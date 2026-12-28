"""Replay frozen UCI 224 recognition under nested sensor failures."""

import argparse
import csv
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import sensor_dropout as fixed

BASE = Path(__file__).resolve().parents[1] / "docs/sensor-dropout"
CALIBRATION = "b0723b8b083c4ee6e9914243a44c3bd271fddcf238733c836f8033afda907eda"
ORIGINAL = "1adc797322f0f957ca3972df1d065269644b00b2808d45bc4c2a7277dc1d1dfa"
DEPTHS = (1, 2, 4, 8, 12, 15)
SEED = 2026122311
N = 16
BITS = np.left_shift(1, np.arange(N)).astype(np.uint16)


def load(path):
    raw = (BASE / "calibration.json").read_bytes()
    if fixed.digest(raw) != CALIBRATION:
        raise ValueError("Unexpected calibration")
    calibration = json.loads(raw)
    version = calibration["version"]
    if fixed.digest(path.read_bytes()) != version["archive"]:
        raise ValueError("Unexpected UCI archive")
    if np.__version__ != version["numpy"]:
        raise ValueError("Unexpected NumPy")
    if (
        fixed.digest(Path(fixed.pattern_memory.__file__).read_bytes())
        != version["core"]
    ):
        raise ValueError("Unexpected recall kernel")
    for name, digest in version["code"].items():
        if fixed.digest(Path(__file__).with_name(name).read_bytes()) != digest:
            raise ValueError("Unexpected stage 2 code")
    cues, observations = [], []
    with ZipFile(path) as archive:
        mean, std, refs, memory = fixed.fit(*fixed.batch(archive, fixed.TRAIN))
        for b in fixed.TEST:
            labels, x = fixed.batch(archive, b)
            cues.append(fixed.encode((x - mean) / std))
            observations.extend((b, row, y) for row, y in enumerate(labels, 1))
    return calibration, refs, memory, np.vstack(cues), np.array(observations)


def walks(rows):
    """A bit set in the uint16 mask denotes one hidden whole sensor."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    order = np.stack([rng.permutation(N) for _ in range(rows)])
    starts = np.argsort(order, axis=1)
    masks = np.zeros((rows, N), np.uint16)
    levels = []
    for offset in range(max(DEPTHS)):
        hidden = np.take_along_axis(order, (starts + offset) % N, axis=1)
        masks |= BITS[hidden]
        if offset + 1 in DEPTHS:
            levels.append(masks.copy())
    return np.stack(levels)


def unique_inputs(masks, cues):
    # The kernel is deterministic and read-only. Drop hidden values before
    # deduplicating, then restore EVERY test attempt in its original order.
    packed = np.packbits(cues.astype(np.uint8), axis=1)
    keys = np.empty((*masks.shape, N + 2), np.uint8)
    keys[..., 0] = masks & 255
    keys[..., 1] = masks >> 8
    keys[..., 2:] = np.where(masks[..., None] & BITS, 0, packed[:, None, :])
    inputs, inverse = np.unique(keys.view("V18").ravel(), return_inverse=True)
    return inputs.view(np.uint8).reshape(-1, N + 2), inverse.reshape(masks.shape)


def evaluate(keys, refs, memory):
    masks = keys[:, 0].astype(np.uint16) + 256 * keys[:, 1].astype(np.uint16)
    visible = ((masks[:, None] & BITS) == 0).repeat(8, axis=1)
    cues = np.unpackbits(keys[:, 2:], axis=1).astype(np.float32)
    results = []
    for cue, keep in zip(cues, visible, strict=True):
        ok, inferred, *scores = fixed.predict(memory, refs, cue, keep)
        results.append([ok, int(inferred, 16) if len(inferred) == 2 else -1, *scores])
    return np.asarray(results, dtype=np.int16)


def verify_single_loss(observations, predictions):
    path = BASE / "test.csv.gz"
    if fixed.digest(path.read_bytes()) != ORIGINAL:
        raise ValueError("Unexpected single-loss reference")
    first = {b: int(np.flatnonzero(observations[:, 0] == b)[0]) for b in fixed.TEST}
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        seen = 0
        for b, row, truth, sensor, _, ok, inferred, *scores in reader:
            if sensor == "0":
                continue
            idx = first[int(b)] + int(row) - 1
            actual = predictions[idx, int(sensor) - 1].tolist()
            if observations[idx].tolist() != [
                int(b),
                int(row),
                int(truth),
            ] or actual != [int(ok), int(inferred, 16), *map(int, scores)]:
                raise ValueError(f"Lost stage 2 parity in {b}/{row}/{sensor}")
            seen += 1
    if seen != len(observations) * N:
        raise ValueError("Missing baseline records")


def panel(path, workers):
    calibration, refs, memory, cues, observations = load(path)
    masks = walks(len(cues))
    keys, inverse = unique_inputs(masks, cues)
    print("Distinct masked inputs:", len(keys), "of", masks.size, flush=True)
    chunks = [(keys[i : i + 512], refs, memory) for i in range(0, len(keys), 512)]
    with Pool(workers) as pool:
        scores = np.vstack(pool.starmap(evaluate, chunks, chunksize=1))
    results = scores[inverse]
    verify_single_loss(observations, results[0])
    return observations, masks, results, len(keys), calibration


def analyze(obs, scores, thresholds, policy):
    truth = obs[:, 2]
    cutoffs = np.array(
        [
            [
                thresholds[str(start if policy == "anchored" else 0)][m]
                for m in fixed.METHODS
            ]
            for start in range(1, N + 1)
        ]
    )
    decisions = np.where(scores[..., 3::2] >= cutoffs, scores[..., 2::2], 0)
    known = truth != 1
    y = np.broadcast_to(truth[:, None], decisions.shape[1:3])

    def totals(actual, preds):
        counts = fixed.describe(actual.ravel(), preds.reshape(-1, len(fixed.METHODS)))
        for name in fixed.METHODS:
            val = counts[name]
            val["declined_fraction"] = round(
                (val["abstain_known"] + val["abstain_unknown"]) / actual.size, 8
            )
            val["unfamiliar_accept_fraction"] = round(
                val["false"] / int((actual == 1).sum()), 8
            )
        return counts

    levels = {}
    for k, pred in zip(DEPTHS, decisions, strict=True):
        row = totals(y, pred)
        by_batch = {}
        for b in fixed.TEST:
            idx = obs[:, 0] == b
            by_batch[str(b)] = totals(y[idx], pred[idx])
        row["batches"] = by_batch
        row["above_limit"] = {}
        row["paired_vs_one"] = {}
        for i, name in enumerate(fixed.METHODS):
            est = pred[..., i]
            over = (est[~known] > 0).sum(axis=0) * 20 > (~known).sum()
            row["above_limit"][name] = (np.flatnonzero(over) + 1).tolist()
            base = decisions[0, ..., i]
            row["paired_vs_one"][name] = {
                "gained": int(((est == y) & (base != y)).sum()),
                "lost": int(((est != y) & (base == y)).sum()),
            }
        row["prefer_filled"] = (
            not row["above_limit"]["filled"]
            and row["gained"] > row["lost"]
            and all(
                row["filled"][key] <= row["direct"][key] for key in ("wrong", "false")
            )
        )
        levels[str(k)] = row
    return levels


def write(folder, obs, masks, scores, distinct, calibration):
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": SEED,
        "sensor_count": N,
        "version": calibration["version"],
        "calibration_sha256": CALIBRATION,
        "reference_sha256": ORIGINAL,
        "thresholds": calibration["thresholds"],
        "rows": len(obs),
        "known_trials_per_level": int((obs[:, 2] != 1).sum()) * N,
        "unknown_trials_per_level": int((obs[:, 2] == 1).sum()) * N,
        "total": masks.size,
        "distinct_inputs": distinct,
        "nonconverged": int((scores[..., 0] == 0).sum()),
    }
    for rule in ("anchored", "intact"):
        report[rule] = analyze(obs, scores, calibration["thresholds"], rule)
    path = folder / "scores.csv.gz"
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6
        ) as stream,
    ):
        stream.write(
            b"depth,batch,row,class,start,hidden_mask,converged,direct_label,direct_score,filled_label,filled_score,recall_label,recall_score\n"
        )
        for depth, group, values in zip(DEPTHS, masks, scores, strict=True):
            for (b, row, y), sets, preds in zip(
                obs.tolist(), group.tolist(), values.tolist(), strict=True
            ):
                for start, (mask, (ok, _, *raw_scores)) in enumerate(
                    zip(sets, preds, strict=True), 1
                ):
                    suffix = ",".join(map(str, raw_scores))
                    stream.write(
                        f"{depth},{b},{row},{y},{start},{mask:04x},{ok},{suffix}\n".encode()
                    )
    report["rows_sha256"] = fixed.digest(gzip.decompress(path.read_bytes()))
    with (folder / "report.json").open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    write(args.out, *panel(args.source, args.workers))

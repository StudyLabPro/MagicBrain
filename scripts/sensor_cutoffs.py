"""Chronological stage 12 transfer study. See docs/sensor-cutoffs/protocol.md."""

import argparse
import csv
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts import sensor_loss as loss
from scripts.sensor_dropout import digest, encode, pattern_memory

SOURCE = "6962b58ee95da3853982dabc444eb0a30ea907c1b97f817bc7369b62cd3ed247"
PROTOCOL = Path(__file__).resolve().parents[1] / "docs/sensor-cutoffs/protocol.md"
KNOWN = (2, 3, 4, 5)
LABELS = (
    "EtOH",
    "Diacetyl_0.1ppm",
    "Diacetyl_1ppm",
    "Phenylethanol_200ppm",
    "Phenylethanol_1000ppm",
)
METHODS = ("direct", "filled")
N = loss.N
DEPTHS = loss.DEPTHS


def features(resistance, phases):
    if not np.isfinite(resistance).all() or (resistance <= 0).any():
        raise ValueError("Invalid resistance")
    indices = [resistance[phases == i] for i in (1, 2, 3)]
    if len(indices[0]) < 60 or min(map(len, indices[1:])) < 4:
        raise ValueError("Incomplete cycle")
    if np.diff(phases).min() < 0 or sum(map(len, indices)) != len(phases):
        raise ValueError("Unexpected phase order")
    baseline = indices[0][-60:].mean(axis=0)
    return np.column_stack(
        [
            part.mean(axis=0) / baseline - 1
            for stage in indices[1:]
            for part in np.array_split(stage, 4)
        ]
    ).ravel()


def files(archive, days):
    return [
        (d, f)
        for d in days
        for f in sorted(archive.namelist())
        if f.startswith(f"Day {d}/") and f.endswith(".csv")
    ]


def read(archive, recordings):
    array, labels = [], []
    for _, name in recordings:
        with archive.open(name) as f:
            header = f.readline().decode().split()
            if (
                header[2:18] != [f"R{i}[Ohm]" for i in range(1, N + 1)]
                or header[-1] != "Cycle_Stage"
            ):
                raise ValueError("Unexpected channel layout")
            data = np.loadtxt(f, usecols=(*range(2, 18), len(header) - 1))
        array.append(features(data[:, :-1], data[:, -1]))
        labels.append(1 + LABELS.index(Path(name).stem.rsplit("_", 1)[0]))
    return np.array(labels), np.stack(array)


def fit(labels, values):
    train = values[labels != 1]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1
    normalized = (values - mean) / std
    refs = encode(np.stack([normalized[labels == k].mean(axis=0) for k in KNOWN]))
    mem = pattern_memory.PatternMemory(128, sparsity=0.5)
    if not np.array_equal(mem.imprint_patterns_batch(refs).patterns, refs):
        raise ValueError("Incomplete training")
    return mean, std, refs, mem


def cutoff(truth, labels, scores, pooled=False):
    """Largest score threshold maximising hits under the group's false limit."""
    if not ((truth == 1).any() and (truth != 1).any()):
        raise ValueError("Need known and unfamiliar observations")
    if labels.shape != scores.shape or labels.shape[1] != len(truth):
        raise ValueError("Unexpected observation count")
    if not np.all(
        ((scores == -1) & (labels == 0))
        | ((scores >= 0) & (scores <= 1000) & np.isin(labels, KNOWN))
    ):
        raise ValueError("Invalid score or label")
    # Score 1001 is the always-decline policy.
    unfamiliar = scores[:, truth == 1, :].transpose(0, 2, 1)
    groups = (
        unfamiliar.reshape(1, -1)
        if pooled
        else unfamiliar.reshape(-1, unfamiliar.shape[-1])
    )

    def survival(x):
        return np.bincount(x[x >= 0], minlength=1002)[::-1].cumsum()[::-1]

    valid = np.logical_and.reduce(
        [20 * survival(group) <= len(group) for group in groups]
    )
    hits = survival(scores[labels == truth[None, :, None]])
    return int(np.flatnonzero(valid & (hits == hits[valid].max()))[-1])


def calibrate(truth, labels, scores):
    return {
        "global": [cutoff(truth, labels, scores)] * len(labels),
        "count": [
            cutoff(truth, labels[i : i + 1], scores[i : i + 1])
            for i in range(len(labels))
        ],
        "pooled": [cutoff(truth, labels, scores, pooled=True)] * len(labels),
    }


def metrics(truth, pred, control):
    expected = truth[:, None]
    known = expected != 1
    ok = pred == expected
    old = control == expected
    false = (~known & (pred != 0)).sum(axis=0)
    unknown = int((~known).sum())
    return {
        "correct": int(ok.sum()),
        "wrong": int((known & ~ok & (pred != 0)).sum()),
        "declined_known": int((known & (pred == 0)).sum()),
        "false": int(false.sum()),
        "declined_unknown": int((~known & (pred == 0)).sum()),
        "declined": int((pred == 0).sum()),
        "gained": int((ok & ~old).sum()),
        "lost": int((~ok & old).sum()),
        "false_by_start": false.tolist(),
        "above_limit": (np.flatnonzero(false * 20 > unknown) + 1).tolist(),
    }


def report(truth, predictions, cuts):
    per = {}
    for i, method in enumerate(METHODS):
        labels, scores = predictions[..., 2 * i], predictions[..., 2 * i + 1]
        rows = {}
        for name, thresholds in cuts[method].items():
            thresholds = np.array(thresholds)
            control = np.where(scores >= cuts[method]["global"][0], labels, 0)
            pred = np.where(scores >= thresholds[:, None, None], labels, 0)
            levels = {
                str(k): metrics(truth, p, c)
                for k, p, c in zip(DEPTHS, pred, control, strict=True)
            }
            totals = {
                key: sum(level[key] for level in levels.values())
                for key in (
                    "correct",
                    "wrong",
                    "declined_known",
                    "false",
                    "declined_unknown",
                    "declined",
                    "gained",
                    "lost",
                )
            }
            totals["groups_over_5pct"] = sum(
                len(level["above_limit"]) for level in levels.values()
            )
            rows[name] = {"levels": levels, "total": totals}
        count, base = rows["count"]["total"], rows["global"]["total"]
        rows["prefer_count"] = bool(
            not count["groups_over_5pct"]
            and count["correct"] > base["correct"]
            and count["wrong"] <= base["wrong"]
            and count["false"] <= base["false"]
        )
        per[method] = rows
    return {
        "recordings": len(truth),
        "unknown_per_start": int((truth == 1).sum()),
        "trials_per_level": len(truth) * N,
        "trials": len(truth) * N * len(DEPTHS),
        **per,
    }


def version(source):
    if digest(source.read_bytes()) != SOURCE:
        raise ValueError("Unexpected archive")
    if np.__version__ != "1.26.4":
        raise ValueError("Use NumPy 1.26.4")
    if (
        digest(Path(pattern_memory.__file__).read_bytes())
        != loss.fixed.CORES["annealed"]
    ):
        raise ValueError("Unexpected kernel")
    return {
        "source": SOURCE,
        "protocol": digest(PROTOCOL.read_bytes()),
        "numpy": np.__version__,
        "kernel": loss.fixed.CORES["annealed"],
        "code": {
            name: digest(Path(__file__).with_name(name).read_bytes())
            for name in (
                "sensor_cutoffs.py",
                "sensor_loss.py",
                "sensor_dropout.py",
                "memory_rejection.py",
                "masked_recall.py",
            )
        },
    }


def write_scores(path, recordings, truth, masks, preds):
    with gzip.open(path, "xt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "day",
                "file",
                "truth",
                "hidden",
                "start",
                "mask",
                "direct_label",
                "direct_score",
                "filled_label",
                "filled_score",
            ]
        )
        for k, group, scores in zip(DEPTHS, masks, preds, strict=True):
            for (d, name), y, ms, values in zip(
                recordings, truth, group, scores, strict=True
            ):
                for start, (mask, scores_row) in enumerate(
                    zip(ms, values, strict=True), 1
                ):
                    writer.writerow(
                        [d, Path(name).name, y, k, start, f"{mask:04x}", *scores_row]
                    )
    return digest(gzip.decompress(path.read_bytes()))


def gated_scores(outcomes):
    scores = outcomes[..., 2:6].copy()
    scores[..., 2:4][outcomes[..., 0] == 0] = (0, -1)
    return scores


def run(source, folder, frozen=None, workers=1):
    ver = version(source)
    mode = "test" if frozen else "calibration"
    result = {"version": ver, "phase": mode, "hidden": DEPTHS, "seed": loss.SEED}
    if frozen:
        raw = frozen.read_bytes()
        previous = json.loads(raw)
        if previous.get("version") != ver or previous.get("phase") != "calibration":
            raise ValueError("Calibration mismatch")
        result["calibration_sha256"] = digest(raw)
    with ZipFile(source) as archive:
        train = files(archive, range(1, 11))
        cal = files(archive, range(11, 21))
        if len(train) != 180 or len(cal) != 161:
            raise ValueError("Incorrect training split")
        mean, std, refs, memory = fit(*read(archive, train))
        sample = files(archive, range(21, 41)) if frozen else cal
        if frozen and len(sample) != 359:
            raise ValueError("Incorrect test split")
        truth, x = read(archive, sample)
    offset = len(train) + (len(cal) if frozen else 0)
    masks = loss.walks(offset + len(sample))[:, offset:]
    cues = encode((x - mean) / std)
    keys, inverse = loss.unique_inputs(masks, cues)
    print(mode, len(keys), "distinct inputs", flush=True)
    chunks = [(keys[i : i + 512], refs, memory) for i in range(0, len(keys), 512)]
    with Pool(workers) as pool:
        outcomes = np.vstack(pool.starmap(loss.evaluate, chunks, chunksize=1))[inverse]
    predictions = gated_scores(outcomes)
    thresholds = (
        previous["thresholds"]
        if frozen
        else {
            m: calibrate(truth, predictions[..., 2 * i], predictions[..., 2 * i + 1])
            for i, m in enumerate(METHODS)
        }
    )
    result.update(
        thresholds=thresholds,
        distinct_patterns=len(np.unique(refs, axis=0)),
        distinct_inputs=len(keys),
        excluded=0,
        nonconverged=int((outcomes[..., 0] == 0).sum()),
        failed_per_depth=(outcomes[..., 0] == 0).sum(axis=(1, 2)).tolist(),
        results=report(truth, predictions, thresholds),
    )
    if frozen:
        periods = np.array([d <= 30 for d, _ in sample])
        result["periods"] = {
            key: report(truth[idx], predictions[:, idx], thresholds)
            for key, idx in (("21-30", periods), ("31-40", ~periods))
        }
    folder.mkdir(parents=True, exist_ok=True)
    result["scores_sha256"] = write_scores(
        folder / (mode + ".csv.gz"), sample, truth, masks, predictions
    )
    with (folder / (mode + ".json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.source, args.out, args.frozen, args.workers)

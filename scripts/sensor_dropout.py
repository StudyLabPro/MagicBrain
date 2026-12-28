"""Reproduce the chronological UCI 224 comparison in docs/sensor-dropout."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.masked_recall import bits, masked_match
from scripts.memory_rejection import CORES, WIDTH, digest, pattern_memory

ARCHIVE = "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4"
METHODS = ("direct", "filled", "recall")
KNOWN = range(2, 7)
SENSORS = range(17)  # zero is the intact control
TRAIN = 1
CAL = range(2, 7)
TEST = range(7, 11)
COUNTS = (0, 445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600)


def batch(archive, number):
    data = []
    with archive.open(f"Dataset/batch{number}.dat") as stream:
        for line in stream:
            label, *fields = line.split()
            if int(label) not in range(1, 7) or len(fields) != WIDTH:
                raise ValueError("Unexpected record")
            values = []
            for i, field in enumerate(fields, 1):
                index, value = field.split(b":")
                if int(index) != i:
                    raise ValueError("Feature order mismatch")
                values.append(float(value))
            data.append([int(label), *values])
    a = np.array(data)
    if len(a) != COUNTS[number] or not np.isfinite(a).all():
        raise ValueError("Invalid batch")
    return a[:, 0].astype(int), a[:, 1:]


def encode(values):
    blocks = values.reshape(-1, 8)
    order = np.argsort(-blocks, axis=1, kind="stable")
    result = np.zeros_like(blocks, dtype=np.float32)
    np.put_along_axis(result, order[:, :4], 1, axis=1)
    return result.reshape(values.shape)


def fit(labels, x):
    train = x[labels != 1]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std[std == 0] = 1
    refs = encode(
        np.stack([((x[labels == k] - mean) / std).mean(axis=0) for k in KNOWN])
    )
    mem = pattern_memory.PatternMemory(WIDTH, sparsity=0.5)
    if not np.array_equal(mem.imprint_patterns_batch(refs).patterns, refs):
        raise ValueError("Incomplete template set")
    return mean, std, refs, mem


def mask(sensor):
    if sensor not in SENSORS:
        raise ValueError("Unknown sensor")
    return np.arange(WIDTH) // 8 + 1 != sensor


def predict(mem, refs, cue, visible):
    result = mem.recall(np.where(visible, cue, np.float32(0.5)))
    inferred = result.recalled_pattern
    full = np.ones(WIDTH, dtype=bool)
    filled = np.where(visible, cue, inferred)
    row = [int(result.converged), bits(inferred[~visible])]
    for signal, keep in ((cue, visible), (filled, full), (inferred, full)):
        label, score = masked_match(refs, signal, keep)
        row.extend((KNOWN[label], score))
    return row


def tune(labels, guesses, scores):
    unknown = labels == 1
    if not unknown.any() or unknown.all():
        raise ValueError("Need known and unfamiliar cases")

    def at_least(selected):
        return np.bincount(scores[selected], minlength=1002)[::-1].cumsum()[::-1]

    hits = at_least(guesses == labels)
    valid = at_least(unknown) * 20 <= unknown.sum()
    return int(np.flatnonzero(valid & (hits == hits[valid].max()))[-1])


def describe(truth, decisions):
    known = truth != 1
    counts = {}
    for name, pred in zip(METHODS, decisions.T, strict=True):
        counts[name] = {
            "correct": int((pred == truth).sum()),
            "wrong": int((known & (pred > 0) & (pred != truth)).sum()),
            "false": int((~known & (pred > 0)).sum()),
            "abstain_known": int((known & (pred == 0)).sum()),
            "abstain_unknown": int((~known & (pred == 0)).sum()),
        }
    direct, filled = (decisions[:, i] == truth for i in (0, 1))
    counts.update(
        gained=int((~direct & filled).sum()), lost=int((direct & ~filled).sum())
    )
    return counts


def summarise(a, cutoffs):
    batches, sensors, truth = a[:, :3].T
    preds = np.zeros((len(a), len(METHODS)), dtype=int)
    if cutoffs is None:
        if set(batches) != set(CAL):
            raise ValueError("Calibration batches only")
        cutoffs = {
            str(s): {
                name: tune(y[:, 2], y[:, 3 + 2 * i], y[:, 4 + 2 * i])
                for i, name in enumerate(METHODS)
            }
            for s in SENSORS
            for y in [a[sensors == s]]
        }
    for s in SENSORS:
        idx = sensors == s
        for i, name in enumerate(METHODS):
            threshold = cutoffs[str(s)][name]
            if type(threshold) is not int or not 0 <= threshold <= 1001:
                raise ValueError("Invalid frozen threshold")
            preds[idx, i] = np.where(
                a[idx, 4 + 2 * i] >= threshold, a[idx, 3 + 2 * i], 0
            )
    if not np.array_equal(preds[sensors == 0, 0], preds[sensors == 0, 1]):
        raise ValueError("Intact controls disagree")

    def group(idx):
        return describe(truth[idx], preds[idx])

    pooled = group(sensors != 0)
    rows = {str(s): group(sensors == s) for s in SENSORS}
    direct, filled = pooled["direct"], pooled["filled"]
    over = [
        s
        for s in SENSORS
        if s
        and 20 * rows[str(s)]["filled"]["false"]
        > int(((sensors == s) & (truth == 1)).sum())
    ]
    return {
        "thresholds": cutoffs,
        "pooled_dropouts": pooled,
        "by_sensor": rows,
        "dropouts_by_batch": {
            str(b): group((batches == b) & (sensors != 0)) for b in sorted(set(batches))
        },
        "above_limit": over,
        "prefer_filled": not over
        and filled["correct"] > direct["correct"]
        and all(filled[k] <= direct[k] for k in ("wrong", "false")),
    }


def run(source, folder, frozen=None):
    data = source.read_bytes()
    if digest(data) != ARCHIVE:
        raise ValueError("Unexpected archive")
    core = digest(Path(pattern_memory.__file__).read_bytes())
    if core != CORES["annealed"]:
        raise ValueError("Unexpected recall kernel")
    code = {
        p: digest(Path(__file__).with_name(p).read_bytes())
        for p in ("sensor_dropout.py", "memory_rejection.py", "masked_recall.py")
    }
    version = {"archive": ARCHIVE, "core": core, "code": code, "numpy": np.__version__}
    phase, subset, cuts = "calibration", CAL, None
    report = {"version": version}
    if frozen:
        raw = frozen.read_bytes()
        previous = json.loads(raw)
        if previous["version"] != version or previous["batches"] != list(CAL):
            raise ValueError("Calibration provenance mismatch")
        cuts = previous["thresholds"]
        report["calibration_sha256"] = digest(raw)
        phase, subset = "test", TEST
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "batch",
            "row",
            "class",
            "sensor",
            "observed_mask",
            "converged",
            "inferred_block",
            *(m + s for m in METHODS for s in ("_label", "_score")),
        ]
    )
    decisions, failures = [], 0
    with ZipFile(io.BytesIO(data)) as archive:
        mean, std, refs, mem = fit(*batch(archive, TRAIN))
        for b in subset:
            labels, x = batch(archive, b)
            cues = encode((x - mean) / std)
            for sensor in SENSORS:
                visible = mask(sensor)
                for n, (label, cue) in enumerate(zip(labels, cues, strict=True), 1):
                    row = predict(mem, refs, cue, visible)
                    failures += 1 - row[0]
                    writer.writerow([b, n, label, sensor, bits(visible), *row])
                    decisions.append([b, sensor, label, *row[2:]])
            print("Completed batch", b, flush=True)
    report.update(summarise(np.array(decisions), cuts))
    rows = buf.getvalue().encode()
    report.update(
        batches=list(subset),
        trials=len(decisions),
        nonconverged=failures,
        rows_sha256=digest(rows),
    )
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (phase + ".csv.gz")).open("xb") as f:
        f.write(gzip.compress(rows, mtime=0))
    with (folder / (phase + ".json")).open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frozen", type=Path)
    args = ap.parse_args()
    run(args.archive, args.out, args.frozen)

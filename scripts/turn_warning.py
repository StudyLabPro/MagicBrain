"""Evaluate paired flight prefixes following docs/turn-warning/protocol.md."""

import argparse
import csv
import gzip
import io
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.masked_recall import bits
from scripts.memory_rejection import CORES, WIDTH, digest, pattern_memory

SCENE = "966b91faffd60d8d202b89f04a8412b88f56b8c572a7b9223c82b7a9ba6c0cbe"
TRAIN, CAL, TEST = range(1, 5), range(5, 9), range(9, 17)
TIMES = (-140, -40, 60, 160)
METHODS = ("direct", "recall", "speed_mm_s")
MASKS = ("intact", "no_rhythm", "no_speed")
ADAPTER = Path(__file__).with_name("turn_observations.mjs")


class Observation(NamedTuple):
    series: int
    draw: int
    delay_ms: int
    offset_ms: int
    jitter_ms: int
    lead_ms: int
    rhythm_hz: float
    delta_vy: float


def draws(series):
    for s in series:
        rng = np.random.default_rng([20261222, 3, s])
        for i in range(128):
            yield {
                "series": s,
                "draw": i,
                "delay": (600, 900)[i % 2],
                "clock": rng.uniform(0, 30),
                "jitter": int(rng.integers(-15, 16)),
                "noise": rng.normal(0, 0.15 if s >= 13 else 0.10, 6).tolist(),
                "paths": [int(rng.integers(2))] if s in TRAIN else [0, 1],
            }


def observe(source, series):
    if digest(source) != SCENE:
        raise ValueError("Wrong flight engine")
    data = {"source": source.decode(), "draws": list(draws(series))}
    raw = subprocess.check_output(["node", ADAPTER], input=json.dumps(data).encode())
    rows = [Observation(*row) for row in json.loads(raw)]
    if len(rows) != sum(4 * len(d["paths"]) for d in data["draws"]):
        raise ValueError("Incomplete series")
    return rows


def encode(values, grid):
    above = np.asarray(values)[..., None] >= grid
    return (
        np.concatenate((above, ~above), axis=-1).astype(np.float32).reshape(-1, WIDTH)
    )


def fit(rows):
    if {r.series for r in rows} != set(TRAIN):
        raise ValueError("Training series only")
    values = np.array([r[-2:] for r in rows])
    truth = np.array([r.lead_ms > 0 for r in rows])
    grid = np.quantile(values, np.arange(1, 33) / 33, axis=0).T
    refs = encode([np.median(values[truth == y], axis=0) for y in (0, 1)], grid)
    memory = pattern_memory.PatternMemory(WIDTH, sparsity=0.5)
    if not np.array_equal(memory.imprint_patterns_batch(refs).patterns, refs):
        raise ValueError("Incomplete templates")
    return grid, refs, memory


def predict(rows, grid, refs, memory):
    delta = refs[1] - refs[0]

    # Equal numbers of active bits make overlap and cosine order equivalent.
    # Reuse deterministic predictions only after erasing the withheld signal.
    @lru_cache(maxsize=2048)
    def score(key):
        cue = np.frombuffer(key, dtype=np.float32)
        result = memory.recall(cue)
        direct = int(np.where(cue == 0.5, 0, cue) @ delta)
        return direct, int(result.recalled_pattern @ delta), int(result.converged)

    cues = encode([r[-2:] for r in rows], grid)
    results = []
    for mask in range(len(MASKS)):
        visible = cues.copy()
        if mask:
            visible[:, (mask - 1) * 64 : mask * 64] = 0.5
        results.append([score(cue.tobytes()) for cue in visible])
    scores = np.stack(results, axis=1)
    velocity = np.floor(1000 * np.array([row.delta_vy for row in rows])).astype(int)
    reference = np.column_stack((velocity, velocity, np.zeros_like(velocity)))
    return np.insert(scores, 2, reference, axis=2)


def tune(truth, scores, *, scalar=False):
    if not truth.any() or truth.all():
        raise ValueError("Both flight paths required")
    choices = []
    thresholds = range(-64, 66)
    if scalar:
        thresholds = sorted(set(scores.tolist()) | {int(scores.max()) + 1})
    for cut in thresholds:
        alerts = scores >= cut
        if 20 * alerts[~truth].sum() <= (~truth).sum():
            choices.append((alerts[truth].sum(), cut))
    return max(choices)[1]


def summarise(rows, predictions, cuts=None):
    series = np.array([r.series for r in rows])
    offset = np.array([r.offset_ms for r in rows])
    truth = np.array([r.lead_ms > 0 for r in rows])
    scores = predictions[:, :, :-1]
    if cuts is None:
        if set(series) != set(CAL):
            raise ValueError("Calibration series only")
        cuts = {
            m: tune(truth, scores[:, 0, j], scalar=m == "speed_mm_s")
            for j, m in enumerate(METHODS)
        }
    elif set(series) != set(TEST):
        raise ValueError("Test series only")
    decisions = scores >= [cuts[m] for m in METHODS]
    decisions[:, 2, 2] = False  # No velocity measurement for scalar reference.
    paired = np.asarray(rows).reshape(-1, 2, 4, len(Observation._fields))
    same = np.array_equal
    if not (
        same(paired[:, 0, :, :5], paired[:, 1, :, :5])
        and (paired[:, :, :, 3] == TIMES).all()
        and (paired[:, 0, :, 5] == 0).all()
        and (paired[:, 1, :, 5] > 0).all()
        and same(paired[:, 0, :, 6], paired[:, 1, :, 6])
        and same(paired[:, 0, :2, 7], paired[:, 1, :2, 7])
        and same(scores[~truth & (offset < 0)], scores[truth & (offset < 0)])
        and same(scores[~truth, 2], scores[truth, 2])
    ):
        raise ValueError("Counterfactual pair or causal control failed")

    def group(selected):
        records = {}
        for j, method in enumerate(METHODS):
            intact = decisions[selected, 0, j]
            reference = truth[selected]
            records[method] = {}
            for i, mask in enumerate(MASKS):
                alerts = decisions[selected, i, j]
                errors = alerts != reference
                changed = alerts != intact
                records[method][mask] = {
                    "errors": int(errors.sum()),
                    "false": int(alerts[~reference].sum()),
                    "misses": int((~alerts[reference]).sum()),
                    "fixed": int((changed & ~errors).sum()),
                    "lost": int((changed & errors).sum()),
                }
        return {"pairs": int(selected.sum() // 2), **records}

    by_window = {}
    for t in TIMES:
        by_window[str(t)] = {
            name: group((offset == t) & idx)
            for name, idx in (
                ("all", series > 0),
                ("nominal", series <= 12),
                ("stress", series >= 13),
            )
            if idx.any()
        }
    return {
        "cutoffs": cuts,
        "series": sorted(set(series.tolist())),
        "nonconverged": int((predictions[:, :, -1] == 0).sum()),
        "by_window_ms": by_window,
    }


def evaluate(source, fitted, series, cuts=None):
    rows = observe(source, series)
    predictions = predict(rows, *fitted)
    report = summarise(rows, predictions, cuts)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([*Observation._fields, "mask", *METHODS, "converged"])
    for row, scores in zip(rows, predictions, strict=True):
        for mask, result in zip(MASKS, scores, strict=True):
            writer.writerow([*row, mask, *result])
    evidence = buf.getvalue().encode()
    report["rows_sha256"] = digest(evidence)
    return report, evidence


def run(scene, folder, frozen=None):
    source = scene.read_bytes()
    core = digest(Path(pattern_memory.__file__).read_bytes())
    if core != CORES["annealed"]:
        raise ValueError("Unexpected recall kernel")
    fitted = fit(observe(source, TRAIN))
    report, evidence = evaluate(source, fitted, CAL)
    phase = "calibration"
    report.update(
        scene=SCENE,
        core=core,
        numpy=np.__version__,
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        code={
            p.name: digest(p.read_bytes())
            for p in (
                ADAPTER,
                Path(__file__),
                ADAPTER.with_name("masked_recall.py"),
                ADAPTER.with_name("memory_rejection.py"),
            )
        },
        quantiles=fitted[0].tolist(),
        templates=[bits(x) for x in fitted[1]],
    )
    if frozen is not None:
        raw = frozen.read_bytes()
        if json.loads(raw) != report:
            raise ValueError("Frozen calibration does not match replay")
        phase = "test"
        report, evidence = evaluate(source, fitted, TEST, report["cutoffs"])
        report["calibration_sha256"] = digest(raw)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (phase + ".csv.gz")).open("xb") as stream:
        stream.write(gzip.compress(evidence, mtime=0))
    with (folder / (phase + ".json")).open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    run(args.scene, args.out, args.frozen)

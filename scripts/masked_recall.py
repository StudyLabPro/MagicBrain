"""Paired original-signal and reconstructed-signal screening with missing features."""

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from math import isqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.memory_rejection import (
    CALIBRATION,
    CORES,
    ONES,
    STORED,
    TEST,
    WIDTH,
    corrupt,
    digest,
    match,
    pattern_memory,
    sources,
)

MISSING = (0, 32, 64, 96)
METHODS = ("direct", "screened", "post")
REPEATS = 5


class Row(NamedTuple):
    library: int
    source: int
    draw: int
    missing: int
    mask: str
    observed: str
    direct_label: int
    direct_score: int
    memory_label: int
    memory_score: int
    converged: int


def masked_match(templates, cue, visible):
    """Rank exact squared cosines, then round the winning score down to the grid."""
    x = cue[visible].astype(np.int64)
    refs = templates[:, visible].astype(np.int64)
    numerators = (refs @ x) ** 2
    denominators = np.maximum(1, refs.sum(axis=1) * x.sum())
    best = 0
    for i in range(1, len(refs)):
        if numerators[i] * denominators[best] > numerators[best] * denominators[i]:
            best = i
    return best, isqrt(int(numerators[best]) * 1_000_000 // int(denominators[best]))


def bits(x):
    return np.packbits(x.astype(np.uint8)).tobytes().hex()


def evaluate(memory, templates, cue, visible):
    direct = masked_match(templates, cue, visible)
    result = memory.recall(np.where(visible, cue, np.float32(0.5)))
    label, overlap = match(templates, result.recalled_pattern)
    if result.matched_index != label or result.similarity != overlap / ONES:
        raise ValueError("Inconsistent recall score")
    return *direct, label, overlap * 1000 // ONES, int(result.converged)


def generate(library):
    rng = np.random.Generator(np.random.PCG64([20261222, 2, library]))
    clean, _ = sources(rng)
    templates = clean[:STORED]
    memory = pattern_memory.PatternMemory(WIDTH, sparsity=ONES / WIDTH)
    imprint = memory.imprint_patterns_batch(templates)
    if not np.array_equal(imprint.patterns, templates):
        raise ValueError("Incomplete library")
    for source, pattern in enumerate(clean):
        for draw in range(REPEATS):
            cue = corrupt(rng, pattern, 8)
            order = rng.permutation(WIDTH)
            for missing in MISSING:
                visible = np.ones(WIDTH, dtype=bool)
                visible[order[:missing]] = False
                yield Row(
                    library,
                    source,
                    draw,
                    missing,
                    bits(visible),
                    bits(cue * visible),
                    *evaluate(memory, templates, cue, visible),
                )


def signals(row, method):
    if method not in METHODS:
        raise ValueError("Unknown screen")
    label = row.direct_label if method == "direct" else row.memory_label
    score = row.memory_score if method == "post" else row.direct_score
    return label, score


def tune(rows, method):
    if {r.library for r in rows} != set(CALIBRATION) or len(
        {r.missing for r in rows}
    ) != 1:
        raise ValueError("Use one level and calibration libraries only")
    known, unknown = Counter(), Counter()
    for r in rows:
        label, score = signals(r, method)
        if r.source >= STORED:
            unknown[score] += 1
        elif label == r.source:
            known[score] += 1
    if sum(unknown.values()) != 400 or len(rows) != 800:
        raise ValueError("Incomplete calibration")
    best, hits, errors = (0, 1001), 0, 0
    for threshold in range(1000, -1, -1):
        hits += known[threshold]
        errors += unknown[threshold]
        if errors > 20:
            break
        best = max(best, (hits, threshold))
    return best[1]


def score(rows, method, threshold):
    counts = {
        "correct": 0,
        "wrong": 0,
        "false": 0,
        "abstain_known": 0,
        "abstain_unknown": 0,
    }
    for row in rows:
        label, similarity = signals(row, method)
        known = row.source < STORED
        if similarity < threshold:
            key = "abstain_known" if known else "abstain_unknown"
        elif not known:
            key = "false"
        else:
            key = "correct" if row.source == label else "wrong"
        counts[key] += 1
    return counts


def frozen_thresholds(data, version):
    calibration = json.loads(data)
    thresholds = calibration["thresholds"]
    if (
        calibration["version"] != version
        or calibration["libraries"] != list(CALIBRATION)
        or set(thresholds) != set(map(str, MISSING))
    ):
        raise ValueError("Mismatched calibration")
    for level in thresholds.values():
        if set(level) != set(METHODS) or any(
            type(t) is not int or not 0 <= t <= 1001 for t in level.values()
        ):
            raise ValueError("Invalid threshold")
    return thresholds


def run(folder, frozen):
    core = digest(Path(pattern_memory.__file__).read_bytes())
    if core != CORES["annealed"]:
        raise ValueError("Expected the registered memory implementation")
    version = {
        p.name: digest(p.read_bytes())
        for p in (Path(__file__), Path(__file__).with_name("memory_rejection.py"))
    }
    version.update(core=core, numpy=np.__version__)
    phase = "test" if frozen else "calibration"
    libraries = TEST if frozen else CALIBRATION
    report = {"version": version, "libraries": list(libraries), "scores": {}}
    if frozen:
        data = frozen.read_bytes()
        thresholds = frozen_thresholds(data, version)
        report["calibration_sha256"] = digest(data)
    else:
        thresholds = {}
    rows = [r for library in libraries for r in generate(library)]
    for n in MISSING:
        level = [r for r in rows if r.missing == n]
        if not frozen:
            thresholds[str(n)] = {m: tune(level, m) for m in METHODS}
        report["scores"][str(n)] = {
            m: score(level, m, thresholds[str(n)][m]) for m in METHODS
        }
    report["thresholds"] = thresholds
    report["nonconverged"] = sum(1 - r.converged for r in rows)
    if frozen:
        report["prefer_screened"] = all(
            results["screened"]["correct"] > results["direct"]["correct"]
            and results["screened"]["false"] <= results["direct"]["false"]
            for missing, results in report["scores"].items()
            if int(missing) > 0
        )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(Row._fields)
    writer.writerows(rows)
    data = buf.getvalue().encode()
    report["rows_sha256"] = digest(data)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (phase + ".csv.gz")).open("xb") as out:
        out.write(gzip.compress(data, mtime=0))
    with (folder / (phase + ".json")).open("x") as out:
        json.dump(report, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    run(args.out, args.frozen)

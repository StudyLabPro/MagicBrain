"""Paired stage 1 abstention benchmark. See docs/memory-rejection/protocol.md."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from magicbrain.neurogenesis import pattern_memory

SEED = 20261222
WIDTH, ONES, STORED, REPEATS = 128, 64, 8, 20
CALIBRATION, TEST = range(10), range(10, 30)
METHODS = ("nearest", "recall")
CORES = {
    "annealed": "75908db24f1e2ea515ef5fd536257b47a463ad22ce250ac73ae515a3cf7e76ef",
    "kwta": "8a37372f7278228058647b3a03341b21d5e47c1af999bffcdca8faa604ee1b51",
}


class Trial(NamedTuple):
    library: int
    source: int
    kind: str
    parent: int
    query: int
    source_hex: str
    query_hex: str
    nearest_label: int
    nearest_overlap: int
    recall_label: int
    recall_overlap: int
    iterations: int
    converged: int


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def uniform(rng):
    bits = np.zeros(WIDTH, dtype=np.float32)
    bits[rng.choice(WIDTH, ONES, replace=False)] = 1
    return bits


def corrupt(rng, bits, count):
    noisy = bits.copy()
    noisy[rng.choice(np.flatnonzero(bits), count, replace=False)] = 0
    noisy[rng.choice(np.flatnonzero(bits == 0), count, replace=False)] = 1
    return noisy


def sources(rng):
    clean, parents = [], []

    def append(parent=-1):
        while True:
            x = uniform(rng) if parent == -1 else corrupt(rng, clean[parent], 4)
            if not any(np.array_equal(x, other) for other in clean):
                clean.append(x)
                parents.append(parent)
                return

    for _ in range(STORED):
        append()
    for parent in rng.choice(STORED, 4, replace=False):
        append(int(parent))
    for _ in range(4):
        append()
    return np.stack(clean), parents


def match(templates, query):
    # All vectors have fixed norm eight. Cosine is exactly overlap / 64.
    overlaps = templates @ query
    index = int(np.argmax(overlaps))
    return index, int(overlaps[index])


def trials(library, cpu):
    rng = np.random.Generator(np.random.PCG64([SEED, library]))
    clean, parents = sources(rng)
    templates = clean[:STORED]
    start = time.process_time_ns()
    memory = pattern_memory.PatternMemory(WIDTH, sparsity=ONES / WIDTH)
    result = memory.imprint_patterns_batch(templates)
    cpu["imprint"] += time.process_time_ns() - start
    if not np.array_equal(result.patterns, templates):
        raise RuntimeError("Incomplete library")
    for source, pattern in enumerate(clean):
        kind = (
            "familiar"
            if source < STORED
            else "close"
            if parents[source] >= 0
            else "independent"
        )
        for q in range(REPEATS):
            query = corrupt(rng, pattern, 8)
            start = time.process_time_ns()
            direct = match(templates, query)
            cpu["nearest"] += time.process_time_ns() - start
            start = time.process_time_ns()
            recalled = memory.recall(query)
            cpu["recall"] += time.process_time_ns() - start
            # Independently check the matching rule and fixed norm before scoring.
            bits = recalled.recalled_pattern
            if np.count_nonzero(bits == 1) != ONES or np.count_nonzero(bits) != ONES:
                raise RuntimeError("Recall did not return a balanced binary code")
            label, overlap = match(templates, bits)
            if recalled.matched_index != label or recalled.similarity != overlap / ONES:
                raise RuntimeError("Recall and direct matching rules differ")
            yield Trial(
                library,
                source,
                kind,
                parents[source],
                q,
                np.packbits(pattern.astype(np.uint8)).tobytes().hex(),
                np.packbits(query.astype(np.uint8)).tobytes().hex(),
                *direct,
                label,
                overlap,
                recalled.iterations,
                int(recalled.converged),
            )
    if not np.array_equal(result.weight_matrix, memory.W):
        raise RuntimeError("Memory weights changed during recall")


def classify(row, method, threshold):
    if getattr(row, method + "_overlap") < threshold:
        return "abstain"
    if row.kind != "familiar":
        return "false"
    return "correct" if getattr(row, method + "_label") == row.source else "wrong"


def calibrate(rows):
    if {row.library for row in rows} != set(CALIBRATION):
        raise ValueError("Calibration requires only libraries 0 to 9")
    thresholds = {}
    for method in METHODS:
        correct, false = Counter(), Counter()
        for row in rows:
            score = getattr(row, method + "_overlap")
            answer = classify(row, method, 0)
            if answer == "correct":
                correct[score] += 1
            elif answer == "false":
                false[score] += 1
        # Include the above-maximum threshold. Break ties towards abstention.
        best = (0, ONES + 1)
        hits = errors = 0
        for t in range(ONES, -1, -1):
            hits += correct[t]
            errors += false[t]
            if errors > 80:
                break
            best = max(best, (hits, t))
        thresholds[method] = best[1]
    return thresholds


def summary(rows, method, threshold):
    groups = {}
    for kind in ("familiar", "close", "independent"):
        counts = Counter(classify(r, method, threshold) for r in rows if r.kind == kind)
        groups[kind] = {"n": sum(counts.values()), "abstain": counts["abstain"]}
        if kind == "familiar":
            groups[kind].update(correct=counts["correct"], wrong=counts["wrong"])
        else:
            groups[kind]["false"] = counts["false"]
    false = groups["close"]["false"] + groups["independent"]["false"]
    return {
        **groups,
        "correct_rate": groups["familiar"]["correct"] / groups["familiar"]["n"],
        "false_rate": false / (groups["close"]["n"] + groups["independent"]["n"]),
        "abstention_rate": sum(g["abstain"] for g in groups.values()) / len(rows),
    }


def error_map(rows, method, threshold):
    counts = Counter(
        (r.library, r.source, getattr(r, method + "_label"))
        for r in rows
        if getattr(r, method + "_overlap") >= 61
        and classify(r, method, threshold) in ("wrong", "false")
    )
    return [
        {"library": lib, "source": src, "prediction": prediction, "count": count}
        for (lib, src, prediction), count in sorted(counts.items())
    ]


def paired_interval(deltas):
    if len(deltas) != len(TEST):
        raise ValueError("Expected one paired difference per held-out library")
    rng = np.random.Generator(np.random.PCG64([SEED, 30]))
    indices = rng.integers(len(TEST), size=(100_000, len(TEST)))
    gains = np.asarray(deltas)[indices].sum(axis=1) / (len(TEST) * STORED * REPEATS)
    return np.quantile(gains, [0.025, 0.975], method="linear").tolist()


def answers(rows, thresholds):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow((*Trial._fields, "nearest_answer", "recall_answer"))
    for row in rows:
        writer.writerow((*row, *(classify(row, m, thresholds[m]) for m in METHODS)))
    return buf.getvalue().encode()


def frozen(path, provenance):
    data = path.read_bytes()
    lock = json.loads(data)
    if lock["provenance"] != provenance or lock["libraries"] != list(CALIBRATION):
        raise ValueError("Mismatched calibration protocol, code or split")
    csv_data = gzip.decompress(path.with_suffix(".csv.gz").read_bytes())
    if digest(csv_data) != lock["answers_sha256"]:
        raise ValueError("Calibration data changed")
    rows = [
        Trial(
            *(
                v if key in ("kind", "source_hex", "query_hex") else int(v)
                for key, v in zip(Trial._fields, record)
            )
        )
        for record in list(csv.reader(io.StringIO(csv_data.decode())))[1:]
    ]
    if len(rows) != 3200 or calibrate(rows) != lock["minimum_overlap"]:
        raise ValueError("Calibration thresholds do not match the answers")
    return lock["minimum_overlap"], digest(data)


def run(model, out, calibration=None):
    core = digest(Path(pattern_memory.__file__).read_bytes())
    if core != CORES[model]:
        raise ValueError("Unexpected PatternMemory version for " + model)
    provenance = {
        "model": model,
        "seed": SEED,
        "numpy": np.__version__,
        "core_sha256": core,
        "runner_sha256": digest(Path(__file__).read_bytes()),
    }
    phase = "test" if calibration else "calibration"
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / (phase + ext) for ext in (".json", ".csv.gz", "-resources.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a fresh output location")
    libraries = TEST if calibration else CALIBRATION
    report = {"provenance": provenance, "libraries": list(libraries)}
    if calibration:
        thresholds, lock_hash = frozen(calibration, provenance)
        report["calibration_sha256"] = lock_hash
    start = time.perf_counter()
    cpu = Counter()
    banks = [list(trials(i, cpu)) for i in libraries]
    elapsed = time.perf_counter() - start
    rows = [r for bank in banks for r in bank]
    if not calibration:
        thresholds = calibrate(rows)
    report["queries"] = len(rows)
    report["minimum_overlap"] = thresholds
    report["nonconverged"] = sum(1 - r.converged for r in rows)
    report["methods"] = {m: summary(rows, m, thresholds[m]) for m in METHODS}
    report["error_map_095"] = {m: error_map(rows, m, thresholds[m]) for m in METHODS}
    report["per_library"] = [
        {
            "library": bank[0].library,
            **{m: summary(bank, m, thresholds[m]) for m in METHODS},
        }
        for bank in banks
    ]
    if calibration:
        deltas = [
            b["recall"]["familiar"]["correct"] - b["nearest"]["familiar"]["correct"]
            for b in report["per_library"]
        ]
        interval = paired_interval(deltas)
        recall, direct = report["methods"]["recall"], report["methods"]["nearest"]
        report["decision"] = {
            "correct_gain": sum(deltas) / (len(TEST) * STORED * REPEATS),
            "paired_95_interval": interval,
            "false_rate_increased": recall["false_rate"] > direct["false_rate"],
            "passes_gate": interval[0] > 0
            and recall["false_rate"] <= direct["false_rate"],
            "primary": model == "annealed",
        }
    table = answers(rows, thresholds)
    report["answers_sha256"] = digest(table)
    resources = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "trial_wall_seconds": elapsed,
        "cpu_nanoseconds": dict(cpu),
    }
    paths[1].write_bytes(gzip.compress(table, mtime=0))
    paths[2].write_text(json.dumps(resources, indent=2) + "\n")
    paths[0].write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=CORES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--frozen",
        type=Path,
        help="Score held-out libraries using this calibration JSON.",
    )
    args = parser.parse_args()
    run(args.model, args.out, args.frozen)

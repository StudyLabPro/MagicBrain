"""Paired CPU pilot. Run at the project root via python -m scripts.memory_pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import platform
import struct
import time
from pathlib import Path

import numpy as np

from magicbrain.neurogenesis.pattern_memory import PatternMemory

# SHA-256 of uncompressed test images. Never import sample labels.
INPUTS = {
    "MNIST": "0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7",
    "FashionMNIST": "5b4141f0afbad91edebe8549f8fcffe087ea10ca49f1dbef5c9a5cd8815ce37b",
}
METHODS = ("nearest", "annealed", "kwta")
CONDITIONS = ("clean", "hidden50", "swap20", "swap40")
SEED = 20261221
BANKS = 5
BANK_SIZE = 20


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def codes(root, dataset, indices):
    """2x2 average pooling, top 19 pixels, stable index order on ties."""
    path = root / dataset / "raw" / "t10k-images-idx3-ubyte"
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != INPUTS[dataset]:
        raise ValueError(f"unexpected SHA-256 for {dataset}")
    if struct.unpack(">4I", blob[:16]) != (2051, 10000, 28, 28):
        raise ValueError(f"unexpected IDX header for {dataset}")
    images = np.frombuffer(blob, dtype=np.uint8, offset=16).reshape(10000, 28, 28)
    pools = images[indices].reshape(-1, 14, 2, 14, 2).sum((2, 4), dtype=np.int32)
    # Sums and averages induce exactly the same ordering.
    winners = np.argsort(-pools.reshape(-1, 196), kind="stable")[:, :19]
    result = np.zeros((len(indices), 196), dtype=np.float32)
    np.put_along_axis(result, winners, 1, axis=1)
    return result


def corrupt(x, condition, rng):
    cue = x.copy()
    visible = np.ones(len(x), dtype=bool)
    if condition == "hidden50":
        visible[rng.choice(len(x), len(x) // 2, replace=False)] = False
        cue[~visible] = x.mean()
    elif condition in ("swap20", "swap40"):
        rate = 0.2 if condition == "swap20" else 0.4
        count = round(rate * x.sum())
        cue[rng.choice(np.flatnonzero(x), count, replace=False)] = 0
        cue[rng.choice(np.flatnonzero(x == 0), count, replace=False)] = 1
    elif condition != "clean":
        raise ValueError("unknown corruption")
    return cue, visible


def evaluate(method, memory, bank, cue, visible):
    if method == "nearest":
        distance = np.count_nonzero((bank != cue) & visible, axis=1)
        index = int(distance.argmin())
        return bank[index], index, None, None, int((distance == distance[index]).sum())
    result = memory.recall(cue, max_iterations=200, method=method)
    return (
        result.recalled_pattern,
        result.matched_index,
        int(result.iterations),
        int(result.converged),
        None,
    )


def packed(bits):
    return np.packbits(bits.astype(np.uint8)).tobytes().hex()


def experiment(root):
    for dataset_id, dataset in enumerate(("random128", *INPUTS)):
        sample = np.random.default_rng([SEED, dataset_id])
        indices = sample.permutation(10000)[: BANKS * BANK_SIZE]
        if dataset == "random128":
            all_codes = np.zeros((len(indices), 128), dtype=np.float32)
            for row in all_codes:
                row[sample.choice(128, 12, replace=False)] = 1
        else:
            all_codes = codes(root, dataset, indices)
        for b, bank in enumerate(np.split(all_codes, BANKS)):
            n = bank.shape[1]
            memory = PatternMemory(n, sparsity=0.1, max_capacity_fraction=0.2)
            if memory.imprint_patterns_batch(bank).n_patterns != BANK_SIZE:
                raise RuntimeError("truncated memory bank")
            checksum = hashlib.sha256(memory.W.tobytes()).hexdigest()
            for target, pattern in enumerate(bank):
                for c, condition in enumerate(CONDITIONS):
                    rng = np.random.default_rng([SEED, dataset_id, b, target, c])
                    cue, visible = corrupt(pattern, condition, rng)
                    offset = (b + target + c) % len(METHODS)
                    for method in METHODS[offset:] + METHODS[:offset]:
                        start = time.process_time_ns()
                        state, index, steps, done, ties = evaluate(
                            method, memory, bank, cue, visible
                        )
                        cpu_ns = time.process_time_ns() - start
                        yield (
                            {
                                "dataset": dataset,
                                "bank": b,
                                "target": target,
                                "source_index": int(indices[b * BANK_SIZE + target])
                                if dataset != "random128"
                                else None,
                                "condition": condition,
                                "hidden": packed(~visible),
                                "flipped": packed((cue != pattern) & visible),
                                "method": method,
                                "exact": int(np.array_equal(state, pattern)),
                                "bit_errors": int(np.count_nonzero(state != pattern)),
                                "prediction": index,
                                "correct_index": int(index == target),
                                "iterations": steps,
                                "converged": done,
                                "nearest_ties": ties,
                                "weights_sha256": checksum,
                            },
                            cpu_ns,
                        )
            if hashlib.sha256(memory.W.tobytes()).hexdigest() != checksum:
                raise RuntimeError("weights changed during recall")


def aggregate(rows):
    groups = {}
    for r in rows:
        key = (r["dataset"], r["condition"], r["method"])
        groups.setdefault(key, []).append(r)

    def mean(group, field):
        return sum(r[field] for r in group) / len(group)

    records = []
    for (dataset, condition, method), group in sorted(groups.items()):
        if len(group) != BANKS * BANK_SIZE:
            raise RuntimeError("incomplete condition")
        records.append(
            {
                "dataset": dataset,
                "condition": condition,
                "method": method,
                "n": len(group),
                "exact_fraction": mean(group, "exact"),
                "correct_index_fraction": mean(group, "correct_index"),
                "mean_bit_errors": mean(group, "bit_errors"),
                "exact_fraction_per_bank": [
                    mean([r for r in group if r["bank"] == i], "exact")
                    for i in range(BANKS)
                ],
                "nonconverged": sum(r["converged"] == 0 for r in group)
                if method != "nearest"
                else None,
                "iteration_limit": sum(
                    r["converged"] == 0 and r["iterations"] == 200 for r in group
                )
                if method != "nearest"
                else None,
                "nearest_tied": sum(r["nearest_ties"] > 1 for r in group)
                if method == "nearest"
                else None,
            }
        )
    return records


def peak_rss_kib():
    """Use this Linux process image's high-water mark, excluding earlier execs."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:") and line.endswith(" kB"):
            return int(line.split()[1])
    raise RuntimeError("Linux procfs with VmHWM required for peak RSS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(variable) != "1":
            parser.error(f"set {variable}=1 before starting Python")
    args.out.mkdir(parents=True, exist_ok=False)
    costs = {m: 0 for m in METHODS}
    rows = []
    cpu, wall = time.process_time(), time.perf_counter()
    for row, ns in experiment(args.data):
        rows.append(row)
        costs[row["method"]] += ns
    elapsed = time.perf_counter() - wall
    used = time.process_time() - cpu
    summary = aggregate(rows)
    path = args.out / "trials.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "seed": SEED,
        "banks": BANKS,
        "bank_size": BANK_SIZE,
        "data_sha256": INPUTS,
        "script_sha256": digest(__file__),
        "core_sha256": digest(inspect.getfile(PatternMemory)),
        "trials_sha256": digest(path),
        "rows": len(rows),
        "summary": summary,
    }
    resources = {
        "cpu_seconds": used,
        "wall_seconds": elapsed,
        "recall_cpu_seconds": {m: ns / 1e9 for m, ns in costs.items()},
        "peak_rss_kib_linux": peak_rss_kib(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": platform.machine(),
        "system": platform.system(),
    }
    for filename, data in (("report", report), ("resources", resources)):
        (args.out / f"{filename}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(f"rows={len(rows)} sha256={report['trials_sha256']}")
    print(json.dumps(resources, indent=2))


if __name__ == "__main__":
    main()

"""Paired local CPU experiment. See docs/certified-recall/DECISION.md."""

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from random import Random
from statistics import median

from candidate.magicbrain import hopfield as new
from control.magicbrain import hopfield as scan
from reference.magicbrain import hopfield as old

PINS = [
    "d7b8d755ca249a2eef5e98a1125265a1ea6134bc4a70ce273a9128b0f33fe6da",
    "698f05d73992e6c8de57b37a1f21f44d850e273d2ae48c158a709870c69e8237",
]
PAIRS = {
    "full": ("old_full", "full"),
    "packed_full": ("full", "packed_full"),
    "short": ("full", "short"),
    "reuse": ("short", "packed_short"),
    "word_pruning": ("scan_short", "packed_short"),
}


def digest(rows, items):
    return hashlib.sha256(
        json.dumps([rows, items], separators=(",", ":")).encode()
    ).hexdigest()


def long_case():
    """A long-input stress test with fixed noise, missing signs and ties."""
    rng = Random(72112028)
    width = 4096
    rows = [rng.choices((-1, 1), k=width) for _ in range(64)]
    bank = old.PrototypeBank(rows)
    items = []
    for i, source in enumerate(rows):
        # Four observation regimes. The stress set uses a Python reference.
        seen = source.copy()
        flips, hidden = [(0, 0), (128, 512), (32, 2304), (2000, 0)][i % 4]
        indices = rng.sample(range(width), flips + hidden)
        for k in indices[:flips]:
            seen[k] *= -1
        for k in indices[flips:]:
            seen[k] = 0
        budget = i % 3
        prediction = bank.certify(seen, backend="python", error_budget=budget)[
            "prediction"
        ]
        items.append((seen, budget, prediction))
    return rows, items


def schedule(names, seed):
    rng = Random(seed)
    base = list(names)
    rng.shuffle(base)
    orders = []
    for order in (base, base[::-1]):
        orders.extend(order[i:] + order[:i] for i in range(len(order)))
    rng.shuffle(orders)
    return orders


def measure(fn, queries, passes, backend, full):
    # No clocks in the inner loop. Each call includes the same outcome check.
    cpu = time.process_time_ns()
    wall = time.perf_counter_ns()
    for _ in range(passes):
        for cue, budget, expected in queries:
            result = fn(cue, error_budget=budget, backend=backend)
            prediction = result["prediction"] if full else result
            if prediction != expected:
                raise ValueError("A decision changed during measurement")
    wall = time.perf_counter_ns() - wall
    cpu = time.process_time_ns() - cpu
    return {"cpu_ns": cpu, "wall_ns": wall}


def benchmark(rows, items, passes, args):
    baseline = old.PrototypeBank(rows)
    candidate = new.PrototypeBank(rows)
    control = scan.PrototypeBank(rows)
    prepared = [(new.PackedObservation(x), e, y) for x, e, y in items]
    alternate = [(scan.PackedObservation(x), e, y) for x, e, y in items]
    methods = {
        "old_full": (baseline.certify, items, True),
        "full": (candidate.certify, items, True),
        "packed_full": (candidate.certify, prepared, True),
        "short": (candidate.decide, items, False),
        "packed_short": (candidate.decide, prepared, False),
        "scan_short": (control.decide, alternate, False),
    }
    for cue, budget, expected in items:
        prior = baseline.certify(cue, error_budget=budget, backend=args.backend)
        packed = new.PackedObservation(cue)
        if prior["prediction"] != expected or prior["backend"] != args.backend:
            raise ValueError("Reference mismatch")
        for value in (cue, packed):
            if (
                candidate.certify(value, error_budget=budget, backend=args.backend)
                != prior
            ):
                raise ValueError("Certificate changed")
    for fn, queries, full in methods.values():
        measure(fn, queries, 1, args.backend, full)
    blocks = []
    for order in schedule(methods, args.seed):
        block = {}
        for name in order:
            fn, queries, full = methods[name]
            block[name] = measure(fn, queries, passes, args.backend, full)
        blocks.append(block)
    calls = passes * len(items)
    stats = {
        name: {
            key: median(b[name][key] for b in blocks) / calls
            for key in ("cpu_ns", "wall_ns")
        }
        for name in methods
    }
    paired = {}
    for name, (a, b) in PAIRS.items():
        ratios = [block[a]["cpu_ns"] / block[b]["cpu_ns"] for block in blocks]
        paired[name] = {
            "ratio": f"{a}/{b}",
            "median": median(ratios),
            "min": min(ratios),
            "max": max(ratios),
            "faster_blocks": sum(r > 1 for r in ratios),
        }
    return {
        "rows": len(rows),
        "width": len(rows[0]),
        "inputs_sha256": digest(rows, items),
        "queries": len(items),
        "abstentions": sum(item[2] is None for item in items),
        "calls_per_method_per_block": calls,
        "total_timed_calls": calls * len(methods) * len(blocks),
        "median_per_call": stats,
        "paired_cpu": paired,
        "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--backend", choices=["c", "asm"], default="c")
    args = parser.parse_args()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    files = {}
    for variant, module in (("reference", old), ("candidate", new), ("control", scan)):
        files[variant] = {
            Path(part.__file__).name: hashlib.sha256(
                Path(part.__file__).read_bytes()
            ).hexdigest()
            for part in (module, module._votes)
        }
    if len({m._votes.__file__ for m in (old, new, scan)}) != 3:
        raise ValueError("Expected three independent native builds")
    cases = json.loads(args.inputs.read_bytes())
    if [digest(rows, items) for rows, items, _, _ in cases] != PINS:
        raise ValueError("Expected the two fixed pilot series")
    runs = [benchmark(rows, items, 16, args) for rows, items, _, _ in cases]
    runs.append(benchmark(*long_case(), 3, args))
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "platform": platform.machine(),
                "cpu": cpu,
                "backend": args.backend,
                "order_seed": args.seed,
                "loaded_sha256": files,
                "series": runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""Compare three query policies on held-out IDX images with exact full-score checks."""

from __future__ import annotations

import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path
import platform
import struct
import sys
from time import process_time_ns

import numpy as np
from magicbrain import ActiveClassBank, PackedObservation, PrototypeBank, hopfield
from helpers import digest, encode, permutation, read_idx, require, train

HERE = Path(__file__).resolve().parent
DATASETS = ("MNIST", "FashionMNIST")
CHECKSUMS = {
    "inputs.json": "ff087c6b7998ee2ebfe8bcc89cac5ed0ee6f4b940ece0cd7d16915a50894bd3e",
    "prior.json": "8247dbea00b87c967f434f808ce048a0d839c394e9287e8aa3b67b67b99979e7",
}
METHODS = ("baseline", "fixed", "adaptive")
ORDERS = tuple(permutations(METHODS))
PAIRS = (("adaptive", "baseline"), ("adaptive", "fixed"), ("fixed", "baseline"))
LIMITS = (64, 98, 147, 196)
WIDTH = 196
N = 1000


def fingerprint(values):
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def select(i, previous):
    omitted = set(previous["prior"])
    require(len(omitted) == 340 and omitted <= set(range(10000)), "Invalid prior split")
    for seed, checksum in (
        (72112028, "centers_sha256"),
        (72112029, "classvote_sha256"),
    ):
        ids = [int(x) for x in permutation(10000, seed, i, 2) if x not in omitted][:N]
        require(fingerprint(ids) == previous[checksum], "Previous sample mismatch")
        omitted.update(ids)
    ids = [int(x) for x in permutation(10000, 72112030, i, 2) if x not in omitted][:N]
    require(
        len(omitted) == 2340 and len(set(ids)) == N and not (set(ids) & omitted),
        "Split overlap",
    )
    return ids


def open_queries(root):
    # Check header only here. Hash and decode the full test file after all
    # trajectories are complete, before making any decision about the results.
    path = root / "raw" / "t10k-images-idx3-ubyte"
    with path.open("rb") as stream:
        require(
            stream.read(16) == struct.pack(">IIII", 2051, 10000, 28, 28),
            "Bad test header",
        )
    require(path.stat().st_size == 16 + 10000 * 784, "Bad test image count")
    data = np.memmap(path, mode="r", dtype=np.uint8, offset=16, shape=(10000, 784))

    def read_sign(index, position):
        y, x = divmod(position, 14)
        start = 56 * y + 2 * x
        total = int(data[index, start]) + int(data[index, start + 1])
        total += int(data[index, start + 28]) + int(data[index, start + 29])
        return 1 if total >= 512 else -1

    return read_sign


def trajectory(active, method, index, read_sign, fixed_order):
    state = PackedObservation([0] * WIDTH)
    seen = set()
    cpu = 0
    while True:
        started = process_time_ns()
        result = active.step(state, backend="c", policy=method)
        cpu += process_time_ns() - started
        prediction, pos = result["prediction"], result["next_index"]
        if prediction is not None:
            require(
                type(prediction) is int and 0 <= prediction < 10 and pos is None,
                "Invalid decision",
            )
            break
        if pos is None:
            require(len(seen) == WIDTH, "Unexplained early abstention")
            break
        require(
            type(pos) is int and 0 <= pos < WIDTH and pos not in seen,
            "Bad or repeated position",
        )
        if method != "adaptive":
            require(pos == fixed_order[len(seen)], "Unexpected fixed-order request")
        seen.add(pos)
        started = process_time_ns()
        state = state.updated(pos, read_sign(index, pos))
        cpu += process_time_ns() - started
    return {"bits": len(seen), "prediction": prediction, "cpu_ns": cpu}


def collect(root, hashes, previous, i):
    groups, training, train_ids, costs = train(root, hashes, i)
    require(
        fingerprint(train_ids) == previous["training_sha256"],
        "Training indices changed",
    )
    require(fingerprint(costs) == previous["losses_sha256"], "Training losses changed")
    centers = {row.tobytes() for group in groups.values() for row in group}
    templates = groups["multi16"]
    require(templates.shape == (160, WIDTH), "Wrong bank dimensions")
    labels = [k for k in range(10) for _ in range(16)]
    active = ActiveClassBank(templates.tolist(), labels)
    counts = np.count_nonzero(templates == 1, axis=0).tolist()
    order = sorted(
        range(WIDTH), key=lambda p: (-counts[p] * (len(templates) - counts[p]), p)
    )
    read_sign = open_queries(root)
    records = []
    for rank, index in enumerate(select(i, previous)):
        policies = ORDERS[rank % len(ORDERS)]
        records.append(
            {
                "index": index,
                "methods": {
                    m: trajectory(active, m, index, read_sign, order) for m in policies
                },
            }
        )
    return templates, training, centers, records


def exact_class(templates, cue):
    costs = np.count_nonzero(templates != cue, axis=1)
    scores = [
        sum(1 << (WIDTH - int(cost)) for cost in block)
        for block in costs.reshape(10, 16)
    ]
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def evaluate(root, hashes, collected):
    templates, training, centers, records = collected
    images = read_idx(root, hashes, "t10k", True)
    labels = [k for k in range(10) for _ in range(16)]
    bank = PrototypeBank(templates.tolist())
    codes = encode(images[[t["index"] for t in records]])
    seen = set()
    for record, cue in zip(records, codes):
        idx = record["index"]
        expected = exact_class(templates, cue)
        full = bank.decide_class(cue.tolist(), labels, error_budget=0, backend="c")
        require(
            full == expected and type(full) is type(expected),
            f"Full-score mismatch at index {idx}",
        )
        for method, out in record["methods"].items():
            require(
                out["prediction"] == expected,
                f"Invalid {method} decision at index {idx}",
            )
        code = cue.tobytes()
        reasons = [
            name
            for name, group in (
                ("training", training),
                ("center", centers),
                ("repeat", seen),
            )
            if code in group
        ]
        seen.add(code)
        record.update(full_prediction=full, accepted=not reasons, excluded=reasons)
    target = read_idx(root, hashes, "t10k", False)
    for row in records:
        row["label"] = int(target[row["index"]])
    return records


def metrics(accepted, limit):
    by_method = {}
    reads = {}
    for m in METHODS:
        costs = []
        correct = wrong = abstained = 0
        for t in accepted:
            result = t["methods"][m]
            prediction = result["prediction"] if result["bits"] <= limit else None
            costs.append(min(limit, result["bits"]))
            if prediction is None:
                abstained += 1
            elif prediction == t["label"]:
                correct += 1
            else:
                wrong += 1
        answered = correct + wrong
        reads[m] = costs
        by_method[m] = dict(
            total_bits=sum(costs),
            mean_bits=sum(costs) / len(costs),
            correct=correct,
            wrong=wrong,
            abstained=abstained,
            answered=answered,
            wrong_per_answer=wrong / answered if answered else None,
        )
    paired = {}
    for a, b in PAIRS:
        saved = [y - x for x, y in zip(reads[a], reads[b])]
        paired[f"{a}_vs_{b}"] = dict(
            wins=sum(v > 0 for v in saved),
            losses=sum(v < 0 for v in saved),
            ties=saved.count(0),
            total_saved=sum(saved),
            mean_saved=sum(saved) / len(saved),
        )
    return {"methods": by_method, "paired": paired}


def summary(records):
    kept = [row for row in records if row["accepted"]]
    require(kept, "No accepted records")
    limits = {str(cap): metrics(kept, cap) for cap in LIMITS}
    full = limits[str(WIDTH)]["methods"]
    passed = all(
        full["adaptive"]["total_bits"] < full[control]["total_bits"]
        for control in ("baseline", "fixed")
    )
    cpu = {}
    for method in METHODS:
        cpu[method] = {
            "total_ns": sum(row["methods"][method]["cpu_ns"] for row in records),
            "accepted_ns": sum(row["methods"][method]["cpu_ns"] for row in kept),
        }
    return dict(
        selected=len(records),
        accepted=len(kept),
        excluded=len(records) - len(kept),
        full_checked=len(records),
        trajectories_checked=len(records) * len(METHODS),
        mismatches=0,
        passed=passed,
        limits=limits,
        cpu=cpu,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    for file, checksum in CHECKSUMS.items():
        require(digest(HERE / file) == checksum, f"Manifest changed: {file}")
    hashes = json.loads((HERE / "inputs.json").read_text())
    prior = json.loads((HERE / "prior.json").read_text())
    require(hopfield._votes is not None, "Native extension required")
    sources = [HERE / name for name in ("study.py", "helpers.py", "protocol.md")]
    sources.extend(
        Path(module.__file__)
        for module in (
            hopfield,
            hopfield._votes,
            sys.modules[ActiveClassBank.__module__],
        )
    )
    versions = {f.name: digest(f) for f in sources}
    # No full test image is encoded and no test label is opened during collection.
    samples = {
        name: collect(args.data / name, hashes[name], prior[name], i)
        for i, name in enumerate(DATASETS, 1)
    }
    records = {
        name: evaluate(args.data / name, hashes[name], samples[name])
        for name in DATASETS
    }
    results = {name: summary(rows) for name, rows in records.items()}
    results["pooled"] = summary([t for rows in records.values() for t in rows])
    require(
        all(digest(f) == versions[f.name] for f in sources),
        "Sources changed during run",
    )
    report = {
        "passed": all(results[name]["passed"] for name in DATASETS),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "backend": "c",
            "sha256": {**CHECKSUMS, **versions},
        },
        "settings": {
            "test_seed": 72112030,
            "train_seed": 72112028,
            "prior_count": 2340,
            "budget": 0,
            "width": WIDTH,
            "classes": 10,
            "centers_per_class": 16,
            "limits": LIMITS,
        },
        "summary": results,
        "records": records,
    }
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

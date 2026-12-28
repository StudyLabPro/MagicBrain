"""Fixed-input comparison of three real voting backends on Linux x86-64."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

from magicbrain import PrototypeBank, certify_recall, hopfield

BACKENDS = ("python", "c", "asm")
SEED = 20261221
ROUNDS = 9


def inputs(width, rows):
    rng = random.Random(SEED + width + rows)
    bank = [[rng.choice((-1, 1)) for _ in range(width)] for _ in range(rows)]
    x = bank[-1].copy()
    x[0] *= -1
    for i in range(3, width, 5):
        x[i] = 0
    return bank, x


def audit_native():
    native = hopfield._votes
    if native is None or not native.asm_available():
        raise RuntimeError("all three backends required, including Linux x86-64 POPCNT")
    path = Path(native.__file__).resolve()

    def instructions(symbol):
        result = subprocess.run(
            ["objdump", "-d", "-M", "intel", f"--disassemble={symbol}", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return [line.strip() for line in result.stdout.splitlines() if "\t" in line]

    asm = instructions("nr_vote_surplus64")
    caller = instructions("evaluate")
    calls = [s for s in caller if "nr_vote_surplus64" in s and "call" in s]
    if not calls or not any("popcnt" in line for line in asm):
        raise RuntimeError("native call or POPCNT missing from disassembly")
    lib = ctypes.CDLL(str(path))
    fn = lib.nr_vote_surplus64
    fn.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_uint32]
    fn.restype = ctypes.c_int32
    rng = random.Random(SEED)
    observed = []
    for _ in range(1024):
        x, p, known, diff = (rng.getrandbits(64) for _ in range(4))
        threshold = bin(diff).count("1") // 2 + rng.randrange(33)
        support = sum(
            bool((known >> i) & 1)
            and bool((diff >> i) & 1)
            and (x >> i) % 2 == (p >> i) % 2
            for i in range(64)
        )
        value = fn(x, p, known, diff, threshold)
        if value != support - threshold:
            raise ArithmeticError("loaded assembly disagrees with coordinate oracle")
        observed.append(value)
    return {
        "extension_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "assembly": asm,
        "caller": calls,
        "direct_calls": len(observed),
        "signed_range_seen": [min(observed), max(observed)],
    }


def measure(width, count, stage, repeats):
    bank, obs = inputs(width, count)
    stored = PrototypeBank(bank)
    packed = stored._packed, *hopfield._pack_observation(obs)
    if stage == "packed_counts":

        def call(backend):
            return hopfield._vote_counts(*packed, backend)
    elif stage == "cached_bank":

        def call(backend):
            return stored.certify(obs, error_budget=1, backend=backend)
    else:

        def call(backend):
            return certify_recall(bank, obs, error_budget=1, backend=backend)

    def normalize(result):
        if stage != "packed_counts":
            result = result.copy()
            result.pop("backend")
        return result

    reference = normalize(call("python"))
    for backend in BACKENDS:
        if normalize(call(backend)) != reference:
            raise ArithmeticError(f"{backend} disagrees with Python")
        for _ in range(3):
            call(backend)
    samples = {name: [] for name in BACKENDS}
    for r in range(ROUNDS):
        offset = r % len(BACKENDS)
        for backend in BACKENDS[offset:] + BACKENDS[:offset]:
            start = time.process_time_ns()
            for _ in range(repeats):
                call(backend)
            samples[backend].append((time.process_time_ns() - start) / repeats)
    return {
        "width": width,
        "patterns": count,
        "stage": stage,
        "repeats_per_round": repeats,
        "median_cpu_ns": {
            k: round(statistics.median(v), 1) for k, v in samples.items()
        },
        "cpu_ns_by_round": samples,
        "inputs_sha256": hashlib.sha256(b"".join(packed)).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin to one CPU with taskset before running")
    report = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_model": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            "unspecified",
        ),
        "seed": SEED,
        "rounds": ROUNDS,
        "native": audit_native(),
        "results": [],
    }
    for width, count, public, packed in (
        (25, 3, 1000, 8000),
        (65, 20, 100, 1000),
        (196, 20, 35, 1000),
        (1025, 64, 5, 200),
    ):
        for stage, n in (
            ("public_api", public),
            ("cached_bank", max(50, packed // 4)),
            ("packed_counts", packed),
        ):
            row = measure(width, count, stage, n)
            print(width, count, stage, row["median_cpu_ns"])
            report["results"].append(row)
    args.out.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Audit saved flight decisions separately from the prediction code."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs" / "turn-warning"


def load(name):
    report = json.loads((ROOT / f"{name}.json").read_bytes())
    raw = gzip.decompress((ROOT / f"{name}.csv.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == report["rows_sha256"]
    return report, list(csv.DictReader(raw.decode().splitlines()))


def test_temporal_cutoffs_and_flight_counts():
    calibration, prior = load("calibration")
    first, held = load("test")
    repeat, fresh = load("recalibration")
    assert first["cutoffs"] == repeat["fixed_cutoffs"] == calibration["cutoffs"]
    assert first["calibration_sha256"] == repeat["calibration_sha256"]
    assert len(prior) == 12288
    assert len(held) == len(fresh) == 24576
    for phase, rows in (
        (range(5, 9), prior),
        (range(9, 17), held),
        (range(17, 25), fresh),
    ):
        assert {int(row["series"]) for row in rows} == set(phase)
        keys = {
            (r["series"], r["draw"], r["offset_ms"], int(r["lead_ms"]) > 0, r["mask"])
            for r in rows
        }
        assert len(keys) == len(rows)

    # Check the upper tail of actual scores instead of rerunning the tuning loop.
    series = defaultdict(list)
    for row in prior + held + fresh:
        if row["mask"] == "intact":
            series[int(row["series"])].append(row)
    for target, cuts in {"9": first["cutoffs"], **repeat["rolling_cutoffs"]}.items():
        previous = [
            row for s in range(int(target) - 4, int(target)) for row in series[s]
        ]
        assert len(previous) == 4096
        for name, threshold in cuts.items():
            negatives = sorted(
                [int(r[name]) for r in previous if int(r["lead_ms"]) == 0], reverse=True
            )
            positives = [int(r[name]) for r in previous if int(r["lead_ms"]) > 0]
            first_excluded = negatives[len(negatives) // 20]
            accepted = [value for value in positives if value > first_excluded]
            fallback = max([*negatives, *positives]) + 1 if name == "speed_mm_s" else 65
            assert threshold == min(accepted, default=fallback)

    for phase, rows in (("first", held), ("fixed", fresh), ("rolling", fresh)):
        groups = defaultdict(list)
        for row in rows:
            groups[row["offset_ms"], row["mask"]].append(row)
        assert len(groups) == 12
        for (offset, mask), group in groups.items():
            assert len(group) == 2048
            scores = (
                first["by_window_ms"][offset]["all"]
                if phase == "first"
                else repeat[phase][offset]
            )
            for method, frozen in first["cutoffs"].items():
                hits, false, misses = 0, 0, 0
                for row in group:
                    cutoff = (
                        repeat["rolling_cutoffs"][row["series"]][method]
                        if phase == "rolling"
                        else frozen
                    )
                    alert = int(row[method]) >= cutoff and (mask, method) != (
                        "no_speed",
                        "speed_mm_s",
                    )
                    truth = int(row["lead_ms"]) > 0
                    hits += alert and truth
                    false += alert and not truth
                    misses += truth and not alert
                result = scores[method][mask]
                assert hits + misses == 1024
                assert result["false"] == false
                assert result["misses"] == misses
                assert result["errors"] == misses + false
                if phase != "first":
                    assert result["hits"] == hits

"""Check transfer isolation, threshold fitting and independent score recount."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from scripts import sensor_cutoffs as study

OUT = Path(__file__).resolve().parents[1] / "docs/sensor-cutoffs"


def test_masked_sensor_cannot_affect_other_features():
    x = np.arange(16 * 100).reshape(100, 16) + 1.0
    phases = np.repeat([1, 2, 3], [70, 15, 15])
    initial = study.features(x, phases)
    x[:10] += 300
    assert np.array_equal(initial, study.features(x, phases))
    x[70:, 0] *= 10
    assert np.array_equal(initial[8:], study.features(x, phases)[8:])
    assert not np.array_equal(initial, study.features(x, phases))
    with pytest.raises(ValueError):
        study.features(x[13:], phases[13:])


def test_unknown_does_not_affect_templates():
    rng = np.random.default_rng(321)
    truth = np.repeat(np.arange(1, 6), 10)
    x = rng.normal(size=(len(truth), 128))
    a = study.fit(truth, x)
    x[truth == 1] += 1000
    b = study.fit(truth, x)
    for i in range(3):
        assert np.array_equal(a[i], b[i])
    assert np.array_equal(a[-1].W, b[-1].W)


def test_failed_recall_must_decline_even_at_zero_threshold():
    failed = np.array(
        [[0, -1, 2, 812, 3, 1000, 3, 1000], [1, -1, 3, 781, 2, 875, 2, 875]]
    )
    assert study.gated_scores(failed).tolist() == [[2, 812, 0, -1], [3, 781, 2, 875]]


def test_group_limit_and_ties():
    truth = np.array([1] * 20 + [2])
    guesses = np.full((2, 21, 2), 2)
    scores = np.full_like(guesses, 100)
    scores[:, 20, :] = 650
    scores[0, :2, 0] = 900
    scores[1, 0, :] = 800
    assert study.calibrate(truth, guesses, scores) == {
        "global": [1001, 1001],
        "count": [1001, 650],
        "pooled": [650, 650],
    }
    with pytest.raises(ValueError):
        study.cutoff(truth, guesses, scores + 1001)


def read(phase):
    report = json.loads((OUT / (phase + ".json")).read_bytes())
    data = gzip.decompress((OUT / (phase + ".csv.gz")).read_bytes())
    assert sha256(data).hexdigest() == report["scores_sha256"]
    return report, list(csv.DictReader(data.decode().splitlines()))


def independent_cutoff(rows, method, pooled=False):
    # Examine distinct successful scores, descending. A cutoff between them
    # cannot improve hits and cannot be a better tie break.
    by_score = defaultdict(list)
    totals = Counter()
    for row in rows:
        truth = int(row["truth"])
        key = 0 if pooled else (row["hidden"], row["start"])
        totals[key] += int(truth == 1)
        by_score[int(row[method + "_score"])].append(
            (truth, int(row[method + "_label"]), key)
        )
    best, most, correct = 1001, 0, 0
    false = Counter()
    for score in sorted(by_score, reverse=True):
        if score < 0:
            break
        for label, pred, key in by_score[score]:
            correct += int(pred == label)
            if label == 1:
                false[key] += 1
        if any(20 * n > totals[key] for key, n in false.items()):
            break
        if correct > most:
            most, best = correct, score
    return best


def test_cutoffs_use_calibration_only():
    cal, rows = read("calibration")
    test, future = read("test")
    assert max(int(r["day"]) for r in rows) == 20
    assert min(int(r["day"]) for r in future) == 21
    assert (
        sha256((OUT / "calibration.json").read_bytes()).hexdigest()
        == test["calibration_sha256"]
    )
    assert cal["version"] == test["version"]
    assert cal["thresholds"] == test["thresholds"]
    for method in study.METHODS:
        t = cal["thresholds"][method]
        for rule in ("global", "pooled"):
            assert t[rule] == [independent_cutoff(rows, method, rule == "pooled")] * 6
        for k, value in zip(study.DEPTHS, t["count"], strict=True):
            assert (
                independent_cutoff([r for r in rows if int(r["hidden"]) == k], method)
                == value
            )


@pytest.mark.parametrize(("phase", "count"), [("calibration", 161), ("test", 359)])
def test_recount(phase, count):
    r, rows = read(phase)
    assert r["results"]["recordings"] == count
    assert r["results"]["trials"] == len(rows) == count * 96
    assert len({(v["day"], v["file"], v["hidden"], v["start"]) for v in rows}) == len(
        rows
    )
    failures = []
    for i, k in enumerate(study.DEPTHS):
        group = [v for v in rows if int(v["hidden"]) == k]
        assert len(group) == 16 * count
        for v in group:
            mask = int(v["mask"], 16)
            assert mask.bit_count() == k and mask & (1 << (int(v["start"]) - 1))
            assert (int(v["filled_label"]) == 0) == (int(v["filled_score"]) == -1)
        failures.append(sum(int(v["filled_score"]) == -1 for v in group))
        for method in study.METHODS:
            for name, values in r["thresholds"][method].items():
                level = r["results"][method][name]["levels"][str(k)]
                counts = Counter()
                by_start = Counter()
                for v in group:
                    truth = int(v["truth"])
                    score = int(v[method + "_score"])
                    pred = int(v[method + "_label"]) if score >= values[i] else 0
                    if pred == 0:
                        counts[
                            "declined_unknown" if truth == 1 else "declined_known"
                        ] += 1
                    elif truth == 1:
                        counts["false"] += 1
                        by_start[int(v["start"])] += 1
                    else:
                        counts["correct" if truth == pred else "wrong"] += 1
                for label in (
                    "correct",
                    "wrong",
                    "declined_known",
                    "declined_unknown",
                    "false",
                ):
                    assert counts[label] == level[label]
                assert level["false_by_start"] == [by_start[x] for x in range(1, 17)]
                assert level["above_limit"] == sorted(
                    s
                    for s, n in by_start.items()
                    if 20 * n > r["results"]["unknown_per_start"]
                )
    assert failures == r["failed_per_depth"]
    assert sum(failures) == r["nonconverged"]
    for method in study.METHODS:
        for rule in ("global", "count", "pooled"):
            scores = r["results"][method][rule]
            for key, n in scores["total"].items():
                if key == "groups_over_5pct":
                    assert (
                        sum(
                            len(level["above_limit"])
                            for level in scores["levels"].values()
                        )
                        == n
                    )
                else:
                    assert sum(level[key] for level in scores["levels"].values()) == n
                    if phase == "test":
                        assert (
                            sum(
                                p[method][rule]["total"][key]
                                for p in r["periods"].values()
                            )
                            == n
                        )

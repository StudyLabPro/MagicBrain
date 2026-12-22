"""Protocol checks. The only generated trial library here belongs to calibration."""

import gzip
import json
from collections import Counter

import pytest

from scripts import memory_rejection as study


def test_first_training_library_is_balanced_and_paired():
    rows = list(study.trials(0, Counter()))
    assert len(rows) == 320
    assert Counter(r.kind for r in rows) == {
        "familiar": 160,
        "close": 80,
        "independent": 80,
    }
    clean = {r.source: int(r.source_hex, 16) for r in rows}
    assert len(set(clean.values())) == len(clean) == 16
    assert len({r.parent for r in rows if r.kind == "close"}) == 4
    for row in rows:
        original = int(row.source_hex, 16)
        noisy = int(row.query_hex, 16)
        assert original == clean[row.source]
        assert original.bit_count() == noisy.bit_count() == 64
        assert (original ^ noisy).bit_count() == 16
        if row.kind == "close":
            assert 0 <= row.parent < 8
            assert (original ^ clean[row.parent]).bit_count() == 8
        else:
            assert row.parent == -1
        overlaps = [(noisy & clean[j]).bit_count() for j in range(8)]
        assert row.nearest_label == overlaps.index(max(overlaps))
        assert row.nearest_overlap == max(overlaps)
        assert 0 <= row.recall_label < 8 and 0 <= row.recall_overlap <= 64
        assert 1 <= row.iterations <= 200


def examples():
    # A hypothetical boundary case with exactly 5% unfamiliar false matches.
    for lib in range(10):
        for q in range(160):
            yield study.Trial(lib, 0, "familiar", -1, q, "", "", 0, 56, 0, 64, 1, 1)
            yield study.Trial(
                lib, 8, "close", 0, q, "", "", 0, 56 if q < 8 else 55, 0, 64, 1, 1
            )


def test_threshold_boundary_ties_decline_all_and_split_guard():
    rows = list(examples())
    assert study.calibrate(rows) == {"nearest": 56, "recall": 65}
    rows[1] = rows[1]._replace(library=10)
    with pytest.raises(ValueError, match="Calibration"):
        study.calibrate(rows)


def test_accepted_errors_are_separate_from_declined_queries():
    row = next(examples())._replace(recall_label=3)
    rows = [
        row,
        row._replace(kind="close", source=8),
        row._replace(kind="independent", source=12, recall_overlap=60),
    ]
    assert study.classify(row, "recall", 64) == "wrong"
    assert study.classify(row, "recall", 65) == "abstain"
    assert study.classify(rows[1], "recall", 61) == "false"
    assert len(study.error_map(rows, "recall", 60)) == 2
    assert study.error_map(rows, "recall", 65) == []
    counts = study.summary(rows, "recall", 61)
    assert counts["abstention_rate"] == 1 / 3
    assert counts["correct_rate"] == 0 and counts["false_rate"] == 0.5


def test_complete_library_is_bootstrap_unit():
    assert study.paired_interval([-80] * 20) == [-0.5, -0.5]
    with pytest.raises(ValueError, match="library"):
        study.paired_interval([0] * 3200)


def test_frozen_thresholds_are_bound_to_answers_and_model(tmp_path):
    path = tmp_path / "calibration.json"
    rows = list(examples())
    thresholds = study.calibrate(rows)
    data = study.answers(rows, thresholds)
    lock = {
        "libraries": list(range(10)),
        "provenance": {"model": "example"},
        "answers_sha256": study.digest(data),
        "minimum_overlap": thresholds,
    }
    path.write_text(json.dumps(lock))
    path.with_suffix(".csv.gz").write_bytes(gzip.compress(data))
    assert study.frozen(path, lock["provenance"])[0] == thresholds
    with pytest.raises(ValueError, match="protocol"):
        study.frozen(path, {"model": "different"})
    lock["minimum_overlap"]["recall"] = 64
    path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="thresholds"):
        study.frozen(path, lock["provenance"])
    path.with_suffix(".csv.gz").write_bytes(gzip.compress(data + b"x"))
    with pytest.raises(ValueError, match="changed"):
        study.frozen(path, lock["provenance"])


def test_recorded_decisions_match_the_identical_query_streams():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "docs/memory-rejection"
    for phase, ids in (("calibration", range(10)), ("test", range(10, 30))):
        inputs = None
        for model, core in study.CORES.items():
            path = root / model / f"{phase}.json"
            report = json.loads(path.read_bytes())
            assert report["provenance"]["core_sha256"] == core
            data = gzip.decompress(path.with_suffix(".csv.gz").read_bytes())
            assert study.digest(data) == report["answers_sha256"]
            records = list(csv.DictReader(data.decode().splitlines()))
            assert len(records) == report["queries"] == 320 * len(ids)
            assert [
                (int(r["library"]), int(r["source"]), int(r["query"])) for r in records
            ] == [
                (bank, source, q)
                for bank in ids
                for source in range(16)
                for q in range(20)
            ]
            paired = [tuple(r[k] for k in study.Trial._fields[:9]) for r in records]
            if inputs is not None:
                assert paired == inputs
            inputs = paired
            thresholds, lock_hash = study.frozen(
                path.with_name("calibration.json"), report["provenance"]
            )
            assert report["minimum_overlap"] == thresholds
            if phase == "test":
                assert report["calibration_sha256"] == lock_hash
            for method in study.METHODS:
                counts = Counter()
                for r in records:
                    familiar = int(r["source"]) < 8
                    accepted = int(r[method + "_overlap"]) >= thresholds[method]
                    expected = "abstain"
                    if accepted and familiar:
                        expected = (
                            "correct"
                            if r[method + "_label"] == r["source"]
                            else "wrong"
                        )
                    elif accepted:
                        expected = "false"
                    assert r[method + "_answer"] == expected
                    counts[expected] += 1
                summary = report["methods"][method]
                assert summary["correct_rate"] == counts["correct"] / (160 * len(ids))
                assert summary["false_rate"] == counts["false"] / (160 * len(ids))
                assert summary["abstention_rate"] == counts["abstain"] / len(records)

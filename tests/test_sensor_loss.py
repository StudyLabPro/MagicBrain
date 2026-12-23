"""Balanced mask generation, exact compressed inputs, and evidence consistency."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import sensor_loss as loss

OUT = Path(__file__).resolve().parents[1] / "docs/sensor-loss"


def test_balanced_nested_rotations():
    a = loss.walks(100)
    assert np.array_equal(a, loss.walks(100))
    assert (a[0] == loss.BITS).all()
    assert np.array_equal(a[:-1] & a[1:], a[:-1])
    for k, masks in zip(loss.DEPTHS, a, strict=True):
        occupied = masks[..., None] & loss.BITS > 0
        assert (occupied.sum(axis=1) == k).all()
        assert (occupied.sum(axis=2) == k).all()
        assert np.all(np.diff(np.sort(masks, axis=1)) > 0)


def test_missing_channels_cannot_change_an_observed_key():
    cues = np.ones((2, 128))
    cues[1, :8] = 0
    masks = loss.walks(2)[:1]
    keys, inverse = loss.unique_inputs(masks, cues)
    assert len(keys) == 31
    assert inverse[0, 0, 0] == inverse[0, 1, 0]
    assert np.all(inverse[0, 0, 1:] != inverse[0, 1, 1:])


def test_collapsed_inputs_equal_native_recall():
    rng = np.random.default_rng(42891)
    train = rng.normal(size=(25, 128))
    _, _, refs, mem = loss.fixed.fit(np.repeat(np.arange(2, 7), 5), train)
    cues = loss.fixed.encode(train[:2])
    masks = loss.walks(len(cues))[:, :, [0, 15]]
    keys, inverse = loss.unique_inputs(masks, cues)
    preds = loss.evaluate(keys, refs, mem)[inverse]
    for idx in np.ndindex(masks.shape):
        keep = np.repeat(masks[idx] & loss.BITS == 0, 8)
        ok, _, *raw = loss.fixed.predict(mem, refs, cues[idx[1]], keep)
        assert preds[idx][0] == ok
        assert preds[idx][2:].tolist() == raw


def test_archived_comparison():
    previous = json.loads((loss.BASE / "test.json").read_bytes())
    report = json.loads((OUT / "report.json").read_bytes())
    assert report["thresholds"] == previous["thresholds"]
    assert report["version"] == previous["version"]
    assert report["nonconverged"] == 0
    assert report["total"] == 765792
    assert report["rows"] == 7977
    baseline = report["anchored"]["1"]
    for name in ("direct", "filled", "recall"):
        for key, n in previous["pooled_dropouts"][name].items():
            assert baseline[name][key] == n
    for kind in ("anchored", "intact"):
        for row in report[kind].values():
            for name in ("direct", "filled", "recall"):
                values = row[name]
                assert (
                    values["correct"] + values["wrong"] + values["abstain_known"]
                    == 106192
                )
                assert values["false"] + values["abstain_unknown"] == 21440
                diff = row["paired_vs_one"][name]
                assert (
                    diff["gained"] - diff["lost"]
                    == values["correct"] - report[kind]["1"][name]["correct"]
                )
                for key in (
                    "correct",
                    "wrong",
                    "false",
                    "abstain_known",
                    "abstain_unknown",
                ):
                    assert (
                        sum(b[name][key] for b in row["batches"].values())
                        == values[key]
                    )
            assert (
                row["gained"] - row["lost"]
                == row["filled"]["correct"] - row["direct"]["correct"]
            )


def test_csv_independent_recount():
    report = json.loads((OUT / "report.json").read_bytes())
    path = OUT / "scores.csv.gz"
    with gzip.open(path, "rb") as raw:
        assert hashlib.file_digest(raw, "sha256").hexdigest() == report["rows_sha256"]
    with gzip.open(path, "rt") as stream:
        reader = csv.reader(stream)
        next(reader)
        prev = [0] * (16 * 7977)
        for depth in (1, 2, 4, 8, 12, 15):
            counts = [[0] * 5 for _ in range(3)]
            n = 0
            for batch, length in [(7, 3613), (8, 294), (9, 470), (10, 3600)]:
                for row in range(1, length + 1):
                    for start in range(1, 17):
                        k, b, r, y, s, bits, converged, *scores = next(reader)
                        assert (int(k), int(b), int(r), int(s)) == (
                            depth,
                            batch,
                            row,
                            start,
                        )
                        mask = int(bits, 16)
                        assert mask.bit_count() == depth and mask & (1 << (start - 1))
                        assert mask & prev[n] == prev[n]
                        prev[n] = mask
                        n += 1
                        assert converged == "1"
                        for i, method in enumerate(("direct", "filled", "recall")):
                            guess, score = scores[2 * i : 2 * i + 2]
                            accept = int(score) >= report["thresholds"][s][method]
                            if y == "1":
                                slot = 3 if accept else 4
                            elif not accept:
                                slot = 2
                            else:
                                slot = 0 if guess == y else 1
                            counts[i][slot] += 1
            for i, name in enumerate(("direct", "filled", "recall")):
                level = report["anchored"][str(depth)][name]
                assert counts[i] == [
                    level[key]
                    for key in (
                        "correct",
                        "wrong",
                        "abstain_known",
                        "false",
                        "abstain_unknown",
                    )
                ]
        assert next(reader, None) is None

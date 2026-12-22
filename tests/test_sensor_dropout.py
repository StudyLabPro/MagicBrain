import numpy as np
import pytest

from scripts import sensor_dropout as study


def test_sensor_local_encoding_and_provenance():
    x = np.random.default_rng(31).normal(size=(24, 128))
    labels = np.tile(np.arange(1, 7), 4)
    mean, std, refs, mem = study.fit(labels, x)
    cue = study.encode((x[0] - mean) / std)
    assert np.all(cue.reshape(16, 8).sum(axis=1) == 4)
    for s in range(1, 17):
        keep = study.mask(s)
        assert keep.sum() == 120
        alt = study.encode(np.where(keep, (x[0] - mean) / std, 1e6))
        assert np.array_equal(cue[keep], alt[keep])
        row = study.predict(mem, refs, cue, keep)
        assert row == study.predict(mem, refs, alt, keep)
        assert len(row[1]) == 2
    intact = study.predict(mem, refs, cue, study.mask(0))
    assert intact[1] == "" and intact[2:4] == intact[4:6]
    x[labels == 1] += 99
    for a, b in zip((mean, std, refs), study.fit(labels, x)[:3], strict=True):
        assert np.array_equal(a, b)


def test_threshold_and_paired_counts():
    y = np.array([1] * 20 + [2, 3])
    p = np.full(22, 2)
    assert study.tune(y, p, np.array([1] * 19 + [10, 8, 9])) == 8
    assert study.tune(y, p, np.full(22, 1000)) == 1001
    results = study.describe(
        np.array([1, 2, 3, 4]), np.array([[0, 2, 0], [2, 0, 0], [2, 3, 0], [0, 0, 0]])
    )
    assert results["gained"] == results["lost"] == 1
    assert results["filled"]["false"] == 1
    assert results["direct"]["wrong"] == 1
    assert results["recall"]["abstain_known"] == 3


def test_frozen_required_on_later_batches():
    with pytest.raises(ValueError, match="Calibration"):
        study.summarise(np.array([[7, 1, 2, 2, 3, 2, 3, 2, 3]]), None)
    with pytest.raises(ValueError):
        study.mask(17)

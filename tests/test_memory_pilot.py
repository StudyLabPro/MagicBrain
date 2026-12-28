"""Small checks of the paired diagnostic protocol."""

import numpy as np
import pytest

from scripts.memory_pilot import codes, corrupt, evaluate


def test_erasure_and_swaps_preserve_the_original():
    x = np.r_[np.ones(19), np.zeros(177)].astype(np.float32)
    original = x.copy()
    rng = np.random.default_rng(1)
    for name, changed in (("swap20", 8), ("swap40", 16), ("clean", 0)):
        cue, visible = corrupt(x, name, rng)
        assert cue.sum() == 19 and np.count_nonzero(cue != x) == changed
        assert visible.all()
    cue, visible = corrupt(x, "hidden50", rng)
    assert visible.sum() == 98 and np.all(cue[~visible] == x.mean())
    np.testing.assert_array_equal(x, original)


def test_nearest_ignores_hidden_and_resolves_ties_stably():
    bank = np.array([[1, 1, 0], [1, 0, 1]])
    cue = np.array([1, 0, 1])
    assert evaluate("nearest", None, bank, cue, np.array([True, False, False]))[1:] == (
        0,
        None,
        None,
        2,
    )
    assert evaluate("nearest", None, bank, cue, np.ones(3, dtype=bool))[1] == 1


def test_dataset_integrity(tmp_path):
    raw = tmp_path / "MNIST" / "raw"
    raw.mkdir(parents=True)
    (raw / "t10k-images-idx3-ubyte").write_bytes(b"not an IDX file")
    with pytest.raises(ValueError, match="SHA-256"):
        codes(tmp_path, "MNIST", np.array([3]))

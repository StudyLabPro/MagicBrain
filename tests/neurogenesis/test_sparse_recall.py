"""Regression tests for sparse fixed-size associative recall."""

from itertools import combinations

import numpy as np
import pytest

from magicbrain.neurogenesis.pattern_memory import PatternMemory


def sparse_bank(seed=37):
    rng = np.random.default_rng(seed)
    bank = np.zeros((12, 128), dtype=np.float32)
    for row in bank:
        row[rng.choice(128, 12, replace=False)] = 1
    mem = PatternMemory(128)
    mem.imprint_patterns_batch(bank)
    return mem, bank


def test_sparse_reconstruction_scores_the_original_and_preserves_input():
    mem, bank = sparse_bank()
    for i, row in enumerate(bank):
        cue = row.copy()
        cue[np.flatnonzero(row)[:3]] = 0
        before = cue.copy()
        result = mem.recall(cue)
        np.testing.assert_array_equal(cue, before)
        np.testing.assert_array_equal(result.recalled_pattern, row)
        assert result.matched_index == i
        assert result.converged
    assert mem.quality_metrics().capacity_ratio == 12 / mem.max_patterns


def test_centered_storkey_matches_the_pair_exclusion_formula():
    memory = PatternMemory(12, sparsity=0.25, max_capacity_fraction=1)
    W = np.zeros((12, 12), dtype=np.float64)
    for start in (0, 2, 5):
        x = np.roll(np.array([1] * 3 + [0] * 9), start)
        p = 2 * (x - x.mean())
        delta = np.zeros_like(W)
        for i, j in combinations(range(12), 2):
            keep = [k for k in range(12) if k not in (i, j)]
            hi, hj = W[[i, j]][:, keep] @ p[keep]
            delta[i, j] = delta[j, i] = (p[i] * p[j] - p[i] * hj - p[j] * hi) / 12
        W += delta
        assert memory.imprint_pattern(x)
        np.testing.assert_allclose(memory.W, W, atol=1e-7)


def test_local_optimality_and_iteration_limit_on_every_binary_cue():
    memory = PatternMemory(6, sparsity=0.5, max_capacity_fraction=1)
    memory.imprint_patterns_batch(np.array([[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 0]]))
    hit_limit = False
    for bits in range(64):
        cue = (bits >> np.arange(6)) & 1
        result = memory.recall(cue)
        assert result.converged
        x = result.recalled_pattern
        assert x.sum() == 3

        def score(y):
            return (y - 0.5) @ memory.W @ (y - 0.5)

        for i in np.flatnonzero(x):
            for j in np.flatnonzero(x == 0):
                moved = x.copy()
                moved[i], moved[j] = 0, 1
                assert score(moved) <= score(x) + 1e-6
        first = memory.recall(cue, max_iterations=1)
        hit_limit |= not first.converged
    assert hit_limit


def test_target_fidelity_does_not_reward_another_memorized_code():
    mem, bank = sparse_bank()
    # A degenerate matrix gives every malformed cue the same recovered state.
    mem.W.fill(0)
    mem.patterns = [np.zeros_like(bank[0]), np.r_[np.ones(12), np.zeros(116)]]
    assert mem.quality_metrics().avg_recall_fidelity == pytest.approx(0.5)


def test_legacy_temperature_replays_annealed_control():
    mem, bank = sparse_bank()
    baseline = mem.recall(bank[0], method="annealed")
    tuned = mem.recall(bank[0], 200, 1e-4, 0.1)
    np.testing.assert_array_equal(tuned.recalled_pattern, baseline.recalled_pattern)
    assert tuned[1:] == baseline[1:]


@pytest.mark.parametrize(
    "kw",
    [
        {"max_iterations": 0},
        {"max_iterations": 0.5},
        {"tau": 0},
        {"tolerance": np.nan},
        {"method": "kwta", "tau": 0.1},
        {"method": "bad"},
    ],
)
def test_invalid_recall_config(kw):
    mem, bank = sparse_bank()
    with pytest.raises(ValueError):
        mem.recall(bank[0], **kw)


def test_invalid_vector_does_not_modify_memory():
    mem = PatternMemory(32)
    for x in (np.zeros((32, 1)), np.ones(3), np.full(32, np.nan), np.full(32, 1.1)):
        with pytest.raises(ValueError):
            mem.imprint_pattern(x)
        with pytest.raises(ValueError):
            mem.recall(x)
    with pytest.raises(ValueError):
        mem.imprint_patterns_batch(np.array([np.ones(32), np.full(32, np.nan)]))
    with pytest.raises(ValueError):
        mem.recall(np.zeros(32))
    assert not mem.n_stored and not mem.W.any()

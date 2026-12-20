"""End-to-end recall with the installed Balansis exact dot product."""

import json
from itertools import product

import pytest

from magicbrain import recall, recall_robust


def test_prototype_recall_corrects_visible_errors_without_mutating_observation():
    patterns = [[1, 1, 1, 1], [-1, -1, -1, -1]]
    observation = [1, -1, 0, -1]
    fixed = recall(patterns, observation)
    assert fixed["state"][0] == 1
    robust = recall_robust(patterns, observation)
    assert robust == {
        "state": [-1, -1, -1, -1],
        "prediction": 1,
        "energy": [2.5, 0.5, 0.0],
        "ambiguous": False,
    }
    assert observation == [1, -1, 0, -1]
    assert json.loads(json.dumps(robust, allow_nan=False)) == robust


def test_noisy_recall_depends_only_on_visible_support():
    patterns = [[1, 1, -1, 1], [-1, 1, 1, 1], [-1, 1, 1, -1]]
    for bits in product((-1, 0, 1), repeat=4):
        result = recall_robust(patterns, list(bits))
        errors = [
            sum(bit != 0 and bit != ref for bit, ref in zip(bits, row))
            for row in patterns
        ]
        best = min(errors)
        assert result["ambiguous"] is (errors.count(best) > 1)
        assert result["prediction"] == errors.index(best)
        assert result["state"] == patterns[errors.index(best)]
        trace = result["energy"]
        assert trace[0] == 2 * best + 0.5 * bits.count(0)
        assert trace[-1] == 0.0
        assert all(a > b for a, b in zip(trace, trace[1:]))


def test_an_additional_visible_bit_disambiguates_two_memories():
    patterns = [[1, 1, -1, -1], [1, -1, -1, 1]]
    partial = [1, 0, 0, 0]
    clearer = [1, -1, 0, 0]
    assert recall(patterns, partial)["prediction"] == 0
    result = recall(patterns, clearer)
    assert result == {
        "state": [1, -1, -1, 1],
        "prediction": 1,
        "energy": [0.0, -2.0, -4.0],
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert recall(patterns[::-1], clearer)["state"] == result["state"]
    assert recall(patterns[::-1], clearer)["prediction"] == 0
    assert clearer == [1, -1, 0, 0]
    assert patterns == [[1, 1, -1, -1], [1, -1, -1, 1]]


def test_revisit_a_neuron_after_the_first_sweep():
    patterns = [[-1, -1, -1, -1], [-1, -1, 1, -1], [-1, 1, -1, -1]]
    assert recall(patterns, [0, -1, 0, 0]) == {
        "state": [-1, -1, -1, -1],
        "prediction": 0,
        "energy": [0.0, -1.0, -1.0, -4.0, -6.0],
    }


def test_unknown_tie_and_clamped_conflict():
    assert recall([[-1], [1]], [0]) == {
        "state": [1],
        "prediction": 1,
        "energy": [0.0, 0.0],
    }
    assert recall([[1, 1], [-1, -1]], [1, -1]) == {
        "state": [1, -1],
        "prediction": 0,
        "energy": [2.0],
    }


def test_all_four_bit_observations_reach_a_clamped_fixed_point():
    patterns = [[1, 1, -1, -1], [-1, 1, -1, 1], [-1, -1, 1, 1]]

    # Independent pairwise sums exclude self-interactions by construction.
    def coupling(i, j):
        return sum(row[i] * row[j] for row in patterns)

    def energy(bits):
        return -sum(
            coupling(i, j) * bits[i] * bits[j] for i in range(4) for j in range(i)
        )

    for bits in product((-1, 0, 1), repeat=4):
        result = recall(patterns, list(bits))
        state = result["state"]
        trace = result["energy"]
        assert trace[0] == energy(bits)
        assert trace[-1] == energy(state)
        assert all(a >= b for a, b in zip(trace, trace[1:]))
        for i, observed in enumerate(bits):
            field = sum(coupling(i, j) * state[j] for j in range(4) if j != i)
            assert state[i] == (observed or (1 if field >= 0 else -1))
        distances = [sum(a != b for a, b in zip(row, state)) for row in patterns]
        assert result["prediction"] == distances.index(min(distances))


@pytest.mark.parametrize(
    "patterns, observation",
    [
        ([], [1]),
        ([[]], []),
        ([[1], [1, -1]], [1]),
        ([[1, 0]], [1, -1]),
        ([[True]], [1]),
        ([[1.0]], [1]),
        ([[1]], ["1"]),
        ([[1]], [False]),
        ([[1]], [2]),
        ([[1]], None),
    ],
)
def test_reject_malformed_inputs(patterns, observation):
    with pytest.raises(ValueError):
        recall(patterns, observation)
    with pytest.raises(ValueError):
        recall_robust(patterns, observation)

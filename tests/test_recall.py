"""End-to-end recall with the installed Balansis exact dot product."""

import json
from itertools import product

import pytest

from magicbrain import recall, recall_interactive, recall_robust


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


def test_interactive_recall_keeps_guesses_separate_from_answers():
    patterns = [[1, 1, -1], [1, -1, 1], [-1, 1, 1]]
    observed = [1, 0, 0]
    result = recall_interactive(patterns, observed)
    assert result == {
        "candidates": [0, 1],
        "state": [1, 0, 0],
        "status": "ambiguous",
        "prediction": None,
        "distance": 0,
    }
    answers = [-1, 0, 0]
    # A correction can recover an initially worse candidate at no penalty.
    corrected = recall_interactive(patterns, observed, confirmed=answers)
    assert corrected == {
        "candidates": [2],
        "state": [-1, 1, 1],
        "status": "resolved",
        "prediction": 2,
        "distance": 0,
    }
    assert observed == [1, 0, 0]
    assert answers == [-1, 0, 0]
    assert recall_interactive(patterns, observed) == result
    assert recall_interactive(patterns, observed, confirmed=[-1, -1, 0]) == {
        "candidates": [],
        "state": [-1, -1, 0],
        "status": "incompatible",
        "prediction": None,
        "distance": None,
    }


def test_interactive_recall_does_not_identify_duplicate_rows():
    result = recall_interactive([[1], [1]], [-1], confirmed=[1])
    assert result["status"] == "ambiguous"
    assert result["state"] == [1]
    assert result["prediction"] is None
    assert result["candidates"] == [0, 1]


def test_interactive_recall_matches_exhaustive_masked_hamming_search():
    patterns = [[1, 1, -1], [1, -1, 1], [-1, 1, 1]]
    inputs = list(product((-1, 0, 1), repeat=3))
    for observed, confirmed in product(inputs, repeat=2):
        errors = {
            i: sum(
                a == 0 and x != 0 and x != p
                for x, a, p in zip(observed, confirmed, row)
            )
            for i, row in enumerate(patterns)
            if all(a == 0 or a == p for a, p in zip(confirmed, row))
        }
        distance = min(errors.values(), default=None)
        nearest = [i for i, error in errors.items() if error == distance]
        result = recall_interactive(patterns, list(observed), confirmed=list(confirmed))
        assert result["candidates"] == nearest
        assert result["distance"] == distance
        assert result["prediction"] == (nearest[0] if len(nearest) == 1 else None)
        if nearest:
            assert result["status"] == (
                "resolved" if len(nearest) == 1 else "ambiguous"
            )
            for j, value in enumerate(result["state"]):
                votes = {patterns[i][j] for i in nearest}
                assert value == (votes.pop() if len(votes) == 1 else 0)
        else:
            assert result["status"] == "incompatible"
            assert result["state"] == list(confirmed)

        reverse = recall_interactive(
            patterns[::-1], list(observed), confirmed=list(confirmed)
        )
        assert reverse["state"] == result["state"]
        assert reverse["candidates"] == [2 - i for i in nearest[::-1]]
        assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("answers", [[], [0, 1], [False], [1.0], [-2], "1", (1,)])
def test_interactive_recall_rejects_invalid_confirmations(answers):
    with pytest.raises(ValueError, match="confirmed"):
        recall_interactive([[1]], [0], confirmed=answers)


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
    with pytest.raises(ValueError):
        recall_interactive(patterns, observation)

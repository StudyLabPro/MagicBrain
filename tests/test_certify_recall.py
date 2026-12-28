"""Exhaustive oracle using full Hamming classifications, independent of vote math."""

import json
from itertools import combinations, combinations_with_replacement, product
from random import Random

import pytest

from magicbrain import PrototypeBank, certify_recall, hopfield

BACKENDS = ["python"]
if hopfield._votes is not None:
    BACKENDS.append("c")
    if hopfield._votes.asm_available():
        BACKENDS.append("asm")


def oracle(bank, observed, budget):
    """Enumerate every binary world allowed by actual visible mismatches."""
    visible_errors = [
        sum(a != 0 and a != b for a, b in zip(observed, row)) for row in bank
    ]
    nearest = [
        i for i, cost in enumerate(visible_errors) if cost == min(visible_errors)
    ]
    leader = nearest[0]
    for full in product((-1, 1), repeat=len(observed)):
        if sum(a != 0 and a != b for a, b in zip(observed, full)) > budget:
            continue
        distances = [sum(a != b for a, b in zip(row, full)) for row in bank]
        if any(
            i != leader and cost <= distances[leader]
            for i, cost in enumerate(distances)
        ):
            return nearest, None
    return nearest, leader


def direct_margins(bank, obs, leader, budget):
    result = []
    for rival, row in enumerate(bank):
        if rival == leader:
            continue
        positions = [i for i, v in enumerate(row) if v != bank[leader][i]]
        supported = sum(obs[i] == bank[leader][i] for i in positions)
        result.append(
            {
                "rival": rival,
                "support": supported,
                "distance": len(positions),
                "surplus": supported - len(positions) // 2 - budget,
            }
        )
    return result


def check_all(bank, obs, budget, nearest, prediction):
    stored = PrototypeBank(bank)
    margins = direct_margins(bank, obs, nearest[0], budget)
    for backend in BACKENDS:
        answer = certify_recall(bank, obs, error_budget=budget, backend=backend)
        assert stored.certify(obs, error_budget=budget, backend=backend) == answer
        assert answer == {
            "certified": prediction is not None,
            "prediction": prediction,
            "candidates": nearest,
            "leader": nearest[0],
            "margins": margins,
            "backend": backend,
        }, (bank, obs, budget, answer)


def test_all_three_bit_banks_with_two_or_three_rows_against_full_worlds():
    patterns = [list(r) for r in product((-1, 1), repeat=3)]
    cases = 0
    for size in (2, 3):
        for rows in combinations_with_replacement(patterns, size):
            bank = list(rows)
            for bits in product((-1, 0, 1), repeat=3):
                for budget in range(4):
                    obs = list(bits)
                    check_all(bank, obs, budget, *oracle(bank, obs, budget))
                    cases += 1
    assert cases == (36 + 120) * 27 * 4


def test_one_row_is_vacuously_certified_and_duplicate_tie_abstains():
    for n in (1, 25, 65):
        row = [-1] * n
        check_all([row], [0] * n, n + 3, [0], 0)
        check_all([row, row], row, 0, [0, 1], None)


def test_ties_hidden_and_unbounded_integer_budgets():
    check_all([[1], [-1]], [0], 0, [0, 1], None)
    bank = [[1, 1], [-1, -1]]
    check_all(bank, [1, 0], 0, [0], None)
    check_all(bank, [1, 1], 1, [0], None)
    check_all(bank, [-1, -1], 10**100, [1], None)


@pytest.mark.parametrize(
    "n", [1, 7, 8, 9, 31, 32, 63, 64, 65, 127, 128, 129, 196, 1025]
)
def test_masks_tails_and_multiword_reductions(n):
    rng = Random(n)
    for _ in range(12):
        bank = [[rng.choice((-1, 1)) for _ in range(n)] for _ in range(6)]
        obs = [rng.choice((-1, 0, 1)) for _ in range(n)]
        expected = certify_recall(bank, obs, error_budget=2, backend="python")
        costs = [sum(a != b and b != 0 for a, b in zip(row, obs)) for row in bank]
        indices = [i for i, c in enumerate(costs) if c == min(costs)]
        check_all(bank, obs, 2, indices, expected["prediction"])
        packed = PrototypeBank(bank)._packed
        x, mask = hopfield._pack_observation(obs)
        assert len(packed) == len(bank) * len(mask)
        assert int.from_bytes(mask, "little") == sum(
            1 << i for i, v in enumerate(obs) if v
        )
        assert int.from_bytes(x, "little") == sum(
            1 << i for i, v in enumerate(obs) if v > 0
        )
        assert int.from_bytes(packed[: len(x)], "little") == sum(
            1 << i for i, v in enumerate(bank[0]) if v > 0
        )


def test_floor_is_global_and_error_budget_spent_once():
    row = [1] * 129
    other = row.copy()
    other[0] = other[64] = other[128] = -1
    check_all([row, other], row, 1, [0], 0)
    cue = row.copy()
    cue[64] = cue[128] = 0
    check_all([row, other], cue, 0, [0], None)


def test_repeated_points_across_multiple_words_against_exhaustive_completions():
    # Enumerate 2^2 completions and each single visible inversion even at width >64.
    rng = Random(42)
    for n in (65, 130):
        for _ in range(8):
            bank = [[rng.choice((-1, 1)) for _ in range(n)] for _ in range(5)]
            obs = [rng.choice((-1, 1)) for _ in range(n)]
            obs[0] = obs[64] = 0
            nearest = certify_recall(bank, obs, backend="python")["candidates"]
            winners = set()
            for bits in product((-1, 1), repeat=2):
                for budget in range(2):
                    for flip in combinations(
                        [i for i, v in enumerate(obs) if v], budget
                    ):
                        state = obs.copy()
                        state[0], state[64] = bits
                        for i in flip:
                            state[i] *= -1
                        costs = [
                            sum(a != b for a, b in zip(state, row)) for row in bank
                        ]
                        winners.update(
                            i for i, x in enumerate(costs) if x == min(costs)
                        )
            prediction = next(iter(winners)) if len(winners) == 1 else None
            check_all(bank, obs, 1, nearest, prediction)


def test_auto_reports_actual_backend_and_serializable_result():
    answer = certify_recall([[-1, 1], [1, 1]], [-1, 0])
    assert answer["backend"] == BACKENDS[-1]
    assert json.loads(json.dumps(answer)) == answer
    for backend in {"asm", "c"} - set(BACKENDS):
        with pytest.raises(RuntimeError):
            certify_recall([[1]], [1], backend=backend)


@pytest.mark.parametrize(
    "bank, obs",
    [
        ([], [1]),
        ([[0]], [1]),
        ([[1]], []),
        ([[True]], [1]),
        ([[1]], [True]),
        ([[1]], [-1.0]),
        ([[1, 1]], [0]),
        ([[1], [1, 1]], [1]),
        ([[-1]], [2]),
    ],
)
def test_reject_invalid_bits(bank, obs):
    with pytest.raises(ValueError):
        certify_recall(bank, obs)


@pytest.mark.parametrize("budget", [True, -1, 0.5, None])
def test_reject_bad_budget(budget):
    with pytest.raises(ValueError):
        certify_recall([[1]], [1], error_budget=budget)


def test_invalid_backend_and_native_dimensions():
    with pytest.raises(ValueError):
        certify_recall([[1]], [1], backend="gpu")
    if hopfield._votes is not None:
        for args in (
            (b"", b"", b""),
            (b"1", b"1", b"1"),
            (bytes(12), bytes(8), bytes(8)),
            (bytes(8), bytes(8), bytes(16)),
        ):
            with pytest.raises(ValueError):
                hopfield._votes.evaluate(*args, False)
        with pytest.raises(TypeError):
            hopfield._votes.evaluate([], b"", b"", False)


def test_reused_bank_owns_immutable_template_snapshot():
    rows = [[1, 1], [-1, -1]]
    bank = PrototypeBank(rows)
    packed = bank._packed
    rows[0][0] = -1
    rows.clear()
    with pytest.raises(AttributeError):
        bank.width = 1
    with pytest.raises(AttributeError):
        bank._packed = b""
    for backend in BACKENDS:
        first = bank.certify([1, 1], backend=backend)
        assert first["prediction"] == 0
        first["margins"].clear()
        assert bank.certify([-1, -1], backend=backend)["prediction"] == 1
        assert bank.certify([0, 0], backend=backend)["prediction"] is None
        assert bank.certify([1, 1], backend=backend)["margins"][0]["surplus"] == 1
        assert bank._packed is packed
    with pytest.raises(ValueError):
        bank.certify([1])
    with pytest.raises(ValueError):
        bank.certify([True, 1])
    with pytest.raises(ValueError):
        PrototypeBank([[]])

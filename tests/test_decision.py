"""Decision-only recall checked against complete worlds and full certificates."""

from itertools import product

import pytest

from magicbrain import PackedObservation, PrototypeBank, hopfield

BACKENDS = ["python"]
if hopfield._votes is not None:
    BACKENDS.append("c")
    if hopfield._votes.asm_available():
        BACKENDS.append("asm")


def unanimous_winner(rows, observed, budget):
    """Take the union of nearest rows over all admissible complete inputs."""
    winners = set()
    for world in product((-1, 1), repeat=len(observed)):
        if sum(a != 0 and a != b for a, b in zip(observed, world)) > budget:
            continue
        costs = [sum(a != b for a, b in zip(row, world)) for row in rows]
        best = min(costs)
        winners.update(i for i, cost in enumerate(costs) if cost == best)
    return winners.pop() if len(winners) == 1 else None


def check_decision(bank, observed, packed, budget, backend, expected):
    reference = bank.certify(observed, error_budget=budget, backend="python")
    assert reference["prediction"] == expected
    reference["backend"] = backend
    for cue in (observed, packed):
        assert bank.certify(cue, error_budget=budget, backend=backend) == reference
        actual = bank.decide(cue, error_budget=budget, backend=backend)
        assert actual == expected and type(actual) is type(expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_ordered_two_bit_banks_including_duplicates(backend):
    patterns = [list(bits) for bits in product((-1, 1), repeat=2)]
    for size in (1, 2, 3):
        for rows in product(patterns, repeat=size):
            bank = PrototypeBank(list(rows))
            for bits in product((-1, 0, 1), repeat=2):
                observed = list(bits)
                packed = PackedObservation(observed)
                for budget in range(3):
                    expected = unanimous_winner(rows, observed, budget)
                    check_decision(bank, observed, packed, budget, backend, expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_temporary_tie_then_unique_leader_and_global_budget(backend):
    observed = [1] * 129
    first, second = observed.copy(), observed.copy()
    for i in (0, 64, 128):
        first[i] = second[i] = -1
    second[0], second[63] = 1, -1
    bank = PrototypeBank([first, second, observed])
    packed = PackedObservation(observed)
    for budget, expected in ((0, 2), (1, 2), (2, None), (2**64, None), (10**100, None)):
        check_decision(bank, observed, packed, budget, backend, expected)
    single = PrototypeBank([observed])
    check_decision(single, observed, packed, 10**100, backend, 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("width", [1, 63, 64, 65, 127, 128, 129, 257, 1025])
def test_updates_preserve_prior_snapshots_across_word_boundaries(backend, width):
    observed = [1] * width
    packed = PackedObservation(observed)
    assert packed.width == width
    with pytest.raises(AttributeError):
        packed.width = 0
    for index in sorted({0, 7, 8, 63, 64, 127, 128, width - 1}):
        if index >= width:
            continue
        # A rival differing only at this bit makes every transition observable.
        rival = observed.copy()
        rival[index] = -1
        # The opposite row's support also detects writes to neighbouring bits.
        rows = [observed, rival]
        if width > 1:
            rows.append([-1] * width)
        bank = PrototypeBank(rows)
        for value in (0, -1, 1, -1, 0, 1):
            before, old = observed.copy(), packed
            packed = old.updated(index, value)
            observed[index] = value
            for bits, snapshot in ((before, old), (observed, packed)):
                expected = {1: 0, -1: 1, 0: None}[bits[index]]
                check_decision(bank, bits, snapshot, 0, backend, expected)


def test_snapshot_owns_input_and_auto_dispatches():
    observed = [1, -1]
    packed = PackedObservation(observed)
    observed.clear()
    bank = PrototypeBank([[1, -1], [-1, 1]])
    assert bank.decide(packed) == bank.decide([1, -1]) == 0
    assert bank.certify(packed)["backend"] == BACKENDS[-1]
    for backend in {"asm", "c"} - set(BACKENDS):
        with pytest.raises(RuntimeError):
            bank.decide(packed, backend=backend)


@pytest.mark.parametrize("invalid", [[], (1,), [True], [1.0], [2], [-2], [None]])
def test_reject_invalid_observation(invalid):
    with pytest.raises(ValueError):
        PackedObservation(invalid)
    with pytest.raises(ValueError):
        PrototypeBank([[1]]).decide(invalid)


def test_reject_invalid_updates_and_parameters():
    packed = PackedObservation([1, -1])
    for index in (-1, 2, 2**64, True, 0.0, None):
        with pytest.raises(ValueError):
            packed.updated(index, 1)
    for value in (-2, 2, False, 1.0, None):
        with pytest.raises(ValueError):
            packed.updated(0, value)
    bank = PrototypeBank([[1, -1]])
    for method in (bank.decide, bank.certify):
        for cue in ([1], PackedObservation([1])):
            with pytest.raises(ValueError):
                method(cue)
        for budget in (True, -1, 0.5, None):
            with pytest.raises(ValueError):
                method(packed, error_budget=budget)
        with pytest.raises(ValueError):
            method(packed, backend="gpu")


@pytest.mark.parametrize("backend", BACKENDS)
def test_prefix_bounds_at_and_around_strict_threshold(backend):
    # Two words processed, 64 bits left. Prefix gap 64 is *not* enough
    # to win yet. A hostile hidden suffix can still force a tie.
    leader = [1] * 192
    rival = [-1] * 192
    for support in (63, 64, 65, 95, 96, 97, 98):
        prefix = [1] * support + [0] * (128 - support)
        for suffix in ([0] * 64, [1] * 64, [-1] * 64):
            cue = prefix + suffix
            for budget in (0, 1, 32, 96):
                expected = 0 if cue.count(1) > 96 + budget else None
                check_decision(
                    PrototypeBank([leader, rival]),
                    cue,
                    PackedObservation(cue),
                    budget,
                    backend,
                    expected,
                )
    # A forced win against one rival does not imply a win against all.
    near = leader.copy()
    near[-1] = -1
    cue = leader[:-1] + [0]
    check_decision(
        PrototypeBank([leader, rival, near]),
        cue,
        PackedObservation(cue),
        0,
        backend,
        None,
    )


def test_native_masks_and_validation():
    from random import Random

    rng = Random(918)
    for width in (1, 8, 25, 63, 64, 65, 196, 257, 1025, 4096):
        bits = [rng.choice((-1, 0, 1)) for _ in range(width)]
        snapshot = PackedObservation(bits)
        assert (snapshot._positive, snapshot._known) == hopfield._pack_observation(bits)
    for value in (2**100, -(2**100), True, None, 1.0):
        with pytest.raises(ValueError):
            PackedObservation([1] * 128 + [value])

    native = hopfield._votes
    if native is not None:
        for bad in ([], (), [False], [2**256], [object()]):
            with pytest.raises(ValueError):
                native.pack(bad)
        for sizes in ((0, 0, 0), (8, 2, 2), (12, 8, 8), (8, 8, 16)):
            with pytest.raises(ValueError):
                native.decide(*map(bytes, sizes), False, 0)
        with pytest.raises(ValueError):
            native.decide(bytes(8), bytes(8), bytes(8), False, -1)
        with pytest.raises(TypeError):
            native.decide([], bytes(8), bytes(8), False, 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_multiple_blocks_do_not_drop_the_last_rival_or_partial_tail(backend):
    for width in (513, 1024, 1025, 1279, 1536, 4097):
        leader = [1] * width
        opposite = [-1] * width
        near = leader.copy()
        near[-1] = -1
        bank = PrototypeBank([leader, opposite, near])
        for bit, expected in ((0, None), (1, 0), (-1, 2)):
            cue = leader[:-1] + [bit]
            check_decision(bank, cue, PackedObservation(cue), 0, backend, expected)
        bank = PrototypeBank([leader, opposite])
        for boundary in (width // 2, width // 2 + 1, width // 2 + 2):
            for budget in (0, 1):
                cue = [1] * boundary + [0] * (width - boundary)
                expected = 0 if boundary > width // 2 + budget else None
                check_decision(
                    bank, cue, PackedObservation(cue), budget, backend, expected
                )


def exact_class(rows, labels, world):
    """Independent rational scoring without a common integer scale."""
    from collections import Counter
    from fractions import Fraction

    sizes = Counter(labels)
    scores = {label: 0 for label in sizes}
    for row, label in zip(rows, labels):
        distance = sum(a != b for a, b in zip(row, world))
        scores[label] += Fraction(1, 2**distance * sizes[label])
    best = max(scores.values())
    winners = [k for k, v in scores.items() if v == best]
    return winners[0] if len(winners) == 1 else None


@pytest.mark.parametrize("backend", BACKENDS)
def test_class_certificates_against_all_completions_and_flips(backend):
    patterns = [list(bits) for bits in product((-1, 1), repeat=2)]
    worlds = list(product((-1, 1), repeat=2))
    labels = [7, 3, 7]
    for rows in product(patterns, repeat=3):
        bank = PrototypeBank(list(rows))
        winners = {w: exact_class(rows, labels, w) for w in worlds}
        for obs in product((-1, 0, 1), repeat=2):
            for budget in range(3):
                possible = {
                    winners[w]
                    for w in worlds
                    if sum(a != 0 and a != b for a, b in zip(obs, w)) <= budget
                }
                for cue in (list(obs), PackedObservation(list(obs))):
                    result = bank.decide_class(
                        cue, labels, error_budget=budget, backend=backend
                    )
                    if result is not None:
                        assert possible == {result}
                    if not budget and 0 not in obs:
                        assert result == winners[obs]


@pytest.mark.parametrize("backend", BACKENDS)
def test_class_scores_are_exact_normalized_and_separate_from_row(backend):
    # Even the leading term of an ordinary floating-point score would vanish.
    x = [1] * 2048
    a, b = [-1] * len(x), [-1] * len(x)
    a[0] = 1
    bank = PrototypeBank([a, a, b])
    assert bank.decide(x, backend=backend) is None
    assert bank.decide_class(x, [9, 9, 3], backend=backend) == 9
    assert bank.decide_class(x, [9, 3, 3], backend=backend) == 9
    assert bank.decide_class(x, [9, 9, 3], backend=backend, error_budget=1) is None
    tied = PrototypeBank([a, a, a])
    assert tied.decide_class(x, [9, 3, 3], backend=backend) is None
    assert tied.decide_class(x, [9] * 3, backend=backend, error_budget=10**100) == 9
    # Independent bounds are sufficient. They need not resolve every
    # unanimous class when the hidden bit affects all rows identically.
    conservative = PrototypeBank([[1, 1], [-1, 1]])
    assert conservative.decide_class([1, 0], [1, 2], backend=backend) is None
    for bit in (-1, 1):
        assert conservative.decide_class([1, bit], [1, 2], backend=backend) == 1


@pytest.mark.parametrize(
    "labels", [[], (1, 2), [0], [0, 1, 2], [0, -1], [False, 1], [0.0, 1]]
)
def test_reject_invalid_class_labels(labels):
    with pytest.raises(ValueError):
        PrototypeBank([[1], [-1]]).decide_class([1], labels)


@pytest.mark.parametrize("backend", BACKENDS)
def test_class_positive_certificate_with_hidden_bits_and_flips(backend):
    rows = [[1] * 65, [1] * 64 + [-1], [-1] * 65]
    bank = PrototypeBank(rows)
    cue = [1] * 48 + [0] * 17
    for value in (cue, PackedObservation(cue)):
        assert (
            bank.decide_class(value, [3, 3, 2], error_budget=15, backend=backend) == 3
        )
        assert (
            bank.decide_class(value, [3, 3, 2], error_budget=16, backend=backend)
            is None
        )

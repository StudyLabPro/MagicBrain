"""Check active class decisions against complete, rationally scored worlds."""

from fractions import Fraction
from itertools import product

import pytest

from magicbrain import ActiveClassBank, PackedObservation, PrototypeBank, hopfield

BACKENDS = ["python"]
if hopfield._votes is not None:
    BACKENDS.append("c")
    if hopfield._votes.asm_available():
        BACKENDS.append("asm")
POLICIES = ("baseline", "fixed", "adaptive")


def winning_classes(rows, labels, world):
    scores = {}
    for row, label in zip(rows, labels):
        distance = sum(a != b for a, b in zip(row, world))
        scores[label] = scores.get(label, 0) + Fraction(1, 2**distance)
    means = {label: total / labels.count(label) for label, total in scores.items()}
    return {label for label, score in means.items() if score == max(means.values())}


def fixed_order(rows):
    # Count disagreeing row pairs directly, preserving order for equal counts.
    def disagreements(i):
        return sum(a[i] != b[i] for j, a in enumerate(rows) for b in rows[:j])

    return sorted(range(len(rows[0])), key=disagreements, reverse=True)


def check_step(step, observed, backend):
    assert set(step) == {"prediction", "next_index", "status", "backend", "certificate"}
    assert step["backend"] == backend
    index = step["next_index"]
    if step["prediction"] is None:
        assert step["certificate"] is None
    if step["prediction"] is not None:
        assert type(step["prediction"]) is int
        assert step["status"] == "resolved" and index is None
        assert step["certificate"] in ("absolute", "relative")
    elif 0 in observed:
        assert step["status"] == "query" and type(index) is int
        assert 0 <= index < len(observed) and observed[index] == 0
    else:
        assert step["status"] == "abstained" and index is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_all_two_bit_banks_with_unequal_classes_and_flips(backend):
    labels = [7, 0, 7]
    patterns = [list(bits) for bits in product((-1, 1), repeat=2)]
    for triple in product(patterns, repeat=3):
        rows = list(triple)
        bank = PrototypeBank(rows)
        active = ActiveClassBank(rows, labels)
        order = fixed_order(rows)
        worlds = {
            w: winning_classes(rows, labels, w) for w in product((-1, 1), repeat=2)
        }
        for signs in product((-1, 0, 1), repeat=2):
            observed = list(signs)
            packed = PackedObservation(observed)
            first = next((i for i in order if not observed[i]), None)
            for budget in range(3):
                possible = set()
                for w, winners in worlds.items():
                    if sum(a != 0 and a != b for a, b in zip(signs, w)) <= budget:
                        possible.update(winners)
                options = dict(error_budget=budget, backend=backend)
                previous = bank.decide_class(observed, labels, **options)
                predictions = {}
                for policy in POLICIES:
                    step = active.step(observed, policy=policy, **options)
                    assert step == active.step(packed, policy=policy, **options)
                    check_step(step, observed, backend)
                    prediction = predictions[policy] = step["prediction"]
                    if prediction is not None:
                        assert possible == {prediction}
                        if policy == "baseline":
                            assert step["certificate"] == "absolute"
                    if not budget and 0 not in signs:
                        expected = next(iter(possible)) if len(possible) == 1 else None
                        assert prediction == expected
                    if policy != "adaptive" and prediction is None:
                        assert step["next_index"] == first
                assert predictions["baseline"] == previous
                assert predictions["fixed"] == predictions["adaptive"]
                if previous is not None:
                    assert predictions["fixed"] == previous


@pytest.mark.parametrize("backend", BACKENDS)
def test_shared_hidden_part_can_resolve_earlier(backend):
    active = ActiveClassBank([[1, 1], [-1, 1]], [0, 3])
    cue = [1, 0]
    baseline = active.step(cue, backend=backend, policy="baseline")
    assert baseline["status"] == "query" and baseline["next_index"] == 1
    for policy in ("fixed", "adaptive"):
        step = active.step(cue, backend=backend, policy=policy)
        check_step(step, cue, backend)
        assert step["prediction"] == 0
        assert step["certificate"] == "relative"
        assert (
            active.step(cue, backend=backend, policy=policy, error_budget=1)["status"]
            == "query"
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adaptive_ranks_rivals_again_when_budget_changes(backend):
    # With the third bit observed, the first nine rivals score 0, the last
    # nine score 1. One allowed flip lifts the first group to 2. Taking only
    # the top 16 therefore changes a 7:9 split into 9:7.
    rows = [[-1, 1, -1]] * 9 + [[1, 1, 1]] + [[1, -1, 1]] * 9
    active = ActiveClassBank(rows, [2] * 9 + [0] + [1] * 9)
    cue = [0, 0, 1]
    assert active.step(cue, backend=backend, policy="fixed")["next_index"] == 0
    for budget, expected in ((0, 1), (1, 0), (0, 1)):
        step = active.step(cue, backend=backend, error_budget=budget)
        check_step(step, cue, backend)
        assert step["next_index"] == expected


@pytest.mark.parametrize("backend", BACKENDS)
def test_exact_resolution_after_updates_across_words(backend):
    # Underflow in ordinary floating-point scores would create a false tie.
    cue = [1] * 2049
    a = [-1] * len(cue)
    b = a.copy()
    for index in (63, 64, 2048):
        cue[index] = 0
        a[index] = 1
    active = ActiveClassBank([a, b, a], [9, 3, 9])
    packed = PackedObservation(cue)
    for i in (63, 64, 2048):
        step = active.step(packed, backend=backend, error_budget=1)
        assert step["next_index"] == i
        packed = packed.updated(i, 1)
    step = active.step(packed, backend=backend, error_budget=1)
    assert step["prediction"] == 9 and step["next_index"] is None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("width", [63, 64, 65, 127, 128, 129])
def test_tied_classes_exhaust_every_coordinate_once(backend, policy, width):
    # Identical class distributions force a tie even after the final answer.
    a = [1] * width
    b = [-1 if i in (1, 63, 64, 127, 128) else 1 for i in range(width)]
    rows = [a, a, b, b]
    active = ActiveClassBank(rows, [2, 5, 2, 5])
    order = fixed_order(rows)
    cue = [0] * width
    packed = PackedObservation(cue)
    for count in range(width + 1):
        step = active.step(packed, backend=backend, policy=policy)
        assert step == active.step(cue, backend=backend, policy=policy)
        check_step(step, cue, backend)
        assert step["prediction"] is None
        if count == width:
            assert step["status"] == "abstained"
            break
        i = step["next_index"]
        if policy != "adaptive":
            assert i == order[count]
        cue[i] = -1 if i % 2 else 1
        packed = packed.updated(i, cue[i])


@pytest.mark.parametrize("backend", BACKENDS)
def test_acquire_reads_only_until_limit_decision_or_exhaustion(backend):
    active = ActiveClassBank([[1, 1], [1, -1]], [2, 0])
    calls = []

    def read(index):
        assert index not in calls
        calls.append(index)
        return [1, -1][index]

    for limit, budget, status, expected in (
        (0, 0, "limit", []),
        (1, 0, "resolved", [1]),
        (None, 0, "resolved", [1]),
        (1, 1, "limit", [1]),
        (None, 1, "abstained", [1, 0]),
    ):
        calls.clear()
        result = active.acquire(read, limit=limit, backend=backend, error_budget=budget)
        assert calls == result["indices"] == expected
        assert result["backend"] == backend and result["status"] == status
        assert result["prediction"] == (0 if status == "resolved" else None)
        assert result["certificate"] == ("relative" if status == "resolved" else None)


def test_acquire_rejects_invalid_limits_and_readings():
    active = ActiveClassBank([[1], [-1]], [0, 1])
    for limit in (True, -1, 2, 0.5):
        with pytest.raises(ValueError):
            active.acquire(lambda _: pytest.fail("unexpected read"), limit=limit)
    for sign in (0, True, 1.0, 2, None):
        with pytest.raises(ValueError):
            active.acquire(lambda _: sign)


def test_snapshot_auto_dispatch_and_unbounded_budget():
    rows, labels = [[1], [-1]], [0, 2**80]
    active = ActiveClassBank(rows, labels)
    rows[0][0] = -1
    rows.clear()
    labels.clear()
    assert active.width == 1
    with pytest.raises(AttributeError):
        active.width = 2
    for sign, expected in ((1, 0), (-1, 2**80)):
        cue = [sign]
        step = active.step(cue)
        assert cue == [sign]
        assert step == active.step(cue, policy="adaptive", backend=BACKENDS[-1])
        check_step(step, cue, BACKENDS[-1])
        assert step["prediction"] == expected
        assert active.step(cue, error_budget=10**100)["status"] == "abstained"
    single = ActiveClassBank([[1], [-1]], [3, 3])
    assert single.step([0], error_budget=10**100)["prediction"] == 3


def test_bad_inputs_and_unavailable_backends():
    for rows in ([], [[0]], [[True]], [[1], [1, 1]]):
        with pytest.raises(ValueError):
            ActiveClassBank(rows, [1] * len(rows))
    for labels in ([], [0], (0, 1), [0, -1], [0, True], [0, 1.0]):
        with pytest.raises(ValueError):
            ActiveClassBank([[1], [-1]], labels)
    active = ActiveClassBank([[1], [-1]], [0, 1])
    for cue in ([], [1, 1], PackedObservation([1, 0]), [True], [0.0], [2], (0,)):
        with pytest.raises(ValueError):
            active.step(cue)
    for budget in (True, -1, 0.5, None):
        with pytest.raises(ValueError):
            active.step([0], error_budget=budget)
    with pytest.raises(ValueError):
        active.step([1], policy="unknown")
    with pytest.raises(ValueError):
        active.step([0], backend="gpu")
    for backend in {"asm", "c"} - set(BACKENDS):
        with pytest.raises(RuntimeError):
            active.step([1], backend=backend)


def test_native_screen_boundaries_and_bad_counts():
    # At k=4 an upper exponent of 4 qualifies, but 3 does not.
    native = hopfield._votes
    if native is not None:
        errors = [0, 0, 0]
        tags = bytes([0, 1, 2])
        pairs = [(0, 0), (0, 4), (0, 3)]
        assert native.plan(errors, pairs, tags, 0, 4, True) is None
        pairs[2] = (0, 4)
        assert native.plan(errors, pairs, tags, 0, 4, True) == (1, 2)
        assert native.plan(errors, pairs, tags, 0, 4, False) == ()
        assert native.plan(errors, pairs, bytes([0, 1, 1]), 0, 4, True) is None
        for bad in (
            [],
            [(0, 0)],
            [(1, 0)] * 3,
            [(-1, 0)] * 3,
            [(2, 3)] * 3,
            [(1, 2, 3)] * 3,
            [(1, False)] * 3,
            [None] * 3,
        ):
            with pytest.raises(ValueError):
                native.plan(errors, bad, tags, 0, 4, True)
        for anchor, threshold in ((-1, 3), (3, 3), (0, -1)):
            with pytest.raises(ValueError):
                native.plan(errors, pairs, tags, anchor, threshold, True)
        with pytest.raises(OverflowError):
            native.plan(errors, [(0, 10**100)] * 3, tags, 0, 0, True)


@pytest.mark.parametrize("classes", [2, 5, 256, 257])
def test_rank_and_absence_of_false_abstention_across_native_group_limit(classes):
    from random import Random

    rng = Random(587 + classes)
    patterns, labels = [], []
    for label in range(classes):
        for _ in range(1 + label % 3):
            patterns.append(rng.choices((-1, 1), k=65))
            labels.append(2**80 + 1024 * label)
    bank = ActiveClassBank(patterns, labels)
    for n in (0, 1, 25, 35, 55, 63, 64, 65):
        cue = patterns[rng.randrange(len(patterns))][:n] + [0] * (65 - n)
        for policy in ("fixed", "adaptive"):
            reference = bank.step(cue, backend="python", policy=policy)
            for backend in BACKENDS:
                assert bank.step(cue, backend=backend, policy=policy) == dict(
                    reference, backend=backend
                )


def test_sensor_pipe_stops_and_rejects_missing_or_out_of_order_readings():
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    scripts = root / "scripts" / "active_class"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    command = [
        sys.executable,
        "-B",
        str(scripts / "sensor.py"),
        str(scripts / "sensor-bank.json"),
    ]

    def exchange(payload, *params):
        return subprocess.run(
            command + list(params),
            env=env,
            input=payload,
            text=True,
            capture_output=True,
            timeout=15,
        )

    ok = exchange('{"index":0,"value":1}\n{"index":1,"value":1}\n')
    assert ok.returncode == 0, ok.stderr
    first, second, result = map(json.loads, ok.stdout.splitlines())
    assert [first, second] == [{"type": "read", "index": i} for i in (0, 1)]
    assert result["status"] == "resolved" and result["prediction"] == 0
    assert result["indices"] == [0, 1]
    limited = exchange("", "--limit", "0")
    assert limited.returncode == 0 and json.loads(limited.stdout)["status"] == "limit"
    for payload in (
        "",
        "not json",
        '{"index":false,"value":1}',
        '{"index":1,"value":1}',
        '{"index":0,"value":0}',
    ):
        fail = exchange(payload)
        assert fail.returncode == 2 and json.loads(fail.stderr)["type"] == "error"
        assert json.loads(fail.stdout) == {"type": "read", "index": 0}

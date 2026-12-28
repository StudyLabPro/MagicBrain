"""Discrete associative recall with fixed or noisy observations."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Literal, TypedDict

import numpy as np


class Recall(TypedDict):
    state: list[int]
    prediction: int
    energy: list[float]


class PrototypeRecall(Recall):
    ambiguous: bool


class InteractiveRecall(TypedDict):
    candidates: list[int]
    state: list[int]
    status: Literal["resolved", "ambiguous", "incompatible"]
    prediction: int | None
    distance: int | None


def _validate_partial(bits: list[int], name: str) -> None:
    if (
        not isinstance(bits, list)
        or not bits
        or any(type(bit) is not int or bit not in (-1, 0, 1) for bit in bits)
    ):
        raise ValueError(f"{name} must be a nonempty list of -1, 0 or 1")


def _validate_patterns(patterns: list[list[int]]) -> int:
    if (
        not isinstance(patterns, list)
        or not patterns
        or any(
            not isinstance(row, list)
            or not row
            or len(row) != len(patterns[0])
            or any(type(bit) is not int or bit not in (-1, 1) for bit in row)
            for row in patterns
        )
    ):
        raise ValueError("patterns must contain nonempty bipolar rows of equal length")
    return len(patterns[0])


class RivalMargin(TypedDict):
    rival: int
    support: int
    distance: int
    surplus: int


class CertifiedRecall(TypedDict):
    certified: bool
    prediction: int | None
    candidates: list[int]
    leader: int
    margins: list[RivalMargin]
    backend: str


try:
    _votes = import_module("._votes", __package__)
except ModuleNotFoundError as exc:
    if exc.name != f"{__package__}._votes":
        raise
    _votes = None


def _vote_backend(requested: str) -> str:
    if requested not in ("auto", "python", "c", "asm"):
        raise ValueError("backend must be auto, python, c or asm")
    if requested == "python":
        return "python"
    if _votes is None:
        if requested != "auto":
            raise RuntimeError("native voting extension is not installed")
        return "python"
    if requested == "c":
        return "c"
    if _votes.asm_available():
        return "asm"
    if requested == "asm":
        raise RuntimeError("asm requires a Linux x86-64 build and POPCNT")
    return "c"


def _pack_positive(bits: list[int]) -> bytearray:
    # Coordinate zero is the low bit of the first word. Every row has zero
    # padding, so padding never contributes to a difference or observation.
    row = bytearray(((len(bits) + 63) // 64) * 8)
    for i, bit in enumerate(bits):
        if bit == 1:
            row[i // 8] |= 1 << (i % 8)
    return row


def _pack_observation(observed: list[int]) -> tuple[bytes, bytes]:
    x = bytearray(((len(observed) + 63) // 64) * 8)
    known = bytearray(len(x))
    for i, bit in enumerate(observed):
        if bit:
            bit_mask = 1 << (i % 8)
            known[i // 8] |= bit_mask
            if bit == 1:
                x[i // 8] |= bit_mask
    return bytes(x), bytes(known)


def _checked_masks(observed: list[int], native: bool) -> tuple[bytes, bytes]:
    if native and type(observed) is list:
        return _votes.pack(observed)
    _validate_partial(observed, "observed")
    return _pack_observation(observed)


@dataclass(frozen=True, init=False, repr=False)
class PackedObservation:
    """Immutable evidence, reusable with any bank of the same width."""

    __slots__ = ("width", "_positive", "_known")
    width: int
    _positive: bytes
    _known: bytes

    def __init__(self, observed: list[int]):
        positive, known = _checked_masks(observed, _votes is not None)
        object.__setattr__(self, "width", len(observed))
        object.__setattr__(self, "_positive", positive)
        object.__setattr__(self, "_known", known)

    def updated(self, index: int, value: int) -> PackedObservation:
        """Replace one coordinate, copying only the masks that change."""
        if type(index) is not int or not 0 <= index < self.width:
            raise ValueError("index must be an integer within the observation")
        if type(value) is not int or value not in (-1, 0, 1):
            raise ValueError("value must be -1, 0 or 1")
        offset, shift = divmod(index, 8)
        bit = 1 << shift

        def replace(mask: bytes, enabled: bool) -> bytes:
            if bool(mask[offset] & bit) == enabled:
                return mask
            copy = bytearray(mask)
            copy[offset] ^= bit
            return bytes(copy)

        positive = replace(self._positive, value == 1)
        known = replace(self._known, value != 0)
        if positive is self._positive and known is self._known:
            return self
        result = object.__new__(PackedObservation)
        object.__setattr__(result, "width", self.width)
        object.__setattr__(result, "_positive", positive)
        object.__setattr__(result, "_known", known)
        return result


def _popcount(x: int) -> int:
    # Python 3.9 lacks int.bit_count.
    return x.bit_count() if hasattr(int, "bit_count") else bin(x).count("1")


def _vote_counts(bank: bytes, observation: bytes, known: bytes, backend: str):
    if backend != "python":
        return _votes.evaluate(bank, observation, known, backend == "asm")
    stride = len(observation)
    x = int.from_bytes(observation, "little")
    visible = int.from_bytes(known, "little")
    rows = [
        int.from_bytes(bank[i : i + stride], "little")
        for i in range(0, len(bank), stride)
    ]
    errors = [_popcount((row ^ x) & visible) for row in rows]
    leader = rows[errors.index(min(errors))]
    agrees = visible & ~(x ^ leader)
    counts = [
        (_popcount(agrees & (leader ^ row)), _popcount(leader ^ row)) for row in rows
    ]
    return errors, counts


def _validate_labels(labels: list[int], rows: int) -> None:
    if (
        not isinstance(labels, list)
        or len(labels) != rows
        or any(type(label) is not int or label < 0 for label in labels)
    ):
        raise ValueError("provide one nonnegative integer label per row")


def _strict_class(bounds: dict[int, tuple[int, int, int]]) -> int | None:
    """Separate one lower mean strictly from all other upper means."""
    winner = next(iter(bounds))
    for label, (lo, _, count) in bounds.items():
        best, _, size = bounds[winner]
        if lo * size > best * count:
            winner = label
    best, _, size = bounds[winner]
    for label, (_, hi, count) in bounds.items():
        if label != winner and best * count <= hi * size:
            return None
    return winner


def _absolute_class(
    errors: list[int],
    labels: list[int] | tuple[int, ...],
    width: int,
    hidden: int,
    error_budget: int,
) -> int | None:
    # Scale every contribution by 2**width. Compare means by cross
    # multiplication, without floating-point underflow or rounding.
    bounds: dict[int, tuple[int, int, int]] = {}
    for label, cost in zip(labels, errors):
        lo, hi, count = bounds.get(label, (0, 0, 0))
        far = min(width, cost + hidden + error_budget)
        near = max(0, cost - error_budget)
        bounds[label] = (
            lo + (1 << (width - far)),
            hi + (1 << (width - near)),
            count + 1,
        )

    return _strict_class(bounds)


@dataclass(frozen=True, init=False, repr=False)
class PrototypeBank:
    """Validated immutable snapshot of bipolar templates, packed once per bank."""

    __slots__ = ("_packed", "width")
    width: int
    _packed: bytes

    def __init__(self, patterns: list[list[int]]):
        object.__setattr__(self, "width", _validate_patterns(patterns))
        object.__setattr__(self, "_packed", b"".join(map(_pack_positive, patterns)))

    def _query(
        self, observed: list[int] | PackedObservation, error_budget: int, backend: str
    ) -> tuple[bytes, bytes, str]:
        if type(error_budget) is not int or error_budget < 0:
            raise ValueError("error_budget must be a nonnegative integer")
        selected = _vote_backend(backend)
        if isinstance(observed, PackedObservation):
            if observed.width != self.width:
                raise ValueError("observed length must match the bank width")
            return observed._positive, observed._known, selected
        if isinstance(observed, list) and len(observed) != self.width:
            raise ValueError("observed length must match the bank width")
        x, known = _checked_masks(observed, selected != "python")
        return x, known, selected

    def decide(
        self,
        observed: list[int] | PackedObservation,
        *,
        error_budget: int = 0,
        backend: str = "auto",
    ) -> int | None:
        """Return exactly certify(...)["prediction"], without diagnostics."""
        x, known, selected = self._query(observed, error_budget, backend)
        if selected != "python":
            # No completion can flip more than width signs, even for huge ints.
            return _votes.decide(
                self._packed, x, known, selected == "asm", min(error_budget, self.width)
            )
        errors, counts = _vote_counts(self._packed, x, known, selected)
        leader = errors.index(min(errors))
        for rival, (support, distance) in enumerate(counts):
            if rival != leader and support <= distance // 2 + error_budget:
                return None
        return leader

    def decide_class(
        self,
        observed: list[int] | PackedObservation,
        labels: list[int],
        *,
        error_budget: int = 0,
        backend: str = "auto",
    ) -> int | None:
        """Certify a class by mean 2**(-Hamming distance) over its rows.

        This is a different scoring rule from the unique row in decide().
        A positive decision holds for every allowed completion. With unknowns
        or flips, overlapping bounds can cause a conservative abstention.
        Full observations without flips give an exact tie-aware decision.
        """
        x, known, selected = self._query(observed, error_budget, backend)
        _validate_labels(labels, len(self._packed) // len(x))
        errors, _ = _vote_counts(self._packed, x, known, selected)
        hidden = self.width - _popcount(int.from_bytes(known, "little"))
        return _absolute_class(errors, labels, self.width, hidden, error_budget)

    def certify(
        self,
        observed: list[int] | PackedObservation,
        *,
        error_budget: int = 0,
        backend: str = "auto",
    ) -> CertifiedRecall:
        """Apply certify_recall to a new observation, retaining no query state."""
        x, known, selected = self._query(observed, error_budget, backend)
        errors, counts = _vote_counts(self._packed, x, known, selected)
        best = min(errors)
        candidates = [i for i, cost in enumerate(errors) if cost == best]
        leader = candidates[0]
        margins: list[RivalMargin] = [
            {
                "rival": rival,
                "support": support,
                "distance": distance,
                "surplus": support - (distance // 2 + error_budget),
            }
            for rival, (support, distance) in enumerate(counts)
            if rival != leader
        ]
        certified = all(r["surplus"] > 0 for r in margins)
        return {
            "certified": certified,
            "prediction": leader if certified else None,
            "candidates": candidates,
            "leader": leader,
            "margins": margins,
            "backend": selected,
        }


def certify_recall(
    patterns: list[list[int]],
    observed: list[int],
    *,
    error_budget: int = 0,
    backend: str = "auto",
) -> CertifiedRecall:
    """Certify a unique Hamming winner for every allowed full observation.

    Patterns are bipolar. A zero in observed is unknown. Up to error_budget
    visible signs may flip, and every unknown may independently take either
    sign. A certificate is about this fixed bank, not object identity. The
    leader is only the first nearest visible candidate unless certified.
    """
    return PrototypeBank(patterns).certify(
        observed, error_budget=error_budget, backend=backend
    )


def _prepare(patterns: list[list[int]], observation: list[int]):
    _validate_partial(observation, "observation")
    if _validate_patterns(patterns) != len(observation):
        raise ValueError("patterns must have observation length")
    # Keep the basic MagicBrain import NumPy-only. A missing exact dot product
    # is an installation error for this API, never a change of arithmetic.
    try:
        from balansis import dot_array
    except ImportError as exc:
        raise ImportError("recall requires Balansis >= 1.2 with dot_array") from exc
    return (
        np.asarray(patterns, dtype=np.float64),
        np.asarray(observation, dtype=np.float64),
        dot_array,
    )


def recall_robust(patterns: list[list[int]], observation: list[int]) -> PrototypeRecall:
    """Project a noisy partial observation onto the closest stored prototype.

    For bipolar rows, dot(p, x) = visible_count - 2 * visible_mismatches.
    Thus unobserved bits provide no support. Ties select the first row and
    are explicitly flagged. The energy is half the squared Euclidean distance
    to the prototype set, including the initial observation.
    """
    memory, state, dot_array = _prepare(patterns, observation)
    scores = [dot_array(row, state) for row in memory]
    best = max(scores)
    prediction = scores.index(best)
    winner = memory[prediction]
    delta = state - winner
    energy = [0.5 * dot_array(delta, delta)]

    # Copying one coordinate from a minimiser keeps it a minimiser.
    # Missing bits cost 1/2 each, observed disagreements cost 2 each.
    for i in np.flatnonzero(delta):
        energy.append(float(energy[-1] - 0.5 * delta[i] ** 2))
        state[i] = winner[i]
    return {
        "state": state.astype(int).tolist(),
        "prediction": prediction,
        "energy": energy,
        "ambiguous": scores.count(best) > 1,
    }


def recall_interactive(
    patterns: list[list[int]],
    observed: list[int],
    *,
    confirmed: list[int] | None = None,
) -> InteractiveRecall:
    """Find every nearest prototype consistent with trusted human answers.

    Zero means unknown in both inputs. Confirmations override observations.
    Reuse the original observations and accumulated answers on each call;
    a predicted bit is never itself an observation. If no row fits, retain
    only the confirmed bits. Otherwise abstain where the best rows differ.
    """
    memory, evidence, dot_array = _prepare(patterns, observed)
    if confirmed is None:
        confirmed = [0] * len(observed)
    else:
        _validate_partial(confirmed, "confirmed")
        if len(confirmed) != len(observed):
            raise ValueError("confirmed must have the same length as observed")

    answers = np.asarray(confirmed)
    trusted = answers != 0
    evidence[trusted] = 0
    compatible = np.all(memory[:, trusted] == answers[trusted], axis=1)
    scores = {
        i: dot_array(memory[i], evidence) for i in np.flatnonzero(compatible).tolist()
    }
    if not scores:
        return {
            "candidates": [],
            "state": confirmed.copy(),
            "status": "incompatible",
            "prediction": None,
            "distance": None,
        }

    best = max(scores.values())
    candidates = [i for i, score in scores.items() if score == best]
    rows = memory[candidates]
    consensus = np.where(np.all(rows == rows[0], axis=0), rows[0], 0)
    unique = len(candidates) == 1
    return {
        "candidates": candidates,
        "state": consensus.astype(int).tolist(),
        "status": "resolved" if unique else "ambiguous",
        "prediction": candidates[0] if unique else None,
        "distance": (int(np.count_nonzero(evidence)) - int(best)) // 2,
    }


def recall(patterns: list[list[int]], observation: list[int]) -> Recall:
    """Complete a partial bipolar pattern by asynchronous Hopfield updates.

    Nonzero observations stay fixed. Only unknown coordinates (zeros) are
    updated, in order of decreasing initial field magnitude, then index.
    A zero field selects +1. The trace starts at the partial observation and
    records each state change. Prediction is the first nearest training row
    by Hamming distance to the terminal state.
    """
    from .neurogenesis.energy import EnergyFunction

    memory, state, dot_array = _prepare(patterns, observation)
    weights = memory.T @ memory
    np.fill_diagonal(weights, 0)
    energy_fn = EnergyFunction(lambda_sparse=0)
    energy = [energy_fn.energy(state, weights, np.zeros_like(state))]

    # Resolve the best-supported missing bits before ambiguous ones.
    order = sorted(
        np.flatnonzero(state == 0),
        key=lambda i: -abs(dot_array(weights[i], state)),
    )
    while True:
        changed = False
        for i in order:
            field = dot_array(weights[i], state)
            value = 1 if field >= 0 else -1
            if state[i] == value:
                continue
            # Exact single-coordinate energy delta for symmetric W with W_ii=0.
            # Zero-field ties can only move towards +1, so no plateau cycles.
            energy.append(float(energy[-1] - (value - state[i]) * field))
            state[i] = value
            changed = True
        if not changed:
            break

    distances = np.count_nonzero(memory != state, axis=1)
    return {
        "state": state.astype(int).tolist(),
        "prediction": int(distances.argmin()),
        "energy": energy,
    }

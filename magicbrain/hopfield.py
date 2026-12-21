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


@dataclass(frozen=True, init=False, repr=False)
class PrototypeBank:
    """Validated immutable snapshot of bipolar templates, packed once per bank."""

    __slots__ = ("_packed", "width")
    width: int
    _packed: bytes

    def __init__(self, patterns: list[list[int]]):
        object.__setattr__(self, "width", _validate_patterns(patterns))
        object.__setattr__(self, "_packed", b"".join(map(_pack_positive, patterns)))

    def certify(
        self, observed: list[int], *, error_budget: int = 0, backend: str = "auto"
    ) -> CertifiedRecall:
        """Apply certify_recall to a new observation, retaining no query state."""
        _validate_partial(observed, "observed")
        if len(observed) != self.width:
            raise ValueError("observed length must match the bank width")
        if type(error_budget) is not int or error_budget < 0:
            raise ValueError("error_budget must be a nonnegative integer")
        selected = _vote_backend(backend)
        errors, counts = _vote_counts(
            self._packed, *_pack_observation(observed), selected
        )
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

"""Discrete associative recall with fixed or noisy observations."""

from __future__ import annotations

from typing import Literal, Optional, TypedDict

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
    prediction: Optional[int]
    distance: Optional[int]


def _validate_partial(bits: list[int], name: str) -> None:
    if (
        not isinstance(bits, list)
        or not bits
        or any(type(bit) is not int or bit not in (-1, 0, 1) for bit in bits)
    ):
        raise ValueError(f"{name} must be a nonempty list of -1, 0 or 1")


def _prepare(patterns: list[list[int]], observation: list[int]):
    _validate_partial(observation, "observation")
    if (
        not isinstance(patterns, list)
        or not patterns
        or any(
            not isinstance(row, list)
            or len(row) != len(observation)
            or any(type(bit) is not int or bit not in (-1, 1) for bit in row)
            for row in patterns
        )
    ):
        raise ValueError("patterns must contain bipolar rows of observation length")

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
    confirmed: Optional[list[int]] = None,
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

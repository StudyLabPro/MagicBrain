"""Adaptive measurements for exact class votes over a fixed bank."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Literal, TypedDict

from .hopfield import (
    PackedObservation,
    PrototypeBank,
    _absolute_class,
    _popcount,
    _strict_class,
    _validate_labels,
    _vote_counts,
    _votes,
)


class ClassStep(TypedDict):
    status: Literal["resolved", "query", "abstained"]
    prediction: int | None
    next_index: int | None
    certificate: Literal["absolute", "relative"] | None
    backend: str


class Acquisition(TypedDict):
    status: Literal["resolved", "limit", "abstained"]
    prediction: int | None
    indices: list[int]
    certificate: Literal["absolute", "relative"] | None
    backend: str


def _max_columns(masks: list[int], available: int) -> int:
    """Return all free coordinates with maximum votes, including ties.

    Plane i holds bit i of every column count. XOR adds without carry and
    AND propagates the carry. No carry crosses a coordinate boundary.
    """
    planes: list[int] = []
    for carry in masks:
        for i, plane in enumerate(planes):
            planes[i] = plane ^ carry
            carry &= plane
            if not carry:
                break
        if carry:
            planes.append(carry)
    for plane in reversed(planes):
        available = (available & plane) or available
    return available


@dataclass(frozen=True, init=False, repr=False)
class ActiveClassBank:
    """Ask for one unknown sign or certify a class for all allowed worlds.

    A row with minimal visible errors is only a reference for the bounds.
    The class vote is the mean of 2**(-distance) over each label's rows.
    An unresolved step never returns a guess.
    """

    __slots__ = ("_bank", "_labels", "_words", "_order", "_groups", "_threshold")
    _bank: PrototypeBank
    _labels: tuple[int, ...]
    _words: tuple[int, ...]
    _order: tuple[int, ...]
    _groups: bytes | None
    _threshold: int

    def __init__(self, patterns: list[list[int]], labels: list[int]):
        bank = PrototypeBank(patterns)
        _validate_labels(labels, len(patterns))
        stride = len(bank._packed) // len(patterns)
        rows = tuple(
            int.from_bytes(bank._packed[i : i + stride], "little")
            for i in range(0, len(bank._packed), stride)
        )
        split = []
        for column in zip(*patterns):
            positives = column.count(1)
            split.append(positives * (len(rows) - positives))
        order = sorted(range(bank.width), key=split.__getitem__, reverse=True)
        sizes = Counter(labels)
        # One byte per group for the native shortcut. Arbitrary-sized label
        # values are preserved. Larger vocabularies use exact comparisons.
        ids = {label: i for i, label in enumerate(sizes)}
        groups = bytes(ids[k] for k in labels) if len(ids) <= 256 else None
        object.__setattr__(self, "_groups", groups)
        object.__setattr__(self, "_threshold", (max(sizes.values()) - 1).bit_length())
        object.__setattr__(self, "_bank", bank)
        object.__setattr__(self, "_labels", tuple(labels))
        object.__setattr__(self, "_words", rows)
        object.__setattr__(self, "_order", tuple(order))

    @property
    def width(self) -> int:
        return self._bank.width

    def _relative(
        self,
        errors: list[int],
        pairs: list[tuple[int, int]],
        budget: int,
        best: int,
    ) -> int | None:
        """Scale every class sum by the same completed anchor factor."""
        width = self.width
        bounds: dict[int, tuple[int, int, int]] = {}
        for label, cost, (s, h) in zip(self._labels, errors, pairs):
            # On differences, s visible votes favour the anchor and t the row.
            # cost - best = s - t because all common mismatches cancel.
            t = s + best - cost
            if budget:
                s, t = max(0, s - budget), max(0, t - budget)
            low, high, count = bounds.get(label, (0, 0, 0))
            bounds[label] = (
                low + (1 << (width - h + 2 * t)),
                high + (1 << (width + h - 2 * s)),
                count + 1,
            )
        return _strict_class(bounds)

    def _adaptive_mask(
        self, anchor: int, pairs: list[tuple[int, int]], budget: int, free: int
    ) -> int:
        # The largest upper ratios identify potential challengers. Ignore
        # rivals which cannot be distinguished by a new measurement.
        row, label = self._words[anchor], self._labels[anchor]
        ranked = []
        for i, (s, h) in enumerate(pairs):
            if self._labels[i] == label:
                continue
            diff = (row ^ self._words[i]) & free
            if diff:
                score = h - 2 * (max(0, s - budget) if budget else s)
                ranked.append((-score, i, diff))
        ranked.sort()
        return _max_columns([entry[2] for entry in ranked[:16]], free)

    def step(
        self,
        observed: list[int] | PackedObservation,
        *,
        error_budget: int = 0,
        backend: str = "auto",
        policy: str = "adaptive",
    ) -> ClassStep:
        """Return an immutable-input decision or the next coordinate to read.

        baseline uses the original absolute bounds and static split order.
        fixed adds pair-relative bounds with that same order. adaptive also
        changes how an unresolved observation selects its next coordinate.
        """
        if policy not in ("baseline", "fixed", "adaptive"):
            raise ValueError("policy must be baseline, fixed or adaptive")
        x, mask, selected = self._bank._query(observed, error_budget, backend)
        errors, pairs = _vote_counts(self._bank._packed, x, mask, selected)
        free = ((1 << self.width) - 1) ^ int.from_bytes(mask, "little")
        prediction = None
        anchor = 0
        certificate = None
        plan = None
        if policy != "baseline":
            best = min(errors)
            anchor = errors.index(best)
            if (
                free
                and not error_budget
                and selected != "python"
                and self._groups is not None
            ):
                plan = _votes.plan(
                    errors,
                    pairs,
                    self._groups,
                    anchor,
                    self._threshold,
                    policy == "adaptive",
                )
            if plan is None:
                prediction = self._relative(errors, pairs, error_budget, best)
                if prediction is not None:
                    certificate = "relative"
        if plan is None and prediction is None:
            prediction = _absolute_class(
                errors, self._labels, self.width, _popcount(free), error_budget
            )
            if prediction is not None:
                certificate = "absolute"
        index = None
        if prediction is not None:
            status = "resolved"
        elif not free:
            status = "abstained"
        else:
            if policy == "adaptive":
                if plan is None:
                    free = self._adaptive_mask(anchor, pairs, error_budget, free)
                else:
                    row = self._words[anchor]
                    free = _max_columns([row ^ self._words[i] for i in plan], free)
            index = next(i for i in self._order if free & (1 << i))
            status = "query"
        return {
            "status": status,
            "prediction": prediction,
            "next_index": index,
            "certificate": certificate,
            "backend": selected,
        }

    def acquire(
        self,
        read: Callable[[int], int],
        *,
        limit: int | None = None,
        error_budget: int = 0,
        backend: str = "auto",
        policy: str = "adaptive",
    ) -> Acquisition:
        """Call read(index) only as needed. A missing or invalid sign is an error."""
        if limit is None:
            limit = self.width
        if type(limit) is not int or not 0 <= limit <= self.width:
            raise ValueError("limit must be an integer between zero and the width")
        if not callable(read):
            raise ValueError("read must be callable")
        state = PackedObservation([0] * self.width)
        indices: list[int] = []
        while True:
            result = self.step(
                state, error_budget=error_budget, backend=backend, policy=policy
            )
            index = result["next_index"]
            if index is None or len(indices) == limit:
                return {
                    "status": "limit" if index is not None else result["status"],
                    "prediction": result["prediction"],
                    "indices": indices,
                    "certificate": result["certificate"],
                    "backend": result["backend"],
                }
            sign = read(index)
            if type(sign) is not int or sign not in (-1, 1):
                raise ValueError("each reading must be an integer -1 or 1")
            state = state.updated(index, sign)
            indices.append(index)

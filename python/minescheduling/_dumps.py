"""Waste dump placement after a fixed pit schedule (landform progression and haulage)."""

from __future__ import annotations

from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._stochastic import _floats
from minescheduling._transition import _ints
from minescheduling.errors import InvalidInput

_OBJECTIVES = ("work", "balance", "weighted", "productivity")


class DumpScheduleResult:
    """Placement of a fixed pit schedule in dump blocks, period by period.

    :func:`schedule_waste_dumps` returns it. S sources, J dump blocks, T periods. Haulage work
    is distance (or truck hours per unit volume) times volume.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._DumpSchedule) -> None:
        if not isinstance(inner, _ext._DumpSchedule):
            raise InvalidInput("DumpScheduleResult wraps a schedule from schedule_waste_dumps")
        self._inner = inner

    @property
    def num_sources(self) -> int:
        return self._inner.num_sources

    @property
    def num_dumps(self) -> int:
        return self._inner.num_dumps

    @property
    def num_periods(self) -> int:
        return self._inner.num_periods

    @property
    def objective(self) -> str:
        """``"work"``, ``"balance"``, ``"weighted"``, or ``"productivity"``."""
        return self._inner.objective

    @property
    def objective_value(self) -> float:
        """Value of the objective; productivity is maximized, the others minimized."""
        return self._inner.objective_value

    @property
    def bound(self) -> float:
        """Proven branch-and-bound bound on the objective, in the same sense."""
        return self._inner.bound

    @property
    def status(self) -> str:
        """``"optimal"`` or ``"node_limit"``."""
        return self._inner.status

    @property
    def nodes(self) -> int:
        return self._inner.nodes

    @property
    def flow(self) -> np.ndarray:
        """Volume each source sends to each dump block in each period, shape (S, J, T)."""
        return self._inner.flow.reshape(self.num_sources, self.num_dumps, self.num_periods)

    @property
    def rehandle(self) -> np.ndarray:
        """Volume rehandled from stockpile block ``k`` to block ``j`` in period ``t``, shape
        (J, J, T); zeros without stockpiles."""
        j, t = self.num_dumps, self.num_periods
        r = self._inner.rehandle
        return r.reshape(j, j, t) if r.size else np.zeros((j, j, t))

    @property
    def placed(self) -> np.ndarray:
        """Volume entering each block in each period, from the pit and from rehandling, shape (J, T)."""
        return self._inner.placed.reshape(self.num_dumps, self.num_periods)

    @property
    def rehandled(self) -> np.ndarray:
        """Volume rehandled out of each block in each period, shape (J, T)."""
        return self._inner.rehandled.reshape(self.num_dumps, self.num_periods)

    @property
    def content(self) -> np.ndarray:
        """Volume in each block at the end of each period, shape (J, T)."""
        return self._inner.content.reshape(self.num_dumps, self.num_periods)

    @property
    def open_period(self) -> np.ndarray:
        """First period in which every lower lift of each block was full at the end of the period
        before, shape (J,): 0 for a block with no lower lift, -1 when its lower lifts never fill."""
        return self._inner.open_period

    @property
    def work(self) -> np.ndarray:
        """Haulage work ``W[t]`` of each period, shape (T,)."""
        return self._inner.work

    @property
    def total_work(self) -> float:
        return self._inner.total_work

    @property
    def total_deviation(self) -> float:
        """``sum_t |W[t] - W[t - 1]|``, the change of truck demand between periods."""
        return self._inner.total_deviation

    @property
    def productivity(self) -> float:
        """``sum flow / distance`` over pairs with a positive distance (volume per unit distance)."""
        return self._inner.productivity

    def verify(self) -> float:
        """Recheck the placement against its inputs.

        Flows are non-negative and only on admissible pairs, every source sends its volume, no
        block exceeds its capacity, stockpiles stay within capacity and end empty, ``full_by``
        blocks fill in time, no block takes material before its lower lifts are full, and the
        stored open periods and haulage work match the flows.

        Returns
        -------
        float
            Largest violation relative to the largest volume or capacity.

        Raises
        ------
        SolverError
            A violation above 1e-6.
        """
        return self._inner.verify()

    def table(self) -> Table:
        """One row per period: ``period``, ``placed_volume`` (from the pit),
        ``rehandled_volume``, ``haulage_work``, and ``work_change`` (``W[t] - W[t - 1]``,
        0 in the first period)."""
        work = self.work
        return Table(
            {
                "period": np.arange(self.num_periods, dtype=np.int64),
                "placed_volume": self.flow.sum(axis=(0, 1)),
                "rehandled_volume": self.rehandled.sum(axis=0),
                "haulage_work": work,
                "work_change": np.diff(work, prepend=work[:1]),
            }
        )

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> DumpScheduleResult:
        return DumpScheduleResult(_ext._DumpSchedule.from_json(data))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DumpScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"DumpScheduleResult({self.num_sources} sources, {self.num_dumps} blocks, "
            f"{self.num_periods} periods, {self.objective}={self.objective_value:.6g}, {self.status})"
        )


def schedule_waste_dumps(
    volume: Any,
    capacity: Any,
    distance: Any,
    *,
    lifts: Any = None,
    full_by: Any = None,
    stockpile: Any = None,
    rehandle_distance: Any = None,
    objective: str = "work",
    balance_weight: float = 1.0,
    node_limit: int = 1_000_000,
    max_memory_bytes: int | None = None,
    seed: int = 0,
) -> DumpScheduleResult:
    """Place the material of a fixed pit schedule in dump blocks, period by period.

    The landform progression MIP of Li, Topal and Ramazan (AASMP ch. 39). Continuous flows send
    each source's volume to dump blocks, every source empties in its period, no dump block takes
    more than its capacity, and one binary per upper lift and period keeps an upper lift closed
    until its lower lifts are full at the end of the period before. Stockpile blocks hold
    material, such as growth medium, for rehandling to dump blocks and end the horizon empty.

    Parameters
    ----------
    volume
        Volume each source sends out in each period, shape (S, T). A source is a material and
        location aggregate of the pit schedule.
    capacity
        Capacity of each dump block, shape (J,). Lift volumes of ``mineplanning.design_dump``
        fit here.
    distance
        Haul distance or truck hours per unit volume from each source to each block in each
        period, shape (S, J, T). NaN or inf marks a pair that takes nothing in that period, such
        as a block inside a restriction zone.
    lifts
        ``(lower, upper)`` block pairs, shape (A, 2): ``upper`` takes nothing in period ``t``
        until ``lower`` is full at the end of period ``t - 1``. The pairs must not form a cycle.
    full_by
        Period by whose end each block holds its capacity, shape (J,); -1 for none. Staged
        construction deadlines, such as a tailings wall, go here.
    stockpile
        Boolean mask of stockpile blocks, shape (J,). A stockpile's capacity bounds its
        inventory, and it ends the last period empty.
    rehandle_distance
        Distance from stockpile block ``k`` to dump block ``j`` in period ``t``, shape (J, J, T),
        NaN or inf where no rehandling happens. Required when a block is a stockpile.
    objective
        ``"work"`` minimizes total haulage work. ``"balance"`` minimizes the sum of
        ``|W[t] - W[t - 1]|``, the change of truck demand between periods. ``"weighted"``
        minimizes total work plus ``balance_weight`` times that sum. ``"productivity"``
        maximizes ``sum flow / distance``, the OP model of the source; it needs positive
        distances.
    balance_weight
        Weight of the change of work under ``"weighted"``.
    node_limit
        Branch-and-bound node limit.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the branch-and-bound tie-breaking. The result does not depend on the thread
        count.

    Returns
    -------
    DumpScheduleResult
        Flows, block content, open periods, haulage work per period, and the solver report.

    Raises
    ------
    InvalidInput
        Bad shapes or values, a lift cycle, a lift or ``full_by`` on a stockpile, a source with
        volume and no admissible block, or a model above the memory budget.
    InfeasibleSchedule
        No placement meets the capacities, lifts, deadlines, and stockpile rows.
    SolverError
        The node limit stopped the search before any placement was found.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> res = ms.schedule_waste_dumps(
    ...     [[5.0, 5.0]], [5.0, 10.0], np.array([[[1.0, 1.0], [2.0, 2.0]]]), lifts=[[0, 1]])
    >>> res.open_period.tolist(), res.work.tolist()
    ([0, 1], [5.0, 10.0])
    """
    if objective not in _OBJECTIVES:
        raise InvalidInput(f"objective must be one of {_OBJECTIVES}; got {objective!r}")
    vol = _floats(volume, "volume")
    if vol.ndim != 2:
        raise InvalidInput(f"volume must have shape (S, T); got {vol.shape}")
    s, t = vol.shape
    cap = _floats(capacity, "capacity")
    if cap.ndim != 1:
        raise InvalidInput(f"capacity must have shape (J,); got {cap.shape}")
    j = cap.shape[0]
    dist = _floats(distance, "distance")
    if dist.shape != (s, j, t):
        raise InvalidInput(f"distance has shape {dist.shape}; expected {(s, j, t)}")
    arcs = _ints(np.zeros((0, 2), dtype=np.int64) if lifts is None else lifts, "lifts", 2)
    deadline = _ints(np.full(j, -1) if full_by is None else full_by, "full_by", 1)
    if deadline.shape != (j,):
        raise InvalidInput(f"full_by has shape {deadline.shape}; expected ({j},)")
    pile = np.zeros(j, dtype=bool) if stockpile is None else np.asarray(stockpile)
    if pile.dtype.kind != "b" or pile.shape != (j,):
        raise InvalidInput(
            f"stockpile must be a boolean array of shape ({j},); got {pile.shape} {pile.dtype}"
        )
    rehandle = None
    if rehandle_distance is not None:
        rehandle = _floats(rehandle_distance, "rehandle_distance")
        if rehandle.shape != (j, j, t):
            raise InvalidInput(f"rehandle_distance has shape {rehandle.shape}; expected {(j, j, t)}")
    inner = _ext._schedule_waste_dumps(
        vol,
        cap,
        dist,
        arcs,
        deadline,
        np.ascontiguousarray(pile),
        rehandle,
        objective,
        float(balance_weight),
        int(node_limit),
        None if max_memory_bytes is None else int(max_memory_bytes),
        int(seed),
    )
    return DumpScheduleResult(inner)

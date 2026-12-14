"""Open-pit to underground transition depth over nested shells."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._report import _weighted_quantile
from minescheduling._stochastic import StochasticScheduleResult, _floats
from minescheduling.errors import InvalidInput

_SETS = ("total", "pit", "pillar", "stope", "other")


class TransitionStudyResult:
    """Value of every candidate transition depth, its distribution, and the bookkeeping behind it.

    :func:`optimize_transition_depth` returns it. Candidate ``z`` is nested shell ``z``.
    The object is protocol kind ``table`` with one row per candidate (see :meth:`table`).
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._TransitionStudy) -> None:
        if not isinstance(inner, _ext._TransitionStudy):
            raise InvalidInput("TransitionStudyResult wraps a study from optimize_transition_depth")
        self._inner = inner

    @property
    def num_candidates(self) -> int:
        return self._inner.num_candidates

    @property
    def num_scenarios(self) -> int:
        return self._inner.num_scenarios

    @property
    def num_stopes(self) -> int:
        return self._inner.num_stopes

    @property
    def attribute_names(self) -> list[str]:
        """Realization attributes, the Q axis of the metal arrays of :attr:`balance`."""
        return self._inner.attribute_names

    @property
    def scenario_probabilities(self) -> np.ndarray:
        return self._inner.probabilities

    @property
    def transition_periods(self) -> np.ndarray:
        """First underground period of each candidate, shape (W,)."""
        return self._inner.transition_period

    @property
    def transition_capital(self) -> np.ndarray:
        return self._inner.transition_capital

    @property
    def op_value(self) -> np.ndarray:
        """Objective of each candidate's open-pit schedule, shape (W,)."""
        return self._inner.op_value

    @property
    def ug_value(self) -> np.ndarray:
        """Objective of each candidate's underground schedule, 0 without a stope, shape (W,)."""
        return self._inner.ug_value

    @property
    def expected_npv(self) -> np.ndarray:
        """``op_value + ug_value - transition_capital``, shape (W,)."""
        return self._inner.expected_npv

    @property
    def npv_by_scenario(self) -> np.ndarray:
        """Discounted cash flow net of the deviation penalties of both schedules, less the
        capital, per candidate and realization, shape (W, S). Its probability-weighted mean is
        :attr:`expected_npv`."""
        return self._inner.npv_by_scenario.reshape(self.num_candidates, self.num_scenarios)

    @property
    def best_candidate(self) -> int:
        """Candidate of highest expected NPV; the shallowest on a tie."""
        return self._inner.best

    @property
    def stope_status(self) -> np.ndarray:
        """Status of every stope for every candidate, int8 of shape (W, V): -1 not in the
        candidate's layout, 0 scheduled, 1 removed because a block is in the pit or the crown
        pillar, 2 removed because it needs a removed stope."""
        return self._inner.stope_status.reshape(self.num_candidates, self.num_stopes)

    @property
    def balance(self) -> dict[str, np.ndarray]:
        """Tonnes and metal of the block sets of each candidate and of what its schedules mine.

        Keys ``<set>_tonnes`` of shape (W, S) and ``<set>_metal`` of shape (W, Q, S)
        (tonnes times each attribute) for the sets ``total`` (every block), ``pit``,
        ``pillar``, ``stope`` (the blocks of the scheduled stopes), and ``other``; and
        ``op_mined_tonnes``, ``ug_mined_tonnes``, ``op_mined_metal``, ``ug_mined_metal``.
        """
        w, s, q = self.num_candidates, self.num_scenarios, len(self.attribute_names)
        out = {}
        for name, flat in self._inner.balance().items():
            out[name] = flat.reshape(w, q, s) if name.endswith("_metal") else flat.reshape(w, s)
        return out

    def _z(self, candidate: int) -> int:
        z = int(candidate)
        if not 0 <= z < self.num_candidates:
            raise InvalidInput(f"candidate {candidate} is outside [0, {self.num_candidates})")
        return z

    def op_units(self, candidate: int) -> np.ndarray:
        """Block index of each unit of the candidate's open-pit schedule."""
        return self._inner.op_units(self._z(candidate))

    def ug_units(self, candidate: int) -> np.ndarray:
        """Stope index of each unit of the candidate's underground schedule."""
        return self._inner.ug_units(self._z(candidate))

    def op_schedule(self, candidate: int) -> StochasticScheduleResult:
        """The open-pit schedule: the units are :meth:`op_units`, the horizon the periods before
        the transition period, and every unit is mined."""
        return StochasticScheduleResult(self._inner.op_schedule(self._z(candidate)))

    def ug_schedule(self, candidate: int) -> StochasticScheduleResult | None:
        """The underground schedule over the whole horizon, None when no stope is scheduled.
        The units are :meth:`ug_units`; none is mined before the transition period."""
        inner = self._inner.ug_schedule(self._z(candidate))
        return None if inner is None else StochasticScheduleResult(inner)

    def verify(self) -> float:
        """Recheck the study; returns the largest relative residual.

        Per candidate and realization, the pit, crown pillar, stope, and other sets must add up to
        every block in tonnes and in each attribute's metal; the open-pit schedule must mine the
        whole pit (tonnes and metal) before the transition period; the underground schedule must
        mine no more than its stopes hold and nothing before the transition period; every schedule
        must pass :meth:`StochasticScheduleResult.verify`; the expected NPV must equal both the
        sum of its parts and the weighted mean of :attr:`npv_by_scenario`; and
        :attr:`best_candidate` must be the highest.

        Raises
        ------
        SolverError
            When a check fails.
        """
        return self._inner.verify()

    def table(self) -> Table:
        """One row per candidate: ``candidate``, ``transition_period``, ``transition_capital``,
        ``op_value``, ``ug_value``, ``expected_npv``, the minimum, P10, P50, P90, and maximum of
        the NPV over the realizations, the expected ``pit_tonnes``, ``pillar_tonnes``, and
        ``stope_tonnes``, and the number of ``scheduled_stopes``."""
        p = self.scenario_probabilities
        npv = self.npv_by_scenario
        bal = self.balance
        cols: dict[str, Any] = {
            "candidate": np.arange(self.num_candidates, dtype=np.int32),
            "transition_period": self.transition_periods.astype(np.int32),
            "transition_capital": self.transition_capital,
            "op_value": self.op_value,
            "ug_value": self.ug_value,
            "expected_npv": self.expected_npv,
            "npv_min": npv.min(axis=1),
        }
        for q in (10, 50, 90):
            cols[f"npv_p{q}"] = np.array([_weighted_quantile(row, p, q / 100) for row in npv])
        cols["npv_max"] = npv.max(axis=1)
        for name in ("pit", "pillar", "stope"):
            cols[f"{name}_tonnes"] = bal[f"{name}_tonnes"] @ p
        cols["scheduled_stopes"] = (self.stope_status == 0).sum(axis=1).astype(np.int32)
        return Table(cols, units={f"{name}_tonnes": "t" for name in ("pit", "pillar", "stope")})

    def __minetypes__(self) -> dict[str, Any]:
        return self.table().__minetypes__()

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.table().__arrow_c_stream__(requested_schema)

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_pyarrow(self) -> Any:
        return self.table().to_pyarrow()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> TransitionStudyResult:
        return TransitionStudyResult(_ext._TransitionStudy.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (TransitionStudyResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, TransitionStudyResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"TransitionStudyResult(candidates={self.num_candidates}, best={self.best_candidate}, "
            f"expected_npv={self.expected_npv[self.best_candidate]:.6g})"
        )


def _ints(values: Any, what: str, ndim: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.size == 0:
        arr = arr.reshape((0, 2) if ndim == 2 else (0,)).astype(np.int64)
    if arr.ndim != ndim or arr.dtype.kind not in "iu" or (ndim == 2 and arr.shape[1] != 2):
        shape = "(E, 2)" if ndim == 2 else "1D"
        raise InvalidInput(f"{what} must be an integer array of shape {shape}; got {arr.shape} {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _mask(values: Any, what: str, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "iu" and arr.size and not np.isin(arr, (0, 1)).all():
        raise InvalidInput(f"{what} must be boolean (or 0/1 integers)")
    if arr.dtype.kind not in "biu" or arr.shape != shape:
        raise InvalidInput(f"{what} must be a boolean array of shape {shape}; got {arr.shape} {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=bool)


def optimize_transition_depth(
    tonnes: Any,
    realizations: Mapping[str, Any],
    precedence_arcs: Any,
    shells: Any,
    crown_pillars: Any,
    transition_capital: Any,
    transition_periods: Any,
    stope_of_block: Any,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    op_target_rows: Sequence[_ext.TargetDeviationRow],
    ug_target_rows: Sequence[_ext.TargetDeviationRow],
    *,
    block_cost: Any = None,
    stope_cost: Any = None,
    stope_precedence_arcs: Any = None,
    stope_arc_lag_periods: Any = None,
    stope_layouts: Any = None,
    scenario_probabilities: Any = None,
    chunk_blocks: int = 8192,
    bz_rel_tol: float = 1e-6,
    bz_max_iters: int = 200,
    exact_threshold_unit_periods: int = 2000,
    node_limit: int = 20000,
    perturbations: int = 8,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> TransitionStudyResult:
    """Compare candidate open-pit to underground transition depths over nested shells.

    Every nested shell ``z`` is a candidate transition pit (MacNeil and Dimitrakopoulos,
    AASMP ch. 37; the scenario loop of AASMP ch. 19). For each candidate the study

    1. schedules the blocks of shell ``z`` with :func:`schedule_stochastic` over the periods
       before the transition period ``u_z``, every block mined (the pit is the candidate);
    2. removes from the candidate's stope layout every stope with a block in the pit or in the
       crown pillar of ``z``, then every stope that needs a removed stope;
    3. schedules the remaining stopes over the whole horizon, none before ``u_z``; and
    4. values the candidate at ``E[NPV_OP] + E[NPV_UG] - C_z``,

    where each expectation is the objective of its schedule (discounted cash flow net of the
    risk-discounted deviation penalties) and ``C_z`` the transition capital. The best candidate
    has the highest value. Production is sequential: the open pit ends before the underground
    starts, as in the source.

    A stope is a group of blocks: its tonnes are the sum of its blocks' tonnes and its grades the
    tonnage-weighted mean of theirs, per realization.

    Parameters
    ----------
    tonnes
        Block tonnes, shape (N,) or (N, S).
    realizations
        Grade realizations keyed by attribute name, each of shape (N, S).
    precedence_arcs
        Slope precedence between blocks, integer array of shape (E, 2): row ``(i, j)`` means block
        ``i`` needs block ``j`` mined in the same or an earlier period. Every shell must be closed
        under it.
    shells
        Smallest nested shell that holds each block, integer array of shape (N,) with -1 for
        none, or an object with that array as ``shell_of_block`` (such as the nested shells of
        ``mineplanning``). The W candidates are the shells 0 to W - 1, and the pit of candidate
        ``z`` is every block with shell ``0..z``.
    crown_pillars
        Crown pillar blocks of each candidate, boolean array of shape (W, N); none may lie in the
        candidate's pit.
    transition_capital
        Capital of the transition at each candidate depth, shape (W,), subtracted as given (pass
        its present value).
    transition_periods
        First underground period of each candidate, shape (W,), with ``1 <= u < T``.
    stope_of_block
        Stope of each block, integer array of shape (N,) with -1 for none. Stopes are numbered
        0 to V - 1 and each has at least one block.
    horizon
        Periods and discount rates of the whole study.
    destinations
        Destination rules of both schedules.
    op_target_rows, ug_target_rows
        Soft periodic targets over the whole horizon, with bounds (smooth rows are rejected).
        The open-pit rows apply in the periods before each candidate's transition period and the
        underground rows from it on.
    block_cost, stope_cost
        Undiscounted cost of mining each block (extraction and haulage), shape (N,), and each
        stope (development, drilling, extraction, and fill), shape (V,), charged in the mining
        period whatever the destination.
    stope_precedence_arcs
        Stope sequence, integer array of shape (E, 2): row ``(i, j)`` means stope ``i`` needs
        stope ``j``, as a primary and secondary sequence declares it.
    stope_arc_lag_periods
        Non-negative integer lags of shape (E,), one per stope arc. With them every stope arc is
        finish-to-start: stope ``i`` waits ``1 + lag`` periods after stope ``j``.
    stope_layouts
        Stopes designed for each candidate, boolean array of shape (W, V). None designs every
        stope for every candidate.
    scenario_probabilities
        Probabilities of the S realizations; None gives ``1 / S`` each.
    chunk_blocks, bz_rel_tol, bz_max_iters, exact_threshold_unit_periods, node_limit, perturbations
        Settings of every schedule, as in :func:`schedule_stochastic`.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of every schedule. The same seed gives bit-identical studies for any thread count.

    Returns
    -------
    TransitionStudyResult
        The value of every candidate, its distribution over the realizations, the stope status,
        the block set balance, and the schedules.

    Raises
    ------
    InvalidInput
        Bad arrays, a crown pillar block inside its pit, a shell not closed under precedence, a
        transition period outside [1, T), a stope with no block, a smooth target row, or the
        errors of :func:`schedule_stochastic`.
    MissingColumn
        A destination or target row reads an attribute that is not among the realizations.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> h = ms.Horizon([1.0, 1.0, 1.0], discount_rate=0.1)
    >>> mill = ms.DestinationRule("mill", "mill", metal_attribute="au", recovery=0.9, net_price=50.0,
    ...                           processing_cost_per_t=10.0)
    >>> waste = ms.DestinationRule("waste", "waste")
    >>> au = np.array([[1.0, 1.2], [0.1, 0.1], [0.8, 0.6], [1.5, 1.4]])
    >>> study = ms.optimize_transition_depth(
    ...     np.ones(4), {"au": au}, [[1, 0]], [0, 1, -1, -1],
    ...     [[False, True, False, False], [False, False, True, False]], [20.0, 5.0], [1, 2],
    ...     [-1, -1, 0, 1], h, [mill, waste], [], [], stope_cost=[1.0, 1.0])
    >>> study.stope_status.tolist(), study.best_candidate
    ([[0, 0], [1, 0]], 0)
    """
    t = _floats(tonnes, "tonnes")
    if t.ndim not in (1, 2) or t.shape[0] == 0:
        raise InvalidInput(f"tonnes must have shape (N,) or (N, S); got {t.shape}")
    n = t.shape[0]
    if not realizations:
        raise InvalidInput("pass at least one grade realization array")
    reals = {}
    for name, values in realizations.items():
        arr = _floats(values, f"realizations {name!r}")
        if arr.ndim != 2 or arr.shape[0] != n:
            raise InvalidInput(f"realizations {name!r} has shape {arr.shape}; expected ({n}, S)")
        reals[str(name)] = arr
    s = next(iter(reals.values())).shape[1]
    if any(a.shape[1] != s for a in reals.values()) or s == 0 or (t.ndim == 2 and t.shape[1] != s):
        raise InvalidInput("every realization array (and 2D tonnes) needs the same S >= 1 columns")
    shell = _ints(getattr(shells, "shell_of_block", shells), "shells", 1)
    if shell.shape != (n,):
        raise InvalidInput(f"shells has shape {shell.shape}; there are {n} blocks")
    w = int(shell.max()) + 1 if shell.size else 0
    if w < 1:
        raise InvalidInput("no block lies in a candidate shell")
    stope = _ints(stope_of_block, "stope_of_block", 1)
    if stope.shape != (n,):
        raise InvalidInput(f"stope_of_block has shape {stope.shape}; there are {n} blocks")
    v = int(stope.max()) + 1 if stope.size and stope.max() >= 0 else 0
    pillars = _mask(crown_pillars, "crown_pillars", (w, n))
    layouts = None if stope_layouts is None else _mask(stope_layouts, "stope_layouts", (w, v))
    periods = _ints(transition_periods, "transition_periods", 1)
    if periods.size and periods.min() < 0:
        raise InvalidInput("transition_periods must be >= 1")
    stope_arcs = _ints(
        np.zeros((0, 2), dtype=np.int64) if stope_precedence_arcs is None else stope_precedence_arcs,
        "stope_precedence_arcs",
        2,
    )
    lags = None
    if stope_arc_lag_periods is not None:
        lag_arr = _ints(stope_arc_lag_periods, "stope_arc_lag_periods", 1)
        if lag_arr.size and lag_arr.min() < 0:
            raise InvalidInput("stope_arc_lag_periods must be >= 0")
        lags = [int(x) for x in lag_arr]

    def costs(values: Any, what: str, size: int) -> np.ndarray | None:
        if values is None:
            return None
        arr = _floats(values, what)
        if arr.shape != (size,):
            raise InvalidInput(f"{what} has shape {arr.shape}; expected ({size},)")
        return arr

    probs = None
    if scenario_probabilities is not None:
        probs = [float(x) for x in _floats(scenario_probabilities, "scenario_probabilities").reshape(-1)]
    inner = _ext._optimize_transition_depth(
        s,
        t,
        reals,
        probs,
        shell,
        pillars,
        [float(c) for c in _floats(transition_capital, "transition_capital").reshape(-1)],
        [int(u) for u in periods],
        _ints(precedence_arcs, "precedence_arcs", 2),
        costs(block_cost, "block_cost", n),
        stope,
        stope_arcs,
        lags,
        costs(stope_cost, "stope_cost", v),
        layouts,
        horizon,
        list(destinations),
        list(op_target_rows),
        list(ug_target_rows),
        int(chunk_blocks),
        float(bz_rel_tol),
        int(bz_max_iters),
        int(exact_threshold_unit_periods),
        int(node_limit),
        int(perturbations),
        None if max_memory_bytes is None else int(max_memory_bytes),
        int(seed),
    )
    return TransitionStudyResult(inner)

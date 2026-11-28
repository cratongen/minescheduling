"""Open-pit direct block scheduling, schedule-driven phases, and phase-bench scheduling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import OpenPitScheduleResult
from minescheduling._protocol import (
    arcs_array,
    centroids,
    floats,
    lattice,
    needed_attributes,
    read_blocks,
    read_model,
)
from minescheduling.errors import InvalidInput


def _check_inputs(horizon: Any, destinations: Sequence[Any], capacities: Sequence[Any]) -> None:
    if not isinstance(horizon, _ext.Horizon):
        raise InvalidInput(f"horizon must be a Horizon; got {type(horizon).__name__}")
    for d in destinations:
        if not isinstance(d, _ext.DestinationRule):
            raise InvalidInput(f"destinations must hold DestinationRule objects; got {type(d).__name__}")
    for c in capacities:
        if not isinstance(c, _ext.CapacityLimit):
            raise InvalidInput(f"capacities must hold CapacityLimit objects; got {type(c).__name__}")


def _optional_count(value: int | None, what: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise InvalidInput(f"{what} must be a non-negative integer or None; got {value!r}")
    return int(value)


def schedule_openpit_dbs(
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    capacities: Sequence[_ext.CapacityLimit],
    *,
    block_model: Any = None,
    density_column: str = "density",
    coords: Any = None,
    tonnes: Any = None,
    attributes: Mapping[str, Any] | Any = None,
    sinking_rate_benches_per_period: int | None = None,
    bz_rel_tol: float = 1e-6,
    bz_max_iters: int = 200,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    window_periods: int = 2,
    max_window_free_vars: int = 2000,
    exact_threshold_block_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> OpenPitScheduleResult:
    """Schedule every block of an open pit into periods to maximize discounted value.

    The LP relaxation of the cumulative ("by") formulation is solved by Bienstock-Zuckerberg
    decomposition with maximum-closure pricing, which gives a certified upper bound. The
    fractional schedule is rounded by TopoSort thresholds, upper capacities are repaired by
    pushing successor cones later, and the integer schedule is improved by single-block moves
    and sliding window MIPs. When ``N * T <= exact_threshold_block_periods`` the full binary
    problem is solved by branch and bound from the rounded start instead.

    Parameters
    ----------
    precedence_arcs
        Integer array of shape (E, 2). Row ``(i, j)`` means block ``i`` needs block ``j``
        mined in the same or an earlier period.
    horizon
        Period lengths and discounting.
    destinations
        Destination rules. Each block goes to the destination of highest value; ties go to
        waste first.
    capacities
        Per-period upper and optional lower limits.
    block_model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or
        ``grid``, or a mapping with ``origin``, ``size``, ``count``, optional
        ``index``, and ``columns``. The origin is the minimum corner of cell (0, 0, 0),
        x runs fastest, and 3D columns are shaped (nz, ny, nx). Lengths are metres.
    density_column
        Density column of ``block_model`` in t/m3. NaN or zero density marks air.
    coords, tonnes
        Block centroids, shape (N, 3), and tonnes, shape (N,), when no block model is given.
        ``tonnes`` may also override the density of a block model.
    attributes
        Grade columns keyed by name, or a protocol object of kind ``table``. With a block
        model, attributes the destinations or capacities name are read from its columns.
    sinking_rate_benches_per_period
        At most this many new benches per period, counted from the top bench.
    bz_rel_tol, bz_max_iters
        Stopping rule of the decomposition.
    alpha_points
        TopoSort thresholds in (0, 1).
    window_periods, max_window_free_vars
        Size of the window MIPs of the local search.
    exact_threshold_block_periods
        Solve the full binary problem when ``N * T`` is at most this.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps. The same seed gives bit-identical schedules.

    Returns
    -------
    OpenPitScheduleResult
        Periods, destinations, LP fractions, NPV, and the LP upper bound.

    Raises
    ------
    InvalidInput
        Bad arrays, cyclic precedence (the message names the cycle's blocks), or a memory
        need above the budget.
    MissingColumn
        A destination or capacity names an attribute that is not given.
    InfeasibleSchedule
        No schedule meets the hard capacity limits.

    Examples
    --------
    >>> import minescheduling as ms
    >>> model = ms.datasets.synthetic_section(8, 4, seed=1)
    >>> arcs = ms.datasets.cone_arcs(model["count"])
    >>> horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[8000.0] * 3)]
    >>> res = ms.schedule_openpit_dbs(arcs, horizon, dests, caps, block_model=model)
    >>> res.npv <= res.lp_upper_bound + 1e-6
    True
    """
    _check_inputs(horizon, destinations, capacities)
    blocks = read_blocks(
        block_model=block_model,
        density_column=density_column,
        coords=coords,
        tonnes=tonnes,
        attributes=attributes,
        needed=needed_attributes(destinations, capacities),
    )
    arcs = arcs_array(precedence_arcs, len(blocks.tonnes))
    inner = _ext._schedule_openpit_dbs(
        blocks.coords,
        blocks.tonnes,
        blocks.attributes,
        arcs,
        horizon,
        list(destinations),
        list(capacities),
        _optional_count(sinking_rate_benches_per_period, "sinking_rate_benches_per_period"),
        float(bz_rel_tol),
        int(bz_max_iters),
        [float(a) for a in alpha_points],
        int(window_periods),
        int(max_window_free_vars),
        int(exact_threshold_block_periods),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
    )
    return OpenPitScheduleResult(inner)


def generate_schedule_phases(
    dbs_result: OpenPitScheduleResult,
    precedence_arcs: Any,
    *,
    block_model: Any = None,
    tonnes: Any = None,
    grid_dims: tuple[int, int, int] | None = None,
    block_size: tuple[float, float, float] | None = None,
    min_mining_width_m: float,
    min_pushback_width_m: float,
    num_phases: int | None = None,
    phase_tonnes_bounds: tuple[float, float] = (0.5, 2.0),
    split_components: bool = False,
    bench_lag: int = 2,
) -> _ext.PhaseDesignResult:
    """Cluster a schedule's expected extraction times into nested pushback phases.

    Expected extraction times are quantized to 0.01 periods, blocks above ``T + 0.5`` are
    left out, and an exact dynamic program splits the sorted values into ``num_phases``
    contiguous groups of least tonnage-weighted variance within the tonnage bounds. Each
    phase is then opened bench by bench with a disc of the pushback width (its new ring) and
    of the mining width (the whole pit so far), shrunk to its largest precedence-closed
    subset, and the removed blocks move to the next phase.

    The connected components of each phase increment in the undirected precedence graph
    are always reported; with ``split_components`` each becomes its own sub-phase, ordered
    by tonnage-weighted mean expected extraction time. No arc joins two components of one
    increment, so every cumulative sub-phase stays precedence-closed.

    ``v_sd_undesigned`` is the NPV of :func:`schedule_phase_benches` run on the clustered
    phases before the width rule, with the schedule's own horizon, destinations,
    capacities, sinking rate, memory budget, and seed. ``v_sd_undesigned_k_pm1`` repeats it
    with one phase fewer and one more. Each such schedule is a feasible block schedule, so
    it never exceeds ``v_lp``.

    Parameters
    ----------
    dbs_result
        A result of :func:`schedule_openpit_dbs`.
    precedence_arcs
        The arcs the schedule was built with, shape (E, 2).
    block_model
        The block model of the schedule, which gives the parent grid. Without it the grid
        comes from ``grid_dims`` and ``block_size`` (blocks in x-fastest grid order),
        or else from the centroids, which must lie on a regular lattice.
    tonnes
        Clustering weights. None uses the schedule's tonnes.
    grid_dims, block_size
        Parent grid ``(nx, ny, nz)`` and block size in metres.
    min_mining_width_m, min_pushback_width_m
        Disc diameters of the width rule; the pushback width must be at least the mining width.
    num_phases
        Number of phases. None uses the most phases, up to ``min(T, distinct values)``,
        whose tonnage bounds admit a split.
    phase_tonnes_bounds
        Lower and upper phase tonnage as multiples of the mean phase tonnage.
    split_components
        Promote every connected component of each phase increment to its own sub-phase.
        ``parent_phase`` then maps each sub-phase to its clustered phase.
    bench_lag
        Bench lag of the phase-bench schedules behind ``v_sd_undesigned``.

    Returns
    -------
    PhaseDesignResult
        Phase of every block (-1 outside), thresholds, tonnages, width losses, increment
        components, and the undesigned phase-bench NPVs (NaN where that panel problem is
        infeasible or the phase count admits no split).

    Raises
    ------
    InvalidInput
        Bad widths, bounds, or grid, or no clustering that meets the tonnage bounds.
    """
    if not isinstance(dbs_result, OpenPitScheduleResult):
        raise InvalidInput("dbs_result must be an OpenPitScheduleResult")
    n = dbs_result.num_blocks
    arcs = arcs_array(precedence_arcs, n)
    if block_model is not None:
        m = read_model(block_model)
        if m.n != n:
            raise InvalidInput(f"block_model has {m.n} blocks; the schedule has {n}")
        if not np.allclose(centroids(m), dbs_result.coords, rtol=0.0, atol=1e-6):
            raise InvalidInput("block_model centroids differ from the schedule's blocks")
        count, size, index = m.count, tuple(m.size.tolist()), m.index
    elif grid_dims is not None or block_size is not None:
        if grid_dims is None or block_size is None:
            raise InvalidInput("pass grid_dims and block_size together")
        count, size, index = tuple(int(c) for c in grid_dims), tuple(float(s) for s in block_size), None
    else:
        count, size, index = lattice(dbs_result.coords)
    w = None if tonnes is None else floats(tonnes, "tonnes")
    lo, hi = (float(b) for b in phase_tonnes_bounds)
    if not isinstance(split_components, (bool, np.bool_)):
        raise InvalidInput(f"split_components must be a bool; got {split_components!r}")
    lag = _optional_count(bench_lag, "bench_lag")
    return _ext._generate_schedule_phases(
        dbs_result._inner,
        arcs,
        w,
        count,
        size,
        index,
        float(min_mining_width_m),
        float(min_pushback_width_m),
        _optional_count(num_phases, "num_phases"),
        lo,
        hi,
        bool(split_components),
        0 if lag is None else lag,
    )


def schedule_phase_benches(
    phase_id: Any,
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    capacities: Sequence[_ext.CapacityLimit],
    *,
    block_model: Any = None,
    density_column: str = "density",
    coords: Any = None,
    tonnes: Any = None,
    attributes: Mapping[str, Any] | Any = None,
    bench_lag: int = 2,
    sinking_rate_benches_per_period: int | None = None,
    exact_threshold_block_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> OpenPitScheduleResult:
    """Schedule the (phase, bench) panels of a phase design, each panel as one unit.

    A panel needs the panels its blocks' arcs reach, and panel ``(k, b)`` also needs the
    deepest bench no deeper than ``b + bench_lag`` of phase ``k - 1``, so each pushback
    leads the next by ``bench_lag`` benches. Every block takes its panel's period.

    Parameters
    ----------
    phase_id
        Phase of every block, -1 outside every phase, for example
        ``PhaseDesignResult.phase_id``.
    precedence_arcs, horizon, destinations, capacities
        As in :func:`schedule_openpit_dbs`.
    block_model, density_column, coords, tonnes, attributes
        As in :func:`schedule_openpit_dbs`.
    bench_lag
        Benches by which an earlier phase leads the next.
    sinking_rate_benches_per_period
        At most this many new benches per period.
    exact_threshold_block_periods
        Solve the full binary panel problem when ``panels * T`` is at most this.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps.

    Returns
    -------
    OpenPitScheduleResult
        Block periods and destinations; LP fractions are those of each block's panel.

    Raises
    ------
    InvalidInput
        A phase block that needs a block outside every phase, or cyclic panel precedence.
    InfeasibleSchedule
        No panel schedule meets the hard capacity limits.
    """
    _check_inputs(horizon, destinations, capacities)
    blocks = read_blocks(
        block_model=block_model,
        density_column=density_column,
        coords=coords,
        tonnes=tonnes,
        attributes=attributes,
        needed=needed_attributes(destinations, capacities),
    )
    n = len(blocks.tonnes)
    phase = np.asarray(phase_id)
    if phase.shape != (n,) or phase.dtype.kind not in "iu":
        raise InvalidInput(
            f"phase_id must be an integer array of shape ({n},); got {phase.shape} {phase.dtype}"
        )
    lag = _optional_count(bench_lag, "bench_lag")
    inner = _ext._schedule_phase_benches(
        np.ascontiguousarray(phase, dtype=np.int32),
        blocks.coords,
        blocks.tonnes,
        blocks.attributes,
        arcs_array(precedence_arcs, n),
        horizon,
        list(destinations),
        list(capacities),
        0 if lag is None else lag,
        _optional_count(sinking_rate_benches_per_period, "sinking_rate_benches_per_period"),
        int(exact_threshold_block_periods),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
    )
    return OpenPitScheduleResult(inner)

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
from minescheduling._stochastic import StochasticScheduleResult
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


_VARIANT_KEYS = ("weighting", "capacity", "guide", "ore_first", "allow_waste", "rearrange")


def _toposort_variants(variants: Any) -> list[Any]:
    """Each variant as a Table 3 row number or the tuple the extension reads."""
    if isinstance(variants, (str, Mapping)) or not isinstance(variants, Sequence | range | np.ndarray):
        raise InvalidInput(f"toposort_variants must be a sequence of variants; got {variants!r}")
    out: list[Any] = []
    for v in variants:
        if isinstance(v, Mapping):
            unknown = sorted(set(v) - set(_VARIANT_KEYS))
            if unknown:
                raise InvalidInput(
                    f"toposort_variants: unknown keys {unknown}; a variant takes {_VARIANT_KEYS}"
                )
            flags = (_flag(v.get(k, False), f"toposort_variants {k}") for k in _VARIANT_KEYS[2:])
            out.append((str(v.get("weighting", "regular")), str(v.get("capacity", "regular")), *flags))
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool) and v >= 1:
            out.append(int(v))
        else:
            raise InvalidInput(f"toposort_variants takes row numbers from 1 or mappings; got {v!r}")
    return out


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
    toposort_variants: Sequence[int | Mapping[str, Any]] = (),
    capacity_probing: bool = False,
    diamond_cuts: bool = False,
) -> OpenPitScheduleResult:
    """Schedule every block of an open pit into periods to maximize discounted value.

    The LP relaxation of the cumulative ("by") formulation is solved by Bienstock-Zuckerberg
    decomposition with maximum-closure pricing, which gives a certified upper bound. The
    fractional schedule is rounded by TopoSort thresholds and by list schedules that dig the
    best paying cones first, and the best one is improved by moves of blocks with their cones
    and by seeded re-sequencing of short runs of periods. ``toposort_variants`` adds more list
    schedules to that rounding (see Notes). When
    ``N * T <= exact_threshold_block_periods`` branch and bound then solves the full binary
    problem; otherwise sliding window MIPs improve the schedule. Both spend a work budget
    proportional to ``N * T`` and are skipped where it cannot pay for a useful search.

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
        Size of the window MIPs. A window with more free binaries is skipped, or cut to this
        many when it holds a violated limit.
    exact_threshold_block_periods
        Solve the full binary problem when ``N * T`` is at most this and the work budget allows.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps. The same seed gives bit-identical schedules.
    toposort_variants
        TopoSort variants added to the rounding; none by default. An entry is a row number
        of Table 3 of the source in Notes (1 to 14, so ``range(1, 15)`` takes them all), or a
        mapping with the keys ``weighting`` (``"regular"``, ``"first"``, ``"middle"``,
        ``"max"``, or ``"zero"``), ``capacity`` (``"regular"``, ``"lp_guided"``,
        ``"extraction"``, or ``"lp_guided_extraction"``), and the flags ``guide``,
        ``ore_first``, ``allow_waste``, and ``rearrange``. A key left out is ``"regular"`` or
        False.
    capacity_probing
        Close to each block the first periods whose upper limits cannot take the block and
        every block it needs (see Notes). Off by default.
    diamond_cuts
        Add the Diamond cuts to the LP relaxation (see Notes). Off by default.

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

    Notes
    -----
    A TopoSort variant (Rudge, Hill, Place and Poblete, Strategic Mine Planning 2026,
    pp. 485-488) is a list schedule of the blocks the LP mines. A block waits until its
    predecessors have a period. The waiting block of least weight goes next, into the first
    period with room, counted from the period of its weight.

    ``weighting`` is the period the LP expects the block in: ``"regular"`` the mean period
    of its LP shares with the unmined share at the horizon, ``"first"`` the first period with
    a share, ``"max"`` the period with the largest share, and ``"middle"`` half way from the
    first period to the one that completes the LP share. ``"zero"`` orders the blocks as
    ``"regular"`` and lets each start in period 0. Blocks of equal weight go by descending
    value. With ``ore_first`` they go in the reverse of a peel from the bottom of the pit
    that takes off, again and again, the block of least value no remaining block needs, so
    waste goes as late as precedence lets it.

    ``capacity`` is the room of a period: ``"regular"`` the upper limits, ``"lp_guided"``
    what the LP uses of each limit in that period, ``"extraction"`` the ``total_tonnes``
    limits alone, and ``"lp_guided_extraction"`` what the LP uses of those. With ``guide``
    the LP usage closes a limit to further blocks, and the block that crosses it has to fit
    under the upper limit. With ``allow_waste`` a period takes no more blocks once a limit
    other than ``total_tonnes`` has refused one.

    Each block keeps its best destination here, and ``lp_upper_bound`` bounds the schedules
    with those destinations. So ``rearrange`` does nothing (row 3 repeats row 2), and after
    a variant that fills the ``total_tonnes`` limits alone, the blocks over another limit
    move to later periods with the blocks that need them.
    :func:`schedule_openpit_stockpiles_blending` runs the same variants with a destination
    pass. A variant's schedule leaves out the blocks that earn nothing and that no mined block
    needs, unless a capacity has a lower limit. The variants do not see lower limits.

    The rounding keeps the best of its thresholds, list schedules, and variants, so its NPV
    with variants is at least its NPV without them. The local search and the MIPs then
    start from another schedule, and the final NPV can move either way.

    ``capacity_probing`` and ``diamond_cuts`` tighten the LP relaxation with conditions that
    every schedule within the upper limits meets, so ``lp_upper_bound`` falls or stays and
    is still a bound. Probing: a block mined by period ``t`` has its cone (the block and
    every block it needs) mined by ``t``, so the block cannot go in a period by which the
    limits cannot take the cone. A Diamond cut takes a block ``b``, a block ``a`` it needs,
    and the blocks between them, which need ``a`` and which ``b`` needs. When the limits
    of periods ``s`` to ``t`` cannot take that set, ``b`` mined by ``t`` needs ``a`` mined
    before ``s``. With a sinking rate the set also waits for its benches to open. The
    source adds probing and Diamond cuts to bench-based models (p. 491) and does not state
    their form; this is the form used here. Each cut is an arc of the pricing graph. The
    work grows with the blocks times the square of the cone size and a table of blocks by
    blocks bits is held in memory, so the cuts suit the panels of
    :func:`schedule_phase_benches` more than a block model. The schedule found can change
    with either option, because the rounding starts from another LP solution.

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
        _toposort_variants(toposort_variants),
        _flag(capacity_probing, "capacity_probing"),
        _flag(diamond_cuts, "diamond_cuts"),
    )
    return OpenPitScheduleResult(inner)


def _flag(value: Any, what: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise InvalidInput(f"{what} must be a bool; got {value!r}")
    return bool(value)


def generate_schedule_phases(
    dbs_result: OpenPitScheduleResult | StochasticScheduleResult | Sequence[OpenPitScheduleResult],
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
    exact_width_mip: bool = False,
) -> _ext.PhaseDesignResult:
    """Cluster a schedule's expected extraction times into nested pushback phases.

    The expected extraction time comes from one schedule, from the mean over one schedule per
    equally probable realization, or from the first-stage LP fractions of a two-stage
    stochastic schedule. A mean of times that never decrease down a precedence arc never
    decreases either, so the phases stay precedence-closed in every mode.

    Expected extraction times are quantized to 0.01 periods, blocks above ``T + 0.5`` are
    left out, and an exact dynamic program splits the sorted values into ``num_phases``
    contiguous groups of least tonnage-weighted variance within the tonnage bounds. Each
    phase is then opened bench by bench with a disc of the pushback width (its new ring) and
    of the mining width (the whole pit so far), shrunk to its largest precedence-closed
    subset, and the removed blocks move to the next phase. Blocks pushed out of the last phase
    leave the pit; their tonnes and value are the width loss. A phase the width rule empties is
    dropped, listed in ``empty_phases``, and the later phases move up one id.

    With ``exact_width_mip`` a branch-and-bound MIP on each bench replaces the two openings.
    It keeps the subset of the candidate ring that is a union of pushback-width discs inside
    the kept ring and is covered by mining-width discs inside the pit, at least cost. Keeping
    block ``b`` in phase ``k`` costs ``m_b |t_b - mu_k|`` and deferring it costs
    ``m_b |t_b - mu_(k+1)|``, where ``mu_k`` is the tonnage-weighted mean quantized time
    of clustered phase ``k`` and ``mu_(K+1) = T + 1``. Ties keep the block. Closure and
    the fixed point work as in the default mode, so nesting, closure, deferral without
    expansion, and both widths hold for either mode.

    The connected components of each phase increment in the undirected precedence graph
    are always reported; with ``split_components`` each becomes its own sub-phase, ordered
    by tonnage-weighted mean expected extraction time. No arc joins two components of one
    increment, so every cumulative sub-phase stays precedence-closed.

    ``v_sd_undesigned`` is the NPV of :func:`schedule_phase_benches` run on the clustered
    phases before the width rule, with the schedule's own horizon, destinations,
    capacities, sinking rate, memory budget, and seed. ``v_sd_undesigned_k_pm1`` repeats it
    with one phase fewer and one more. Each such schedule is a feasible block schedule, so
    it never exceeds ``v_lp``. Over several realization schedules ``v_lp``, ``v_dbs``, the
    block values behind ``width_loss_value``, and these NPVs are means over the runs, so
    the bound still holds. A stochastic schedule carries no blocks: its phase-bench NPVs are
    NaN, ``v_lp`` is its LP bound, ``v_dbs`` its objective, and the block value its
    expected value.

    Parameters
    ----------
    dbs_result
        A result of :func:`schedule_openpit_dbs`, a non-empty sequence of them (one per
        realization, same blocks and horizon), or a :class:`StochasticScheduleResult` from
        :func:`schedule_stochastic`. A stochastic schedule needs ``tonnes`` and either
        ``block_model`` or ``grid_dims`` with ``block_size``.
    precedence_arcs
        The arcs the schedule was built with, shape (E, 2).
    block_model
        The block model of the schedule, which gives the parent grid. Without it the grid
        comes from ``grid_dims`` and ``block_size`` (blocks in x-fastest grid order),
        or else from the centroids, which must lie on a regular lattice.
    tonnes
        Clustering weights. None uses the schedule's tonnes (the mean over realization
        schedules).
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
    exact_width_mip
        Enforce the widths with the per-bench MIP instead of the morphological opening.
        ``width_mip_optimal`` reports whether every bench MIP closed its gap within the
        node limit.

    Returns
    -------
    PhaseDesignResult
        Phase of every block (-1 outside), thresholds, tonnages, width losses, emptied
        phases, increment components, and the undesigned phase-bench NPVs (NaN where that
        panel problem is infeasible, the phase count admits no split, or the source is a
        stochastic schedule).

    Raises
    ------
    InvalidInput
        Bad widths, bounds, or grid, no clustering that meets the tonnage bounds, realization
        schedules of different blocks, an evaluated stochastic schedule (it has no LP
        fractions), or widths that empty every phase.
    """
    if isinstance(dbs_result, OpenPitScheduleResult):
        runs, stochastic = [dbs_result], None
    elif isinstance(dbs_result, StochasticScheduleResult):
        runs, stochastic = [], dbs_result
    elif (
        isinstance(dbs_result, Sequence)
        and len(dbs_result) > 0
        and all(isinstance(r, OpenPitScheduleResult) for r in dbs_result)
    ):
        runs, stochastic = list(dbs_result), None
    else:
        raise InvalidInput(
            "dbs_result must be an OpenPitScheduleResult, a non-empty sequence of them, "
            "or a StochasticScheduleResult"
        )
    n = stochastic.num_units if stochastic is not None else runs[0].num_blocks
    coords = None if stochastic is not None else runs[0].coords
    arcs = arcs_array(precedence_arcs, n)
    if block_model is not None:
        m = read_model(block_model)
        if m.n != n:
            raise InvalidInput(f"block_model has {m.n} blocks; the schedule has {n}")
        if coords is not None and not np.allclose(centroids(m), coords, rtol=0.0, atol=1e-6):
            raise InvalidInput("block_model centroids differ from the schedule's blocks")
        count, size, index = m.count, tuple(m.size.tolist()), m.index
    elif grid_dims is not None or block_size is not None:
        if grid_dims is None or block_size is None:
            raise InvalidInput("pass grid_dims and block_size together")
        count, size, index = tuple(int(c) for c in grid_dims), tuple(float(s) for s in block_size), None
    elif coords is None:
        raise InvalidInput(
            "a stochastic schedule has no block centroids; pass block_model or grid_dims and block_size"
        )
    else:
        count, size, index = lattice(coords)
    w = None if tonnes is None else floats(tonnes, "tonnes")
    lo, hi = (float(b) for b in phase_tonnes_bounds)
    split = _flag(split_components, "split_components")
    exact = _flag(exact_width_mip, "exact_width_mip")
    lag = _optional_count(bench_lag, "bench_lag")
    return _ext._generate_schedule_phases(
        [r._inner for r in runs],
        None if stochastic is None else stochastic._inner,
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
        split,
        0 if lag is None else lag,
        exact,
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
    bin_sequence: Any = None,
    sinking_rate_benches_per_period: int | None = None,
    exact_threshold_block_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
    capacity_probing: bool = False,
    diamond_cuts: bool = False,
) -> OpenPitScheduleResult:
    """Schedule the (phase, bench) panels of a phase design, each panel as one unit.

    A panel needs the panels its blocks' arcs reach, and panel ``(k, b)`` also needs the
    deepest bench no deeper than ``b + bench_lag`` of phase ``k - 1``, so each pushback
    leads the next by ``bench_lag`` benches. Every block takes its panel's period.

    With ``bin_sequence`` a panel is a cluster of bins mined in sequence (Rudge et al.,
    Strategic Mine Planning 2026, pp. 482-485). The blocks of a panel that share a value
    form one bin, and the bins go in ascending value: the mining direction. A panel starts
    in the period that finishes the panels it needs, or later. It takes one period, or two
    consecutive ones with its first bins in the first and the rest in the second. A panel
    started in the last period may stop after any bin. The LP relaxation has one variable
    per bin and period and prices on a contracted graph of two nodes per panel and
    period; ``lp_upper_bound`` is its optimum within the relative tolerance 1e-6.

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
    bin_sequence
        Integer per block, shape (N,): the place of the block's bin in the mining order of
        its panel, read only for blocks in a phase. For a parallel advance, floor the
        distance of the centroid along the advance direction over the bin width. For a
        radial advance, do the same with the distance from the centre. None schedules
        every panel as one unit.
    sinking_rate_benches_per_period
        At most this many new benches per period.
    exact_threshold_block_periods
        Solve the full binary panel problem when ``panels * T`` is at most this, or
        ``bins * T`` with ``bin_sequence``. Above it a sequenced schedule is the best
        list schedule in the orders of the LP (``method == "heuristic"``).
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps.
    capacity_probing, diamond_cuts
        Capacity probing and Diamond cuts on the panels, as in the Notes of
        :func:`schedule_openpit_dbs`: the panels between two panels of a chain need the
        room of the periods between them. Off by default, and not built for
        ``bin_sequence``.

    Returns
    -------
    OpenPitScheduleResult
        Block periods and destinations; LP fractions are those of each block's panel, or
        of its bin with ``bin_sequence``.

    Raises
    ------
    InvalidInput
        A phase block that needs a block outside every phase, or cyclic panel precedence.
        With ``bin_sequence``: a capacity with a lower limit, a block sequenced before
        a block of its own panel that it needs, or ``capacity_probing`` or
        ``diamond_cuts``.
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
    bins = None
    if bin_sequence is not None:
        bins = np.asarray(bin_sequence)
        if bins.shape != (n,) or bins.dtype.kind not in "iu":
            raise InvalidInput(
                f"bin_sequence must be an integer array of shape ({n},); got {bins.shape} {bins.dtype}"
            )
        if bins.size and (bins.min() < -(2**31) or bins.max() >= 2**31):
            raise InvalidInput("bin_sequence must fit in 32-bit integers")
        bins = np.ascontiguousarray(bins, dtype=np.int32)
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
        bins,
        _flag(capacity_probing, "capacity_probing"),
        _flag(diamond_cuts, "diamond_cuts"),
    )
    return OpenPitScheduleResult(inner)


class PhaseBenchmarkResult:
    """Designed schedule-driven phases against designed nested-shell phases.

    :func:`benchmark_designed_phases` returns it. Each path has a designed block set
    ``B_D``: the blocks in a phase with a positive design fraction, their tonnes scaled by
    that fraction. Every NPV and bound uses the horizon, destinations, capacities, sinking
    rate, memory budget, and seed of the source schedule. NaN marks a schedule that no
    feasible solution exists for.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._PhaseBenchmark) -> None:
        if not isinstance(inner, _ext._PhaseBenchmark):
            raise InvalidInput("PhaseBenchmarkResult wraps a benchmark from benchmark_designed_phases")
        self._inner = inner

    @property
    def v_lp(self) -> float:
        """LP bound of the block schedule on the original block set."""
        return self._inner.v_lp

    @property
    def v_lp_design(self) -> float:
        """LP bound of the block schedule on the designed schedule-driven set."""
        return self._inner.v_lp_design

    @property
    def v_sd(self) -> float:
        """Phase-bench NPV of the designed schedule-driven phases, at most ``v_lp_design``."""
        return self._inner.v_sd

    @property
    def v_lp_design_ns(self) -> float:
        """LP bound of the block schedule on the designed nested-shell set."""
        return self._inner.v_lp_design_ns

    @property
    def v_ns(self) -> float:
        """Phase-bench NPV of the designed nested-shell phases, at most ``v_lp_design_ns``."""
        return self._inner.v_ns

    @property
    def design_effect(self) -> float:
        """``v_lp_design - v_lp``. Either sign: a design can drop a predecessor."""
        return self._inner.design_effect

    @property
    def bench_lag(self) -> int:
        return self._inner.bench_lag

    @property
    def design_blocks(self) -> np.ndarray:
        """Original block ids of the designed schedule-driven set, ascending."""
        return self._inner.design_blocks

    @property
    def nested_shell_blocks(self) -> np.ndarray:
        """Original block ids of the designed nested-shell set, ascending."""
        return self._inner.nested_shell_blocks

    @property
    def design_tonnes(self) -> float:
        """Sum of fraction times tonnes over the designed schedule-driven set."""
        return self._inner.design_tonnes

    @property
    def nested_shell_tonnes(self) -> float:
        """Sum of fraction times tonnes over the designed nested-shell set."""
        return self._inner.nested_shell_tonnes

    @property
    def design_schedule(self) -> OpenPitScheduleResult | None:
        """Phase-bench schedule of the designed schedule-driven set, one row per entry of
        :attr:`design_blocks`; None when infeasible."""
        s = self._inner.design_schedule
        return None if s is None else OpenPitScheduleResult(s)

    @property
    def nested_shell_schedule(self) -> OpenPitScheduleResult | None:
        """Phase-bench schedule of the designed nested-shell set, one row per entry of
        :attr:`nested_shell_blocks`; None when infeasible."""
        s = self._inner.nested_shell_schedule
        return None if s is None else OpenPitScheduleResult(s)

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> PhaseBenchmarkResult:
        return PhaseBenchmarkResult(_ext._PhaseBenchmark.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (PhaseBenchmarkResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PhaseBenchmarkResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"PhaseBenchmarkResult(v_sd={self.v_sd:.6g}, v_ns={self.v_ns:.6g}, "
            f"v_lp_design={self.v_lp_design:.6g}, design_effect={self.design_effect:.6g})"
        )


def _design(phase_id: Any, fraction: Any, n: int, what: str) -> tuple[np.ndarray, np.ndarray]:
    phase = np.asarray(phase_id)
    if phase.shape != (n,) or phase.dtype.kind not in "iu":
        raise InvalidInput(
            f"{what}_phase_id must be an integer array of shape ({n},); got {phase.shape} {phase.dtype}"
        )
    f = np.ones(n) if fraction is None else floats(fraction, f"{what}_fraction")
    if f.shape != (n,):
        raise InvalidInput(f"{what}_fraction must have shape ({n},); got {f.shape}")
    return np.ascontiguousarray(phase, dtype=np.int32), np.ascontiguousarray(f, dtype=np.float64)


def benchmark_designed_phases(
    dbs_result: OpenPitScheduleResult,
    precedence_arcs: Any,
    design_phase_id: Any,
    nested_shell_phase_id: Any,
    *,
    design_fraction: Any = None,
    nested_shell_fraction: Any = None,
    bench_lag: int = 2,
) -> PhaseBenchmarkResult:
    """Schedule designed schedule-driven and designed nested-shell phases and bound each.

    Each path keeps the blocks in a phase with a positive design fraction. Their tonnes are
    scaled by the fraction, so contained metal and block value scale with them, and only the
    slope arcs with both blocks kept remain. On that designed set ``B_D`` the function runs
    the direct block schedule for its LP bound (``v_lp_design``) and schedules the designed
    phases with :func:`schedule_phase_benches` (``v_sd``, or ``v_ns`` for the nested
    shells). The panel schedule meets every row of that LP, so ``v_sd <= v_lp_design`` and
    ``v_ns <= v_lp_design_ns``. The design effect ``v_lp_design - v_lp`` can take either
    sign.

    Parameters
    ----------
    dbs_result
        The block schedule of :func:`schedule_openpit_dbs`. Its blocks, attributes, horizon,
        destinations, capacities, sinking rate, memory budget, and seed apply to both paths.
    precedence_arcs
        The arcs the schedule was built with, shape (E, 2).
    design_phase_id
        Designed phase of every block of the schedule-driven path, -1 outside, for example
        after reconciling :attr:`PhaseDesignResult.phase_id` with a pit design in
        ``mineplanning``.
    nested_shell_phase_id
        Phase of every block of the nested-shell path, -1 outside, for example the
        ``phase_of_block`` of ``mineplanning`` pushbacks.
    design_fraction, nested_shell_fraction
        Design fraction of every block in [0, 1], for example the block fractions of a
        ``mineplanning`` pit design. None counts each phase block whole.
    bench_lag
        Benches by which an earlier phase leads the next in both panel schedules.

    Returns
    -------
    PhaseBenchmarkResult
        ``v_lp``, ``v_lp_design``, ``v_sd``, ``v_lp_design_ns``, ``v_ns``, the design
        effect, and both designed sets with their panel schedules.

    Raises
    ------
    InvalidInput
        Bad shapes, phase ids below -1, fractions outside [0, 1], or a path with no block.
    """
    if not isinstance(dbs_result, OpenPitScheduleResult):
        raise InvalidInput("dbs_result must be an OpenPitScheduleResult")
    n = dbs_result.num_blocks
    dp, df = _design(design_phase_id, design_fraction, n, "design")
    sp, sf = _design(nested_shell_phase_id, nested_shell_fraction, n, "nested_shell")
    lag = _optional_count(bench_lag, "bench_lag")
    inner = _ext._benchmark_designed_phases(
        dbs_result._inner,
        arcs_array(precedence_arcs, n),
        dp,
        df,
        sp,
        sf,
        0 if lag is None else lag,
    )
    return PhaseBenchmarkResult(inner)

"""Lane's cut-off policy, grade-binned stockpiles, head-grade blending, and multi-destination routing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._openpit import _check_inputs, _optional_count, _toposort_variants
from minescheduling._protocol import arcs_array, floats, needed_attributes, read_blocks
from minescheduling.errors import InvalidInput


class _TableView:
    """Protocol kind ``table`` through :meth:`table`."""

    __slots__ = ()

    def table(self) -> Table:
        raise NotImplementedError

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


class LaneCutoffSchedule(_TableView):
    """Cut-off policies of an ordered reserve, one row per reserve step.

    Columns: ``remaining_reserve_tonnes``, ``step_tonnes``, ``start_year_dp`` (NaN once
    the DP policy has closed the mine), ``cutoff_dp`` (lowest grade milled; +inf mills
    nothing, NaN closed), ``ore_tonnes_dp``, ``recovered_metal_dp``, ``remaining_npv_dp``,
    ``cutoff_lane`` and ``remaining_npv_lane`` (Lane's fixed point), and the limiting and
    balancing cut-offs ``gm``, ``gh``, ``gk``, ``gmh``, ``ghk``, ``gmk`` under the DP value.
    Each column is also an attribute.
    """

    __slots__ = ("_cols", "_inner")

    def __init__(self, inner: _ext._LaneCutoffSchedule) -> None:
        if not isinstance(inner, _ext._LaneCutoffSchedule):
            raise InvalidInput("LaneCutoffSchedule wraps a result of optimize_lane_cutoffs")
        self._inner = inner
        self._cols = dict(inner.columns())

    def __getattr__(self, name: str) -> Any:
        cols = object.__getattribute__(self, "_cols")
        if name in cols:
            return cols[name]
        raise AttributeError(name)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._cols)

    @property
    def config(self) -> _ext.LaneConfig:
        return self._inner.config

    @property
    def limiting_cutoffs(self) -> dict[str, np.ndarray]:
        """``gm``, ``gh``, ``gk``, ``gmh``, ``ghk``, and ``gmk`` per step."""
        return {k: self._cols[k] for k in ("gm", "gh", "gk", "gmh", "ghk", "gmk")}

    @property
    def npv_dp(self) -> float:
        return self._inner.npv_dp

    @property
    def npv_lane_fixed_point(self) -> float:
        return self._inner.npv_lane_fixed_point

    @property
    def npv_lane_one_pass(self) -> float:
        """Value of Lane's cut-offs computed once from the breakeven policy's value."""
        return self._inner.npv_lane_one_pass

    @property
    def npv_breakeven(self) -> float:
        return self._inner.npv_breakeven

    @property
    def mine_life_years_dp(self) -> float:
        return self._inner.mine_life_years_dp

    @property
    def lane_iterations(self) -> int:
        return self._inner.lane_iterations

    @property
    def lane_converged(self) -> bool:
        return self._inner.lane_converged

    def table(self) -> Table:
        """The per-step columns as a :class:`Table`."""
        units = {
            "remaining_reserve_tonnes": "t",
            "step_tonnes": "t",
            "ore_tonnes_dp": "t",
            "start_year_dp": "a",
        }
        return Table(self._cols, units=units)

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> LaneCutoffSchedule:
        return LaneCutoffSchedule(_ext._LaneCutoffSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (LaneCutoffSchedule.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LaneCutoffSchedule) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"LaneCutoffSchedule({len(self._cols['step_tonnes'])} steps, npv_dp={self.npv_dp:.6g}, "
            f"npv_lane_fixed_point={self.npv_lane_fixed_point:.6g}, npv_breakeven={self.npv_breakeven:.6g})"
        )


def optimize_lane_cutoffs(
    increment_tonnes: Any,
    increment_grades: Any,
    config: _ext.LaneConfig,
    *,
    num_reserve_steps: int = 200,
) -> LaneCutoffSchedule:
    """Optimize the cut-off grade policy of an ordered reserve with Lane's three capacities.

    The reserve is mined in stage order and cut into ``num_reserve_steps`` steps of equal rock
    tonnes. Milling every parcel of grade at least ``v`` in a step of ``R`` rock tonnes with
    ``O`` ore tonnes and ``A`` metal runs at ``Q = min(M, H R / O, K R / (y A))`` rock tonnes per
    year, takes ``tau = R / Q`` years, and earns ``s y A - c O - m R - F tau`` at the step's end,
    with ``s = price - selling_cost``. The backward dynamic program

    ``V(k) = max(0, max_v (cash(k, v) + V(k + 1)) (1 + d) ** -tau(k, v))``

    runs over every distinct parcel grade ``v`` of the step plus "mill nothing", so it is exact
    over all cut-off policies; 0 closes the mine. Lane's limiting cut-offs ``gm = c / (y s)``,
    ``gh = (c + T / H) / (y s)``, and ``gk = c / (y (s - T / K))`` (+inf when ``s <= T / K``) with
    ``T = F + d V``, and the balancing cut-offs where mining and milling, milling and refining,
    or mining and refining are both full, give Lane's cut-off as the median of the three
    clamped balancing cut-offs. Lane's fixed point starts from the value of the breakeven
    policy (``gm`` everywhere) and alternates cut-offs and policy values until the milled sets
    repeat. Every policy may close the mine once its remaining value is not positive.

    Parameters
    ----------
    increment_tonnes, increment_grades
        Arrays of shape (stages, parcels), or (parcels,) for one stage: row ``s`` is the
        grade-tonnage curve of stage ``s``, mined in row order. Grades are metal units per
        tonne. Zero-tonne entries pad ragged stages.
    config
        Prices, costs, capacities, and the discount rate.
    num_reserve_steps
        Equal rock steps of the dynamic program.

    Returns
    -------
    LaneCutoffSchedule
        Per-step DP and Lane cut-offs and values, with ``npv_dp >= npv_lane_fixed_point`` and
        ``npv_dp >= npv_breakeven``.

    Raises
    ------
    InvalidInput
        Bad shapes, negative or non-finite values, or a reserve with no tonnes.

    Examples
    --------
    >>> import minescheduling as ms
    >>> cfg = ms.LaneConfig(price=10.0, selling_cost=1.0, milling_cost_per_t=4.0, mining_cost_per_t=1.0,
    ...                     fixed_cost_per_year=50.0, recovery=0.9, mining_capacity_tpy=100.0,
    ...                     milling_capacity_tpy=50.0, refining_capacity_py=float("inf"), discount_rate=0.1)
    >>> res = ms.optimize_lane_cutoffs([[30.0, 30.0, 40.0]], [[0.2, 0.6, 1.5]], cfg, num_reserve_steps=4)
    >>> res.npv_dp >= res.npv_lane_fixed_point
    True
    """
    if not isinstance(config, _ext.LaneConfig):
        raise InvalidInput(f"config must be a LaneConfig; got {type(config).__name__}")
    t = floats(increment_tonnes, "increment_tonnes")
    g = floats(increment_grades, "increment_grades")
    if t.ndim == 1 and g.ndim == 1:
        t, g = t[None, :], g[None, :]
    if t.ndim != 2 or t.shape != g.shape:
        raise InvalidInput(
            f"increment_tonnes {t.shape} and increment_grades {g.shape} need one (stages, parcels) shape"
        )
    steps = _optional_count(num_reserve_steps, "num_reserve_steps")
    inner = _ext._optimize_lane_cutoffs(
        np.ascontiguousarray(t), np.ascontiguousarray(g), config, 0 if steps is None else steps
    )
    return LaneCutoffSchedule(inner)


def stockpile_bin_edges(
    grades: Any, tonnes: Any, num_bins: int, *, method: str = "dp"
) -> tuple[np.ndarray, float]:
    """Bin edges of a stockpile's grades and the a-priori error proxy ``sum_j h_j m_j``.

    ``h_j`` is the grade range and ``m_j`` the tonnes of bin ``j``. Method ``"dp"`` finds the
    least proxy over every split of the sorted distinct grades into ``num_bins`` contiguous
    groups, exactly (the group cost meets the quadrangle inequality, so divide and conquer
    applies); ``"quantile"`` cuts at equal tonnage.

    Parameters
    ----------
    grades, tonnes
        Grades and tonnes of the blocks that may enter the stockpile. Zero-tonne blocks are
        ignored.
    num_bins
        Number of bins; fewer distinct grades give one bin per grade.
    method
        ``"dp"`` or ``"quantile"``.

    Returns
    -------
    edges : numpy.ndarray
        ``a_0 < ... < a_J``: grade ``g`` is in bin ``j`` when ``a_j <= g < a_(j+1)``, the last bin
        closed at ``a_J``.
    proxy : float
        ``sum_j h_j m_j``.

    Raises
    ------
    InvalidInput
        Mismatched lengths, negative tonnes, ``num_bins < 1``, or no positive tonnes.
    """
    g = np.ascontiguousarray(floats(grades, "grades").ravel())
    t = np.ascontiguousarray(floats(tonnes, "tonnes").ravel())
    bins = _optional_count(num_bins, "num_bins")
    edges, proxy = _ext._bin_edges(g, t, 0 if bins is None else bins, str(method))
    return np.array(edges), float(proxy)


class StockpileScheduleResult(_TableView):
    """A routed schedule with grade-binned stockpile flows.

    Sinks are the destinations followed by the stockpiles. Arrays are indexed by stockpile
    ``k``, bin ``j`` (padded to the largest bin count), destination ``d``, period ``t``, and
    attribute ``q`` in ``attribute_names`` order: ``routing_fractions`` (N, S), ``bin_of`` (K, N),
    ``bin_lower`` and ``bin_upper`` (K, J, Q), ``bin_inflow_tonnes`` and ``bin_closing_tonnes``
    (K, J, T), ``bin_reclaim_tonnes`` (K, J, D, T), and ``mixed_grade`` (K, J, T, Q), the
    perfectly mixed grade of the inventory before reclaim. The flows are those of the final
    plan, after the mixing pass when it ran; ``v_bin``, ``v_true_of_binned_plan``, and
    ``delta_v_bound`` describe the binned plan before it. ``method`` tells where the periods
    come from: ``"lp_toposort"`` with the winning ``toposort_threshold``,
    ``"toposort_variant"`` with ``toposort_variant``, the place of the winning variant in the
    ``toposort_variants`` passed, ``"milp_time_window"``, ``"milp_one_dest"``,
    ``"milp_stockpile_dest"``, or ``"milp_waste_dest"`` for the restricted MILP,
    ``"dbs_fallback"``, or ``"fixed"``. ``milp_status`` is how the restricted MILP ended
    (``"optimal"``, ``"node_limit"``, or ``"infeasible"``), None when none ran. The object is
    protocol kind ``table`` with one row per period (see :meth:`table`).
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._StockpileSchedule) -> None:
        if not isinstance(inner, _ext._StockpileSchedule):
            raise InvalidInput(
                "StockpileScheduleResult wraps a result of schedule_openpit_stockpiles_blending"
            )
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_inner"), name)

    def table(self) -> Table:
        """Per-period mined tonnes, direct and reclaimed feed, true head grades, stockpile
        inflow, reclaim, and closing tonnes, and cash flow."""
        inner = self._inner
        nt = inner.num_periods
        tonnes, period, route = inner.tonnes, inner.period, inner.routing_fractions

        def by_period(values: np.ndarray) -> np.ndarray:
            return np.array([values[period == t].sum() for t in range(nt)])

        cols: dict[str, Any] = {"period": np.array(inner.horizon.labels), "mined_tonnes": by_period(tonnes)}
        reclaim = inner.bin_reclaim_tonnes
        mixed = np.nan_to_num(inner.mixed_grade)
        names = inner.attribute_names
        for d, (name, kind) in enumerate(zip(inner.destination_names, inner.destination_kinds, strict=True)):
            direct = by_period(tonnes * route[:, d])
            cols[f"{name}_direct_tonnes"] = direct
            if kind == "waste":
                continue
            rec = reclaim[:, :, d, :].sum(axis=(0, 1))
            cols[f"{name}_reclaim_tonnes"] = rec
            feed = direct + rec
            for qi, q in enumerate(names):
                mass = by_period(tonnes * route[:, d] * inner.attribute(q))
                mass = mass + (reclaim[:, :, d, :] * mixed[:, :, :, qi]).sum(axis=(0, 1))
                with np.errstate(invalid="ignore", divide="ignore"):
                    cols[f"{name}_{q}_grade"] = np.where(feed > 1e-6, mass / feed, np.nan)
        for k, name in enumerate(inner.stockpile_names):
            cols[f"{name}_inflow_tonnes"] = inner.bin_inflow_tonnes[k].sum(axis=0)
            cols[f"{name}_reclaim_tonnes"] = reclaim[k].sum(axis=(0, 1))
            cols[f"{name}_closing_tonnes"] = inner.bin_closing_tonnes[k].sum(axis=0)
        cols["cash_flow"] = inner.cash_flow
        cols["discounted_cash_flow"] = inner.cash_flow * inner.horizon.discount_factors
        return Table(cols, units={c: "t" for c in cols if c.endswith("_tonnes")})

    def verify_balance(self) -> float:
        """Recheck bin mass and metal balances and routing fractions; returns the worst relative error.

        Raises
        ------
        SolverError
            When any balance is off by more than 1e-9 relative.
        """
        return self._inner.verify_balance()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> StockpileScheduleResult:
        return StockpileScheduleResult(_ext._StockpileSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (StockpileScheduleResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StockpileScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"StockpileScheduleResult({self.num_blocks} blocks over {self.num_periods} periods, "
            f"v_bin={self.v_bin:.6g}, v_true_of_binned_plan={self.v_true_of_binned_plan:.6g}, "
            f"method={self.method!r})"
        )


def schedule_openpit_stockpiles_blending(
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    stockpiles: Sequence[_ext.StockpileSpec],
    capacities: Sequence[_ext.CapacityLimit],
    blending: Sequence[_ext.BlendingConstraint] = (),
    *,
    block_model: Any = None,
    density_column: str = "density",
    coords: Any = None,
    tonnes: Any = None,
    attributes: Mapping[str, Any] | Any = None,
    period: Any = None,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    run_mixing_pass: bool = False,
    slp_max_iters: int = 50,
    slp_initial_trust_radius: float = 0.1,
    slp_rel_tol: float = 1e-6,
    max_memory_bytes: int | None = None,
    seed: int = 42,
    toposort_variants: Sequence[int | Mapping[str, Any]] = (),
    restricted_milp: str | None = None,
    milp_node_limit: int | None = None,
) -> StockpileScheduleResult:
    """Route mined blocks across destinations and grade-binned stockpiles under blending limits.

    Each block's tonnes split freely across the destinations and the stockpiles whose bins
    accept its grade. Each stockpile bin keeps a closing inventory
    ``s[t] = s[t-1] + inflow[t] - reclaim[t] >= 0``, so cumulative reclaim never exceeds
    cumulative inflow. Reclaimed tonnes enter the value and every grade row at a bin edge:
    the lowest grade of the bin's blocks where a higher grade helps (payable metal, lower
    head-grade and metal limits) and the highest where it hurts (upper limits). Mixing
    keeps a bin's true grade between those edges, so the binned plan meets every hard limit
    at true mixed grades, and its true value satisfies
    ``v_bin <= v_true_of_binned_plan <= v_bin + delta_v_bound``, where ``delta_v_bound`` sums the
    discounted payable price (and soft penalties) times the bin grade range times the tonnes
    reclaimed.

    Without ``period``, the joint LP over cumulative extraction fractions and routing gives
    ``lp_upper_bound``, an upper bound on ``v_bin`` of any schedule with these bins. Its fractions
    are rounded by TopoSort at every ``alpha_points`` threshold, ``total_tonnes`` limits are
    repaired by delaying successor cones, and the rounding whose routing LP is best wins
    (``method == "lp_toposort"``). When no rounding meets the mining limits, the periods come
    from the block scheduler of :func:`schedule_openpit_dbs` on best-destination values
    (``method == "dbs_fallback"``). With the edges swapped, the routing LP of the final periods
    relaxes every mixed plan, which gives ``v_mix_upper_bound``.

    ``toposort_variants`` adds the periods of TopoSort variants to the roundings (Notes of
    :func:`schedule_openpit_dbs`). A variant sees each block at its best destination, and
    the routing LP of its periods is the destination pass, the Optimised-Destinations step
    of the source: it sends the blocks to other destinations and to the stockpiles where
    that pays or where a limit asks for it. A variant with an ``"extraction"`` capacity
    fills the ``total_tonnes`` limits and leaves the other limits to that LP. With
    ``rearrange``, a block that only a destination or metal limit keeps out of a period goes
    there anyway and counts against the ``total_tonnes`` limits alone, which gives the
    periods of the extraction form of the same capacity (row 3 gives those of row 6). When a variant's periods win, ``method == "toposort_variant"`` and
    ``toposort_variant`` is its place in the list. ``v_bin`` with variants is at least
    ``v_bin`` without them. The variants do not see stockpile limits, lower limits, or
    blending bounds; the routing LP holds those, and periods it cannot route drop out.

    ``restricted_milp`` adds the periods of one restricted MILP (Rudge, Hill, Place and
    Poblete, Strategic Mine Planning 2026, pp. 489-491): the joint LP with binary extraction,
    cut down by the LP solution and solved by branch and bound under a node limit. A
    rounding sets the periods before the routing LP picks a destination. Under limits whose
    coefficients have both signs, such as a head-grade floor at a mill with a minimum feed,
    it can leave a period without the blocks that make the grade, and then no routing
    exists. The MILP picks periods and destinations together.

    - ``"time_window"`` keeps every destination free. A block the LP mines starts no earlier
      than its first LP share and is mined by the period that completes the share, when
      one does. A block the LP leaves in the ground has no window.
    - ``"one_dest"`` keeps every period free and fixes the split of each block across the
      sinks to the split of its LP shares, summed over the periods. A block the LP leaves
      goes whole to its best destination.
    - ``"waste_dest"`` is ``"one_dest"`` where any part of a block may go to a waste
      destination instead, and ``"stockpile_dest"`` where it may go to a stockpile that
      takes the block.

    The routing LP of the MILP's periods joins the candidates and wins a tie
    (``method == "milp_time_window"`` and so on), so ``v_bin`` with a MILP is at least
    ``v_bin`` without it. ``milp_status`` tells how the search ended. A restricted model can
    be ``"infeasible"`` while the full problem is not; the other candidates then stand
    alone. The MILP holds one binary per block and period.

    The mixing pass holds the periods and alternates a trust-region LP, which linearizes the
    reclaimed attribute mass ``(A / P) r`` of perfect mixing around the current plan, with an
    exact forward simulation. A step is kept only when the true value rises and no hard limit
    is broken at true grades; otherwise the trust radius halves. So
    ``v_bin <= v_true_of_binned_plan <= v_mix <= v_mix_upper_bound``.

    Parameters
    ----------
    precedence_arcs
        Integer array of shape (E, 2); row ``(i, j)`` means block ``i`` needs block ``j`` mined
        no later.
    horizon
        Period lengths and discounting.
    destinations
        Mills, leach pads, and waste dumps. Direct feed is valued as in :class:`DestinationRule`.
    stockpiles
        Grade-binned stockpiles. Stockpiled tonnes pay the mining cost of the first reclaim
        destination when mined, the holding cost on closing inventory, and the reclaim and
        processing costs when reclaimed. Inventory left at the end has no value.
    capacities
        Per-period limits. ``"total_tonnes"`` bounds mined tonnes,
        ``"destination_tonnes:<name>"`` the direct plus reclaimed feed of a destination or the
        inflow of a stockpile, and ``"metal:<attribute>"`` the metal fed to processing.
    blending
        Head-grade bounds at processing destinations.
    block_model, density_column, coords, tonnes, attributes
        As in :func:`schedule_openpit_dbs`. Every attribute passed is tracked through the
        stockpiles.
    period
        Fixed mining period of every block (-1 unmined), for example
        ``schedule_openpit_dbs(...).period``. ``lp_upper_bound`` is then NaN.
    alpha_points
        TopoSort thresholds in (0, 1). May be empty when ``toposort_variants`` is not.
    run_mixing_pass
        Run the successive-LP mixing pass.
    slp_max_iters, slp_initial_trust_radius, slp_rel_tol
        Iteration limit, initial trust radius as a fraction of the largest period feed, and
        the relative gain that stops the pass.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the fallback block scheduler.
    toposort_variants
        TopoSort variants whose periods join the roundings; none by default. Row numbers of
        Table 3 of the source (1 to 14) or mappings, as in :func:`schedule_openpit_dbs`.
    restricted_milp
        ``"time_window"``, ``"one_dest"``, ``"stockpile_dest"``, or ``"waste_dest"``; None
        runs no MILP. Not with ``period``.
    milp_node_limit
        Most branch-and-bound nodes of the restricted MILP. None gives it the nodes the work
        budget of the exact MIP of :func:`schedule_openpit_dbs` buys, 200 at least.

    Returns
    -------
    StockpileScheduleResult
        Periods, routing fractions, bin flows and mixed grades, and the value bracket.

    Raises
    ------
    InvalidInput
        Bad arrays or specifications, cyclic precedence, fixed periods that break precedence,
        ``restricted_milp`` with ``period`` or with an unknown name, or a memory need above
        the budget.
    MissingColumn
        A destination, stockpile, capacity, or blending bound names an attribute not given.
    InfeasibleSchedule
        The hard capacity, stockpile, or blending rows admit no routing.

    Examples
    --------
    >>> import minescheduling as ms
    >>> model = ms.datasets.synthetic_section(6, 3, seed=3)
    >>> arcs = ms.datasets.cone_arcs(model["count"])
    >>> horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> pile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=1.0)
    >>> caps = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[2000.0] * 3)]
    >>> res = ms.schedule_openpit_stockpiles_blending(arcs, horizon, dests, [pile], caps, block_model=model)
    >>> res.v_bin <= res.v_true_of_binned_plan <= res.v_bin + res.delta_v_bound + 1e-6
    True
    """
    _check_inputs(horizon, destinations, capacities)
    for s in stockpiles:
        if not isinstance(s, _ext.StockpileSpec):
            raise InvalidInput(f"stockpiles must hold StockpileSpec objects; got {type(s).__name__}")
    for b in blending:
        if not isinstance(b, _ext.BlendingConstraint):
            raise InvalidInput(f"blending must hold BlendingConstraint objects; got {type(b).__name__}")
    needed = needed_attributes(destinations, capacities)
    needed += [s.binning_attribute for s in stockpiles] + [b.attribute for b in blending]
    blocks = read_blocks(
        block_model=block_model,
        density_column=density_column,
        coords=coords,
        tonnes=tonnes,
        attributes=attributes,
        needed=list(dict.fromkeys(needed)),
    )
    n = len(blocks.tonnes)
    fixed = None
    if period is not None:
        p = np.asarray(period)
        if p.shape != (n,) or p.dtype.kind not in "iu":
            raise InvalidInput(f"period must be an integer array of shape ({n},); got {p.shape} {p.dtype}")
        fixed = np.ascontiguousarray(p, dtype=np.int32)
    if not isinstance(run_mixing_pass, (bool, np.bool_)):
        raise InvalidInput(f"run_mixing_pass must be a bool; got {run_mixing_pass!r}")
    iters = _optional_count(slp_max_iters, "slp_max_iters")
    if restricted_milp is not None and not isinstance(restricted_milp, str):
        raise InvalidInput(f"restricted_milp must be a string or None; got {restricted_milp!r}")
    inner = _ext._schedule_openpit_stockpiles_blending(
        blocks.coords,
        blocks.tonnes,
        blocks.attributes,
        arcs_array(precedence_arcs, n),
        horizon,
        list(destinations),
        list(stockpiles),
        list(capacities),
        list(blending),
        fixed,
        [float(a) for a in alpha_points],
        bool(run_mixing_pass),
        0 if iters is None else iters,
        float(slp_initial_trust_radius),
        float(slp_rel_tol),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
        _toposort_variants(toposort_variants),
        restricted_milp,
        _optional_count(milp_node_limit, "milp_node_limit"),
    )
    return StockpileScheduleResult(inner)

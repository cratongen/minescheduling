"""Rust extension of minescheduling. Import the public names from ``minescheduling``."""

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

__version__: str

class Horizon:
    """Period lengths and end-of-period discount factors.

    Parameters
    ----------
    period_years
        Positive length of every period in years.
    discount_rate
        Annual discount rate ``d >= 0``. The factor of period ``t`` is
        ``(1 + d) ** -tau_t`` with ``tau_t`` the cumulative years at its end.
    geological_risk_rate
        Annual rate of the risk discount factors. None uses ``discount_rate``.
    labels
        Period labels. None gives ``"P1"``, ``"P2"``, and so on.

    Raises
    ------
    InvalidInput
        Empty or non-positive periods, a negative rate, or labels of the wrong length.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.Horizon([1.0, 1.0], discount_rate=0.1).discount_factors.round(4).tolist()
    [0.9091, 0.8264]
    """

    def __init__(
        self,
        period_years: Sequence[float],
        *,
        discount_rate: float,
        geological_risk_rate: float | None = None,
        labels: Sequence[str] | None = None,
    ) -> None: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def period_years(self) -> list[float]: ...
    @property
    def cumulative_years(self) -> NDArray[np.float64]: ...
    @property
    def discount_rate(self) -> float: ...
    @property
    def geological_risk_rate(self) -> float: ...
    @property
    def discount_factors(self) -> NDArray[np.float64]: ...
    @property
    def risk_discount_factors(self) -> NDArray[np.float64]: ...
    @property
    def labels(self) -> list[str]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> Horizon: ...

class DestinationRule:
    """A destination and its value function.

    A processing destination (``"mill"`` or ``"leach"``) values a block of ``t`` tonnes
    and grade ``g`` at ``t * (g * recovery * net_price - processing_cost_per_t -
    mining_cost_per_t)``; ``"waste"`` at ``-t * (mining_cost_per_t +
    processing_cost_per_t)``.

    Parameters
    ----------
    name
        Unique destination name.
    kind
        ``"mill"``, ``"leach"``, or ``"waste"``.
    metal_attribute
        Grade attribute of a processing destination.
    recovery
        Metallurgical recovery in [0, 1].
    net_price
        Price net of selling costs per unit of grade times tonne.
    processing_cost_per_t, mining_cost_per_t
        Non-negative costs per tonne.

    Raises
    ------
    InvalidInput
        Unknown kind, a processing destination without a metal attribute, or a value out of range.
    """

    def __init__(
        self,
        name: str,
        kind: str,
        *,
        metal_attribute: str | None = None,
        recovery: float = 1.0,
        net_price: float = 0.0,
        processing_cost_per_t: float = 0.0,
        mining_cost_per_t: float = 0.0,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def metal_attribute(self) -> str | None: ...
    @property
    def recovery(self) -> float: ...
    @property
    def net_price(self) -> float: ...
    @property
    def processing_cost_per_t(self) -> float: ...
    @property
    def mining_cost_per_t(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> DestinationRule: ...

class CapacityLimit:
    """Per-period limits on mined tonnes, destination tonnes, or processed metal.

    Parameters
    ----------
    name
        Row name used in reports and errors.
    target
        ``"total_tonnes"``, ``"destination_tonnes:<name>"``, or ``"metal:<attr>"``
        (metal contained in blocks sent to processing destinations).
    upper
        Upper limit of every period; None leaves a period unbounded.
    lower
        Optional hard lower limit of every period; None entries mean no limit.

    Raises
    ------
    InvalidInput
        Wrong lengths, negative limits, a lower limit above the upper, or an unknown target.
    """

    def __init__(
        self,
        name: str,
        target: str,
        *,
        upper: Sequence[float | None],
        lower: Sequence[float | None] | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def target(self) -> str: ...
    @property
    def upper(self) -> list[float | None]: ...
    @property
    def lower(self) -> list[float | None] | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> CapacityLimit: ...

class _OpenPitSchedule:
    """Rust-side schedule; ``minescheduling.OpenPitScheduleResult`` wraps it."""

    @property
    def destinations(self) -> list[DestinationRule]: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def coords(self) -> NDArray[np.float64]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def value(self) -> NDArray[np.float64]: ...
    @property
    def period(self) -> NDArray[np.int32]: ...
    @property
    def destination(self) -> NDArray[np.int32]: ...
    @property
    def lp_fractions(self) -> NDArray[np.float64]: ...
    @property
    def expected_extraction_time(self) -> NDArray[np.float64]: ...
    @property
    def npv(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def master_lower_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def bz_iterations(self) -> int: ...
    @property
    def method(self) -> str: ...
    @property
    def mip_status(self) -> str | None: ...
    @property
    def toposort_threshold(self) -> float: ...
    @property
    def seed(self) -> int: ...
    @property
    def horizon(self) -> Horizon: ...
    @property
    def destination_names(self) -> list[str]: ...
    @property
    def attribute_names(self) -> list[str]: ...
    def attribute(self, name: str) -> NDArray[np.float64]: ...
    def summary(self) -> dict[str, NDArray[np.float64]]: ...
    def verify_balance(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _OpenPitSchedule: ...

class PhaseDesignResult:
    """Nested pushback phases from a schedule's expected extraction times.

    Attributes
    ----------
    phase_id
        Phase of every block, -1 outside every phase.
    thresholds
        Largest quantized expected extraction time of each clustered phase.
    phase_tonnes
        Tonnes of each phase after the width rule (and component splitting).
    parent_phase
        Clustered phase of each final phase; the identity unless components were split.
    component_tonnes
        Tonnes of the connected components of each clustered phase increment, ordered by
        tonnage-weighted mean expected extraction time.
    deferred_tonnes
        Tonnes the width rule moved to a later phase (counted once per move).
    width_loss_tonnes
        Tonnes the width rule pushed out of the last phase.
    width_loss_value
        Undiscounted best-destination value of those blocks (the mean over realization
        schedules, or the expected value of a stochastic schedule).
    empty_phases
        Clustered phases the width rule emptied. They get no phase id, and the later phases
        move up one id.
    width_mip_optimal
        With the exact width MIP, whether every bench MIP was proven optimal; None when the
        morphological opening ran.
    clustering_cost
        Tonnage-weighted within-phase variance of the clustering.
    v_lp, v_dbs
        LP upper bound and NPV of the schedule the phases come from (means over realization
        schedules; LP bound and objective of a stochastic schedule).
    v_sd_undesigned
        Phase-bench schedule NPV of the clustered phases before the width rule, under the
        schedule's own capacities; NaN when that panel problem is infeasible. At most v_lp.
    v_sd_undesigned_k_pm1
        The same with K - 1 and K + 1 clustered phases; NaN where that count is out of
        range, admits no split within the tonnage bounds, or is infeasible.
    """

    @property
    def phase_id(self) -> NDArray[np.int32]: ...
    @property
    def thresholds(self) -> NDArray[np.float64]: ...
    @property
    def phase_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def num_phases(self) -> int: ...
    @property
    def deferred_tonnes(self) -> float: ...
    @property
    def width_loss_tonnes(self) -> float: ...
    @property
    def width_loss_value(self) -> float: ...
    @property
    def empty_phases(self) -> NDArray[np.int64]: ...
    @property
    def width_mip_optimal(self) -> bool | None: ...
    @property
    def clustering_cost(self) -> float: ...
    @property
    def v_lp(self) -> float: ...
    @property
    def v_dbs(self) -> float: ...
    @property
    def v_sd_undesigned(self) -> float: ...
    @property
    def v_sd_undesigned_k_pm1(self) -> tuple[float, float]: ...
    @property
    def parent_phase(self) -> NDArray[np.int32]: ...
    @property
    def component_tonnes(self) -> list[NDArray[np.float64]]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> PhaseDesignResult: ...

class _PhaseBenchmark:
    @property
    def v_lp(self) -> float: ...
    @property
    def v_lp_design(self) -> float: ...
    @property
    def v_sd(self) -> float: ...
    @property
    def v_lp_design_ns(self) -> float: ...
    @property
    def v_ns(self) -> float: ...
    @property
    def design_effect(self) -> float: ...
    @property
    def bench_lag(self) -> int: ...
    @property
    def design_blocks(self) -> NDArray[np.int64]: ...
    @property
    def nested_shell_blocks(self) -> NDArray[np.int64]: ...
    @property
    def design_tonnes(self) -> float: ...
    @property
    def nested_shell_tonnes(self) -> float: ...
    @property
    def design_schedule(self) -> _OpenPitSchedule | None: ...
    @property
    def nested_shell_schedule(self) -> _OpenPitSchedule | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _PhaseBenchmark: ...

class RateEntry:
    """An advance or production rate for the activities a filter selects.

    Parameters
    ----------
    filter_expr
        Boolean expression over the fields ``kind``, ``level``, ``id``, and ``quantity``,
        with comparisons ``== != < <= > >=``, ``and``, ``or``, ``not``, parentheses, and
        ``true``. Kinds are ``'decline'``, ``'access'``, ``'drive'``, ``'stope'``, and
        ``'backfill'`` (aliases ``'level_access'``, ``'ore_drive'``,
        ``'stope_production'``, ``'fill'``). The first matching entry applies.
    rate_per_year
        Metres, tonnes, or cubic metres per year, scaled by each period's length.
    rate_per_period
        The same per period, whatever its length. Give exactly one of the two rates.

    Raises
    ------
    InvalidInput
        A filter that does not parse, an unknown field or kind, or not exactly one
        finite positive rate.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.RateEntry("kind == 'drive' and level <= -300", rate_per_period=120.0).rate_per_period
    120.0
    """

    def __init__(
        self, filter_expr: str, rate_per_year: float | None = None, *, rate_per_period: float | None = None
    ) -> None: ...
    @property
    def filter_expr(self) -> str: ...
    @property
    def rate_per_year(self) -> float | None: ...
    @property
    def rate_per_period(self) -> float | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> RateEntry: ...

class UndergroundCapacity:
    """Per-period limits of an underground activity schedule.

    Parameters
    ----------
    development_metres
        Metres of decline, access, and drive advance in each period; None entries (or a
        None list) leave a period unlimited.
    hoisting_tonnes
        Stope production tonnes in each period.
    backfill_m3
        Backfill placed in each period, in cubic metres.
    max_active_stopes_per_level
        Largest number of stopes producing on one level in the same period.

    Raises
    ------
    InvalidInput
        A negative or non-finite limit. A list whose length differs from the horizon is
        rejected when the schedule runs.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.UndergroundCapacity(hoisting_tonnes=[60000.0, None]).hoisting_tonnes
    [60000.0, None]
    """

    def __init__(
        self,
        development_metres: Sequence[float | None] | None = None,
        hoisting_tonnes: Sequence[float | None] | None = None,
        backfill_m3: Sequence[float | None] | None = None,
        max_active_stopes_per_level: int | None = None,
    ) -> None: ...
    @property
    def development_metres(self) -> list[float | None] | None: ...
    @property
    def hoisting_tonnes(self) -> list[float | None] | None: ...
    @property
    def backfill_m3(self) -> list[float | None] | None: ...
    @property
    def max_active_stopes_per_level(self) -> int | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> UndergroundCapacity: ...

class _UndergroundSchedule:
    """Rust-side activity schedule; ``minescheduling.UndergroundActivityScheduleResult`` wraps it."""

    @property
    def num_activities(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def num_dev(self) -> int: ...
    @property
    def num_stopes(self) -> int: ...
    @property
    def activity_id(self) -> NDArray[np.uint32]: ...
    @property
    def external_id(self) -> NDArray[np.uint32]: ...
    @property
    def activity_kind(self) -> NDArray[np.uint8]: ...
    @property
    def level(self) -> NDArray[np.int32]: ...
    @property
    def quantity(self) -> NDArray[np.float64]: ...
    @property
    def net_value(self) -> NDArray[np.float64]: ...
    @property
    def is_primary_stope(self) -> NDArray[np.bool_]: ...
    @property
    def start_period(self) -> NDArray[np.int32]: ...
    @property
    def finish_period(self) -> NDArray[np.int32]: ...
    @property
    def progress_fractions(self) -> NDArray[np.float64]: ...
    @property
    def rate_fractions(self) -> NDArray[np.float64]: ...
    @property
    def early_start(self) -> NDArray[np.float64]: ...
    @property
    def late_start(self) -> NDArray[np.float64]: ...
    @property
    def total_float(self) -> NDArray[np.float64]: ...
    @property
    def precedence_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def arc_lag_periods(self) -> NDArray[np.uint16]: ...
    @property
    def arc_rule(self) -> list[str]: ...
    @property
    def npv(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def method(self) -> str: ...
    @property
    def mip_status(self) -> str | None: ...
    @property
    def seed(self) -> int: ...
    @property
    def horizon(self) -> Horizon: ...
    @property
    def capacities(self) -> UndergroundCapacity: ...
    @property
    def attribute_names(self) -> list[str]: ...
    def attribute(self, name: str) -> NDArray[np.float64]: ...
    def summary(self) -> dict[str, NDArray[np.float64]]: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _UndergroundSchedule: ...

class LaneConfig:
    """Prices, costs, capacities, and discounting of Lane's cut-off model.

    Grades are metal units per tonne, prices are per metal unit, and capacities are per
    year. Every argument is keyword-only.

    Parameters
    ----------
    price, selling_cost
        Metal price and selling cost per metal unit; ``price > selling_cost``.
    milling_cost_per_t, mining_cost_per_t
        Cost per tonne milled and per tonne of rock mined.
    fixed_cost_per_year
        Time cost ``F`` per year.
    recovery
        Mill recovery in (0, 1].
    mining_capacity_tpy
        Finite rock tonnes per year ``M``.
    milling_capacity_tpy, refining_capacity_py
        Ore tonnes ``H`` and metal units ``K`` per year; ``inf`` for no limit.
    discount_rate
        Annual discount rate ``d >= 0``.

    Raises
    ------
    InvalidInput
        Negative or non-finite costs, ``price <= selling_cost``, recovery outside (0, 1], or
        non-positive capacities.

    Examples
    --------
    >>> import minescheduling as ms
    >>> cfg = ms.LaneConfig(price=10.0, selling_cost=1.0, milling_cost_per_t=4.0, mining_cost_per_t=1.0,
    ...                     fixed_cost_per_year=50.0, recovery=0.9, mining_capacity_tpy=100.0,
    ...                     milling_capacity_tpy=50.0, refining_capacity_py=float("inf"), discount_rate=0.1)
    >>> cfg.milling_capacity_tpy
    50.0
    """

    def __init__(
        self,
        *,
        price: float,
        selling_cost: float,
        milling_cost_per_t: float,
        mining_cost_per_t: float,
        fixed_cost_per_year: float,
        recovery: float,
        mining_capacity_tpy: float,
        milling_capacity_tpy: float,
        refining_capacity_py: float,
        discount_rate: float,
    ) -> None: ...
    @property
    def price(self) -> float: ...
    @property
    def selling_cost(self) -> float: ...
    @property
    def milling_cost_per_t(self) -> float: ...
    @property
    def mining_cost_per_t(self) -> float: ...
    @property
    def fixed_cost_per_year(self) -> float: ...
    @property
    def recovery(self) -> float: ...
    @property
    def mining_capacity_tpy(self) -> float: ...
    @property
    def milling_capacity_tpy(self) -> float: ...
    @property
    def refining_capacity_py(self) -> float: ...
    @property
    def discount_rate(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> LaneConfig: ...

class _LaneCutoffSchedule:
    """Rust result of ``optimize_lane_cutoffs``; use ``LaneCutoffSchedule``."""

    def columns(self) -> list[tuple[str, NDArray[np.float64]]]: ...
    @property
    def config(self) -> LaneConfig: ...
    @property
    def npv_dp(self) -> float: ...
    @property
    def npv_lane_fixed_point(self) -> float: ...
    @property
    def npv_lane_one_pass(self) -> float: ...
    @property
    def npv_breakeven(self) -> float: ...
    @property
    def mine_life_years_dp(self) -> float: ...
    @property
    def lane_iterations(self) -> int: ...
    @property
    def lane_converged(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _LaneCutoffSchedule: ...

class StockpileSpec:
    """A grade-binned stockpile.

    Blocks whose binning grade lies in ``[min_grade, max_grade]`` may enter it. Bins come
    from ``bin_edges`` or are cut from the eligible blocks by ``edge_method`` (``"dp"``, the
    least ``sum_j h_j m_j``, or ``"quantile"``). Stockpiled tonnes pay the mining cost of the
    first reclaim destination when mined, ``holding_cost_per_t`` per tonne of closing
    inventory each period, and ``reclaim_cost_per_t`` plus the destination's processing cost
    when reclaimed.

    Parameters
    ----------
    name
        Unique name, distinct from every destination.
    binning_attribute
        Attribute the bins split.
    num_bins
        Number of bins when ``bin_edges`` is None.
    bin_edges
        Increasing edges ``a_0 < ... < a_J``.
    edge_method
        ``"dp"`` or ``"quantile"``.
    min_grade, max_grade
        Eligible grade range. None for ``min_grade`` is the grade at which reclaiming to
        the cheapest matching reclaim destination pays; None for ``max_grade`` is no limit.
    max_capacity_tonnes
        Closing inventory limit; None for no limit.
    holding_cost_per_t, reclaim_cost_per_t
        Costs per tonne.
    reclaim_destinations
        Processing destinations it feeds.

    Raises
    ------
    InvalidInput
        Empty names, ``num_bins < 1``, edges that do not increase, negative costs or
        capacity, or no reclaim destination.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.StockpileSpec("lg", "cu", num_bins=3).num_bins
    3
    """

    def __init__(
        self,
        name: str,
        binning_attribute: str,
        *,
        num_bins: int = 4,
        bin_edges: Sequence[float] | None = None,
        edge_method: str = "dp",
        min_grade: float | None = None,
        max_grade: float | None = None,
        max_capacity_tonnes: float | None = None,
        holding_cost_per_t: float = 0.0,
        reclaim_destinations: Sequence[str] = ("mill",),
        reclaim_cost_per_t: float = 0.5,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def binning_attribute(self) -> str: ...
    @property
    def num_bins(self) -> int: ...
    @property
    def bin_edges(self) -> list[float] | None: ...
    @property
    def edge_method(self) -> str: ...
    @property
    def min_grade(self) -> float | None: ...
    @property
    def max_grade(self) -> float | None: ...
    @property
    def max_capacity_tonnes(self) -> float | None: ...
    @property
    def holding_cost_per_t(self) -> float: ...
    @property
    def reclaim_destinations(self) -> list[str]: ...
    @property
    def reclaim_cost_per_t(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> StockpileSpec: ...

class BlendingConstraint:
    """Head-grade bounds on the feed of a processing destination.

    The feed is the direct tonnes plus the reclaimed tonnes. A hard bound
    ``G_min <= A / P <= G_max`` enters as ``A - G_min P >= 0`` and ``A - G_max P <= 0``;
    with ``soft_penalty_per_unit`` each side gets a deviation priced at that penalty per
    unit of attribute mass, discounted.

    Parameters
    ----------
    destination
        Processing destination name.
    attribute
        Attribute the bounds apply to.
    min_grade, max_grade
        A float for every period, a sequence with one entry (None for no bound) per period,
        or None.
    soft_penalty_per_unit
        Positive penalty that makes the bounds soft; None keeps them hard.

    Raises
    ------
    InvalidInput
        No bound given, or a penalty that is not positive.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.BlendingConstraint("mill", "as_ppm", max_grade=200.0).max_grade
    [200.0]
    """

    def __init__(
        self,
        destination: str,
        attribute: str,
        *,
        min_grade: float | Sequence[float | None] | None = None,
        max_grade: float | Sequence[float | None] | None = None,
        soft_penalty_per_unit: float | None = None,
    ) -> None: ...
    @property
    def destination(self) -> str: ...
    @property
    def attribute(self) -> str: ...
    @property
    def min_grade(self) -> list[float | None]: ...
    @property
    def max_grade(self) -> list[float | None]: ...
    @property
    def soft_penalty_per_unit(self) -> float | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> BlendingConstraint: ...

class _StockpileSchedule:
    """Rust result of ``schedule_openpit_stockpiles_blending``; use ``StockpileScheduleResult``."""

    @property
    def destinations(self) -> list[DestinationRule]: ...
    @property
    def num_blocks(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def horizon(self) -> Horizon: ...
    @property
    def destination_names(self) -> list[str]: ...
    @property
    def destination_kinds(self) -> list[str]: ...
    @property
    def stockpile_names(self) -> list[str]: ...
    @property
    def sink_names(self) -> list[str]: ...
    @property
    def attribute_names(self) -> list[str]: ...
    def attribute(self, name: str) -> NDArray[np.float64]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def period(self) -> NDArray[np.int32]: ...
    @property
    def routing_fractions(self) -> NDArray[np.float64]: ...
    @property
    def bin_of(self) -> NDArray[np.int32]: ...
    @property
    def bin_edges(self) -> list[NDArray[np.float64]]: ...
    @property
    def bin_lower(self) -> NDArray[np.float64]: ...
    @property
    def bin_upper(self) -> NDArray[np.float64]: ...
    @property
    def bin_inflow_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def bin_reclaim_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def bin_closing_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def mixed_grade(self) -> NDArray[np.float64]: ...
    @property
    def cash_flow(self) -> NDArray[np.float64]: ...
    @property
    def v_bin(self) -> float: ...
    @property
    def v_true_of_binned_plan(self) -> float: ...
    @property
    def delta_v_bound(self) -> float: ...
    @property
    def v_mix(self) -> float | None: ...
    @property
    def v_mix_upper_bound(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def method(self) -> str: ...
    @property
    def toposort_threshold(self) -> float | None: ...
    @property
    def toposort_variant(self) -> int | None: ...
    @property
    def milp_status(self) -> str | None: ...
    @property
    def slp_iterations(self) -> int: ...
    @property
    def slp_accepted(self) -> int: ...
    def verify_balance(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _StockpileSchedule: ...

class LevelOpeningSpec:
    """Levels of an underground mine, their opening capital and access, and their order.

    Parameters
    ----------
    level_id
        Unique level ids; stopes name their level by id. A larger id is higher in the mine.
    capital_cost
        Capital spent in the period the level opens.
    access_metres
        Level access development, counted against the development limit of the opening
        period.
    predecessor_levels
        ``(succ, pred)`` level id pairs: ``succ`` opens no earlier than ``pred``.
    max_levels_opened_per_period
        Most levels opened in one period; None for no limit.

    Raises
    ------
    InvalidInput
        Lengths that differ, a negative or non-finite value, a repeated id, an unknown id in
        ``predecessor_levels``, or a cycle in the level order.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.LevelOpeningSpec([0, 1], [1e6, 2e6], [300.0, 300.0], [(1, 0)]).predecessor_levels
    [(1, 0)]
    """

    def __init__(
        self,
        level_id: Sequence[int],
        capital_cost: Sequence[float],
        access_metres: Sequence[float],
        predecessor_levels: Sequence[tuple[int, int]] = ...,
        *,
        max_levels_opened_per_period: int | None = None,
    ) -> None: ...
    @property
    def level_id(self) -> list[int]: ...
    @property
    def capital_cost(self) -> list[float]: ...
    @property
    def access_metres(self) -> list[float]: ...
    @property
    def predecessor_levels(self) -> list[tuple[int, int]]: ...
    @property
    def max_levels_opened_per_period(self) -> int | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> LevelOpeningSpec: ...

class _UndergroundStrategicSchedule:
    """Rust-side strategic schedule; ``minescheduling.UndergroundStrategicScheduleResult`` wraps it."""

    @property
    def num_stopes(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def num_levels(self) -> int: ...
    @property
    def stope_id(self) -> NDArray[np.uint32]: ...
    @property
    def stope_level(self) -> NDArray[np.int32]: ...
    @property
    def stope_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def stope_coords(self) -> NDArray[np.float64]: ...
    @property
    def stope_mining_cost(self) -> NDArray[np.float64]: ...
    @property
    def stope_backfill_cost(self) -> NDArray[np.float64]: ...
    @property
    def stope_backfill_m3(self) -> NDArray[np.float64]: ...
    @property
    def stope_drive_metres(self) -> NDArray[np.float64]: ...
    @property
    def stope_cure_lag_periods(self) -> NDArray[np.uint16]: ...
    @property
    def is_primary(self) -> NDArray[np.bool_]: ...
    @property
    def stope_period(self) -> NDArray[np.int32]: ...
    @property
    def fill_period(self) -> NDArray[np.int32]: ...
    @property
    def level_id(self) -> NDArray[np.int32]: ...
    @property
    def level_open_period(self) -> NDArray[np.int32]: ...
    @property
    def stope_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def arc_lag_periods(self) -> NDArray[np.uint16]: ...
    @property
    def routing(self) -> _StockpileSchedule: ...
    @property
    def npv(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def exact_optimal(self) -> bool: ...
    @property
    def method(self) -> str: ...
    @property
    def mip_status(self) -> str | None: ...
    @property
    def seed(self) -> int: ...
    @property
    def drive_cost_per_m(self) -> float: ...
    @property
    def max_active_levels_per_period(self) -> int | None: ...
    @property
    def horizon(self) -> Horizon: ...
    @property
    def levels(self) -> LevelOpeningSpec: ...
    @property
    def capacities(self) -> UndergroundCapacity: ...
    @property
    def attribute_names(self) -> list[str]: ...
    def attribute(self, name: str) -> NDArray[np.float64]: ...
    def summary(self) -> dict[str, NDArray[Any]]: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _UndergroundStrategicSchedule: ...

def _cluster_1d(
    values: Sequence[float], masses: Sequence[float], k: int, lower: float, upper: float
) -> tuple[list[int], float]:
    """Least tonnage-weighted variance split of strictly increasing values into k contiguous groups.

    Returns the exclusive end index of each group and the cost. Raises InvalidInput when no
    split keeps every group's mass within [lower, upper].
    """

def _schedule_openpit_dbs(
    coords: NDArray[np.float64],
    tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    arcs: NDArray[np.int64],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    capacities: Sequence[CapacityLimit],
    sinking_rate: int | None,
    bz_rel_tol: float,
    bz_max_iters: int,
    alpha_points: Sequence[float],
    window_periods: int,
    max_window_free_vars: int,
    exact_threshold_block_periods: int,
    max_memory_bytes: int | None,
    seed: int,
    toposort_variants: Sequence[int | tuple[str, str, bool, bool, bool, bool]],
    capacity_probing: bool = False,
    diamond_cuts: bool = False,
) -> _OpenPitSchedule: ...
def _generate_schedule_phases(
    schedules: Sequence[_OpenPitSchedule],
    stochastic: _StochasticSchedule | None,
    arcs: NDArray[np.int64],
    tonnes: NDArray[np.float64] | None,
    count: tuple[int, int, int],
    size: tuple[float, float, float],
    index: NDArray[np.uint64] | None,
    min_mining_width_m: float,
    min_pushback_width_m: float,
    num_phases: int | None,
    lower: float,
    upper: float,
    split_components: bool,
    bench_lag: int,
    exact_width_mip: bool,
) -> PhaseDesignResult: ...
def _benchmark_designed_phases(
    schedule: _OpenPitSchedule,
    arcs: NDArray[np.int64],
    design_phase: NDArray[np.int32],
    design_fraction: NDArray[np.float64],
    shell_phase: NDArray[np.int32],
    shell_fraction: NDArray[np.float64],
    bench_lag: int,
) -> _PhaseBenchmark: ...
def _schedule_phase_benches(
    phase_id: NDArray[np.int32],
    coords: NDArray[np.float64],
    tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    arcs: NDArray[np.int64],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    capacities: Sequence[CapacityLimit],
    bench_lag: int,
    sinking_rate: int | None,
    exact_threshold_block_periods: int,
    max_memory_bytes: int | None,
    seed: int,
    bin_sequence: NDArray[np.int32] | None = None,
    capacity_probing: bool = False,
    diamond_cuts: bool = False,
) -> _OpenPitSchedule: ...
def _colour_primary_secondary_stopes(
    num_stopes: int, shared_faces: NDArray[np.int64], strike_order: NDArray[np.float64] | None
) -> NDArray[np.bool_]: ...
def _schedule_underground_activities(
    horizon: Horizon,
    rate_table: Sequence[RateEntry],
    capacities: UndergroundCapacity,
    dev_segment_id: NDArray[np.int64],
    dev_kind: NDArray[np.int64],
    dev_level: NDArray[np.int64],
    dev_length_m: NDArray[np.float64],
    dev_cost_per_m: NDArray[np.float64],
    dev_arcs: NDArray[np.int64],
    stope_id: NDArray[np.int64],
    stope_level: NDArray[np.int64],
    stope_tonnes: NDArray[np.float64],
    stope_net_value: NDArray[np.float64],
    stope_backfill_m3: NDArray[np.float64],
    stope_backfill_cost: NDArray[np.float64],
    stope_cure_lag_periods: NDArray[np.int64],
    attributes: Mapping[str, NDArray[np.float64]],
    dev_to_stope_arcs: NDArray[np.int64],
    shared_faces: NDArray[np.int64],
    vertical_arcs: NDArray[np.int64],
    primary_flags: NDArray[np.bool_] | None,
    level_progression: Sequence[str],
    alpha_points: Sequence[float],
    max_window_free_vars: int,
    node_limit: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _UndergroundSchedule: ...
def _optimize_lane_cutoffs(
    tonnes: NDArray[np.float64], grades: NDArray[np.float64], config: LaneConfig, num_steps: int
) -> _LaneCutoffSchedule: ...
def _bin_edges(
    grades: NDArray[np.float64], tonnes: NDArray[np.float64], num_bins: int, method: str
) -> tuple[list[float], float]: ...
def _schedule_openpit_stockpiles_blending(
    coords: NDArray[np.float64],
    tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    arcs: NDArray[np.int64],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    stockpiles: Sequence[StockpileSpec],
    capacities: Sequence[CapacityLimit],
    blending: Sequence[BlendingConstraint],
    period: NDArray[np.int32] | None,
    alpha_points: Sequence[float],
    run_mixing_pass: bool,
    slp_max_iters: int,
    slp_initial_trust_radius: float,
    slp_rel_tol: float,
    max_memory_bytes: int | None,
    seed: int,
    toposort_variants: Sequence[int | tuple[str, str, bool, bool, bool, bool]],
    restricted_milp: str | None = None,
    milp_node_limit: int | None = None,
) -> _StockpileSchedule: ...
def _schedule_underground_strategic(
    horizon: Horizon,
    levels: LevelOpeningSpec,
    capacities: UndergroundCapacity,
    destinations: Sequence[DestinationRule],
    stockpiles: Sequence[StockpileSpec],
    destination_limits: Sequence[CapacityLimit],
    blending: Sequence[BlendingConstraint],
    stope_id: NDArray[np.int64],
    stope_coords: NDArray[np.float64],
    stope_level: NDArray[np.int64],
    stope_tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    stope_mining_cost_per_t: NDArray[np.float64],
    stope_backfill_m3: NDArray[np.float64],
    stope_backfill_cost_per_m3: NDArray[np.float64],
    stope_drive_metres: NDArray[np.float64],
    stope_cure_lag_periods: NDArray[np.int64],
    shared_faces: NDArray[np.int64],
    vertical_arcs: NDArray[np.int64],
    primary_flags: NDArray[np.bool_] | None,
    level_progression: Sequence[str],
    max_active_levels_per_period: int | None,
    drive_cost_per_m: float,
    run_mixing_pass: bool,
    exact_threshold_stope_periods: int,
    window_periods: int,
    max_window_free_vars: int,
    alpha_points: Sequence[float],
    node_limit: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _UndergroundStrategicSchedule: ...

class TargetDeviationRow:
    """A soft periodic target of the stochastic schedule, penalized per unit of deviation.

    Parameters
    ----------
    name
        Row name, unique among the rows.
    kind
        ``"total_tonnes"``, ``"ore_tonnes:<destination>"``, ``"metal:<attribute>"`` (contained
        metal sent to processing destinations), ``"grade:<destination>:<attribute>"``
        (tonnage-weighted head grade), or ``"attribute:<attribute>"`` (tonnes times the
        attribute summed over the mined units, for example truck hours from hours per tonne)
        and ``"attribute:<attribute>:<destination>"`` (the same over the units sent to the
        destination).
    lower, upper
        Per-period bounds (length T, None entries are open). At least one side must be given,
        except on a smooth row, which takes neither.
    shortfall_penalty, surplus_penalty
        Cost per unit of deviation below ``lower`` and above ``upper``; for grade rows per
        tonne times grade unit, and required. None on a tonnes, metal, or attribute row derives
        the cost from the problem scale. A smooth row needs at least one, and the other is 0.
    auto_penalty_weight
        Multiplier of a derived penalty. None is 1.
    smooth
        Penalize the change of the quantity between consecutive periods instead of the
        distance to a band: from the second period on, the rise over the period before costs
        ``surplus_penalty`` per unit and the fall costs ``shortfall_penalty``. Not for grade
        rows, and not with stockpiles.

    Raises
    ------
    InvalidInput
        An unknown kind, no bound, a negative or non-finite bound or penalty, lower above
        upper, or a smooth row that is a grade row, has bounds, or has no penalty.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.TargetDeviationRow("mill", "ore_tonnes:mill", upper=[100.0, 100.0], surplus_penalty=5.0).kind
    'ore_tonnes:mill'
    >>> ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=50.0).smooth
    True
    """

    def __init__(
        self,
        name: str,
        kind: str,
        *,
        lower: Sequence[float | None] | None = None,
        upper: Sequence[float | None] | None = None,
        shortfall_penalty: float | None = None,
        surplus_penalty: float | None = None,
        auto_penalty_weight: float | None = None,
        smooth: bool = False,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def lower(self) -> list[float | None] | None: ...
    @property
    def upper(self) -> list[float | None] | None: ...
    @property
    def shortfall_penalty(self) -> float | None: ...
    @property
    def surplus_penalty(self) -> float | None: ...
    @property
    def auto_penalty_weight(self) -> float | None: ...
    @property
    def smooth(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> TargetDeviationRow: ...

class PeriodCvarConfig:
    """Lower-tail CVaR of period cash flow, as an objective term and optional floors.

    Parameters
    ----------
    alpha
        Tail probability in (0, 1]; 1 gives the expected value.
    weight
        Weight ``w`` in [0, 1) of ``sum_t CVaR_alpha(CF_t)`` against the expected cash flow.
    floor_per_period
        Minimum CVaR per period (length T, None entries are open).

    Raises
    ------
    InvalidInput
        alpha or weight out of range, or a non-finite floor.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.PeriodCvarConfig(0.2, weight=0.5).alpha
    0.2
    """

    def __init__(
        self,
        alpha: float = 0.1,
        *,
        weight: float = 0.0,
        floor_per_period: Sequence[float | None] | None = None,
    ) -> None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def weight(self) -> float: ...
    @property
    def floor_per_period(self) -> list[float | None] | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> PeriodCvarConfig: ...

class _StochasticSchedule:
    @property
    def num_units(self) -> int: ...
    @property
    def num_scenarios(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def horizon(self) -> Horizon: ...
    @property
    def destination_names(self) -> list[str]: ...
    @property
    def destination_processing(self) -> list[bool]: ...
    @property
    def row_names(self) -> list[str]: ...
    @property
    def row_is_grade(self) -> list[bool]: ...
    @property
    def probabilities(self) -> NDArray[np.float64]: ...
    @property
    def destination_stage(self) -> str: ...
    @property
    def period_cvar_config(self) -> PeriodCvarConfig | None: ...
    @property
    def period(self) -> NDArray[np.int32]: ...
    @property
    def destination(self) -> NDArray[np.int32]: ...
    @property
    def expected_value(self) -> NDArray[np.float64]: ...
    @property
    def recourse_value(self) -> NDArray[np.float64]: ...
    @property
    def first_stage_value(self) -> NDArray[np.float64]: ...
    @property
    def y_lp(self) -> NDArray[np.float64]: ...
    @property
    def objective(self) -> float: ...
    @property
    def expected_npv(self) -> float: ...
    @property
    def expected_deviation_penalty(self) -> float: ...
    @property
    def cvar_term(self) -> float: ...
    @property
    def period_objective(self) -> NDArray[np.float64]: ...
    @property
    def period_cash_flow(self) -> NDArray[np.float64]: ...
    @property
    def period_cvar(self) -> NDArray[np.float64]: ...
    @property
    def period_var(self) -> NDArray[np.float64]: ...
    @property
    def mined_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def destination_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def destination_metal(self) -> NDArray[np.float64]: ...
    @property
    def row_a(self) -> NDArray[np.float64]: ...
    @property
    def row_b(self) -> NDArray[np.float64]: ...
    @property
    def surplus(self) -> NDArray[np.float64]: ...
    @property
    def shortfall(self) -> NDArray[np.float64]: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def master_lower_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def bz_iterations(self) -> int: ...
    @property
    def bz_cells(self) -> int: ...
    @property
    def value_of_recourse_information(self) -> float | None: ...
    @property
    def resolved_penalties(self) -> dict[str, tuple[float, float]]: ...
    @property
    def warnings(self) -> list[tuple[int, str, str]]: ...
    @property
    def method(self) -> str: ...
    @property
    def mip_status(self) -> str | None: ...
    @property
    def toposort_threshold(self) -> float: ...
    @property
    def seed(self) -> int: ...
    @property
    def attribute_names(self) -> list[str]: ...
    @property
    def stockpile_names(self) -> list[str]: ...
    @property
    def bin_edges(self) -> list[list[float]]: ...
    @property
    def max_bins(self) -> int: ...
    @property
    def stockpile_fraction(self) -> NDArray[np.float64]: ...
    @property
    def bin_inflow_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def bin_closing_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def bin_reclaim_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def bin_inflow_metal(self) -> NDArray[np.float64]: ...
    @property
    def bin_closing_metal(self) -> NDArray[np.float64]: ...
    @property
    def v_bin(self) -> NDArray[np.float64]: ...
    @property
    def v_true(self) -> NDArray[np.float64]: ...
    @property
    def delta_v_bound(self) -> NDArray[np.float64]: ...
    @property
    def scenario_ids(self) -> list[int]: ...
    @property
    def scenario_warnings(self) -> list[tuple[int, str, str]]: ...
    def provenance_json(self) -> str: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _StochasticSchedule: ...

def _schedule_stochastic(
    num_units: int,
    num_scenarios: int,
    arcs: NDArray[np.int64],
    arc_lag_periods: NDArray[np.int64] | None,
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    target_rows: Sequence[TargetDeviationRow],
    tonnes: NDArray[np.float64] | None,
    realizations: Mapping[str, NDArray[np.float64]],
    domains: NDArray[np.int32] | None,
    chunk_supplier: Any,
    attribute_names: Sequence[str],
    scenario_probabilities: Sequence[float] | None,
    period_cvar: PeriodCvarConfig | None,
    destination_stage: str,
    domain_destinations: Mapping[int, Sequence[str]],
    stockpiles: Sequence[StockpileSpec],
    scenarios: Sequence[int] | None,
    scenario_warnings: Sequence[tuple[int, str, str]],
    chunk_blocks: int,
    bz_rel_tol: float,
    bz_max_iters: int,
    alpha_points: Sequence[float],
    exact_threshold_unit_periods: int,
    node_limit: int,
    perturbations: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _StochasticSchedule: ...
def _evaluate_fixed_schedule(
    num_units: int,
    num_scenarios: int,
    period: NDArray[np.int32],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    target_rows: Sequence[TargetDeviationRow],
    tonnes: NDArray[np.float64] | None,
    realizations: Mapping[str, NDArray[np.float64]],
    domains: NDArray[np.int32] | None,
    chunk_supplier: Any,
    attribute_names: Sequence[str],
    scenario_probabilities: Sequence[float] | None,
    period_cvar: PeriodCvarConfig | None,
    destination_stage: str,
    domain_destinations: Mapping[int, Sequence[str]],
    stockpiles: Sequence[StockpileSpec],
    chunk_blocks: int,
    max_memory_bytes: int | None,
) -> _StochasticSchedule: ...

class _TransitionStudy:
    """Rust result of ``optimize_transition_depth``; use ``TransitionStudyResult``."""

    @property
    def num_candidates(self) -> int: ...
    @property
    def num_scenarios(self) -> int: ...
    @property
    def num_stopes(self) -> int: ...
    @property
    def attribute_names(self) -> list[str]: ...
    @property
    def probabilities(self) -> NDArray[np.float64]: ...
    @property
    def transition_period(self) -> NDArray[np.int64]: ...
    @property
    def transition_capital(self) -> NDArray[np.float64]: ...
    @property
    def op_value(self) -> NDArray[np.float64]: ...
    @property
    def ug_value(self) -> NDArray[np.float64]: ...
    @property
    def expected_npv(self) -> NDArray[np.float64]: ...
    @property
    def npv_by_scenario(self) -> NDArray[np.float64]: ...
    @property
    def best(self) -> int: ...
    @property
    def stope_status(self) -> NDArray[np.int8]: ...
    def balance(self) -> dict[str, NDArray[np.float64]]: ...
    def op_units(self, z: int) -> NDArray[np.uint32]: ...
    def ug_units(self, z: int) -> NDArray[np.uint32]: ...
    def op_schedule(self, z: int) -> _StochasticSchedule: ...
    def ug_schedule(self, z: int) -> _StochasticSchedule | None: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _TransitionStudy: ...

def _optimize_transition_depth(
    num_scenarios: int,
    tonnes: NDArray[np.float64],
    realizations: Mapping[str, NDArray[np.float64]],
    scenario_probabilities: Sequence[float] | None,
    shell_of_block: NDArray[np.int64],
    crown_pillars: NDArray[np.bool_],
    transition_capital: Sequence[float],
    transition_periods: Sequence[int],
    block_arcs: NDArray[np.int64],
    block_cost: NDArray[np.float64] | None,
    stope_of_block: NDArray[np.int64],
    stope_arcs: NDArray[np.int64],
    stope_lags: NDArray[np.int64] | None,
    stope_cost: NDArray[np.float64] | None,
    stope_layouts: NDArray[np.bool_] | None,
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    op_target_rows: Sequence[TargetDeviationRow],
    ug_target_rows: Sequence[TargetDeviationRow],
    chunk_blocks: int,
    bz_rel_tol: float,
    bz_max_iters: int,
    exact_threshold_unit_periods: int,
    node_limit: int,
    perturbations: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _TransitionStudy: ...

class _DumpSchedule:
    """Rust result of ``schedule_waste_dumps``; use ``DumpScheduleResult``."""

    @property
    def num_sources(self) -> int: ...
    @property
    def num_dumps(self) -> int: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def objective(self) -> str: ...
    @property
    def objective_value(self) -> float: ...
    @property
    def bound(self) -> float: ...
    @property
    def status(self) -> str: ...
    @property
    def nodes(self) -> int: ...
    @property
    def flow(self) -> NDArray[np.float64]: ...
    @property
    def rehandle(self) -> NDArray[np.float64]: ...
    @property
    def placed(self) -> NDArray[np.float64]: ...
    @property
    def rehandled(self) -> NDArray[np.float64]: ...
    @property
    def content(self) -> NDArray[np.float64]: ...
    @property
    def open_period(self) -> NDArray[np.int64]: ...
    @property
    def work(self) -> NDArray[np.float64]: ...
    @property
    def total_work(self) -> float: ...
    @property
    def total_deviation(self) -> float: ...
    @property
    def productivity(self) -> float: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _DumpSchedule: ...

def _schedule_waste_dumps(
    volume: NDArray[np.float64],
    capacity: NDArray[np.float64],
    distance: NDArray[np.float64],
    lifts: NDArray[np.int64],
    full_by: NDArray[np.int64],
    stockpile: NDArray[np.bool_],
    rehandle_distance: NDArray[np.float64] | None,
    objective: str,
    balance_weight: float,
    node_limit: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _DumpSchedule: ...

class AvailabilityCalendar:
    """Short-term buckets (months, weeks, shifts), their hours, parent long-term periods, and
    resource availability.

    Parameters
    ----------
    bucket_labels
        One label per bucket.
    bucket_hours
        Positive calendar hours per bucket.
    parent_period_index
        Zero-based long-term period of each bucket, non-decreasing.
    resource_availability
        Fraction in [0, 1] of each bucket a resource works, by resource name; an unlisted
        resource is always available.
    discount_rate_annual
        Annual discount rate; bucket ``b`` is discounted by ``(1 + r) ** -(hours before the end
        of b / 8766)``.
    """

    def __init__(
        self,
        bucket_labels: Sequence[str],
        bucket_hours: Sequence[float],
        parent_period_index: Sequence[int],
        *,
        resource_availability: Mapping[str, Sequence[float]] | None = None,
        discount_rate_annual: float = 0.0,
    ) -> None: ...
    @property
    def num_buckets(self) -> int: ...
    @property
    def bucket_labels(self) -> list[str]: ...
    @property
    def bucket_hours(self) -> NDArray[np.float64]: ...
    @property
    def bucket_years(self) -> NDArray[np.float64]: ...
    @property
    def parent_period_index(self) -> NDArray[np.int32]: ...
    @property
    def discount_rate_annual(self) -> float: ...
    @property
    def discount_factors(self) -> NDArray[np.float64]: ...
    @property
    def resource_availability(self) -> dict[str, list[float]]: ...
    def window(self, parent_period: int) -> tuple[int, int] | None:
        """First and last bucket of a parent period, or None when it has no bucket."""
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> AvailabilityCalendar: ...

class EquipmentRateLimit:
    """A rate limit per bucket: ``hours * availability * max_units_active * nominal_rate_per_hour``.

    Parameters
    ----------
    resource_name
        Resource name looked up in the calendar's availability.
    target
        What the rate measures: ``"total_tonnes"``, ``"destination_tonnes:<name>"``,
        ``"attribute:<name>"`` (sum of tonnes times the attribute), ``"dev_metres"``, or
        ``"backfill_m3"`` (the unit attributes of those names).
    nominal_rate_per_hour
        Non-negative rate of one unit.
    max_units_active
        Units working at once.
    """

    def __init__(
        self, resource_name: str, target: str, nominal_rate_per_hour: float, *, max_units_active: int = 1
    ) -> None: ...
    @property
    def resource_name(self) -> str: ...
    @property
    def target(self) -> str: ...
    @property
    def nominal_rate_per_hour(self) -> float: ...
    @property
    def max_units_active(self) -> int: ...
    def capacity(self, calendar: AvailabilityCalendar) -> NDArray[np.float64]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> EquipmentRateLimit: ...

class ParentPeriodTarget:
    """The units a long-term period mines and the totals its short-term buckets must deliver.

    Parameters
    ----------
    parent_period
        Zero-based long-term period.
    unit_mask
        Boolean array, one entry per unit, True for the units of this period.
    target_ore_tonnes
        Tonnes per destination name that the period's buckets must send there.
    target_metal
        Contained metal per attribute name that the buckets must send to processing.
    strict_reconciliation
        True mines every masked unit inside the period, so bucket totals equal the period's.
    """

    def __init__(
        self,
        parent_period: int,
        unit_mask: NDArray[np.bool_],
        *,
        target_ore_tonnes: Mapping[str, float] | None = None,
        target_metal: Mapping[str, float] | None = None,
        strict_reconciliation: bool = True,
    ) -> None: ...
    @property
    def parent_period(self) -> int: ...
    @property
    def unit_mask(self) -> NDArray[np.bool_]: ...
    @property
    def target_ore_tonnes(self) -> dict[str, float]: ...
    @property
    def target_metal(self) -> dict[str, float]: ...
    @property
    def strict_reconciliation(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> ParentPeriodTarget: ...

class _ShortTermSchedule:
    """Rust result of ``schedule_shortterm``; use ``ShortTermScheduleResult``."""

    @property
    def num_units(self) -> int: ...
    @property
    def num_buckets(self) -> int: ...
    @property
    def calendar(self) -> AvailabilityCalendar: ...
    @property
    def coords(self) -> NDArray[np.float64]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def attribute_names(self) -> list[str]: ...
    def attribute(self, name: str) -> NDArray[np.float64]: ...
    @property
    def destinations(self) -> list[DestinationRule]: ...
    @property
    def destination_names(self) -> list[str]: ...
    @property
    def targets(self) -> list[ParentPeriodTarget]: ...
    @property
    def equipment_limits(self) -> list[EquipmentRateLimit]: ...
    @property
    def precedence_arcs(self) -> NDArray[np.int64]: ...
    @property
    def arc_lag_buckets(self) -> NDArray[np.int64]: ...
    @property
    def bucket(self) -> NDArray[np.int32]: ...
    @property
    def extraction_fractions(self) -> NDArray[np.float64]: ...
    @property
    def routing_fractions(self) -> NDArray[np.float64]: ...
    @property
    def value(self) -> NDArray[np.float64]: ...
    @property
    def limit_usage(self) -> NDArray[np.float64]: ...
    @property
    def limit_capacity(self) -> NDArray[np.float64]: ...
    @property
    def mined_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def destination_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def cash_flow(self) -> NDArray[np.float64]: ...
    @property
    def penalty(self) -> NDArray[np.float64]: ...
    @property
    def parent_reconciliation_error(self) -> dict[str, float]: ...
    @property
    def objective(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def method(self) -> str: ...
    @property
    def mip_status(self) -> str | None: ...
    @property
    def allow_partial_polygons(self) -> bool: ...
    @property
    def seed(self) -> int: ...
    def verify(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _ShortTermSchedule: ...

def _schedule_shortterm(
    coords: NDArray[np.float64],
    tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    arcs: NDArray[np.int64],
    arc_lags: NDArray[np.int64] | None,
    calendar: AvailabilityCalendar,
    destinations: Sequence[DestinationRule],
    limits: Sequence[EquipmentRateLimit],
    blending: Sequence[BlendingConstraint],
    targets: Sequence[ParentPeriodTarget],
    allow_partial: bool,
    node_limit: int | None,
    max_memory_bytes: int | None,
    seed: int,
) -> _ShortTermSchedule: ...

class _PeriodReport:
    """Rust result of ``summarize_period_schedule``; use ``PeriodReport``."""

    @property
    def labels(self) -> list[str]: ...
    @property
    def column_names(self) -> list[str]: ...
    def columns(self) -> dict[str, NDArray[np.float64]]: ...
    def column(self, name: str) -> NDArray[np.float64] | None: ...
    @property
    def units(self) -> dict[str, str]: ...
    @property
    def balance_error(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> _PeriodReport: ...

def _summarize_periods(
    labels: Sequence[str],
    duration_years: NDArray[np.float64],
    discount: NDArray[np.float64],
    dest_names: Sequence[str],
    dest_processing: Sequence[bool],
    dest_metal_attribute: Sequence[str | None],
    dest_recovery: Sequence[float],
    stockpile_names: Sequence[str],
    attributes: Sequence[str],
    flow_period: NDArray[np.int64],
    flow_source: NDArray[np.int64],
    flow_sink: NDArray[np.int64],
    flow_tonnes: NDArray[np.float64],
    flow_metal: NDArray[np.float64],
    mined_tonnes: NDArray[np.float64],
    mined_metal: NDArray[np.float64],
    stockpile_bin_closing: Sequence[NDArray[np.float64]],
    cash_flow: NDArray[np.float64],
    lp_upper_bound: float,
    extra: Sequence[tuple[str, NDArray[np.float64]]],
) -> _PeriodReport: ...
def _summarize_openpit(schedule: _OpenPitSchedule) -> _PeriodReport: ...
def _summarize_stockpile(
    schedule: _StockpileSchedule,
    cash_flow: NDArray[np.float64] | None = None,
    lp_upper_bound: float | None = None,
) -> _PeriodReport: ...
def _summarize_shortterm(schedule: _ShortTermSchedule) -> _PeriodReport: ...
def _gantt_rows(
    id: NDArray[np.int64],
    kind: Sequence[str],
    level: NDArray[np.int64],
    start: NDArray[np.int64],
    finish: NDArray[np.int64],
) -> dict[str, Any]: ...

class _ReblockedUnits:
    """Rust result of ``reblock_smus``; use ``ReblockedUnits``."""

    @property
    def num_smus(self) -> int: ...
    @property
    def num_units(self) -> int: ...
    @property
    def factor(self) -> tuple[int, int, int]: ...
    @property
    def origin(self) -> tuple[float, float, float]: ...
    @property
    def smu_size(self) -> tuple[float, float, float]: ...
    @property
    def smu_count(self) -> tuple[int, int, int]: ...
    @property
    def unit_size(self) -> tuple[float, float, float]: ...
    @property
    def unit_count(self) -> tuple[int, int, int]: ...
    @property
    def destination_names(self) -> list[str]: ...
    @property
    def attribute_names(self) -> list[str]: ...
    @property
    def caller_values(self) -> bool: ...
    @property
    def unit_cell(self) -> NDArray[np.int64]: ...
    @property
    def unit_centres(self) -> NDArray[np.float64]: ...
    @property
    def smu_cell(self) -> NDArray[np.int64]: ...
    @property
    def smu_unit(self) -> NDArray[np.int64]: ...
    @property
    def smu_destination(self) -> NDArray[np.int32]: ...
    @property
    def smu_value(self) -> NDArray[np.float64]: ...
    @property
    def smu_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def value(self) -> NDArray[np.float64]: ...
    @property
    def destination_tonnes(self) -> NDArray[np.float64]: ...
    def destination_metal(self, attribute: str) -> NDArray[np.float64]: ...
    def verify_balance(self) -> float: ...
    def unit_arcs(self, arcs: NDArray[np.int64]) -> NDArray[np.int64]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> _ReblockedUnits: ...

class _UnitRealizations:
    """Rust result of ``aggregate_smu_realizations``; use ``UnitRealizations``."""

    @property
    def num_units(self) -> int: ...
    @property
    def num_scenarios(self) -> int: ...
    @property
    def num_destinations(self) -> int: ...
    @property
    def attribute_names(self) -> list[str]: ...
    @property
    def realized_smus(self) -> int: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    def metal(self, attribute: str) -> NDArray[np.float64]: ...
    @property
    def value(self) -> NDArray[np.float64]: ...
    def verify_balance(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(text: str) -> _UnitRealizations: ...

def _reblock_smus(
    origin: tuple[float, float, float],
    size: tuple[float, float, float],
    count: tuple[int, int, int],
    cell: NDArray[np.int64],
    tonnes: NDArray[np.float64],
    attributes: Mapping[str, NDArray[np.float64]],
    values: NDArray[np.float64] | None,
    factor: tuple[int, int, int],
    destinations: Sequence[DestinationRule],
) -> _ReblockedUnits: ...
def _schedule_reblocked_units(
    units: _ReblockedUnits,
    arcs: NDArray[np.int64],
    horizon: Horizon,
    capacities: Sequence[CapacityLimit],
    sinking_rate: int | None,
    bz_rel_tol: float,
    bz_max_iters: int,
    alpha_points: Sequence[float],
    window_periods: int,
    max_window_free_vars: int,
    exact_threshold_block_periods: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _OpenPitSchedule: ...
def _aggregate_smu_realizations(
    units: _ReblockedUnits,
    chunks: Iterator[tuple[NDArray[np.int64], list[NDArray[np.float64]], NDArray[np.float64] | None]],
    realized: Sequence[str],
    num_scenarios: int,
    max_memory_bytes: int | None,
) -> _UnitRealizations: ...
def _schedule_reblocked_stochastic(
    units: _ReblockedUnits,
    realizations: _UnitRealizations,
    arcs: NDArray[np.int64],
    horizon: Horizon,
    target_rows: Sequence[TargetDeviationRow],
    scenario_probabilities: Sequence[float] | None,
    period_cvar: PeriodCvarConfig | None,
    chunk_blocks: int,
    bz_rel_tol: float,
    bz_max_iters: int,
    alpha_points: Sequence[float],
    exact_threshold_unit_periods: int,
    node_limit: int,
    perturbations: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _StochasticSchedule: ...

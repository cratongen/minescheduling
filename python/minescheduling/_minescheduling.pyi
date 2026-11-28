"""Rust extension of minescheduling. Import the public names from ``minescheduling``."""

from collections.abc import Mapping, Sequence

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
    clustering_cost
        Tonnage-weighted within-phase variance of the clustering.
    v_lp, v_dbs
        LP upper bound and NPV of the schedule the phases come from.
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
) -> _OpenPitSchedule: ...
def _generate_schedule_phases(
    schedule: _OpenPitSchedule,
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
) -> PhaseDesignResult: ...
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
    level_progression: str,
    alpha_points: Sequence[float],
    max_window_free_vars: int,
    node_limit: int,
    max_memory_bytes: int | None,
    seed: int,
) -> _UndergroundSchedule: ...

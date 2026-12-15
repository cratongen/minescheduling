"""Strategic period scheduling of underground stopes and levels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._protocol import protocol_dict
from minescheduling._stockpile import StockpileScheduleResult
from minescheduling._underground import (
    _cure_periods,
    _float_array,
    _int_array,
    _pairs,
    _pick,
    _progression,
    _table_columns,
)
from minescheduling.errors import InvalidInput, MissingColumn

_STOPE_COLUMNS = {
    "stope_id",
    "level",
    "tonnes",
    "diluted_tonnes",
    "x",
    "y",
    "z",
    "mining_cost_per_t",
    "backfill_m3",
    "backfill_volume_m3",
    "backfill_cost_per_m3",
    "drive_metres",
    "cure_lag_periods",
    "cure_lag_days",
    "is_primary",
}


class UndergroundStrategicScheduleResult:
    """A strategic underground schedule: stope mining and fill periods, level openings, and routing.

    The object is protocol kind ``table`` with one row per stope: ``stope_id``, ``level``,
    ``tonnes``, ``is_primary``, ``stope_period`` and ``fill_period`` (-1 when not mined),
    ``mining_cost`` (stope mining plus ore drive cost), ``backfill_cost``, and one
    ``<sink>_fraction`` column per destination and stockpile. :meth:`level_table` has one row
    per level and :meth:`period_table` one row per period. ``routing`` is the
    :class:`StockpileScheduleResult` of the mined stopes with their periods fixed.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._UndergroundStrategicSchedule) -> None:
        if not isinstance(inner, _ext._UndergroundStrategicSchedule):
            raise InvalidInput(
                "UndergroundStrategicScheduleResult wraps a schedule from schedule_underground_strategic"
            )
        self._inner = inner

    @property
    def num_stopes(self) -> int:
        return self._inner.num_stopes

    @property
    def num_periods(self) -> int:
        return self._inner.num_periods

    @property
    def num_levels(self) -> int:
        return self._inner.num_levels

    @property
    def horizon(self) -> _ext.Horizon:
        return self._inner.horizon

    @property
    def levels(self) -> _ext.LevelOpeningSpec:
        return self._inner.levels

    @property
    def capacities(self) -> _ext.UndergroundCapacity:
        return self._inner.capacities

    @property
    def stope_id(self) -> np.ndarray:
        return self._inner.stope_id

    @property
    def stope_level(self) -> np.ndarray:
        """Level id of each stope."""
        return self._inner.stope_level

    @property
    def stope_tonnes(self) -> np.ndarray:
        return self._inner.stope_tonnes

    @property
    def stope_coords(self) -> np.ndarray:
        return self._inner.stope_coords

    @property
    def stope_mining_cost(self) -> np.ndarray:
        """``tonnes * mining_cost_per_t + drive_metres * drive_cost_per_m`` per stope."""
        return self._inner.stope_mining_cost

    @property
    def stope_backfill_cost(self) -> np.ndarray:
        """``backfill_m3 * backfill_cost_per_m3`` per stope."""
        return self._inner.stope_backfill_cost

    @property
    def stope_backfill_m3(self) -> np.ndarray:
        return self._inner.stope_backfill_m3

    @property
    def stope_drive_metres(self) -> np.ndarray:
        return self._inner.stope_drive_metres

    @property
    def stope_cure_lag_periods(self) -> np.ndarray:
        return self._inner.stope_cure_lag_periods

    @property
    def is_primary(self) -> np.ndarray:
        return self._inner.is_primary

    @property
    def stope_period(self) -> np.ndarray:
        """Mining period of each stope, -1 when not mined."""
        return self._inner.stope_period

    @property
    def fill_period(self) -> np.ndarray:
        """Backfill period of each stope, -1 when not mined."""
        return self._inner.fill_period

    @property
    def level_id(self) -> np.ndarray:
        return self._inner.level_id

    @property
    def level_open_period(self) -> np.ndarray:
        """Opening period of each level, -1 when never opened."""
        return self._inner.level_open_period

    @property
    def stope_arcs(self) -> np.ndarray:
        """``[succ, pred]`` stope index pairs, shape (E, 2): ``succ`` is mined at least
        ``1 + lag`` periods after ``pred`` is filled."""
        return self._inner.stope_arcs

    @property
    def arc_lag_periods(self) -> np.ndarray:
        return self._inner.arc_lag_periods

    @property
    def routing(self) -> StockpileScheduleResult:
        """Routing of the mined stopes across destinations and stockpiles."""
        return StockpileScheduleResult(self._inner.routing)

    @property
    def routing_fractions(self) -> np.ndarray:
        """Fraction of each stope per sink (destinations, then stockpiles), shape (M, S)."""
        return self._inner.routing.routing_fractions

    @property
    def attribute_names(self) -> list[str]:
        return self._inner.attribute_names

    def attribute(self, name: str) -> np.ndarray:
        """A stope grade column, shape (M,)."""
        return self._inner.attribute(name)

    @property
    def npv(self) -> float:
        """Binned routing value minus the discounted level capital, stope, and fill costs."""
        return self._inner.npv

    @property
    def lp_upper_bound(self) -> float:
        return self._inner.lp_upper_bound

    @property
    def gap_abs(self) -> float:
        return self._inner.gap_abs

    @property
    def gap_rel(self) -> float:
        return self._inner.gap_rel

    @property
    def exact_optimal(self) -> bool:
        """True when branch and bound proved the schedule optimal."""
        return self._inner.exact_optimal

    @property
    def method(self) -> str:
        """``"exact"``, ``"exact_node_limit"``, or ``"heuristic"``."""
        return self._inner.method

    @property
    def mip_status(self) -> str | None:
        return self._inner.mip_status

    @property
    def seed(self) -> int:
        return self._inner.seed

    def _columns(self) -> dict[str, np.ndarray]:
        cols = {
            "stope_id": self.stope_id,
            "level": self.stope_level,
            "tonnes": self.stope_tonnes,
            "is_primary": self.is_primary,
            "stope_period": self.stope_period,
            "fill_period": self.fill_period,
            "mining_cost": self.stope_mining_cost,
            "backfill_cost": self.stope_backfill_cost,
        }
        route = self.routing_fractions
        for s, name in enumerate(self._inner.routing.sink_names):
            cols[f"{name}_fraction"] = np.ascontiguousarray(route[:, s])
        return cols

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns())

    def table(self) -> Table:
        """The per-stope columns as a :class:`Table`."""
        return Table(self._columns(), units={"tonnes": "t"})

    def level_table(self) -> Table:
        """One row per level: ``level_id``, ``open_period``, ``capital_cost``, ``access_metres``,
        and ``num_stopes_mined``."""
        spec = self.levels
        lvl, mined = self.stope_level, self.stope_period >= 0
        return Table(
            {
                "level_id": self.level_id,
                "open_period": self.level_open_period,
                "capital_cost": np.array(spec.capital_cost),
                "access_metres": np.array(spec.access_metres),
                "num_stopes_mined": np.array(
                    [int(np.count_nonzero(mined & (lvl == i))) for i in self.level_id]
                ),
            },
            units={"access_metres": "m"},
        )

    def period_table(self) -> Table:
        """Per-period levels opened, active levels and stopes, development, hoisting, backfill,
        underground costs, the routing columns of :meth:`StockpileScheduleResult.table`, and the
        total cash flow."""
        summary = self._inner.summary()
        rt = self.routing.table()
        routing = {k: rt[k] for k in rt.column_names}
        cols: dict[str, Any] = {"period": np.array(self.horizon.labels)}
        cols.update(summary)
        for k, v in routing.items():
            if k not in ("period", "cash_flow", "discounted_cash_flow"):
                cols[k] = v
        cols["routing_cash_flow"] = routing["cash_flow"]
        cash = (
            routing["cash_flow"] - summary["level_capital"] - summary["stope_cost"] - summary["backfill_cost"]
        )
        cols["cash_flow"] = cash
        cols["discounted_cash_flow"] = cash * np.asarray(self.horizon.discount_factors)
        units = {c: "t" for c in cols if c.endswith("_tonnes")}
        units.update({"development_metres": "m", "backfill_m3": "m3"})
        return Table(cols, units=units)

    def verify(self) -> float:
        """Recheck every scheduling rule, the routing balances, the NPV, and the LP bound.

        Checks level order and access, fill after mining and inside the horizon, every stope
        arc with its cure lag, the development, hoisting, and backfill limits, the levels
        opened, active levels, and active stopes per level, that the routing uses the stope
        periods, the routing mass and metal balances, the NPV recomputed from its parts, and
        ``npv <= lp_upper_bound``.

        Returns
        -------
        float
            Worst relative routing balance error.

        Raises
        ------
        SolverError
            Naming the first broken invariant.
        """
        return self._inner.verify()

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
    def from_json(data: str) -> UndergroundStrategicScheduleResult:
        return UndergroundStrategicScheduleResult(_ext._UndergroundStrategicSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (UndergroundStrategicScheduleResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UndergroundStrategicScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        mined = int(np.count_nonzero(self.stope_period >= 0))
        opened = int(np.count_nonzero(self.level_open_period >= 0))
        return (
            f"UndergroundStrategicScheduleResult({mined}/{self.num_stopes} stopes and {opened}/"
            f"{self.num_levels} levels over {self.num_periods} periods, npv={self.npv:.6g}, "
            f"lp_upper_bound={self.lp_upper_bound:.6g}, method={self.method!r})"
        )


def _check_list(values: Sequence[Any], cls: type, what: str) -> list[Any]:
    out = list(values)
    for v in out:
        if not isinstance(v, cls):
            raise InvalidInput(f"{what} must hold {cls.__name__} objects; got {type(v).__name__}")
    return out


def _count(name: str, v: Any, minimum: int = 0) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
        raise InvalidInput(f"{name} must be an integer >= {minimum}; got {v!r}")
    return int(v)


def schedule_underground_strategic(
    horizon: _ext.Horizon,
    levels: _ext.LevelOpeningSpec,
    destinations: Sequence[_ext.DestinationRule],
    capacities: _ext.UndergroundCapacity,
    *,
    stope_table: Any = None,
    stope_id: Any = None,
    stope_coords: Any = None,
    stope_level: Any = None,
    stope_tonnes: Any = None,
    stope_attributes: Mapping[str, Any] | Any = None,
    stope_mining_cost_per_t: Any = None,
    stope_backfill_m3: Any = None,
    stope_backfill_cost_per_m3: Any = None,
    stope_drive_metres: Any = None,
    stope_cure_lag_periods: Any = None,
    stope_cure_lag_days: Any = None,
    shared_stope_faces: Any = None,
    vertical_stope_arcs: Any = None,
    primary_flags: Any = None,
    stockpiles: Sequence[_ext.StockpileSpec] = (),
    blending: Sequence[_ext.BlendingConstraint] = (),
    destination_limits: Sequence[_ext.CapacityLimit] = (),
    drive_cost_per_m: float = 0.0,
    level_progression: str | Sequence[str] = "overhand",
    max_active_levels_per_period: int | None = None,
    run_mixing_pass: bool = False,
    exact_threshold_stope_periods: int = 2000,
    window_periods: int = 2,
    max_window_free_vars: int = 600,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    node_limit: int = 5000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> UndergroundStrategicScheduleResult:
    """Choose the period each stope is mined and filled and each level opens, to maximize NPV.

    Each stope is mined whole in one period or not at all, and backfilled in a later period
    inside the horizon. A stope needs its level open, and a level opens no earlier than its
    predecessor levels. A secondary stope waits for the fill of each touching primary plus
    the primary's cure lag (P5), and a stope waits for the fill and cure of the vertically
    adjacent stope below (``overhand``) or above (``underhand``) (P6), for the whole mine or
    for each vertical pair. Each period limits the
    development metres (level access when a level opens, ore drives when a stope is mined),
    the hoisted tonnes, the backfill volume, the levels opened, the stopes producing on one
    level, and the levels producing at once.

    Mined tonnes are routed with the stockpile LP of
    :func:`schedule_openpit_stockpiles_blending`: destinations, grade-binned stockpiles,
    head-grade blending, and destination limits. The NPV is the binned routing value minus
    the discounted level capital, stope mining and drive cost, and backfill cost, each
    charged in the period of its event.

    The LP relaxation of the coupled model gives ``lp_upper_bound``. Constructive schedules,
    one per LP threshold in ``alpha_points``, and a seeded search over the order of the
    stopes give the first incumbent. When ``M * T`` is at
    most ``exact_threshold_stope_periods``, branch and bound solves the whole model
    (``method == "exact"`` when it proves optimality, ``"exact_node_limit"`` when the node limit
    stops it). Otherwise branch and bound over sliding windows of ``window_periods`` periods
    improves the incumbent where a work budget proportional to ``M * T`` buys a search
    (``method == "heuristic"``).

    Parameters
    ----------
    horizon
        Period lengths and discounting.
    levels
        Level ids, opening capital and access metres, the level order, and the most levels
        opened per period.
    destinations
        Mills, leach pads, and waste dumps, valued as in :class:`DestinationRule`.
    capacities
        Per-period development metres, hoisted tonnes, backfill volume, and the most stopes
        producing at once on one level.
    stope_table
        Stopes as a protocol object of kind ``table`` with columns ``level`` and ``tonnes`` (or
        ``diluted_tonnes``), and optional ``stope_id``, ``x``, ``y``, ``z``, ``mining_cost_per_t``,
        ``backfill_m3`` (or ``backfill_volume_m3``), ``backfill_cost_per_m3``, ``drive_metres``,
        ``cure_lag_periods`` or ``cure_lag_days``, and ``is_primary``. Its other numeric columns
        are the stope attributes unless ``stope_attributes`` is given. Explicit arrays override
        its columns.
    stope_id, stope_level, stope_tonnes
        Stope arrays of length M. ``stope_level`` holds level ids from ``levels``; a larger id is
        higher in the mine.
    stope_coords
        Float array (M, 3) of stope centroids (zeros by default).
    stope_attributes
        Grade arrays of length M keyed by name, or a protocol object of kind ``table``.
    stope_mining_cost_per_t
        Stope mining cost per tonne, charged on top of the destination's mining cost.
    stope_backfill_m3, stope_backfill_cost_per_m3
        Fill volume and cost per cubic metre (zeros by default).
    stope_drive_metres
        Ore drive metres developed in the period the stope is mined, charged at
        ``drive_cost_per_m`` and counted against the development limit.
    stope_cure_lag_periods, stope_cure_lag_days
        Cure lag after backfill, as whole periods or in days (converted with the shortest
        period, rounding up). Pass at most one.
    shared_stope_faces
        Integer array (F, 2) of touching stope index pairs.
    vertical_stope_arcs
        Integer array (E, 2) of vertically adjacent stope index pairs on different levels.
    primary_flags
        Boolean array of length M. None two-colours the shared faces, starting primary at
        the least stope id of each group.
    stockpiles, blending
        Grade-binned stockpiles and head-grade bounds, as in
        :func:`schedule_openpit_stockpiles_blending`.
    destination_limits
        Per-period :class:`CapacityLimit` rows on the routed tonnes and metal
        (``"total_tonnes"``, ``"destination_tonnes:<name>"``, ``"metal:<attribute>"``).
    drive_cost_per_m
        Ore drive cost per metre.
    level_progression
        ``"overhand"`` or ``"underhand"`` for the whole mine, or a sequence with one of them
        per row of ``vertical_stope_arcs``, so overhand and underhand mining blocks share one
        schedule.
    max_active_levels_per_period
        Most levels with a stope in production in one period; None for no limit.
    run_mixing_pass
        Run the successive-LP mixing pass on the final routing.
    exact_threshold_stope_periods
        ``M * T`` at or below which branch and bound solves the whole model.
    window_periods
        Periods per window of the window search.
    max_window_free_vars
        Most binaries a window frees.
    alpha_points
        LP thresholds in (0, 1) for the constructive schedules.
    node_limit
        Branch-and-bound node limit per solve; a work budget can stop it earlier. A node limit, never a clock, so results do
        not depend on machine speed.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the branch-and-bound tie-breaking. The same seed gives the same schedule.

    Returns
    -------
    UndergroundStrategicScheduleResult
        Stope and fill periods, level openings, routing, NPV, and the LP bound.

    Raises
    ------
    InvalidInput
        Bad arrays, a stope on a level not in ``levels``, a cycle in the level order or the
        stope arcs, touching stopes with the same primary flag, or a memory need above the
        budget.
    MissingColumn
        A table without a required column.
    InfeasibleSchedule
        Destination limits that no schedule meets, such as a lower bound on mill feed.

    Examples
    --------
    >>> import minescheduling as ms
    >>> horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    >>> mill = ms.DestinationRule("mill", "mill", metal_attribute="au", recovery=0.9,
    ...     net_price=40.0, processing_cost_per_t=10.0)
    >>> levels = ms.LevelOpeningSpec([0], capital_cost=[1e5], access_metres=[200.0])
    >>> res = ms.schedule_underground_strategic(
    ...     horizon, levels, [mill], ms.UndergroundCapacity(),
    ...     stope_level=[0, 0], stope_tonnes=[1e4, 1e4], stope_attributes={"au": [5.0, 0.5]},
    ...     stope_backfill_m3=[3000.0, 3000.0], shared_stope_faces=[[0, 1]],
    ... )
    >>> res.stope_period.tolist(), res.level_open_period.tolist()
    ([0, -1], [0])
    """
    if not isinstance(horizon, _ext.Horizon):
        raise InvalidInput(f"horizon must be a Horizon; got {type(horizon).__name__}")
    if not isinstance(levels, _ext.LevelOpeningSpec):
        raise InvalidInput(f"levels must be a LevelOpeningSpec; got {type(levels).__name__}")
    if not isinstance(capacities, _ext.UndergroundCapacity):
        raise InvalidInput(f"capacities must be an UndergroundCapacity; got {type(capacities).__name__}")
    destinations = _check_list(destinations, _ext.DestinationRule, "destinations")
    if not destinations:
        raise InvalidInput("give at least one destination")
    stockpiles = _check_list(stockpiles, _ext.StockpileSpec, "stockpiles")
    blending = _check_list(blending, _ext.BlendingConstraint, "blending")
    destination_limits = _check_list(destination_limits, _ext.CapacityLimit, "destination_limits")

    scols: dict[str, Any] = {}
    if stope_table is not None:
        scols, _ = _table_columns(stope_table, "stope_table", ("table",))
    s_level = stope_level if stope_level is not None else scols.get("level")
    s_tonnes = stope_tonnes if stope_tonnes is not None else _pick(scols, ("tonnes", "diluted_tonnes"))
    for name, v in (("level", s_level), ("tonnes", s_tonnes)):
        if v is None:
            raise MissingColumn(f"stopes need stope_{name} or a stope_table column {name!r}")
    s_level = _int_array(s_level, "stope_level")
    m = len(s_level)
    if m == 0:
        raise InvalidInput("nothing to schedule: give at least one stope")

    def column(value: Any, names: Sequence[str], what: str, default: float = 0.0) -> np.ndarray:
        if value is None:
            value = _pick(scols, names)
        if value is None:
            return np.full(m, default)
        return _float_array(value, what)

    s_id = stope_id if stope_id is not None else scols.get("stope_id", np.arange(m))
    if stope_coords is None and all(c in scols for c in ("x", "y", "z")):
        stope_coords = np.column_stack([np.asarray(scols[c], dtype=np.float64) for c in ("x", "y", "z")])
    coords = np.zeros((m, 3)) if stope_coords is None else np.asarray(stope_coords, dtype=np.float64)
    if coords.shape != (m, 3):
        raise InvalidInput(f"stope_coords must have shape ({m}, 3); got {coords.shape}")

    if stope_cure_lag_periods is not None and stope_cure_lag_days is not None:
        raise InvalidInput("pass stope_cure_lag_periods or stope_cure_lag_days, not both")
    if stope_cure_lag_periods is None and stope_cure_lag_days is None:
        stope_cure_lag_periods = scols.get("cure_lag_periods")
        if stope_cure_lag_periods is None and "cure_lag_days" in scols:
            stope_cure_lag_days = scols["cure_lag_days"]
    if stope_cure_lag_days is not None:
        cure = _cure_periods(horizon, stope_cure_lag_days)
    elif stope_cure_lag_periods is not None:
        cure = _int_array(stope_cure_lag_periods, "stope_cure_lag_periods")
    else:
        cure = np.zeros(m, dtype=np.int64)
    if primary_flags is None and "is_primary" in scols:
        primary_flags = scols["is_primary"]
    if primary_flags is not None:
        primary_flags = np.ascontiguousarray(np.asarray(primary_flags, dtype=bool))
        if primary_flags.ndim != 1:
            raise InvalidInput("primary_flags must be 1D")

    if stope_attributes is None:
        src = {
            k: v for k, v in scols.items() if k not in _STOPE_COLUMNS and np.asarray(v).dtype.kind in "iuf"
        }
    else:
        d = protocol_dict(stope_attributes)
        if d is not None:
            if d.get("kind") != "table":
                raise InvalidInput(f"stope_attributes of kind {d.get('kind')!r} are not a table")
            src = {k: v for k, v in (d.get("columns") or {}).items() if np.asarray(v).dtype.kind in "iuf"}
        elif isinstance(stope_attributes, Mapping):
            src = dict(stope_attributes)
        else:
            raise InvalidInput("stope_attributes must be a mapping of arrays or a kind 'table' object")
    attrs = {str(k): _float_array(v, f"stope attribute {k!r}") for k, v in src.items()}

    progression = _progression(level_progression)
    drive_cost = float(drive_cost_per_m)
    if max_active_levels_per_period is not None:
        max_active_levels_per_period = _count("max_active_levels_per_period", max_active_levels_per_period, 1)
    if max_memory_bytes is not None:
        max_memory_bytes = _count("max_memory_bytes", max_memory_bytes)

    inner = _ext._schedule_underground_strategic(
        horizon,
        levels,
        capacities,
        destinations,
        stockpiles,
        destination_limits,
        blending,
        _int_array(s_id, "stope_id"),
        np.ascontiguousarray(coords),
        s_level,
        _float_array(s_tonnes, "stope_tonnes"),
        attrs,
        column(stope_mining_cost_per_t, ("mining_cost_per_t",), "stope_mining_cost_per_t"),
        column(stope_backfill_m3, ("backfill_m3", "backfill_volume_m3"), "stope_backfill_m3"),
        column(stope_backfill_cost_per_m3, ("backfill_cost_per_m3",), "stope_backfill_cost_per_m3"),
        column(stope_drive_metres, ("drive_metres",), "stope_drive_metres"),
        cure,
        _pairs(shared_stope_faces, "shared_stope_faces"),
        _pairs(vertical_stope_arcs, "vertical_stope_arcs"),
        primary_flags,
        progression,
        max_active_levels_per_period,
        drive_cost,
        bool(run_mixing_pass),
        _count("exact_threshold_stope_periods", exact_threshold_stope_periods),
        _count("window_periods", window_periods, 1),
        _count("max_window_free_vars", max_window_free_vars),
        [float(a) for a in alpha_points],
        _count("node_limit", node_limit),
        max_memory_bytes,
        _count("seed", seed),
    )
    return UndergroundStrategicScheduleResult(inner)

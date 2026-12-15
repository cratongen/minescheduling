"""Underground development and stope activity scheduling with primary/secondary sequencing."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._protocol import floats, protocol_dict
from minescheduling.errors import InvalidInput, MissingColumn

KIND_NAMES = ("decline", "access", "drive", "stope", "backfill")
_DEV_CODES = {"decline": 0, "access": 1, "level_access": 1, "drive": 2, "ore_drive": 2}
_NO_ARCS = np.zeros((0, 2), dtype=np.int64)


def _int_array(value: Any, what: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise InvalidInput(f"{what} must be 1D; got shape {arr.shape}")
    if arr.size and arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must be integers; got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _float_array(value: Any, what: str) -> np.ndarray:
    arr = floats(value, what)
    if arr.ndim != 1:
        raise InvalidInput(f"{what} must be 1D; got shape {arr.shape}")
    return arr


def _pairs(value: Any, what: str) -> np.ndarray:
    if value is None:
        return _NO_ARCS
    arr = np.asarray(value)
    if arr.size == 0:
        return _NO_ARCS
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must be an integer array of shape (E, 2); got {arr.shape} {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _progression(value: Any) -> list[str]:
    """``level_progression`` as a list: one mine-wide string, or one string per vertical pair."""
    items = [value] if isinstance(value, str) else value
    try:
        items = list(items)
    except TypeError:
        items = None
    if items is None or not all(isinstance(v, str) for v in items):
        raise InvalidInput(
            "level_progression must be 'overhand', 'underhand', or a sequence of them, one per vertical pair"
        )
    return items


def _table_columns(obj: Any, what: str, kinds: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Columns and the protocol dict of a protocol object of one of ``kinds``."""
    d = protocol_dict(obj)
    if d is None:
        raise InvalidInput(f"{what} must carry __minetypes__ (kind {' or '.join(map(repr, kinds))})")
    if d.get("kind") not in kinds:
        raise InvalidInput(f"{what} has kind {d.get('kind')!r}; expected {' or '.join(map(repr, kinds))}")
    return dict(d.get("columns") or {}), d


def _pick(cols: Mapping[str, Any], names: Sequence[str]) -> Any:
    for n in names:
        if n in cols:
            return cols[n]
    return None


def _dev_kind_codes(values: Any, categories: Mapping[str, Any] | None) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in "US":
        names = [str(v) for v in arr]
    elif categories is not None and "kind" in categories:
        cat = list(categories["kind"]["names"])
        names = [cat[int(c)] if 0 <= int(c) < len(cat) else "" for c in arr]
    else:
        return _int_array(arr, "dev_kind")
    unknown = sorted({n for n in names if n not in _DEV_CODES})
    if unknown:
        raise InvalidInput(f"dev kind names {unknown} are not decline, access, or drive")
    return np.array([_DEV_CODES[n] for n in names], dtype=np.int64)


def _polyline_lengths(d: Mapping[str, Any]) -> np.ndarray:
    coords = np.asarray(d["coords"], dtype=np.float64)
    parts = np.asarray(d["part_offsets"], dtype=np.int64)
    feats = np.asarray(d["feature_offsets"], dtype=np.int64)
    closed = np.asarray(d.get("closed", np.zeros(len(parts) - 1, dtype=bool)), dtype=bool)
    part_len = np.zeros(len(parts) - 1)
    for p in range(len(parts) - 1):
        xyz = coords[parts[p] : parts[p + 1]]
        if closed[p] and len(xyz):
            xyz = np.vstack([xyz, xyz[:1]])
        part_len[p] = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
    return np.array([part_len[feats[f] : feats[f + 1]].sum() for f in range(len(feats) - 1)])


def _cure_periods(horizon: _ext.Horizon, days: Any) -> np.ndarray:
    days = _float_array(days, "stope_cure_lag_days")
    if np.any(~np.isfinite(days)) or np.any(days < 0):
        raise InvalidInput("stope_cure_lag_days must be finite and >= 0")
    # The shortest period converts days conservatively: the lag never undercounts the cure.
    shortest = 365.25 * min(horizon.period_years)
    return np.ceil(days / shortest - 1e-9).clip(min=0).astype(np.int64)


class UndergroundActivityScheduleResult:
    """An underground activity schedule, its LP bound, and the critical-path times.

    The object is protocol kind ``table`` with one row per activity: ``activity_id``,
    ``external_id``, ``activity_kind`` (0 decline, 1 level access, 2 ore drive, 3 stope
    production, 4 backfill), ``level``, ``quantity`` (m, t, or m3), ``net_value``,
    ``is_primary_stope``, ``start_period`` and ``finish_period`` (-1 when not scheduled),
    ``early_start``, ``late_start``, and ``total_float`` (NaN when not available).
    Activities ``0 .. D`` are the development segments, ``D + m`` the production of stope
    ``m``, and ``D + M + m`` its backfill.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._UndergroundSchedule) -> None:
        if not isinstance(inner, _ext._UndergroundSchedule):
            raise InvalidInput(
                "UndergroundActivityScheduleResult wraps a schedule from schedule_underground_activities"
            )
        self._inner = inner

    @property
    def num_activities(self) -> int:
        return self._inner.num_activities

    @property
    def num_periods(self) -> int:
        return self._inner.num_periods

    @property
    def num_dev(self) -> int:
        return self._inner.num_dev

    @property
    def num_stopes(self) -> int:
        return self._inner.num_stopes

    @property
    def horizon(self) -> _ext.Horizon:
        return self._inner.horizon

    @property
    def capacities(self) -> _ext.UndergroundCapacity:
        return self._inner.capacities

    @property
    def activity_id(self) -> np.ndarray:
        return self._inner.activity_id

    @property
    def external_id(self) -> np.ndarray:
        """Segment id for development, stope id for production and backfill."""
        return self._inner.external_id

    @property
    def activity_kind(self) -> np.ndarray:
        """0 decline, 1 level access, 2 ore drive, 3 stope production, 4 backfill."""
        return self._inner.activity_kind

    @property
    def level(self) -> np.ndarray:
        return self._inner.level

    @property
    def quantity(self) -> np.ndarray:
        """Metres for development, tonnes for production, cubic metres for backfill."""
        return self._inner.quantity

    @property
    def net_value(self) -> np.ndarray:
        """Undiscounted value earned in proportion to progress (negative for costs)."""
        return self._inner.net_value

    @property
    def is_primary_stope(self) -> np.ndarray:
        """True on the production and backfill rows of primary stopes."""
        return self._inner.is_primary_stope

    @property
    def start_period(self) -> np.ndarray:
        return self._inner.start_period

    @property
    def finish_period(self) -> np.ndarray:
        return self._inner.finish_period

    @property
    def progress_fractions(self) -> np.ndarray:
        """Fraction of each activity done in each period, shape (A, T); rows sum to 0 or 1."""
        return self._inner.progress_fractions

    @property
    def rate_fractions(self) -> np.ndarray:
        """Most of each activity its rate allows in each period, ``min(1, R / q)``, shape (A, T)."""
        return self._inner.rate_fractions

    @property
    def early_start(self) -> np.ndarray:
        """Critical-path earliest start period under unlimited capacities, NaN if it cannot finish."""
        return self._inner.early_start

    @property
    def late_start(self) -> np.ndarray:
        """Latest start that keeps the schedule's last finish period, NaN when not scheduled."""
        return self._inner.late_start

    @property
    def total_float(self) -> np.ndarray:
        """``late_start - early_start`` in periods, NaN when not scheduled."""
        return self._inner.total_float

    @property
    def precedence_arcs(self) -> np.ndarray:
        """Finish-to-start arcs ``[succ, pred]`` over activity ids, shape (E, 2)."""
        return self._inner.precedence_arcs

    @property
    def arc_lag_periods(self) -> np.ndarray:
        return self._inner.arc_lag_periods

    @property
    def arc_rule(self) -> list[str]:
        """Rule of each arc, ``"P1"`` to ``"P6"``."""
        return self._inner.arc_rule

    @property
    def stope_is_primary(self) -> np.ndarray:
        """Primary flag of each stope, shape (M,)."""
        d, m = self.num_dev, self.num_stopes
        return self.is_primary_stope[d : d + m]

    @property
    def attribute_names(self) -> list[str]:
        return self._inner.attribute_names

    def attribute(self, name: str) -> np.ndarray:
        """A stope grade column, shape (M,)."""
        return self._inner.attribute(name)

    @property
    def npv(self) -> float:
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
        return {
            "activity_id": self.activity_id,
            "external_id": self.external_id,
            "activity_kind": self.activity_kind,
            "level": self.level,
            "quantity": self.quantity,
            "net_value": self.net_value,
            "is_primary_stope": self.is_primary_stope,
            "start_period": self.start_period,
            "finish_period": self.finish_period,
            "early_start": self.early_start,
            "late_start": self.late_start,
            "total_float": self.total_float,
        }

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns())

    def table(self) -> Table:
        """The per-activity columns as a :class:`Table`."""
        return Table(self._columns())

    def period_table(self) -> Table:
        """Per-period development metres, hoisted tonnes, metal, backfill, active stopes, and cash flow."""
        cols: dict[str, Any] = {"period": np.array(self.horizon.labels)}
        cols.update(self._inner.summary())
        return Table(cols, units={"development_metres": "m", "hoisting_tonnes": "t", "backfill_m3": "m3"})

    def verify(self) -> float:
        """Recheck precedence, lags, rates, capacities, backfill, and NPV; return the worst balance error.

        Returns
        -------
        float
            Largest ``|sum_t progress - 1|`` over scheduled activities.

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
    def from_json(data: str) -> UndergroundActivityScheduleResult:
        return UndergroundActivityScheduleResult(_ext._UndergroundSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (UndergroundActivityScheduleResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UndergroundActivityScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        done = int(np.count_nonzero(self.finish_period >= 0))
        return (
            f"UndergroundActivityScheduleResult({done}/{self.num_activities} activities over "
            f"{self.num_periods} periods, npv={self.npv:.6g}, lp_upper_bound={self.lp_upper_bound:.6g}, "
            f"method={self.method!r})"
        )


def colour_primary_secondary_stopes(
    num_stopes: int,
    shared_faces: Any,
    *,
    strike_order: Any = None,
) -> np.ndarray:
    """Two-colour touching stopes into alternating primary and secondary stopes.

    Each connected component of the shared-face graph starts primary at its stope of least
    ``strike_order`` (or least index), and breadth-first search alternates the colour across
    every shared face.

    Parameters
    ----------
    num_stopes
        Number of stopes ``M``.
    shared_faces
        Integer array of shape (F, 2): stope index pairs that share a face.
    strike_order
        Float array of shape (M,), for example the strike coordinate of each stope.

    Returns
    -------
    numpy.ndarray
        Boolean array of shape (M,), True for primary stopes.

    Raises
    ------
    InvalidInput
        A face outside ``[0, M)`` or joining a stope to itself, or an odd cycle of shared
        faces; the message lists the stope indices on the cycle.

    Examples
    --------
    >>> import minescheduling as ms
    >>> ms.colour_primary_secondary_stopes(4, [[0, 1], [1, 2], [2, 3]]).tolist()
    [True, False, True, False]
    """
    if isinstance(num_stopes, bool) or not isinstance(num_stopes, (int, np.integer)) or num_stopes < 0:
        raise InvalidInput(f"num_stopes must be a non-negative integer; got {num_stopes!r}")
    order = None if strike_order is None else _float_array(strike_order, "strike_order")
    return _ext._colour_primary_secondary_stopes(int(num_stopes), _pairs(shared_faces, "shared_faces"), order)


def schedule_underground_activities(
    horizon: _ext.Horizon,
    rate_table: Sequence[_ext.RateEntry],
    capacities: _ext.UndergroundCapacity,
    *,
    dev_table: Any = None,
    stope_table: Any = None,
    precedence_arcs: Any = None,
    dev_segment_id: Any = None,
    dev_kind: Any = None,
    dev_level: Any = None,
    dev_length_m: Any = None,
    dev_cost_per_m: Any = None,
    dev_precedence_arcs: Any = None,
    stope_id: Any = None,
    stope_level: Any = None,
    stope_tonnes: Any = None,
    stope_attributes: Mapping[str, Any] | Any = None,
    stope_net_value: Any = None,
    stope_backfill_m3: Any = None,
    stope_backfill_cost: Any = None,
    stope_cure_lag_periods: Any = None,
    stope_cure_lag_days: Any = None,
    dev_to_stope_arcs: Any = None,
    shared_stope_faces: Any = None,
    vertical_stope_arcs: Any = None,
    primary_flags: Any = None,
    level_progression: str | Sequence[str] = "overhand",
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    max_window_free_vars: int = 600,
    node_limit: int = 5000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> UndergroundActivityScheduleResult:
    """Schedule development segments, stope production, and backfill to maximize discounted value.

    Every activity is finish-to-start: a successor starts only in a period after its
    predecessor finishes plus the arc's lag. The network follows rules P1 to P6: decline
    segments in sequence (P1) and level access and drives after the development they hang
    from (P2), both from ``dev_precedence_arcs``; a stope after its access and drives (P3,
    ``dev_to_stope_arcs``); backfill after production (P4); a secondary stope after the
    backfill of each touching primary plus its cure lag (P5); and a stope after the backfill
    and cure of the vertically adjacent stope below (``overhand``) or above (``underhand``)
    (P6), set for the whole mine or for each vertical pair. A started activity finishes within the horizon, and a mined stope is also filled
    within it.

    The LP relaxation of the time-indexed model with completion indicators gives
    ``lp_upper_bound``. Finish-to-start constructive repair at every LP threshold and a
    seeded search over the order of the stopes build the first schedule, and branch and bound improves it over the full model (at most
    ``max_window_free_vars`` binaries, ``method == "exact"`` when it proves optimality) or
    over sliding two-period windows where a work budget proportional to activities times
    periods buys a search (``method == "heuristic"``).

    Parameters
    ----------
    horizon
        Period lengths and discounting.
    rate_table
        Rate entries, first match wins. Every activity must match one.
    capacities
        Period limits on development metres, hoisted stope tonnes, backfill volume, and the
        number of stopes producing at once on one level.
    dev_table
        Development segments as a protocol object of kind ``table`` or ``polylines`` (one
        feature per segment) with columns ``kind`` (0/1/2, or names ``decline``,
        ``access``, ``drive``), ``level``, ``length_m`` (a polyline's length when absent),
        and optional ``segment_id`` and ``cost_per_m``. Explicit arrays override its columns.
    precedence_arcs
        Integer array (E, 2) of ``[succ, pred]`` rows over nodes ``0..D-1`` for the segments
        and ``D + k`` for stope ``k``, as ``mineplanning``'s ``DevelopmentLayout.precedence_arcs``.
        Segment rows become ``dev_precedence_arcs`` and stope rows ``dev_to_stope_arcs``; a
        predecessor must be a segment. Pass it instead of those two arrays.
    stope_table
        Stopes as a protocol object of kind ``table`` with columns ``level``, ``tonnes`` (or
        ``diluted_tonnes``), ``net_value`` (or ``value``), and optional ``stope_id``,
        ``backfill_m3`` (or ``backfill_volume_m3``), ``backfill_cost``,
        ``cure_lag_periods`` or ``cure_lag_days``, and ``is_primary``.
    dev_segment_id, dev_kind, dev_level, dev_length_m, dev_cost_per_m
        Segment arrays of length D. ``dev_kind`` is 0 decline, 1 level access, 2 ore drive.
        A segment's value is ``-length * cost_per_m``.
    dev_precedence_arcs
        Integer array (E, 2) of ``[succ, pred]`` segment indices.
    stope_id, stope_level, stope_tonnes, stope_net_value
        Stope arrays of length M. Larger ``level`` is higher in the mine.
    stope_attributes
        Grade arrays of length M keyed by name, or a protocol object of kind ``table``.
    stope_backfill_m3, stope_backfill_cost
        Fill volume and total fill cost of each stope (zeros by default). A zero-volume fill
        still takes one period.
    stope_cure_lag_periods, stope_cure_lag_days
        Cure lag after backfill, as whole periods or in days (converted with the shortest
        period, rounding up). Pass at most one.
    dev_to_stope_arcs
        Integer array (E, 2) of ``[stope, segment]`` pairs.
    shared_stope_faces
        Integer array (F, 2) of touching stope pairs.
    vertical_stope_arcs
        Integer array (E, 2) of vertically adjacent stope pairs on different levels, in
        either order.
    primary_flags
        Boolean array of length M. None two-colours the shared faces, starting primary at
        the least stope id of each group.
    level_progression
        ``"overhand"`` or ``"underhand"`` for the whole mine, or a sequence with one of them
        per row of ``vertical_stope_arcs``, so overhand and underhand mining blocks share one
        schedule.
    alpha_points
        LP thresholds in (0, 1) for the constructive repair.
    max_window_free_vars
        Binaries at or below which the full model goes to branch and bound, and the most
        binaries a window frees otherwise.
    node_limit
        Branch-and-bound node limit per solve; a work budget can stop it earlier. A node limit, never a clock, so results do
        not depend on machine speed.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the branch-and-bound tie-breaking. The same seed gives the same schedule.

    Returns
    -------
    UndergroundActivityScheduleResult
        Progress per period, start and finish periods, CPM times, NPV, and the LP bound.

    Raises
    ------
    InvalidInput
        Bad arrays, a cycle in the network (the message names its activities), an odd cycle
        of shared faces, touching stopes with the same primary flag, or a memory need above
        the budget. A mix of overhand and underhand pairs that makes a stope wait for itself
        is such a cycle.
    MissingColumn
        An activity no rate entry matches, or a table without a required column.

    Examples
    --------
    >>> import minescheduling as ms
    >>> horizon = ms.Horizon([0.25] * 6, discount_rate=0.1)
    >>> rates = [ms.RateEntry("kind == 'drive'", rate_per_period=50.0), ms.RateEntry("true", rate_per_period=1e9)]
    >>> res = ms.schedule_underground_activities(
    ...     horizon, rates, ms.UndergroundCapacity(),
    ...     dev_kind=[2], dev_level=[0], dev_length_m=[100.0], dev_cost_per_m=[10.0],
    ...     stope_level=[0], stope_tonnes=[5000.0], stope_net_value=[1e5], dev_to_stope_arcs=[[0, 0]],
    ... )
    >>> res.start_period.tolist()
    [0, 2, 3]
    """
    if not isinstance(horizon, _ext.Horizon):
        raise InvalidInput(f"horizon must be a Horizon; got {type(horizon).__name__}")
    rate_table = list(rate_table)
    for r in rate_table:
        if not isinstance(r, _ext.RateEntry):
            raise InvalidInput(f"rate_table must hold RateEntry objects; got {type(r).__name__}")
    if not isinstance(capacities, _ext.UndergroundCapacity):
        raise InvalidInput(f"capacities must be an UndergroundCapacity; got {type(capacities).__name__}")

    dcols: dict[str, Any] = {}
    dcats = None
    dlen_default = None
    if dev_table is not None:
        dcols, d = _table_columns(dev_table, "dev_table", ("table", "polylines"))
        dcats = d.get("categories")
        if d["kind"] == "polylines" and "length_m" not in dcols:
            dlen_default = _polyline_lengths(d)
    kind = dev_kind if dev_kind is not None else dcols.get("kind")
    level = dev_level if dev_level is not None else dcols.get("level")
    length = dev_length_m if dev_length_m is not None else dcols.get("length_m", dlen_default)
    if kind is None and level is None and length is None:
        kind, level, length = [], [], []
    for name, v in (("kind", kind), ("level", level), ("length_m", length)):
        if v is None:
            raise MissingColumn(f"development needs dev_{name} or a dev_table column {name!r}")
    kind = _dev_kind_codes(kind, dcats)
    nd = len(kind)
    seg_id = dev_segment_id if dev_segment_id is not None else dcols.get("segment_id", np.arange(nd))
    cost = dev_cost_per_m if dev_cost_per_m is not None else dcols.get("cost_per_m", np.zeros(nd))

    scols: dict[str, Any] = {}
    if stope_table is not None:
        scols, _ = _table_columns(stope_table, "stope_table", ("table",))
    s_level = stope_level if stope_level is not None else scols.get("level")
    s_tonnes = stope_tonnes if stope_tonnes is not None else _pick(scols, ("tonnes", "diluted_tonnes"))
    s_value = stope_net_value if stope_net_value is not None else _pick(scols, ("net_value", "value"))
    if s_level is None and s_tonnes is None and s_value is None:
        s_level, s_tonnes, s_value = [], [], []
    for name, v in (("level", s_level), ("tonnes", s_tonnes), ("net_value", s_value)):
        if v is None:
            raise MissingColumn(f"stopes need stope_{name} or a stope_table column {name!r}")
    s_level = _int_array(s_level, "stope_level")
    ns = len(s_level)
    s_id = stope_id if stope_id is not None else scols.get("stope_id", np.arange(ns))
    s_fill = (
        stope_backfill_m3
        if stope_backfill_m3 is not None
        else _pick(scols, ("backfill_m3", "backfill_volume_m3"))
    )
    s_fill_cost = stope_backfill_cost if stope_backfill_cost is not None else scols.get("backfill_cost")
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
        cure = np.zeros(ns, dtype=np.int64)
    if primary_flags is None and "is_primary" in scols:
        primary_flags = scols["is_primary"]
    if primary_flags is not None:
        primary_flags = np.ascontiguousarray(np.asarray(primary_flags, dtype=bool))
        if primary_flags.ndim != 1:
            raise InvalidInput("primary_flags must be 1D")

    attrs: dict[str, np.ndarray] = {}
    if stope_attributes is not None:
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

    if nd + ns == 0:
        raise InvalidInput("nothing to schedule: give development segments or stopes")
    progression = _progression(level_progression)
    if precedence_arcs is not None:
        if dev_precedence_arcs is not None or dev_to_stope_arcs is not None:
            raise InvalidInput("pass precedence_arcs or dev_precedence_arcs and dev_to_stope_arcs, not both")
        combined = _pairs(precedence_arcs, "precedence_arcs")
        if combined.size and (combined.min() < 0 or combined.max() >= nd + ns):
            raise InvalidInput(
                f"precedence_arcs name nodes outside [0, {nd + ns}) ({nd} segments, {ns} stopes)"
            )
        if (combined[:, 1] >= nd).any():
            row = int(np.flatnonzero(combined[:, 1] >= nd)[0])
            raise InvalidInput(
                f"precedence_arcs row {row} has stope {int(combined[row, 1]) - nd} as predecessor; "
                "stope order comes from shared_stope_faces and vertical_stope_arcs"
            )
        on_stope = combined[:, 0] >= nd
        dev_precedence_arcs = combined[~on_stope]
        dev_to_stope_arcs = np.column_stack([combined[on_stope, 0] - nd, combined[on_stope, 1]])
    for name, v in (
        ("max_window_free_vars", max_window_free_vars),
        ("node_limit", node_limit),
        ("seed", seed),
    ):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise InvalidInput(f"{name} must be a non-negative integer; got {v!r}")
    if max_memory_bytes is not None and (
        isinstance(max_memory_bytes, bool)
        or not isinstance(max_memory_bytes, (int, np.integer))
        or max_memory_bytes < 0
    ):
        raise InvalidInput(
            f"max_memory_bytes must be a non-negative integer or None; got {max_memory_bytes!r}"
        )

    inner = _ext._schedule_underground_activities(
        horizon,
        rate_table,
        capacities,
        _int_array(seg_id, "dev_segment_id"),
        kind,
        _int_array(level, "dev_level"),
        _float_array(length, "dev_length_m"),
        _float_array(cost, "dev_cost_per_m"),
        _pairs(dev_precedence_arcs, "dev_precedence_arcs"),
        _int_array(s_id, "stope_id"),
        s_level,
        _float_array(s_tonnes, "stope_tonnes"),
        _float_array(s_value, "stope_net_value"),
        _float_array(s_fill if s_fill is not None else np.zeros(ns), "stope_backfill_m3"),
        _float_array(s_fill_cost if s_fill_cost is not None else np.zeros(ns), "stope_backfill_cost"),
        cure,
        attrs,
        _pairs(dev_to_stope_arcs, "dev_to_stope_arcs"),
        _pairs(shared_stope_faces, "shared_stope_faces"),
        _pairs(vertical_stope_arcs, "vertical_stope_arcs"),
        primary_flags,
        progression,
        [float(a) for a in alpha_points],
        int(max_window_free_vars),
        int(node_limit),
        None if max_memory_bytes is None else int(max_memory_bytes),
        int(seed),
    )
    return UndergroundActivityScheduleResult(inner)

"""Short-term scheduling across nested calendar buckets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._openpit import _optional_count
from minescheduling._protocol import arcs_array, floats, protocol_dict, read_blocks
from minescheduling.errors import InvalidInput


class ShortTermScheduleResult:
    """A short-term schedule over calendar buckets, its bound, and per-unit report columns.

    Arrays are indexed by unit ``p``, destination ``d`` (``destination_names`` order), and
    bucket ``b``: ``extraction_fractions`` (N, B), ``routing_fractions`` (N, D, B) (fractions of
    the whole unit, so ``routing_fractions.sum(axis=1) == extraction_fractions``), ``value``
    (N, D), ``limit_usage`` and ``limit_capacity`` (L, B) in ``equipment_limits`` order, and
    ``destination_tonnes`` (D, B). The object is protocol kind ``table`` with one row per unit:
    ``x``, ``y``, ``z``, ``tonnes``, ``bucket``, ``first_bucket``, ``last_bucket``,
    ``mined_fraction``, and the attribute columns.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._ShortTermSchedule) -> None:
        if not isinstance(inner, _ext._ShortTermSchedule):
            raise InvalidInput("ShortTermScheduleResult wraps a result of schedule_shortterm")
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_inner"), name)

    @property
    def x(self) -> np.ndarray:
        return self._inner.coords[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self._inner.coords[:, 1]

    @property
    def z(self) -> np.ndarray:
        return self._inner.coords[:, 2]

    def _columns(self) -> dict[str, np.ndarray]:
        ext = self._inner.extraction_fractions
        mined = ext > 0.0
        nb = ext.shape[1]
        any_mined = mined.any(axis=1)
        first = np.where(any_mined, mined.argmax(axis=1), -1)
        last = np.where(any_mined, nb - 1 - mined[:, ::-1].argmax(axis=1), -1)
        cols = {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "tonnes": self._inner.tonnes,
            "bucket": self._inner.bucket,
            "first_bucket": first.astype(np.int32),
            "last_bucket": last.astype(np.int32),
            "mined_fraction": ext.sum(axis=1),
        }
        for name in self._inner.attribute_names:
            cols.setdefault(name, self._inner.attribute(name))
        return cols

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns())

    def table(self) -> Table:
        """The per-unit columns as a :class:`Table`."""
        return Table(self._columns(), units={"x": "m", "y": "m", "z": "m", "tonnes": "t"})

    def period_table(self) -> Any:
        """The per-bucket summary that :func:`summarize_period_schedule` builds."""
        from minescheduling._report import summarize_period_schedule

        return summarize_period_schedule(self)

    def verify(self) -> float:
        """Recheck every rule and balance of the schedule; returns the worst relative balance error.

        Checks unit windows, precedence with lags, completion of strict parent-period units,
        every equipment limit (1e-6 relative, the solver's tolerance), hard blending bounds,
        parent-period targets, and per-bucket and per-parent-period mass and metal balances
        (1e-9 relative).

        Raises
        ------
        SolverError
            Naming the first broken rule.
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
    def from_json(data: str) -> ShortTermScheduleResult:
        return ShortTermScheduleResult(_ext._ShortTermSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (ShortTermScheduleResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ShortTermScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        mined = float(self._inner.extraction_fractions.sum())
        return (
            f"ShortTermScheduleResult({mined:.6g}/{self._inner.num_units} units mined over "
            f"{self._inner.num_buckets} buckets, objective={self._inner.objective:.6g}, "
            f"lp_upper_bound={self._inner.lp_upper_bound:.6g}, method={self._inner.method!r})"
        )


def _check_list(values: Sequence[Any], cls: type, what: str) -> list[Any]:
    out = list(values)
    for v in out:
        if not isinstance(v, cls):
            raise InvalidInput(f"{what} must hold {cls.__name__} objects; got {type(v).__name__}")
    return out


def _needed(
    destinations: Sequence[Any], limits: Sequence[Any], blending: Sequence[Any], targets: Sequence[Any]
) -> list[str]:
    names = [d.metal_attribute for d in destinations if d.metal_attribute is not None]
    for lim in limits:
        t = lim.target
        if t.startswith("attribute:"):
            names.append(t.split(":", 1)[1])
        elif t in ("dev_metres", "backfill_m3"):
            names.append(t)
    names += [b.attribute for b in blending]
    for tg in targets:
        names += list(tg.target_metal)
    return list(dict.fromkeys(names))


def _polygon_units(table: Any) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    d = protocol_dict(table)
    if d is None and isinstance(table, Mapping):
        d = table
    if d is None or d.get("kind") != "table":
        raise InvalidInput("polygons_table must be an object or mapping of protocol kind 'table'")
    cols = dict(d.get("columns") or {})
    if "tonnes" not in cols:
        raise InvalidInput(f"polygons_table needs a 'tonnes' column; it has {sorted(cols)}")
    t = floats(cols.pop("tonnes"), "polygons_table tonnes")
    if t.ndim != 1:
        raise InvalidInput("polygons_table tonnes must be 1D")
    xyz = np.zeros((len(t), 3))
    for k, name in enumerate(("x", "y", "z")):
        if name in cols:
            xyz[:, k] = floats(cols.pop(name), f"polygons_table {name}")
    attrs = {}
    for name, values in cols.items():
        arr = np.asarray(values)
        if arr.dtype.kind in "iuf" and arr.shape == t.shape:
            attrs[str(name)] = floats(arr, f"polygons_table {name}")
    return xyz, t, attrs


def schedule_shortterm(
    precedence_arcs: Any,
    calendar: _ext.AvailabilityCalendar,
    destinations: Sequence[_ext.DestinationRule],
    equipment_limits: Sequence[_ext.EquipmentRateLimit],
    *,
    block_model: Any = None,
    density_column: str = "density",
    polygons_table: Any = None,
    coords: Any = None,
    tonnes: Any = None,
    attributes: Mapping[str, Any] | Any = None,
    blending: Sequence[_ext.BlendingConstraint] = (),
    parent_targets: Sequence[_ext.ParentPeriodTarget] = (),
    arc_lag_buckets: Any = None,
    allow_partial_polygons: bool = True,
    node_limit: int | None = 200_000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> ShortTermScheduleResult:
    """Schedule polygons, bench blocks, or underground activities across calendar buckets.

    With ``y[p, b]`` the cumulative fraction of unit ``p`` mined by the end of bucket ``b`` and
    ``w[p, d, b]`` the fraction sent to destination ``d`` in bucket ``b``, the schedule maximizes
    ``sum_b delta_b (sum_{p,d} v[p, d] w[p, d, b] - soft blending penalties)``, where ``v`` is the
    unit's value at the destination (as in :class:`DestinationRule`) and ``delta_b`` the
    calendar discount factor, subject to:

    - ``sum_d w[p, d, b] = y[p, b] - y[p, b - 1]``, with every unit of a parent target mined
      only inside the buckets of its parent period;
    - ``y[p, b] <= y[q, b - lag]`` for every arc ``(p, q)``: unit ``p`` never has more mined
      than unit ``q`` had ``lag`` buckets earlier (``lag = 0`` is a dig line);
    - ``y[p, last bucket of the parent period] = 1`` under strict reconciliation, so the bucket
      totals of every parent period equal its units' tonnes and metal;
    - every equipment limit, ``sum consumption * w <= H_b * alpha[b, e] * K_e * R_e``;
    - hard or soft head-grade bounds per bucket, and the parent-period destination tonnes
      and processed metal targets as equalities.

    With ``allow_partial_polygons`` the model is an LP solved to optimality by the in-house
    simplex (``method == "lp"``; the gap is floating-point rounding only). Without it every unit goes to one bucket and the
    in-house branch-and-bound solves the MIP (``method == "mip"``, or ``"mip_node_limit"`` when
    ``node_limit`` stops it; ``lp_upper_bound`` is then its proven bound).

    Parameters
    ----------
    precedence_arcs
        Integer array of shape (E, 2); row ``(p, q)`` means unit ``p`` needs unit ``q``.
    calendar
        Buckets, their hours, parent periods, availability, and discounting.
    destinations
        Mills, leach pads, and waste dumps.
    equipment_limits
        Rate limits; a resource the calendar does not list is always available.
    block_model, density_column, coords, tonnes, attributes
        The units, as in :func:`schedule_openpit_dbs`. ``coords`` may be left out with
        ``tonnes``; the units then sit at the origin.
    polygons_table
        The units as a protocol kind ``table`` with a ``tonnes`` column, optional ``x``,
        ``y``, ``z``, and numeric attribute columns.
    blending
        Head-grade bounds per bucket at processing destinations; one bound or one per bucket.
    parent_targets
        The units each long-term period mines and the totals its buckets must deliver. Units
        outside every mask may go in any bucket, or stay in place.
    arc_lag_buckets
        Non-negative bucket lag per arc; None for 0. Without partial units, a lag of
        ``1 + L`` is a finish-to-start rule with ``L`` idle buckets.
    allow_partial_polygons
        Let units split across buckets (LP). False schedules each unit in one bucket (MIP).
    node_limit
        Branch-and-bound node limit; None for no limit.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the branch-and-bound tie-breaking; the result does not depend on the thread
        count.

    Returns
    -------
    ShortTermScheduleResult
        Extraction and routing fractions, limit use, cash flow per bucket, bound, gap, and
        parent-period reconciliation errors.

    Raises
    ------
    InvalidInput
        Bad arrays or specifications, cyclic precedence, a strict unit whose predecessor
        cannot be mined in time, or a memory need above the budget.
    MissingColumn
        A destination, limit, blending bound, or target names an attribute not given.
    InfeasibleSchedule
        A strict parent period needs more of a limit than its buckets offer (``row`` names the
        resource, ``period`` the parent period, and ``required`` and ``available`` the two
        amounts), or no schedule meets the hard rows (``row`` names the most violated one).

    Examples
    --------
    >>> import numpy as np
    >>> import minescheduling as ms
    >>> cal = ms.AvailabilityCalendar(["W1", "W2"], [168.0, 168.0], [0, 0],
    ...                               resource_availability={"shovel": [1.0, 0.5]})
    >>> dests = [ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9,
    ...                             net_price=60.0, processing_cost_per_t=10.0),
    ...          ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0)]
    >>> limits = [ms.EquipmentRateLimit("shovel", "total_tonnes", 10.0)]
    >>> target = ms.ParentPeriodTarget(0, np.ones(3, dtype=bool))
    >>> res = ms.schedule_shortterm(np.array([[1, 0], [2, 1]]), cal, dests, limits,
    ...                             tonnes=[1000.0, 1000.0, 500.0],
    ...                             attributes={"cu": np.array([0.1, 0.5, 0.4])},
    ...                             parent_targets=[target])
    >>> bool(np.allclose(res.extraction_fractions.sum(axis=1), 1.0))
    True
    """
    if not isinstance(calendar, _ext.AvailabilityCalendar):
        raise InvalidInput(f"calendar must be an AvailabilityCalendar; got {type(calendar).__name__}")
    dests = _check_list(destinations, _ext.DestinationRule, "destinations")
    limits = _check_list(equipment_limits, _ext.EquipmentRateLimit, "equipment_limits")
    blends = _check_list(blending, _ext.BlendingConstraint, "blending")
    targets = _check_list(parent_targets, _ext.ParentPeriodTarget, "parent_targets")
    if polygons_table is not None:
        if block_model is not None or coords is not None or tonnes is not None:
            raise InvalidInput("pass polygons_table alone, without block_model, coords, or tonnes")
        xyz, t, attrs = _polygon_units(polygons_table)
        if attributes is not None:
            extra = read_blocks(
                block_model=None,
                density_column=density_column,
                coords=xyz,
                tonnes=t,
                attributes=attributes,
                needed=[],
            )
            attrs.update(extra.attributes)
    else:
        if block_model is None and coords is None and tonnes is not None:
            coords = np.zeros((len(np.asarray(tonnes)), 3))
        blocks = read_blocks(
            block_model=block_model,
            density_column=density_column,
            coords=coords,
            tonnes=tonnes,
            attributes=attributes,
            needed=_needed(dests, limits, blends, targets),
        )
        xyz, t, attrs = blocks.coords, blocks.tonnes, blocks.attributes
    arcs = arcs_array(precedence_arcs, len(t))
    lags = None
    if arc_lag_buckets is not None:
        lag = np.asarray(arc_lag_buckets)
        if lag.shape != (len(arcs),) or lag.dtype.kind not in "iu":
            raise InvalidInput(
                f"arc_lag_buckets must be an integer array of shape ({len(arcs)},); got {lag.shape} {lag.dtype}"
            )
        lags = np.ascontiguousarray(lag, dtype=np.int64)
    if not isinstance(allow_partial_polygons, (bool, np.bool_)):
        raise InvalidInput(f"allow_partial_polygons must be a bool; got {allow_partial_polygons!r}")
    inner = _ext._schedule_shortterm(
        np.ascontiguousarray(xyz, dtype=np.float64),
        np.ascontiguousarray(t, dtype=np.float64),
        {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in attrs.items()},
        arcs,
        lags,
        calendar,
        dests,
        limits,
        blends,
        targets,
        bool(allow_partial_polygons),
        _optional_count(node_limit, "node_limit"),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
    )
    return ShortTermScheduleResult(inner)

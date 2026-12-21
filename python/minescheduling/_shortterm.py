"""Short-term scheduling across nested calendar buckets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table, _ForwardingTableView
from minescheduling._protocol import needed_attributes, read_blocks, table_columns
from minescheduling._validate import (
    as_arcs,
    as_floats,
    as_ints,
    check_bool,
    check_instance,
    check_list,
    check_opt_int,
)
from minescheduling.errors import InvalidInput

_SHORTTERM_COLS = (
    "x",
    "y",
    "z",
    "tonnes",
    "bucket",
    "first_bucket",
    "last_bucket",
    "mined_fraction",
)


class ShortTermScheduleResult(_ForwardingTableView):
    """A short-term schedule over calendar buckets, its bound, and per-unit report columns.

    Arrays are indexed by unit ``p``, destination ``d`` (``destination_names`` order), and
    bucket ``b``: ``extraction_fractions`` (N, B), ``routing_fractions`` (N, D, B) (fractions of
    the whole unit, so ``routing_fractions.sum(axis=1) == extraction_fractions``), ``value``
    (N, D), ``limit_usage`` and ``limit_capacity`` (L, B) in ``equipment_limits`` order, and
    ``destination_tonnes`` (D, B). The object is protocol kind ``table`` with one row per unit:
    ``x``, ``y``, ``z``, ``tonnes``, ``bucket``, ``first_bucket``, ``last_bucket``,
    ``mined_fraction``, and the attribute columns.
    """

    __slots__ = ()
    _inner_type = _ext._ShortTermSchedule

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
        inner = self._inner
        coords = inner.coords
        ext = inner.extraction_fractions
        mined = ext > 0.0
        any_mined = mined.any(axis=1)
        cols = {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "tonnes": inner.tonnes,
            "bucket": inner.bucket,
            "first_bucket": np.where(any_mined, mined.argmax(axis=1), -1).astype(np.int32),
            "last_bucket": np.where(any_mined, ext.shape[1] - 1 - mined[:, ::-1].argmax(axis=1), -1).astype(
                np.int32
            ),
            "mined_fraction": ext.sum(axis=1),
        }
        for name in inner.attribute_names:
            cols.setdefault(name, inner.attribute(name))
        return cols

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*_SHORTTERM_COLS, *self._inner.attribute_names)))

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

    def __repr__(self) -> str:
        mined = float(self._inner.extraction_fractions.sum())
        return (
            f"ShortTermScheduleResult({mined:.6g}/{self._inner.num_units} units mined over "
            f"{self._inner.num_buckets} buckets, objective={self._inner.objective:.6g}, "
            f"lp_upper_bound={self._inner.lp_upper_bound:.6g}, method={self._inner.method!r})"
        )


def _polygon_units(table: Any) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    cols, _ = table_columns(table, "polygons_table", ("table",), allow_mapping=True)
    if "tonnes" not in cols:
        raise InvalidInput(f"polygons_table needs a 'tonnes' column; it has {sorted(cols)}")
    t = as_floats(cols.pop("tonnes"), "polygons_table tonnes", ndim=1)
    xyz = np.zeros((len(t), 3))
    for k, name in enumerate(("x", "y", "z")):
        if name in cols:
            xyz[:, k] = as_floats(cols.pop(name), f"polygons_table {name}")
    attrs = {
        str(name): as_floats(values, f"polygons_table {name}")
        for name, values in cols.items()
        if np.asarray(values).dtype.kind in "iuf" and np.asarray(values).shape == t.shape
    }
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
    check_instance(calendar, _ext.AvailabilityCalendar, "calendar")
    dests = check_list(destinations, _ext.DestinationRule, "destinations")
    limits = check_list(equipment_limits, _ext.EquipmentRateLimit, "equipment_limits")
    blends = check_list(blending, _ext.BlendingConstraint, "blending")
    targets = check_list(parent_targets, _ext.ParentPeriodTarget, "parent_targets")
    if polygons_table is not None:
        if block_model is not None or coords is not None or tonnes is not None:
            raise InvalidInput("pass polygons_table alone, without block_model, coords, or tonnes")
        xyz, t, attrs = _polygon_units(polygons_table)
        if attributes is not None:
            attrs.update(
                read_blocks(
                    block_model=None,
                    density_column=density_column,
                    coords=xyz,
                    tonnes=t,
                    attributes=attributes,
                    needed=(),
                ).attributes
            )
    else:
        if block_model is None and coords is None and tonnes is not None:
            coords = np.zeros((len(np.asarray(tonnes)), 3))
        blocks = read_blocks(
            block_model=block_model,
            density_column=density_column,
            coords=coords,
            tonnes=tonnes,
            attributes=attributes,
            needed=needed_attributes(dests, limits=limits, blending=blends, targets=targets),
        )
        xyz, t, attrs = blocks.coords, blocks.tonnes, blocks.attributes
    arcs = as_arcs(precedence_arcs, n=len(t))
    lags = (
        None if arc_lag_buckets is None else as_ints(arc_lag_buckets, "arc_lag_buckets", shape=(len(arcs),))
    )
    return ShortTermScheduleResult(
        _ext._schedule_shortterm(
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
            check_bool(allow_partial_polygons, "allow_partial_polygons"),
            check_opt_int(node_limit, "node_limit"),
            check_opt_int(max_memory_bytes, "max_memory_bytes"),
            int(seed),
        )
    )

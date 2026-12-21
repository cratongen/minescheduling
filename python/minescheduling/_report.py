"""Period summary reports and activity Gantt tables for every kind of schedule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import OpenPitScheduleResult, Table, _RustWrapper, _TableView
from minescheduling.errors import InvalidInput, SolverError


class PeriodReport(_TableView, _RustWrapper):
    """Per-period summary of a schedule, protocol kind ``table`` with one row per period.

    Columns, in order: ``period`` (label), ``period_index``, ``duration_years``,
    ``discount_factor``, ``mined_tonnes``, ``ore_mined_tonnes`` and ``waste_mined_tonnes``
    (mined tonnes sent straight to processing and to waste), ``<dest>_tonnes`` (all feed,
    reclaim included), ``<dest>_<attr>_grade`` at processing destinations (NaN without feed),
    ``mined_<attr>_metal``, ``recovered_<attr>_metal``, ``<pile>_inflow_tonnes``,
    ``<pile>_reclaim_tonnes``, ``<pile>_closing_tonnes``, ``<pile>_bin<j>_closing_tonnes``,
    ``cash_flow``, ``discounted_cash_flow``, ``cumulative_npv``, ``lp_upper_bound`` (the same in
    every row, NaN without a bound), and for stochastic schedules the risk profile over the
    realizations: ``<q>_min``, ``<q>_mean``, ``<q>_max``, ``<q>_p10``, ``<q>_p50``, and ``<q>_p90`` for
    ``q`` in ``ore_mined_tonnes`` (tonnes sent straight from the pit to processing destinations),
    ``ore_<attr>_metal`` (contained metal sent straight to processing), ``cumulative_npv``, and
    per stockpile ``<pile>_inflow_tonnes``, ``<pile>_reclaim_tonnes``, and
    ``<pile>_closing_tonnes``, then ``period_cvar``.

    In every period ``mined_tonnes == ore_mined_tonnes + waste_mined_tonnes + sum of the
    stockpile inflows``, and ``discounted_cash_flow`` sums to the schedule's NPV.
    """

    __slots__ = ()
    _inner_type = _ext._PeriodReport

    @property
    def labels(self) -> list[str]:
        return self._inner.labels

    @property
    def balance_error(self) -> float:
        """Worst relative mass, metal, or inventory balance error found while summarizing."""
        return self._inner.balance_error

    @property
    def units(self) -> dict[str, str]:
        return dict(self._inner.units)

    def table(self) -> Table:
        return Table(
            {"period": np.array(self._inner.labels), **self._inner.columns()}, units=self._inner.units
        )

    @property
    def column_names(self) -> tuple[str, ...]:
        return ("period", *self._inner.column_names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.table()[name]

    def __len__(self) -> int:
        return len(self._inner.labels)

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_pyarrow(self) -> Any:
        return self.table().to_pyarrow()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> PeriodReport:
        return PeriodReport(_ext._PeriodReport.from_json(data))

    def __repr__(self) -> str:
        return f"PeriodReport({len(self)} periods, columns={list(self.column_names)})"


def _f64(v: Any) -> np.ndarray:
    return np.ascontiguousarray(v, dtype=np.float64)


def _i64(v: Any) -> np.ndarray:
    return np.ascontiguousarray(v, dtype=np.int64)


class _Flows:
    """Flows of one schedule, gathered before the Rust summary."""

    def __init__(self, num_periods: int, attributes: Sequence[str]) -> None:
        self.t, self.attributes = num_periods, list(attributes)
        self.rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def add(self, period: Any, source: Any, sink: Any, tonnes: Any, metal: Any) -> None:
        t = np.asarray(tonnes, dtype=np.float64).reshape(-1)
        keep, k = t != 0, len(t)
        self.rows.append(
            (
                np.broadcast_to(np.asarray(period, dtype=np.int64), (k,))[keep],
                np.broadcast_to(np.asarray(source, dtype=np.int64), (k,))[keep],
                np.broadcast_to(np.asarray(sink, dtype=np.int64), (k,))[keep],
                t[keep],
                np.asarray(metal, dtype=np.float64).reshape(k, len(self.attributes))[keep],
            )
        )

    def arrays(self) -> tuple[np.ndarray, ...]:
        na = len(self.attributes)
        if not self.rows:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty, np.zeros(0), np.zeros((0, na))
        p, s, d, t, m = zip(*self.rows, strict=True)
        return (
            _i64(np.concatenate(p)),
            _i64(np.concatenate(s)),
            _i64(np.concatenate(d)),
            _f64(np.concatenate(t)),
            _f64(np.concatenate(m).reshape(-1, na)),
        )


def _summarize(
    *,
    time_axis: Any,
    destinations: Sequence[Any],
    flows: _Flows,
    mined_tonnes: Any,
    mined_metal: Any,
    cash_flow: Any,
    lp_upper_bound: float,
    stockpiles: Sequence[str] = (),
    bin_closing: Sequence[np.ndarray] = (),
    extra: Sequence[tuple[str, np.ndarray]] = (),
) -> PeriodReport:
    period, source, sink, tonnes, metal = flows.arrays()
    labels = getattr(time_axis, "bucket_labels", None) or time_axis.labels
    years = getattr(time_axis, "bucket_years", None)
    if years is None:
        years = time_axis.period_years
    return PeriodReport(
        _ext._summarize_periods(
            list(labels),
            _f64(years),
            _f64(time_axis.discount_factors),
            [d.name for d in destinations],
            [d.kind != "waste" for d in destinations],
            [d.metal_attribute for d in destinations],
            [float(d.recovery) for d in destinations],
            list(stockpiles),
            flows.attributes,
            period,
            source,
            sink,
            tonnes,
            metal,
            _f64(mined_tonnes),
            _f64(np.asarray(mined_metal).reshape(flows.t, len(flows.attributes))),
            [_f64(np.nan_to_num(b)) for b in bin_closing],
            _f64(cash_flow),
            float(lp_upper_bound),
            [(name, _f64(v)) for name, v in extra],
        )
    )


def _mined(
    period: np.ndarray, tonnes: np.ndarray, grades: np.ndarray, nt: int
) -> tuple[np.ndarray, np.ndarray]:
    mined_t = np.array([tonnes[period == t].sum() for t in range(nt)])
    mined_m = np.array([(tonnes[period == t, None] * grades[period == t]).sum(axis=0) for t in range(nt)])
    return mined_t, mined_m.reshape(nt, grades.shape[1])


def _grades(result: Any, names: Sequence[str], n: int) -> np.ndarray:
    return (
        np.column_stack([np.asarray(result.attribute(a), dtype=np.float64) for a in names])
        if names
        else np.zeros((n, 0))
    )


def _shortterm(res: Any) -> PeriodReport:
    cal, names, tonnes = res.calendar, list(res.attribute_names), np.asarray(res.tonnes)
    g = _grades(res, names, len(tonnes))
    ext, route = np.asarray(res.extraction_fractions), np.asarray(res.routing_fractions)
    flows = _Flows(cal.num_buckets, names)
    p_idx, d_idx, b_idx = np.nonzero(route)
    w = route[p_idx, d_idx, b_idx] * tonnes[p_idx]
    flows.add(b_idx, -1, d_idx, w, w[:, None] * g[p_idx])
    return _summarize(
        time_axis=cal,
        destinations=res.destinations,
        flows=flows,
        mined_tonnes=(tonnes[:, None] * ext).sum(axis=0),
        mined_metal=np.einsum("pb,pa->ba", tonnes[:, None] * ext, g),
        cash_flow=np.asarray(res.cash_flow) - np.asarray(res.penalty),
        lp_upper_bound=res.lp_upper_bound,
    )


def _openpit(res: OpenPitScheduleResult) -> PeriodReport:
    names = list(res.attribute_names)
    tonnes, period, dest = np.asarray(res.tonnes), np.asarray(res.period), np.asarray(res.destination)
    g, nt = _grades(res, names, len(tonnes)), res.num_periods
    flows, sel = _Flows(nt, names), period >= 0
    flows.add(period[sel], -1, dest[sel], tonnes[sel], tonnes[sel, None] * g[sel])
    mined_t, mined_m = _mined(period, tonnes, g, nt)
    value = np.asarray(res.value)
    return _summarize(
        time_axis=res.horizon,
        destinations=res._inner.destinations,
        flows=flows,
        mined_tonnes=mined_t,
        mined_metal=mined_m,
        cash_flow=[value[period == t].sum() for t in range(nt)],
        lp_upper_bound=res.lp_upper_bound,
    )


def _stockpile(res: Any, *, cash_flow: Any = None, lp_upper_bound: float | None = None) -> PeriodReport:
    inner = res._inner
    names, tonnes, period = list(inner.attribute_names), np.asarray(inner.tonnes), np.asarray(inner.period)
    g, nt, route = _grades(inner, names, len(tonnes)), inner.num_periods, np.asarray(inner.routing_fractions)
    flows, sel = _Flows(nt, names), period >= 0
    for s in range(route.shape[1]):
        w = tonnes[sel] * route[sel, s]
        flows.add(period[sel], -1, s, w, w[:, None] * g[sel])
    reclaim, mixed = np.asarray(inner.bin_reclaim_tonnes), np.nan_to_num(np.asarray(inner.mixed_grade))
    nk = len(inner.stockpile_names)
    for k in range(nk):
        for j in range(reclaim.shape[1]):
            for d in range(reclaim.shape[2]):
                r = reclaim[k, j, d, :]
                flows.add(np.arange(nt), k, d, r, r[:, None] * mixed[k, j, :, :])
    mined_t, mined_m = _mined(period, tonnes, g, nt)
    closing = np.asarray(inner.bin_closing_tonnes)
    return _summarize(
        time_axis=inner.horizon,
        destinations=inner.destinations,
        stockpiles=inner.stockpile_names,
        flows=flows,
        mined_tonnes=mined_t,
        mined_metal=mined_m,
        bin_closing=[closing[k] for k in range(nk)],
        cash_flow=inner.cash_flow if cash_flow is None else cash_flow,
        lp_upper_bound=inner.lp_upper_bound if lp_upper_bound is None else lp_upper_bound,
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[order])
    i = int(np.searchsorted(cdf, q * cdf[-1] - 1e-12, side="left"))
    return float(values[order][min(i, len(values) - 1)])


def _stochastic(res: Any, destinations: Sequence[Any] | None) -> PeriodReport:
    if destinations is None:
        raise InvalidInput(
            "a stochastic schedule does not keep its destination rules; pass destinations=[...] "
            "as given to schedule_stochastic"
        )
    dests = list(destinations)
    if [d.name for d in dests] != list(res.destination_names):
        raise InvalidInput(
            f"destinations {[d.name for d in dests]} do not match the schedule's {res.destination_names}"
        )
    hz, nt, nd, p = res.horizon, res.num_periods, len(dests), np.asarray(res.scenario_probabilities)
    names = sorted({d.metal_attribute for d in dests if d.metal_attribute is not None and d.kind != "waste"})
    piles = list(res.stockpile_names)
    dest_t = np.asarray(res.destination_tonnes)
    dest_m = np.asarray(res.destination_metal)
    direct_t, direct_m = dest_t.copy(), dest_m.copy()
    flows, pile_cols, closing = _Flows(nt, names), [], []
    t_idx = np.arange(nt)
    if piles:
        attrs = list(res.attribute_names)
        reclaim, in_m, close_m = res.bin_reclaim_tonnes, res.bin_inflow_metal, res.bin_closing_metal
        out = reclaim.sum(axis=2)
        prev_m = np.concatenate([np.zeros_like(close_m[..., :1, :]), close_m[..., :-1, :]], axis=-2)
        reclaimed_m = prev_m + in_m - close_m
        rm_scale = np.maximum(1.0, np.abs(prev_m) + np.abs(in_m))
        reclaimed_m = np.where((reclaimed_m < 0.0) & (reclaimed_m >= -1e-9 * rm_scale), 0.0, reclaimed_m)
        share = np.divide(reclaim, out[:, :, None], out=np.zeros_like(reclaim), where=out[:, :, None] > 0)
        inflow = res.bin_inflow_tonnes
        for k, name in enumerate(piles):
            m_in = (
                np.column_stack([in_m[k, :, attrs.index(a)].sum(axis=0) @ p for a in names])
                if names
                else np.zeros((nt, 0))
            )
            flows.add(t_idx, -1, nd + k, inflow[k].sum(axis=0) @ p, m_in)
            for d, rule in enumerate(dests):
                r_t, m = reclaim[k, :, d].sum(axis=0), np.zeros((nt, len(names)))
                if rule.metal_attribute in names and rule.kind != "waste":
                    r_m = (share[k, :, d] * reclaimed_m[k, :, attrs.index(rule.metal_attribute)]).sum(axis=0)
                    m[:, names.index(rule.metal_attribute)] = r_m @ p
                    direct_m[d] -= r_m
                flows.add(t_idx, k, d, r_t @ p, m)
                direct_t[d] -= r_t
            closing.append(res.bin_closing_tonnes[k] @ p)
            pile_cols += [
                (f"{name}_inflow_tonnes", inflow[k].sum(axis=0)),
                (f"{name}_reclaim_tonnes", reclaim[k].sum(axis=(0, 1))),
                (f"{name}_closing_tonnes", res.bin_closing_tonnes[k].sum(axis=0)),
            ]
        t_scale = np.maximum(1.0, np.abs(dest_t))
        m_scale = np.maximum(1.0, np.abs(dest_m))
        direct_t = np.where((direct_t < 0.0) & (direct_t >= -1e-9 * t_scale), 0.0, direct_t)
        direct_m = np.where((direct_m < 0.0) & (direct_m >= -1e-9 * m_scale), 0.0, direct_m)
        if np.any(direct_t < 0.0) or np.any(direct_m < 0.0):
            raise SolverError("stockpile reclaim exceeds destination tonnes or metal")
    for d, rule in enumerate(dests):
        m = np.zeros((nt, len(names)))
        if rule.metal_attribute in names and rule.kind != "waste":
            m[:, names.index(rule.metal_attribute)] = direct_m[d] @ p
        flows.add(t_idx, -1, d, direct_t[d] @ p, m)
    period, source, _, _, metal = flows.arrays()
    pit = source < 0
    mined_m = np.array([metal[pit & (period == t)].sum(axis=0) for t in range(nt)]).reshape(nt, len(names))
    cf, df = np.asarray(res.period_cash_flow_by_scenario), np.asarray(hz.discount_factors)
    processing = [d for d, rule in enumerate(dests) if rule.kind != "waste"]
    per_scenario = [
        ("ore_mined_tonnes", direct_t[processing].sum(axis=0)),
        *(
            (f"ore_{a}_metal", direct_m[[d for d in processing if dests[d].metal_attribute == a]].sum(axis=0))
            for a in names
        ),
        ("cumulative_npv", np.cumsum(cf, axis=0)),
        *pile_cols,
    ]
    extra = []
    for name, x in per_scenario:
        extra += [
            (f"{name}_min", x.min(axis=1)),
            (f"{name}_mean", x @ p),
            (f"{name}_max", x.max(axis=1)),
            *(
                (f"{name}_p{q}", np.array([_weighted_quantile(x[t], p, q / 100) for t in range(nt)]))
                for q in (10, 50, 90)
            ),
        ]
    extra.append(("period_cvar", np.asarray(res.period_cvar)))
    return _summarize(
        time_axis=hz,
        destinations=dests,
        stockpiles=piles,
        flows=flows,
        mined_tonnes=np.asarray(res.mined_tonnes) @ p,
        mined_metal=mined_m,
        bin_closing=closing,
        cash_flow=(cf @ p) / df,
        lp_upper_bound=res.lp_upper_bound,
        extra=extra,
    )


def summarize_period_schedule(schedule: Any, *, destinations: Sequence[Any] | None = None) -> PeriodReport:
    """The period-by-period summary table of a schedule.

    Every schedule is reduced to flows of tonnes and contained metal from the pit or a
    stockpile to a destination or a stockpile. The Rust summary adds them up per period and
    checks that mined tonnes and metal equal the flows that leave the pit and that every
    stockpile closes at its opening plus inflow minus reclaim, within 1e-9 relative.

    Parameters
    ----------
    schedule
        An :class:`OpenPitScheduleResult`, :class:`StockpileScheduleResult`,
        :class:`UndergroundStrategicScheduleResult` (its routing, with the underground costs in
        the cash flow), :class:`ShortTermScheduleResult` (one row per bucket; the cash flow is
        net of soft blending penalties, so the discounted cash flow sums to the objective), or
        :class:`StochasticScheduleResult` (expected tonnes, stockpile flows, and cash flow; the
        minimum, mean, maximum, P10, P50, and P90 over the realizations of ore tonnes and ore
        metal sent straight from the pit, cumulative discounted cash flow, and each stockpile's
        inflow, reclaim, and closing tonnes; and the period CVaR), from
        :func:`schedule_stochastic` or :func:`evaluate_fixed_schedule`.
    destinations
        The destination rules of a stochastic schedule, which does not keep them. Ignored for
        the other schedules.

    Returns
    -------
    PeriodReport
        Protocol kind ``table`` with one row per period or bucket.

    Raises
    ------
    InvalidInput
        An unsupported schedule, or missing or mismatched destinations for a stochastic one.
    SolverError
        When the schedule's flows do not balance.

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
    >>> res = ms.schedule_openpit_dbs(arcs, horizon, dests, [], block_model=model)
    >>> report = ms.summarize_period_schedule(res)
    >>> bool(abs(report["discounted_cash_flow"].sum() - res.npv) < 1e-6 * max(1.0, abs(res.npv)))
    True
    """
    from minescheduling._shortterm import ShortTermScheduleResult
    from minescheduling._stochastic import StochasticScheduleResult
    from minescheduling._stockpile import StockpileScheduleResult
    from minescheduling._strategic import UndergroundStrategicScheduleResult

    if isinstance(schedule, ShortTermScheduleResult):
        return _shortterm(schedule)
    if isinstance(schedule, OpenPitScheduleResult):
        return _openpit(schedule)
    if isinstance(schedule, StockpileScheduleResult):
        return _stockpile(schedule)
    if isinstance(schedule, UndergroundStrategicScheduleResult):
        return _stockpile(
            schedule.routing,
            cash_flow=np.asarray(schedule.period_table()["cash_flow"]),
            lp_upper_bound=schedule.lp_upper_bound,
        )
    if isinstance(schedule, StochasticScheduleResult):
        return _stochastic(schedule, destinations)
    raise InvalidInput(f"summarize_period_schedule cannot summarize a {type(schedule).__name__}")


_KINDS = ("decline", "level_access", "ore_drive", "stope", "backfill")


def activity_gantt_table(schedule: Any) -> Table:
    """One Gantt bar per scheduled activity, protocol kind ``table``.

    Columns: ``activity`` (id), ``kind``, ``level``, ``start``, and ``finish`` (inclusive period
    or bucket indices), sorted by level, start, kind, and id. Unscheduled activities are left
    out.

    Parameters
    ----------
    schedule
        An :class:`UndergroundActivityScheduleResult` (kinds ``decline``, ``level_access``,
        ``ore_drive``, ``stope``, ``backfill``), an :class:`UndergroundStrategicScheduleResult`
        (a ``stope`` and a ``backfill`` bar per mined stope), or a
        :class:`ShortTermScheduleResult` (one ``unit`` bar per mined unit from its first to its
        last bucket, with the ``level`` attribute as level when the units carry one).

    Returns
    -------
    Table

    Raises
    ------
    InvalidInput
        For any other object.
    """
    from minescheduling._shortterm import ShortTermScheduleResult
    from minescheduling._strategic import UndergroundStrategicScheduleResult
    from minescheduling._underground import UndergroundActivityScheduleResult

    if isinstance(schedule, UndergroundActivityScheduleResult):
        args = (
            _i64(schedule.activity_id),
            [_KINDS[int(k)] for k in schedule.activity_kind],
            _i64(schedule.level),
            _i64(schedule.start_period),
            _i64(schedule.finish_period),
        )
    elif isinstance(schedule, UndergroundStrategicScheduleResult):
        sid, lvl = _i64(schedule.stope_id), _i64(schedule.stope_level)
        periods = np.concatenate([_i64(schedule.stope_period), _i64(schedule.fill_period)])
        args = (
            np.concatenate([sid, sid]),
            ["stope"] * len(sid) + ["backfill"] * len(sid),
            np.concatenate([lvl, lvl]),
            periods,
            periods,
        )
    elif isinstance(schedule, ShortTermScheduleResult):
        t = schedule.table()
        if "level" in schedule.attribute_names:
            raw_level = np.asarray(schedule.attribute("level"), dtype=np.float64)
            if np.any(np.isinf(raw_level)):
                raise InvalidInput("level attribute must not contain inf")
            rounded = np.round(np.where(np.isnan(raw_level), 0.0, raw_level))
            if np.any((rounded < -(2**62)) | (rounded > 2**62)):
                raise InvalidInput("level attribute values do not fit in int64")
            level = _i64(rounded)
        else:
            level = np.zeros(len(t), dtype=np.int64)
        args = (
            np.arange(len(t), dtype=np.int64),
            ["unit"] * len(t),
            level,
            _i64(t["first_bucket"]),
            _i64(t["last_bucket"]),
        )
    else:
        raise InvalidInput(f"activity_gantt_table cannot read a {type(schedule).__name__}")
    cols = _ext._gantt_rows(*args)
    cols["kind"] = np.array(cols["kind"], dtype=str)
    return Table(cols)

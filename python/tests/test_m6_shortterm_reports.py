"""M6 acceptance: short-term schedules nested in a two-year direct block schedule, checked
rule by rule in NumPy; optimality against an independent brute force over every bucket
assignment and against an LP closed form; the pre-solve bottleneck error; period report
columns recomputed in NumPy for every schedule kind; table exports; and the plots."""

from __future__ import annotations

import doctest
import itertools
import json
import os
import pickle
import subprocess
import sys

import minescheduling as ms
import minescheduling._report as rp
import minescheduling._shortterm as st
import numpy as np
import pytest

TOL = 1e-9
ROW = 1e-6  # simplex row tolerance, relative
BUDGET = 256 * 1024 * 1024
MINE, PROC, REC, PRICE = 2.0, 12.0, 0.9, 60.0


def _dests() -> list[ms.DestinationRule]:
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=REC,
            net_price=PRICE,
            processing_cost_per_t=PROC,
            mining_cost_per_t=MINE,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=MINE),
    ]


def _values(tonnes: np.ndarray, cu: np.ndarray) -> np.ndarray:
    """Unit value at (mill, waste), shape (N, 2), written here."""
    return np.column_stack([tonnes * (cu * REC * PRICE - PROC - MINE), -tonnes * MINE])


def _discount(hours: np.ndarray, rate: float) -> np.ndarray:
    return (1.0 + rate) ** -(np.cumsum(hours) / 8766.0)


def _close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _check_precedence(res: ms.ShortTermScheduleResult, tol: float = ROW) -> None:
    y = np.cumsum(res.extraction_fractions, axis=1)
    for (p, q), lag in zip(res.precedence_arcs, res.arc_lag_buckets, strict=True):
        for b in range(res.num_buckets):
            prev = y[q, b - lag] if b - lag >= 0 else 0.0
            assert y[p, b] <= prev + tol, f"arc ({p}, {q}) lag {lag} broken in bucket {b}"


def _check_capacity(res: ms.ShortTermScheduleResult, cal: ms.AvailabilityCalendar) -> None:
    """Usage recomputed from the routing, against hours * availability * units * rate."""
    hours = np.asarray(cal.bucket_hours)
    avail = cal.resource_availability
    route = res.routing_fractions * res.tonnes[:, None, None]
    names = res.destination_names
    for lim, used in zip(res.equipment_limits, res.limit_usage, strict=True):
        alpha = np.asarray(avail.get(lim.resource_name, np.ones(len(hours))))
        cap = hours * alpha * lim.max_units_active * lim.nominal_rate_per_hour
        np.testing.assert_allclose(lim.capacity(cal), cap, rtol=TOL)
        if lim.target == "total_tonnes":
            mine = route.sum(axis=1).sum(axis=0)
        elif lim.target.startswith("destination_tonnes:"):
            mine = route[:, names.index(lim.target.split(":", 1)[1]), :].sum(axis=0)
        else:
            raise AssertionError(lim.target)
        np.testing.assert_allclose(used, mine, rtol=1e-9, atol=1e-6)
        assert np.all(mine <= cap * (1 + ROW) + ROW), f"{lim.resource_name} over capacity"


# ---------------------------------------------------------------------------------------------
# 1. Nested reconciliation with a two-year DBS


def _dbs():
    model = ms.datasets.synthetic_section(8, 4, seed=3)
    arcs = ms.datasets.cone_arcs(model["count"])
    tonnes = 10.0 * 10.0 * 10.0 * 2.7
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[8 * tonnes] * 2)]
    res = ms.schedule_openpit_dbs(arcs, horizon, _dests(), caps, block_model=model, max_memory_bytes=BUDGET)
    return res, arcs


def test_shortterm_nested_reconciliation():
    dbs, arcs = _dbs()
    period = dbs.period
    keep = np.flatnonzero(period >= 0)
    assert set(period[keep]) == {0, 1}, "the DBS should mine in both years"
    index = -np.ones(len(period), dtype=np.int64)
    index[keep] = np.arange(len(keep))
    sub = np.array([(index[p], index[q]) for p, q in arcs if index[p] >= 0], dtype=np.int64)
    assert np.all(sub >= 0), "a mined block's predecessors are mined"
    tonnes = dbs.tonnes[keep]
    cu = dbs.attribute("cu")[keep]
    par = period[keep]
    mill = dbs.destination[keep] == dbs.destination_names.index("mill")

    hours = np.full(24, 730.0)
    crusher_alpha = np.ones(24)
    crusher_alpha[3] = 0.2  # month 4 maintenance
    cal = ms.AvailabilityCalendar(
        [f"Y{1 + b // 12}M{1 + b % 12:02d}" for b in range(24)],
        hours,
        [b // 12 for b in range(24)],
        resource_availability={"crusher": crusher_alpha.tolist()},
        discount_rate_annual=0.1,
    )
    np.testing.assert_allclose(cal.discount_factors, _discount(hours, 0.1), rtol=TOL)
    rock = max(tonnes[par == t].sum() for t in (0, 1))
    ore = max(tonnes[(par == t) & mill].sum() for t in (0, 1))
    limits = [
        ms.EquipmentRateLimit("shovel", "total_tonnes", 1.3 * rock / 12 / 730.0),
        ms.EquipmentRateLimit(
            "crusher", "destination_tonnes:mill", 0.75 * ore / 12 / 730.0, max_units_active=2
        ),
    ]
    targets = [
        ms.ParentPeriodTarget(
            t,
            par == t,
            target_ore_tonnes={"mill": float(tonnes[(par == t) & mill].sum())},
            target_metal={"cu": float((tonnes * cu)[(par == t) & mill].sum())},
        )
        for t in (0, 1)
    ]
    res = ms.schedule_shortterm(
        sub,
        cal,
        _dests(),
        limits,
        coords=dbs.coords[keep],
        tonnes=tonnes,
        attributes={"cu": cu},
        parent_targets=targets,
        max_memory_bytes=BUDGET,
    )
    assert res.method == "lp" and res.gap_abs <= 1e-9 * abs(res.objective)
    assert res.verify() <= TOL
    _check_precedence(res)
    _check_capacity(res, cal)
    ext = res.extraction_fractions
    # Every unit is mined inside its parent year, so the buckets reconcile exactly.
    for t in (0, 1):
        window = slice(12 * t, 12 * t + 12)
        outside = np.ones(24, dtype=bool)
        outside[window] = False
        assert np.all(ext[par == t][:, outside] == 0.0), "a unit left its parent period"
        np.testing.assert_allclose(ext[par == t][:, window].sum(axis=1), 1.0, rtol=0, atol=TOL)
        mined = (tonnes[:, None] * ext)[:, window].sum()
        metal = (tonnes[:, None] * cu[:, None] * ext)[:, window].sum()
        assert _close(mined, tonnes[par == t].sum(), TOL)
        assert _close(metal, (tonnes * cu)[par == t].sum(), TOL)
        routed = res.routing_fractions[:, 0, window] * tonnes[:, None]
        assert _close(routed.sum(), targets[t].target_ore_tonnes["mill"], ROW)
        assert _close((routed * cu[:, None]).sum(), targets[t].target_metal["cu"], ROW)
    crusher = limits[1].capacity(cal)
    assert crusher[3] == pytest.approx(0.2 * crusher[2])
    assert res.destination_tonnes[0, 3] <= crusher[3] * (1 + ROW)
    for key, err in res.parent_reconciliation_error.items():
        assert abs(err) <= ROW * max(1.0, tonnes.sum()), key
    # The LP is solved exactly, so the discounted cash flow is its objective and bound.
    np.testing.assert_allclose(res.value, _values(tonnes, cu), rtol=TOL)
    df = np.asarray(cal.discount_factors)
    w = res.routing_fractions
    obj = np.einsum("pdb,pd,b->", w, res.value, df)
    assert _close(obj, res.objective, 1e-9)
    assert _close(res.objective, res.lp_upper_bound, 1e-9)


# ---------------------------------------------------------------------------------------------
# 2. Optimality: brute force (MIP) and closed form (LP)


def _tiny(seed: int):
    rng = np.random.default_rng(seed)
    n = 5
    tonnes = rng.uniform(80.0, 160.0, size=n).round()
    cu = rng.lognormal(np.log(0.4), 0.6, size=n)
    arcs = np.array([(1, 0), (2, 0), (3, 1), (4, 2), (4, 3)], dtype=np.int64)
    lags = rng.integers(0, 2, size=len(arcs))
    hours = np.array([100.0, 60.0, 120.0])
    rate = float(rng.uniform(1.2, 2.0))
    alpha = [1.0, float(rng.uniform(0.3, 1.0)), 1.0]
    return tonnes, cu, arcs, lags, hours, rate, alpha


def _brute_force(tonnes, cu, arcs, lags, cap, df, mandatory):
    """Best objective over every bucket (or none) per unit, written here."""
    n, nb = len(tonnes), len(cap)
    best_v = _values(tonnes, cu).max(axis=1)
    best = -np.inf
    for assign in itertools.product(range(-1, nb), repeat=n):
        a = np.array(assign)
        if np.any(a[mandatory] < 0):
            continue
        ok = True
        for (p, q), lag in zip(arcs, lags, strict=True):
            if a[p] >= 0 and (a[q] < 0 or a[p] < a[q] + lag):
                ok = False
                break
        if not ok:
            continue
        used = np.array([tonnes[a == b].sum() for b in range(nb)])
        if np.any(used > cap * (1 + 1e-12)):
            continue
        val = sum(df[a[p]] * best_v[p] for p in range(n) if a[p] >= 0)
        best = max(best, val)
    return best


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("strict", [False, True])
def test_mip_matches_brute_force(seed, strict):
    tonnes, cu, arcs, lags, hours, rate, alpha = _tiny(seed)
    if strict:
        rate *= 2.5  # room for every unit, so the brute force has feasible assignments
    cal = ms.AvailabilityCalendar(
        ["a", "b", "c"], hours, [0, 0, 0], resource_availability={"shovel": alpha}, discount_rate_annual=8.0
    )
    lim = ms.EquipmentRateLimit("shovel", "total_tonnes", rate)
    cap = hours * np.array(alpha) * rate
    df = _discount(hours, 8.0)
    mandatory = np.full(len(tonnes), strict)
    expect = _brute_force(tonnes, cu, arcs, lags, cap, df, mandatory)
    targets = [ms.ParentPeriodTarget(0, np.ones(len(tonnes), dtype=bool))] if strict else []
    kw = {
        "tonnes": tonnes,
        "attributes": {"cu": cu},
        "arc_lag_buckets": lags,
        "parent_targets": targets,
        "max_memory_bytes": BUDGET,
    }
    if not np.isfinite(expect):
        with pytest.raises(ms.InfeasibleSchedule):
            ms.schedule_shortterm(arcs, cal, _dests(), [lim], allow_partial_polygons=False, **kw)
        return
    mip = ms.schedule_shortterm(arcs, cal, _dests(), [lim], allow_partial_polygons=False, **kw)
    assert mip.method == "mip" and mip.mip_status == "optimal"
    assert _close(mip.objective, expect, 1e-7), (mip.objective, expect)
    assert mip.verify() <= TOL
    _check_precedence(mip)
    ext = mip.extraction_fractions
    assert np.all((ext == 0.0) | (ext == 1.0))
    lp = ms.schedule_shortterm(arcs, cal, _dests(), [lim], **kw)
    assert lp.objective >= expect - 1e-7 * max(1.0, abs(expect))
    assert mip.lp_upper_bound >= mip.objective - 1e-9


def test_lp_closed_form_split():
    """One unit too large for bucket 0: the LP mines all bucket 0 allows, then the rest."""
    tonnes, cu = np.array([300.0]), np.array([1.0])
    hours = np.array([100.0, 100.0])
    cal = ms.AvailabilityCalendar(["a", "b"], hours, [0, 0], discount_rate_annual=0.5)
    lim = ms.EquipmentRateLimit("shovel", "total_tonnes", 2.0)
    res = ms.schedule_shortterm(
        np.zeros((0, 2), dtype=np.int64),
        cal,
        _dests(),
        [lim],
        tonnes=tonnes,
        attributes={"cu": cu},
        parent_targets=[ms.ParentPeriodTarget(0, np.array([True]))],
        max_memory_bytes=BUDGET,
    )
    df = _discount(hours, 0.5)
    v = _values(tonnes, cu)[0, 0]
    f0 = 200.0 / 300.0
    np.testing.assert_allclose(res.extraction_fractions[0], [f0, 1 - f0], rtol=TOL)
    assert _close(res.objective, v * (f0 * df[0] + (1 - f0) * df[1]), 1e-9)
    assert res.bucket.tolist() == [0]


# ---------------------------------------------------------------------------------------------
# 3. Shutdowns and the bottleneck error


def test_shutdown_bucket_and_bottleneck_error():
    tonnes = np.array([400.0, 400.0, 400.0])
    cu = np.array([0.8, 0.6, 0.2])
    arcs = np.array([[1, 0], [2, 1]], dtype=np.int64)
    hours = np.array([168.0, 168.0, 168.0])
    cal = ms.AvailabilityCalendar(
        ["W1", "W2", "W3"], hours, [0, 0, 0], resource_availability={"shovel": [1.0, 0.0, 1.0]}
    )
    lim = ms.EquipmentRateLimit("shovel", "total_tonnes", 4.0)
    kw = {"tonnes": tonnes, "attributes": {"cu": cu}, "max_memory_bytes": BUDGET}
    res = ms.schedule_shortterm(
        arcs, cal, _dests(), [lim], parent_targets=[ms.ParentPeriodTarget(0, np.ones(3, dtype=bool))], **kw
    )
    assert np.all(res.extraction_fractions[:, 1] == 0.0), "the shutdown bucket mines nothing"
    assert res.limit_capacity[0, 1] == 0.0
    _check_capacity(res, cal)
    _check_precedence(res)
    slow = ms.EquipmentRateLimit("shovel", "total_tonnes", 3.0)
    with pytest.raises(ms.InfeasibleSchedule) as err:
        ms.schedule_shortterm(
            arcs,
            cal,
            _dests(),
            [slow],
            parent_targets=[ms.ParentPeriodTarget(0, np.ones(3, dtype=bool))],
            **kw,
        )
    e = err.value
    assert e.row == "shovel" and e.period == 0
    assert e.required == pytest.approx(1200.0) and e.available == pytest.approx(2 * 168.0 * 3.0)
    assert e.violation == pytest.approx(1200.0 - 1008.0)
    assert "shovel" in str(e)
    # Without the parent target nothing is forced, so the same limit is no error.
    loose = ms.schedule_shortterm(arcs, cal, _dests(), [slow], **kw)
    assert loose.limit_usage.max() <= 168.0 * 3.0 * (1 + ROW)


def test_input_errors():
    cal = ms.AvailabilityCalendar(["a"], [10.0], [0])
    lim = ms.EquipmentRateLimit("s", "total_tonnes", 1.0)
    with pytest.raises(ms.InvalidInput):
        ms.AvailabilityCalendar(["a", "b"], [10.0, 10.0], [1, 0])
    with pytest.raises(ms.InvalidInput):
        ms.AvailabilityCalendar(["a"], [10.0], [0], resource_availability={"s": [1.5]})
    with pytest.raises(ms.InvalidInput):
        ms.EquipmentRateLimit("s", "bogus", 1.0)
    with pytest.raises(ms.InvalidInput):
        ms.schedule_shortterm(
            np.array([[0, 1], [1, 0]]), cal, _dests(), [lim], tonnes=[1.0, 1.0], attributes={"cu": [0.1, 0.2]}
        )
    with pytest.raises(ms.MissingColumn):
        ms.schedule_shortterm(np.zeros((0, 2), dtype=int), cal, _dests(), [lim], tonnes=[1.0])
    with pytest.raises(ms.InvalidInput):
        ms.schedule_shortterm(
            np.zeros((0, 2), dtype=int),
            cal,
            _dests(),
            [lim],
            tonnes=[1.0],
            attributes={"cu": [0.1]},
            max_memory_bytes=10,
        )


# ---------------------------------------------------------------------------------------------
# 4. Reports for every schedule kind


def _shortterm_small() -> ms.ShortTermScheduleResult:
    tonnes, cu, arcs, lags, hours, rate, alpha = _tiny(5)
    cal = ms.AvailabilityCalendar(
        ["a", "b", "c"], hours, [0, 0, 0], resource_availability={"shovel": alpha}, discount_rate_annual=8.0
    )
    return ms.schedule_shortterm(
        arcs,
        cal,
        _dests(),
        [ms.EquipmentRateLimit("shovel", "total_tonnes", rate)],
        tonnes=tonnes,
        attributes={"cu": cu, "level": np.array([0.0, 0.0, 1.0, 1.0, 2.0])},
        arc_lag_buckets=lags,
        max_memory_bytes=BUDGET,
    )


def _check_exports(rep: ms.PeriodReport) -> None:
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    df = rep.to_pandas()
    assert list(df.columns) == list(rep.column_names) and len(df) == len(rep)
    for c in rep.column_names[1:]:
        np.testing.assert_array_equal(df[c].to_numpy(), rep[c])
        np.testing.assert_array_equal(rep.to_polars()[c].to_numpy(), rep[c])
    assert rep.to_pyarrow().column_names == list(rep.column_names)
    assert pa.table(rep).num_rows == len(rep)
    assert pl.from_arrow(rep.to_pyarrow()).shape == rep.to_polars().shape
    assert pd.api.types.is_float_dtype(df["mined_tonnes"])
    d = rep.__minetypes__()
    assert d["kind"] == "table" and d["protocol"] == 1
    assert ms.PeriodReport.from_json(rep.to_json()) == rep
    assert pickle.loads(pickle.dumps(rep)) == rep


def test_report_tables_and_dataframe_exports():
    res = _shortterm_small()
    rep = ms.summarize_period_schedule(res)
    assert rep == res.period_table()
    t = res.tonnes
    cu = res.attribute("cu")
    ext = res.extraction_fractions
    w = res.routing_fractions * t[:, None, None]
    np.testing.assert_allclose(rep["mined_tonnes"], (t[:, None] * ext).sum(axis=0), rtol=TOL)
    np.testing.assert_allclose(rep["mill_tonnes"], w[:, 0, :].sum(axis=0), rtol=TOL, atol=1e-9)
    np.testing.assert_allclose(rep["waste_tonnes"], w[:, 1, :].sum(axis=0), rtol=TOL, atol=1e-9)
    metal = (w[:, 0, :] * cu[:, None]).sum(axis=0)
    np.testing.assert_allclose(rep["recovered_cu_metal"], REC * metal, rtol=TOL, atol=1e-9)
    feed = w[:, 0, :].sum(axis=0)
    on = feed > 0
    np.testing.assert_allclose(rep["mill_cu_grade"][on], metal[on] / feed[on], rtol=TOL)
    assert np.all(np.isnan(rep["mill_cu_grade"][~on]))
    np.testing.assert_allclose(rep["discount_factor"], res.calendar.discount_factors, rtol=TOL)
    assert _close(rep["discounted_cash_flow"].sum(), res.objective, 1e-9)
    np.testing.assert_allclose(rep["cumulative_npv"], np.cumsum(rep["discounted_cash_flow"]), rtol=TOL)
    assert rep.labels == ["a", "b", "c"] and rep["period"].tolist() == ["a", "b", "c"]
    _check_exports(rep)

    # Per-unit table, JSON, pickle, and protocol.
    table = res.to_pandas()
    assert list(table.columns)[:8] == [
        "x",
        "y",
        "z",
        "tonnes",
        "bucket",
        "first_bucket",
        "last_bucket",
        "mined_fraction",
    ]
    assert ms.ShortTermScheduleResult.from_json(res.to_json()) == res
    assert pickle.loads(pickle.dumps(res)) == res
    for obj in (res.calendar, *res.equipment_limits, *res.targets):
        assert pickle.loads(pickle.dumps(obj)) == obj

    # Gantt of the short-term units, levels from the 'level' attribute.
    g = ms.activity_gantt_table(res)
    mined = ext.sum(axis=1) > 0
    assert len(g) == mined.sum()
    assert np.all(np.diff(g["level"]) >= 0)
    for a, s, f in zip(g["activity"], g["start"], g["finish"], strict=True):
        nz = np.flatnonzero(ext[a] > 0)
        assert (s, f) == (nz.min(), nz.max())


def test_report_openpit_and_stockpile():
    dbs, _ = _dbs()
    rep = ms.summarize_period_schedule(dbs)
    pt = dbs.period_table()
    np.testing.assert_allclose(rep["cash_flow"], pt["cash_flow"], rtol=1e-9, atol=1e-6)
    assert _close(rep["discounted_cash_flow"].sum(), dbs.npv, 1e-9)
    period = dbs.period
    for t in range(dbs.num_periods):
        sel = period == t
        assert _close(rep["mined_tonnes"][t], dbs.tonnes[sel].sum(), TOL)
        sel_mill = sel & (dbs.destination == 0)
        assert _close(rep["mined_cu_metal"][t], (dbs.tonnes * dbs.attribute("cu"))[sel].sum(), TOL)
        assert _close(rep["mill_tonnes"][t], dbs.tonnes[sel_mill].sum(), TOL)
    assert rep.balance_error <= TOL
    assert rep["lp_upper_bound"][0] == dbs.lp_upper_bound

    rng = np.random.default_rng(7)
    nx, nz = 8, 4
    n = nx * nz
    ix, iz = np.arange(n) % nx, np.arange(n) // nx
    coords = np.column_stack([ix * 10.0 + 5.0, np.full(n, 5.0), 100.0 - iz * 10.0 - 5.0])
    cu = rng.lognormal(np.log(0.45) + 0.08 * iz, 0.45)
    arcs = np.array(
        [
            (i, j)
            for i in range(n)
            if iz[i] > 0
            for j in range(n)
            if iz[j] == iz[i] - 1 and abs(ix[j] - ix[i]) <= 1
        ]
    )
    T = 3
    horizon = ms.Horizon([1.0] * T, discount_rate=0.1)
    pile = ms.StockpileSpec(
        "lg", "cu", num_bins=3, holding_cost_per_t=0.5, reclaim_destinations=("mill",), reclaim_cost_per_t=1.0
    )
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[3000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[700.0] * T),
    ]
    sp = ms.schedule_openpit_stockpiles_blending(
        arcs,
        horizon,
        _dests(),
        [pile],
        caps,
        [],
        coords=coords,
        tonnes=np.full(n, 250.0),
        attributes={"cu": cu},
        seed=11,
    )
    rep = ms.summarize_period_schedule(sp)
    closing = sp.bin_closing_tonnes
    np.testing.assert_allclose(rep["lg_closing_tonnes"], closing[0].sum(axis=0), rtol=TOL, atol=1e-9)
    for j in range(closing.shape[1]):
        np.testing.assert_allclose(rep[f"lg_bin{j}_closing_tonnes"], closing[0, j], rtol=TOL, atol=1e-9)
    reclaim = sp.bin_reclaim_tonnes[0].sum(axis=(0, 1))
    np.testing.assert_allclose(rep["lg_reclaim_tonnes"], reclaim, rtol=TOL, atol=1e-9)
    inflow = rep["lg_inflow_tonnes"]
    opening = np.concatenate([[0.0], rep["lg_closing_tonnes"][:-1]])
    np.testing.assert_allclose(rep["lg_closing_tonnes"], opening + inflow - reclaim, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(
        rep["mined_tonnes"], rep["ore_mined_tonnes"] + rep["waste_mined_tonnes"] + inflow, rtol=1e-9
    )
    df = np.asarray(horizon.discount_factors)
    assert _close(rep["discounted_cash_flow"].sum(), float(np.dot(sp.cash_flow, df)), 1e-9)
    assert rep.balance_error <= TOL
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    _fig, ax = plot.plot_stockpile_inventory(rep, stockpile_name="lg")
    assert len(ax.lines) == closing.shape[1]
    _fig, ax = plot.plot_stockpile_inventory(rep, by_bin=False)
    assert len(ax.lines) == 1
    plt.close("all")


def test_report_underground_and_stochastic():
    m = 4
    strat = ms.schedule_underground_strategic(
        ms.Horizon([1.0] * 3, discount_rate=0.1),
        ms.LevelOpeningSpec([0, 1], [1e4, 2e4], [50.0, 50.0], [(1, 0)], max_levels_opened_per_period=1),
        _dests(),
        ms.UndergroundCapacity(
            development_metres=[200.0] * 3,
            hoisting_tonnes=[2500.0] * 3,
            backfill_m3=[2000.0] * 3,
            max_active_stopes_per_level=2,
        ),
        stope_level=[0, 0, 1, 1],
        stope_tonnes=[1000.0, 1200.0, 900.0, 1100.0],
        stope_attributes={"cu": np.array([1.2, 0.9, 1.5, 0.4])},
        stope_mining_cost_per_t=np.full(m, 5.0),
        stope_backfill_m3=np.full(m, 300.0),
        stope_backfill_cost_per_m3=np.full(m, 10.0),
        stope_drive_metres=np.full(m, 20.0),
        drive_cost_per_m=100.0,
    )
    rep = ms.summarize_period_schedule(strat)
    pt = strat.period_table()
    np.testing.assert_allclose(rep["cash_flow"], pt["cash_flow"], rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(rep["discounted_cash_flow"], pt["discounted_cash_flow"], rtol=1e-9, atol=1e-6)
    for t in range(3):
        sel = strat.stope_period == t
        assert _close(rep["mined_tonnes"][t], strat.stope_tonnes[sel].sum(), TOL)
    g = ms.activity_gantt_table(strat)
    assert len(g) == 2 * int((strat.stope_period >= 0).sum())

    act = ms.schedule_underground_activities(
        ms.Horizon([0.25] * 4, discount_rate=0.1),
        [ms.RateEntry("true", rate_per_period=1e9)],
        ms.UndergroundCapacity(),
        stope_level=[0, 0, 1],
        stope_tonnes=np.full(3, 1000.0),
        stope_net_value=np.full(3, 10.0),
        stope_cure_lag_periods=np.ones(3, dtype=int),
        shared_stope_faces=[[0, 1]],
    )
    g = ms.activity_gantt_table(act)
    on = act.start_period >= 0
    assert len(g) == on.sum()
    pairs = {(int(a), int(s), int(f)) for a, s, f in zip(g["activity"], g["start"], g["finish"], strict=True)}
    assert pairs == {
        (int(a), int(s), int(f))
        for a, s, f in zip(act.activity_id[on], act.start_period[on], act.finish_period[on], strict=True)
    }
    assert set(g["kind"].tolist()) <= {"stope", "backfill"}

    rng = np.random.default_rng(3)
    n, s = 6, 5
    cu = rng.lognormal(np.log(0.5), 0.6, size=(n, s))
    sto = ms.schedule_stochastic(
        n,
        s,
        np.array([[1, 0], [2, 0], [3, 1]]),
        ms.Horizon([1.0] * 2, discount_rate=0.1),
        _dests(),
        [ms.TargetDeviationRow("mining", "total_tonnes", upper=[300.0] * 2, surplus_penalty=1e3)],
        tonnes=np.full(n, 100.0),
        realizations={"cu": cu},
    )
    with pytest.raises(ms.InvalidInput):
        ms.summarize_period_schedule(sto)
    rep = ms.summarize_period_schedule(sto, destinations=_dests())
    p = sto.scenario_probabilities
    cf = sto.period_cash_flow_by_scenario
    np.testing.assert_allclose(rep["discounted_cash_flow"], cf @ p, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(rep["mined_tonnes"], sto.mined_tonnes @ p, rtol=1e-9)
    q = np.stack([rep["cumulative_npv_p10"], rep["cumulative_npv_p50"], rep["cumulative_npv_p90"]])
    assert np.all(np.diff(q, axis=0) >= 0)
    cum = np.cumsum(cf, axis=0)
    assert np.all(q[0] >= cum.min(axis=1) - 1e-9) and np.all(q[2] <= cum.max(axis=1) + 1e-9)


# ---------------------------------------------------------------------------------------------
# 5. Plots and balances


def test_plot_functions_return_fig_ax():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    res = _shortterm_small()
    rep = ms.summarize_period_schedule(res)
    for fn in (plot.plot_period_tonnage_grade, plot.plot_cumulative_npv, plot.plot_stockpile_inventory):
        fig, ax = fn(rep)
        assert ax.figure is fig
        plt.close(fig)
    fig, ax = plot.plot_period_tonnage_grade(res, grade_attribute="cu")
    assert len(ax.patches) == 2 * len(rep)
    plt.close(fig)
    with pytest.raises(ms.InvalidInput):
        plot.plot_period_tonnage_grade(rep, grade_attribute="nope")
    fig0, ax0 = plt.subplots()
    fig, ax = plot.plot_underground_gantt(res, ax=ax0)
    assert ax is ax0 and fig is fig0 and len(ax.patches) == len(ms.activity_gantt_table(res))
    fig, ax = plot.plot_cumulative_npv(rep)
    assert ax.lines[0].get_ydata().tolist() == rep["cumulative_npv"].tolist()
    assert len(ax.lines) == 2  # the NPV curve and the LP bound
    fig, ax = plot.plot_cumulative_npv(rep, show_lp_bound=False)
    assert len(ax.lines) == 1
    g = ms.activity_gantt_table(res)
    fig, ax = plot.plot_underground_gantt(res, level_filter=[0])
    assert len(ax.patches) == int((g["level"] == 0).sum())
    plt.close("all")


def test_m6_mass_and_metal_balance():
    """Per bucket: mined tonnes and metal equal the routed tonnes and metal; per parent
    period: bucket totals equal the parent's units."""
    for seed in (1, 2, 3):
        tonnes, cu, arcs, _lags, hours, rate, alpha = _tiny(seed)
        cal = ms.AvailabilityCalendar(
            ["a", "b", "c"], hours * 3, [0, 0, 1], resource_availability={"shovel": alpha}
        )
        mask0 = np.array([True, True, True, False, False])
        res = ms.schedule_shortterm(
            arcs,
            cal,
            _dests(),
            [ms.EquipmentRateLimit("shovel", "total_tonnes", rate)],
            tonnes=tonnes,
            attributes={"cu": cu},
            arc_lag_buckets=np.zeros(len(arcs), dtype=int),
            parent_targets=[ms.ParentPeriodTarget(0, mask0), ms.ParentPeriodTarget(1, ~mask0)],
            max_memory_bytes=BUDGET,
        )
        assert res.verify() <= TOL
        ext = res.extraction_fractions
        routed = res.routing_fractions.sum(axis=1)
        np.testing.assert_allclose(routed, ext, rtol=0, atol=1e-12)
        mined = tonnes[:, None] * ext
        np.testing.assert_allclose(res.mined_tonnes, mined.sum(axis=0), rtol=TOL, atol=1e-9)
        np.testing.assert_allclose(res.destination_tonnes.sum(axis=0), mined.sum(axis=0), rtol=TOL, atol=1e-9)
        assert _close(mined[:, :2].sum(), tonnes[mask0].sum(), TOL)
        assert _close((mined * cu[:, None])[:, :2].sum(), (tonnes * cu)[mask0].sum(), TOL)
        assert _close(mined[:, 2].sum(), tonnes[~mask0].sum(), TOL)
        rep = ms.summarize_period_schedule(res)
        assert rep.balance_error <= TOL
        assert _close(rep["mined_cu_metal"].sum(), (tonnes * cu).sum(), TOL)


def _run_for_fingerprint() -> str:
    tonnes, cu, arcs, lags, hours, rate, alpha = _tiny(3)
    cal = ms.AvailabilityCalendar(
        ["a", "b", "c"], hours, [0, 0, 0], resource_availability={"shovel": alpha}, discount_rate_annual=8.0
    )
    res = ms.schedule_shortterm(
        arcs,
        cal,
        _dests(),
        [ms.EquipmentRateLimit("shovel", "total_tonnes", rate)],
        tonnes=tonnes,
        attributes={"cu": cu},
        arc_lag_buckets=lags,
        allow_partial_polygons=False,
        max_memory_bytes=BUDGET,
        seed=9,
    )
    return res.to_json()


def _fingerprint(threads: str) -> str:
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); import test_m6_shortterm_reports as t; "
        "print(json.dumps(t._run_for_fingerprint()))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        env=dict(os.environ, RAYON_NUM_THREADS=threads),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_mip_does_not_depend_on_threads():
    runs = [_fingerprint(t) for t in ("1", "2", "4")]
    assert runs[0] == runs[1] == runs[2]


def test_docstring_examples():
    for mod in (st, rp):
        failed, _ = doctest.testmod(mod, raise_on_error=False)
        assert failed == 0, mod.__name__

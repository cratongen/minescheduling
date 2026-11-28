"""M3 acceptance: Lane's cut-off DP against brute force over every threshold policy, optimal bin
edges against exhaustive enumeration, conservative-edge feasibility at true mixed grades with the
value bracket and the mixing pass, a closed-form stockpile instance, the joint LP bound against
brute force over extraction schedules, and mass and metal balance, all recomputed in NumPy."""

from __future__ import annotations

import itertools
import pickle

import minescheduling as ms
import numpy as np
import pytest

PRICE, RECOVERY, PROC, MINE, RECLAIM, HOLD = 60.0, 0.88, 12.0, 2.0, 0.6, 0.1
PAY = PRICE * RECOVERY


# --- Lane cut-off policy ---------------------------------------------------------------


def _lane_cfg(**over):
    kw = {
        "price": 12.0,
        "selling_cost": 2.0,
        "milling_cost_per_t": 6.0,
        "mining_cost_per_t": 1.5,
        "fixed_cost_per_year": 400.0,
        "recovery": 0.9,
        "mining_capacity_tpy": 1000.0,
        "milling_capacity_tpy": 450.0,
        "refining_capacity_py": 300.0,
        "discount_rate": 0.12,
    }
    kw.update(over)
    return ms.LaneConfig(**kw)


def _step(cfg, rock, ore, metal, nxt):
    """Years and start-of-step value of one step, written from Lane's model."""
    s, y = cfg.price - cfg.selling_cost, cfg.recovery
    rate = cfg.mining_capacity_tpy
    if ore > 0:
        rate = min(rate, cfg.milling_capacity_tpy * rock / ore)
    if metal > 0:
        rate = min(rate, cfg.refining_capacity_py * rock / (y * metal))
    tau = rock / rate
    cash = (
        s * y * metal
        - cfg.milling_cost_per_t * ore
        - cfg.mining_cost_per_t * rock
        - cfg.fixed_cost_per_year * tau
    )
    return tau, (cash + nxt) * (1.0 + cfg.discount_rate) ** -tau


def _milled(tonnes, grades, threshold):
    keep = grades >= threshold
    return tonnes[keep].sum(), (tonnes * grades)[keep].sum()


def _lognormal_stages(rng, stages, parcels, stage_tonnes):
    grades = rng.lognormal(mean=-0.3, sigma=0.7, size=(stages, parcels))
    w = rng.uniform(0.5, 1.5, size=(stages, parcels))
    return w / w.sum(axis=1, keepdims=True) * stage_tonnes, grades


def test_lane_dp_matches_brute_force_over_every_threshold_policy():
    rng = np.random.default_rng(18)
    for trial in range(6):
        tonnes, grades = _lognormal_stages(rng, 3, 3, 600.0)
        cfg = _lane_cfg(fixed_cost_per_year=150.0 * trial)
        res = ms.optimize_lane_cutoffs(tonnes, grades, cfg, num_reserve_steps=3)
        # Every policy: per step, "mill nothing" or mill every parcel of grade >= one of its grades.
        options = [[np.inf, *sorted(set(g))] for g in grades]
        best = 0.0
        for choice in itertools.product(*options):
            v = 0.0
            for k in reversed(range(3)):
                ore, metal = _milled(tonnes[k], grades[k], choice[k])
                v = max(0.0, _step(cfg, tonnes[k].sum(), ore, metal, v)[1])
            best = max(best, v)
        assert res.npv_dp == pytest.approx(best, rel=1e-12, abs=1e-9)
        assert res.npv_dp >= res.npv_lane_fixed_point - 1e-9
        assert res.npv_dp >= res.npv_breakeven - 1e-9


def test_lane_value_function_backward_dp():
    rng = np.random.default_rng(18)
    tonnes, grades = _lognormal_stages(rng, 5, 12, 2000.0)
    cfg = _lane_cfg()
    res = ms.optimize_lane_cutoffs(tonnes, grades, cfg, num_reserve_steps=200)
    # The DP bound is exact; the ordering below it is what this instance shows.
    assert res.npv_breakeven <= res.npv_lane_one_pass + 1e-9
    assert res.npv_lane_one_pass <= res.npv_lane_fixed_point + 1e-9
    assert res.npv_lane_fixed_point <= res.npv_dp + 1e-9
    assert res.lane_converged
    # Lane's cut-off is the median of clamped balances, so it never falls below gm.
    assert np.all(res.cutoff_lane >= res.gm - 1e-12)
    # Forward simulation of the DP policy, 40 equal steps per stage.
    v, year = 0.0, 0.0
    for k in range(200):
        g = res.cutoff_dp[k]
        if np.isnan(g):
            break
        stage = k // 40
        ore, metal = _milled(tonnes[stage] / 40.0, grades[stage], g)
        assert ore == pytest.approx(res.ore_tonnes_dp[k], rel=1e-12, abs=1e-9)
        assert year == pytest.approx(res.start_year_dp[k], rel=1e-9, abs=1e-12)
        tau, value = _step(cfg, tonnes[stage].sum() / 40.0, ore, metal, 0.0)
        v += value * (1.0 + cfg.discount_rate) ** -year
        year += tau
    assert v == pytest.approx(res.npv_dp, rel=1e-9)
    assert res.mine_life_years_dp == pytest.approx(year, rel=1e-12)
    s = cfg.price - cfg.selling_cost
    np.testing.assert_allclose(res.gm, cfg.milling_cost_per_t / (cfg.recovery * s))
    t_cost = cfg.fixed_cost_per_year + cfg.discount_rate * res.remaining_npv_dp
    np.testing.assert_allclose(
        res.gh, (cfg.milling_cost_per_t + t_cost / cfg.milling_capacity_tpy) / (cfg.recovery * s)
    )
    assert res.table().__minetypes__()["kind"] == "table"
    again = pickle.loads(pickle.dumps(res))
    assert again == res and again.npv_dp == res.npv_dp


# --- Bin edges -------------------------------------------------------------------------


def _proxy(values, masses, starts):
    ends = [*starts[1:], len(values)]
    return sum((values[b - 1] - values[a]) * masses[a:b].sum() for a, b in zip(starts, ends, strict=True))


def test_bin_edges_dp_vs_quantiles():
    rng = np.random.default_rng(1059)
    for _ in range(40):
        g = np.round(rng.lognormal(-0.5, 0.6, size=200), 3)
        t = rng.uniform(100.0, 400.0, size=200)
        edges, proxy = ms.stockpile_bin_edges(g, t, 4)
        _, q_proxy = ms.stockpile_bin_edges(g, t, 4, method="quantile")
        assert proxy <= q_proxy + 1e-9
        # The proxy recomputed from the edges' bins.
        j = np.clip(np.searchsorted(edges, g, side="right") - 1, 0, 3)
        again = sum((g[j == b].max() - g[j == b].min()) * t[j == b].sum() for b in range(4))
        assert again == pytest.approx(proxy, rel=1e-12)
    for _ in range(10):
        g = rng.lognormal(-0.5, 0.6, size=25)
        t = rng.uniform(100.0, 400.0, size=25)
        order = np.argsort(g)
        v, m = g[order], t[order]
        best = min(_proxy(v, m, [0, *cuts]) for cuts in itertools.combinations(range(1, 25), 3))
        _, proxy = ms.stockpile_bin_edges(g, t, 4)
        assert proxy == pytest.approx(best, rel=1e-12)


# --- Stockpiles and blending -----------------------------------------------------------


def _dests():
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=RECOVERY,
            net_price=PRICE,
            processing_cost_per_t=PROC,
            mining_cost_per_t=MINE,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=MINE),
    ]


def _pit(seed, nx=14, nz=5):
    """A 2D section of 250 t blocks, each needing the three blocks above it."""
    rng = np.random.default_rng(seed)
    n = nx * nz
    ix, iz = np.arange(n) % nx, np.arange(n) // nx
    coords = np.column_stack([ix * 10.0 + 5.0, np.full(n, 5.0), 100.0 - iz * 10.0 - 5.0])
    cu = rng.lognormal(np.log(0.45) + 0.08 * iz, 0.45)
    as_ppm = rng.uniform(40.0, 320.0, size=n)
    arcs = [
        (i, j)
        for i in range(n)
        if iz[i] > 0
        for j in range(n)
        if iz[j] == iz[i] - 1 and abs(ix[j] - ix[i]) <= 1
    ]
    return coords, np.full(n, 250.0), {"cu": cu, "as_ppm": as_ppm}, np.array(arcs)


def _independent(res, tonnes, attrs):
    """Bin membership, inflows, perfect mixing, values, and head grades from the raw flows."""
    T, n = res.num_periods, res.num_blocks
    route, period, bin_of = res.routing_fractions, res.period, res.bin_of
    reclaim = res.bin_reclaim_tonnes[0, :, 0, :]  # one stockpile, reclaim to the mill
    J = reclaim.shape[0]
    df = res.horizon.discount_factors
    names = res.attribute_names

    def per_bin(stat):
        return np.array(
            [
                [stat(attrs[q][bin_of[0] == j]) if np.any(bin_of[0] == j) else np.nan for q in names]
                for j in range(J)
            ]
        )

    lower, upper = per_bin(np.min), per_bin(np.max)
    # An empty bin reports the tonne-weighted mean grade of its member blocks.
    mean = np.array(
        [
            [
                np.average(attrs[q][bin_of[0] == j], weights=tonnes[bin_of[0] == j])
                if np.any(bin_of[0] == j)
                else np.nan
                for q in names
            ]
            for j in range(J)
        ]
    )
    inflow = np.zeros((J, T))
    inmass = np.zeros((J, T, len(names)))
    for i in range(n):
        if period[i] >= 0 and bin_of[0, i] >= 0:
            f = route[i, 2] * tonnes[i]
            inflow[bin_of[0, i], period[i]] += f
            inmass[bin_of[0, i], period[i]] += f * np.array([attrs[q][i] for q in names])
    closing, grade = np.zeros((J, T)), np.zeros((J, T, len(names)))
    for j in range(J):
        close, mass = 0.0, np.zeros(len(names))
        for t in range(T):
            avail = close + inflow[j, t]
            pre = mass + inmass[j, t]
            grade[j, t] = pre / avail if avail > 0 else mean[j]
            close = avail - reclaim[j, t]
            mass = pre - grade[j, t] * reclaim[j, t]
            assert close >= -1e-9 * max(1.0, avail), "reclaim exceeds the bin inventory"
            assert np.all(mass >= -1e-9 * np.maximum(1.0, pre)), "reclaimed metal exceeds the bin's metal"
            closing[j, t] = close
    cu = names.index("cu")
    direct = np.zeros(T)
    cash_bin, cash_true = np.zeros(T), np.zeros(T)
    feed, feed_mass = np.zeros(T), np.zeros((T, len(names)))
    for i in range(n):
        t = period[i]
        if t < 0:
            continue
        m = tonnes[i]
        v = (
            route[i, 0] * m * (attrs["cu"][i] * PAY - PROC - MINE)
            - route[i, 1] * m * MINE
            - route[i, 2] * m * MINE
        )
        cash_bin[t] += v
        cash_true[t] += v
        direct[t] += route[i, 0] * m
        feed_mass[t] += route[i, 0] * m * np.array([attrs[q][i] for q in names])
    lo = np.nan_to_num(lower[:, cu])
    cash_bin += (reclaim * (PAY * lo[:, None] - PROC - RECLAIM)).sum(axis=0) - HOLD * closing.sum(axis=0)
    cash_true += (reclaim * (PAY * grade[:, :, cu] - PROC - RECLAIM)).sum(axis=0) - HOLD * closing.sum(axis=0)
    feed = direct + reclaim.sum(axis=0)
    feed_mass += np.einsum("jt,jtq->tq", reclaim, np.nan_to_num(grade))
    delta = (df * (reclaim * PAY * np.nan_to_num(upper[:, cu] - lower[:, cu])[:, None]).sum(axis=0)).sum()
    return {
        "v_bin": float(df @ cash_bin),
        "v_true": float(df @ cash_true),
        "delta": float(delta),
        "inflow": inflow,
        "closing": closing,
        "grade": grade,
        "feed": feed,
        "feed_mass": feed_mass,
        "lower": lower,
    }


def _blend_run(seed, *, mixing, blending=True, period=None):
    coords, tonnes, attrs, arcs = _pit(seed)
    T = 5
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    pile = ms.StockpileSpec(
        "lg",
        "cu",
        num_bins=4,
        holding_cost_per_t=HOLD,
        reclaim_destinations=("mill",),
        reclaim_cost_per_t=RECLAIM,
    )
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[4000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1000.0] * T),
    ]
    blend = (
        [
            ms.BlendingConstraint("mill", "cu", min_grade=0.50),
            ms.BlendingConstraint("mill", "as_ppm", max_grade=200.0),
        ]
        if blending
        else []
    )
    res = ms.schedule_openpit_stockpiles_blending(
        arcs,
        horizon,
        _dests(),
        [pile],
        caps,
        blend,
        coords=coords,
        tonnes=tonnes,
        attributes=attrs,
        period=period,
        run_mixing_pass=mixing,
        seed=20261119,
    )
    return res, tonnes, attrs, arcs


def test_conservative_edges_and_slp_relations():
    res, tonnes, attrs, _arcs = _blend_run(20261119, mixing=False)
    ind = _independent(res, tonnes, attrs)
    names = res.attribute_names
    cu, ars = names.index("cu"), names.index("as_ppm")
    on = ind["feed"] > 1e-6
    assert np.any(res.bin_reclaim_tonnes > 1.0), "the instance should reclaim from the stockpile"
    head_cu = ind["feed_mass"][on, cu] / ind["feed"][on]
    head_as = ind["feed_mass"][on, ars] / ind["feed"][on]
    assert np.all(head_cu >= 0.50 - 1e-7) and np.all(head_as <= 200.0 + 1e-5)
    assert np.all(ind["feed"] <= 1000.0 * (1 + 1e-7))
    np.testing.assert_allclose(res.mixed_grade[0], ind["grade"], rtol=1e-9, atol=1e-12)
    assert res.v_bin == pytest.approx(ind["v_bin"], rel=1e-9)
    assert res.v_true_of_binned_plan == pytest.approx(ind["v_true"], rel=1e-9)
    assert res.delta_v_bound == pytest.approx(ind["delta"], rel=1e-9, abs=1e-9)
    assert 0.0 <= ind["v_true"] - ind["v_bin"] + 1e-9 * abs(ind["v_bin"])
    assert ind["v_true"] - ind["v_bin"] <= ind["delta"] + 1e-9 * abs(ind["v_bin"])
    assert res.v_bin <= res.lp_upper_bound + 1e-6 * abs(res.lp_upper_bound)

    mixed, _, _, _ = _blend_run(20261119, mixing=True)
    assert mixed.v_mix is not None
    assert mixed.v_mix >= res.v_true_of_binned_plan - 1e-9 * abs(res.v_true_of_binned_plan)
    assert mixed.v_mix <= mixed.v_mix_upper_bound + 1e-6 * abs(mixed.v_mix_upper_bound)
    mi = _independent(mixed, tonnes, attrs)
    assert mixed.v_mix == pytest.approx(mi["v_true"], rel=1e-9)
    on = mi["feed"] > 1e-6
    assert np.all(mi["feed_mass"][on, cu] / mi["feed"][on] >= 0.50 - 1e-7)
    assert np.all(mi["feed_mass"][on, ars] / mi["feed"][on] <= 200.0 + 1e-5)

    # Without blending, the lower-edge plan and the upper-edge relaxation bracket the mixed optimum.
    free, _, _, _ = _blend_run(20261119, mixing=True, blending=False, period=res.period)
    assert free.v_bin <= free.v_true_of_binned_plan + 1e-9 * abs(free.v_bin)
    assert free.v_true_of_binned_plan <= free.v_mix + 1e-9 * abs(free.v_bin)
    assert free.v_mix <= free.v_mix_upper_bound + 1e-6 * abs(free.v_mix_upper_bound)


def test_m3_mass_and_metal_balance():
    for seed in (1, 2, 3):
        res, tonnes, attrs, _ = _blend_run(seed, mixing=seed == 3)
        ind = _independent(res, tonnes, attrs)
        T = res.num_periods
        route, period = res.routing_fractions, res.period
        np.testing.assert_allclose(route[period >= 0].sum(axis=1), 1.0, rtol=0, atol=1e-12)
        assert np.all(route[period < 0] == 0.0)
        np.testing.assert_allclose(res.bin_inflow_tonnes[0], ind["inflow"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(res.bin_closing_tonnes[0], ind["closing"], rtol=1e-9, atol=1e-9)
        reclaim = res.bin_reclaim_tonnes[0].sum(axis=1)
        assert np.all(np.cumsum(reclaim, axis=1) <= np.cumsum(ind["inflow"], axis=1) * (1 + 1e-12) + 1e-9)
        prev = np.zeros(reclaim.shape[0])
        total = tonnes.sum()
        for t in range(T):
            mined = tonnes[period == t].sum()
            direct = (tonnes[:, None] * route)[period == t, :2].sum()
            closing = ind["closing"][:, t]
            stock = (closing - prev + reclaim[:, t]).sum()
            assert mined == pytest.approx(direct + stock, rel=1e-9, abs=1e-9 * total)
            for q in res.attribute_names:
                g = attrs[q]
                mined_q = (tonnes * g)[period == t].sum()
                direct_q = (tonnes[:, None] * g[:, None] * route)[period == t, :2].sum()
                inflow_q = (tonnes * g * route[:, 2])[period == t].sum()
                assert mined_q == pytest.approx(direct_q + inflow_q, rel=1e-9, abs=1e-9)
            prev = closing
        assert res.verify_balance() <= 1e-9
        again = pickle.loads(pickle.dumps(res))
        assert again == res and again.to_json() == res.to_json()
        table = res.table()
        np.testing.assert_allclose(table["mined_tonnes"].sum(), tonnes[period >= 0].sum(), rtol=1e-12)
        np.testing.assert_allclose(
            table["discounted_cash_flow"].sum(),
            res.v_mix if res.v_mix is not None else res.v_true_of_binned_plan,
            rtol=1e-9,
        )


def test_closed_form_stockpile_instance():
    """Period 0 mines eight ore blocks for a 1000 t mill; the four best go direct, the rest
    wait one period in a single-bin stockpile."""
    g_ore = np.array([1.9, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7])
    grades = np.concatenate([g_ore, np.zeros(4)])
    n = len(grades)
    tonnes = np.full(n, 250.0)
    period = np.array([0] * 8 + [1] * 4)
    coords = np.column_stack([np.arange(n) * 10.0, np.zeros(n), np.zeros(n)])
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    d0, d1 = horizon.discount_factors
    pile = ms.StockpileSpec("lg", "cu", num_bins=1, min_grade=0.3, reclaim_cost_per_t=RECLAIM)
    caps = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1000.0, 1000.0])]
    res = ms.schedule_openpit_stockpiles_blending(
        np.zeros((0, 2), dtype=np.int64),
        horizon,
        _dests(),
        [pile],
        caps,
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": grades},
        period=period,
        run_mixing_pass=True,
    )
    m = 250.0
    direct = d0 * m * (g_ore[:4] * PAY - PROC - MINE).sum()
    waste = -d1 * 4 * m * MINE
    stocked = -d0 * 4 * m * MINE
    lo, hi, mean = g_ore.min(), g_ore.max(), g_ore[4:].mean()
    v_bin = direct + waste + stocked + d1 * 1000.0 * (lo * PAY - PROC - RECLAIM)
    v_true = direct + waste + stocked + d1 * 1000.0 * (mean * PAY - PROC - RECLAIM)
    assert res.v_bin == pytest.approx(v_bin, rel=1e-9)
    assert res.v_true_of_binned_plan == pytest.approx(v_true, rel=1e-9)
    assert res.delta_v_bound == pytest.approx(d1 * 1000.0 * PAY * (hi - lo), rel=1e-9)
    # The upper-edge relaxation values every reclaimed tonne at 1.9: only the 1.9 block goes
    # direct (it saves the reclaim cost), the other seven are stockpiled, and 750 t and 1000 t
    # are reclaimed in periods 0 and 1.
    top = hi * PAY - PROC
    upper_edge = (
        d0 * (m * (top - MINE) - 7 * m * MINE + 3 * m * (top - RECLAIM))
        + d1 * 4 * m * (top - RECLAIM)
        + waste
    )
    assert res.v_mix_upper_bound == pytest.approx(upper_edge, rel=1e-9)
    # Swapping any direct block with a stockpiled one only lowers value: v_mix stays at v_true.
    assert res.v_mix == pytest.approx(v_true, rel=1e-9)
    np.testing.assert_allclose(res.routing_fractions[:4, 0], 1.0)
    np.testing.assert_allclose(res.routing_fractions[4:8, 2], 1.0)


def test_lp_bound_against_brute_force_over_extraction():
    """Three top blocks over two; every precedence-feasible two-period schedule is tried."""
    grades = np.array([0.2, 1.5, 0.3, 0.9, 1.1])
    tonnes = np.full(5, 250.0)
    coords = np.array([[0, 0, 20], [10, 0, 20], [20, 0, 20], [5, 0, 10], [15, 0, 10]], dtype=float)
    arcs = np.array([[3, 0], [3, 1], [4, 1], [4, 2]])
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    pile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=RECLAIM)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[750.0, 750.0]),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[250.0, 250.0]),
    ]
    blend = [ms.BlendingConstraint("mill", "cu", min_grade=0.8)]
    kw = {"coords": coords, "tonnes": tonnes, "attributes": {"cu": grades}}
    res = ms.schedule_openpit_stockpiles_blending(arcs, horizon, _dests(), [pile], caps, blend, **kw)
    best = -np.inf
    for p in itertools.product([-1, 0, 1], repeat=5):
        p = np.array(p)
        if any(p[i] >= 0 and (p[j] < 0 or p[j] > p[i]) for i, j in arcs):
            continue
        if any(tonnes[p == t].sum() > 750.0 for t in range(2)):
            continue
        fixed = ms.schedule_openpit_stockpiles_blending(
            arcs, horizon, _dests(), [pile], caps, blend, period=p, **kw
        )
        best = max(best, fixed.v_bin)
    assert res.v_bin <= best + 1e-6
    assert res.lp_upper_bound >= best - 1e-6


def test_inputs_are_checked():
    coords, tonnes, attrs, arcs = _pit(5)
    horizon = ms.Horizon([1.0] * 2, discount_rate=0.1)
    pile = ms.StockpileSpec("lg", "cu", reclaim_destinations=("waste",))
    with pytest.raises(ms.InvalidInput, match="waste"):
        ms.schedule_openpit_stockpiles_blending(
            arcs, horizon, _dests(), [pile], [], coords=coords, tonnes=tonnes, attributes=attrs
        )
    with pytest.raises(ms.MissingColumn):
        ms.schedule_openpit_stockpiles_blending(
            arcs,
            horizon,
            _dests(),
            [],
            [],
            [ms.BlendingConstraint("mill", "zn", max_grade=1.0)],
            coords=coords,
            tonnes=tonnes,
            attributes=attrs,
        )
    with pytest.raises(ms.InvalidInput):
        ms.BlendingConstraint("mill", "cu")
    with pytest.raises(ms.InvalidInput):
        ms.StockpileSpec("lg", "cu", bin_edges=[1.0, 0.5])
    with pytest.raises(ms.InvalidInput):
        _lane_cfg(price=1.0)
    spec = ms.StockpileSpec("lg", "cu", num_bins=3)
    assert pickle.loads(pickle.dumps(spec)) == spec

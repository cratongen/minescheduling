"""Conformance checks for minescheduling 0.1.0 across open-pit DBS, schedule-driven phases,
Lane cut-offs, grade-binned stockpiles and blending, two-stage stochastic scheduling, and
underground precedence and activity scheduling."""

from __future__ import annotations

import math

import minescheduling as ms
import numpy as np
import pytest

TOL = 1e-9
PRICE, RECOVERY, PROC, MINE = 40.0, 0.88, 12.0, 2.0
SP_PRICE, SP_REC, SP_PROC, SP_MINE, SP_RECLAIM, SP_HOLD = 60.0, 0.88, 12.0, 2.0, 0.6, 0.1
SP_PAY = SP_PRICE * SP_REC


def _mill_waste(price=PRICE, rec=RECOVERY, proc=PROC, mine=MINE):
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=rec,
            net_price=price,
            processing_cost_per_t=proc,
            mining_cost_per_t=mine,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=mine),
    ]


def _check_precedence(period: np.ndarray, arcs: np.ndarray) -> None:
    if len(arcs) == 0:
        return
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0), "mined unit has unmined predecessor"
    assert np.all(period[j][mined] <= period[i][mined]), "predecessor mined later than successor"


def _check_closed_set(mask: np.ndarray, arcs: np.ndarray) -> None:
    if len(arcs) == 0:
        return
    assert np.all(~mask[arcs[:, 0]] | mask[arcs[:, 1]]), "set is not precedence-closed"


def _check_openpit_balance(res: ms.OpenPitScheduleResult, tonnes: np.ndarray, attrs: dict[str, np.ndarray]):
    period = np.asarray(res.period)
    dest = np.asarray(res.destination)
    table = res.period_table()
    mined = period >= 0
    assert np.all((dest >= 0) == mined)
    for t in range(res.num_periods):
        sel = period == t
        m_t = float(tonnes[sel].sum())
        assert table["mined_tonnes"][t] == pytest.approx(m_t, rel=1e-9, abs=1e-9)
        by_dest = [float(tonnes[sel & (dest == d)].sum()) for d in range(len(res.destination_names))]
        assert sum(by_dest) == pytest.approx(m_t, rel=1e-9, abs=1e-9)
        for attr, g in attrs.items():
            q_t = float((tonnes * g)[sel].sum())
            assert table[f"mined_{attr}_metal"][t] == pytest.approx(q_t, rel=1e-9, abs=1e-9)
            q_d = [float((tonnes * g)[sel & (dest == d)].sum()) for d in range(len(res.destination_names))]
            assert sum(q_d) == pytest.approx(q_t, rel=1e-9, abs=1e-9)
    assert float(np.sum(table["mined_tonnes"])) == pytest.approx(
        float(tonnes[mined].sum()), rel=1e-9, abs=1e-9
    )
    assert res.verify_balance() <= 1e-9
    assert res.npv <= res.lp_upper_bound + 1e-7 * max(1.0, abs(res.lp_upper_bound))


def _check_stockpile_balance(
    res: ms.StockpileScheduleResult, tonnes: np.ndarray, attrs: dict[str, np.ndarray]
):
    period = np.asarray(res.period)
    route = np.asarray(res.routing_fractions)
    n_dest = len(res.destination_names)
    np.testing.assert_allclose(route[period >= 0].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert np.all(route[period < 0] == 0.0)
    for t in range(res.num_periods):
        sel = period == t
        mined = float(tonnes[sel].sum())
        direct = float((tonnes[:, None] * route)[sel, :n_dest].sum())
        inflow = float(res.bin_inflow_tonnes[:, :, t].sum()) if len(res.stockpile_names) else 0.0
        assert mined == pytest.approx(direct + inflow, rel=1e-9, abs=1e-9 * max(1.0, float(tonnes.sum())))
        for q in res.attribute_names:
            g = attrs[q]
            mined_q = float((tonnes * g)[sel].sum())
            routed_q = float((tonnes[:, None] * g[:, None] * route)[sel].sum())
            assert mined_q == pytest.approx(routed_q, rel=1e-9, abs=1e-9 * max(1.0, abs(mined_q)))
    if len(res.stockpile_names):
        reclaim = res.bin_reclaim_tonnes.sum(axis=2)
        cum_in = np.cumsum(res.bin_inflow_tonnes, axis=2)
        cum_rec = np.cumsum(reclaim, axis=2)
        assert np.all(cum_rec <= cum_in * (1.0 + 1e-12) + 1e-9)
        np.testing.assert_allclose(
            res.bin_closing_tonnes, np.maximum(0.0, cum_in - cum_rec), rtol=1e-9, atol=1e-9
        )
    assert res.verify_balance() <= 1e-9
    if np.isfinite(res.lp_upper_bound):
        assert res.v_bin <= res.lp_upper_bound + 1e-6 * max(1.0, abs(res.lp_upper_bound))


def _check_stochastic_balance(
    res: ms.StochasticScheduleResult,
    tonnes: np.ndarray,
    attrs: dict[str, np.ndarray],
    dest_metal_attr: list[str | None],
) -> None:
    t_2d = np.repeat(tonnes[:, None], res.num_scenarios, axis=1) if tonnes.ndim == 1 else tonnes
    period = np.asarray(res.period)
    route = np.asarray(res.destination_by_scenario)
    for t in range(res.num_periods):
        at = period == t
        np.testing.assert_allclose(res.mined_tonnes[t], t_2d[at].sum(axis=0), rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(
            res.destination_tonnes[:, t].sum(axis=0), res.mined_tonnes[t], rtol=1e-12, atol=1e-9
        )
        for d, attr in enumerate(dest_metal_attr):
            if attr is None:
                assert np.all(res.destination_metal[d, t] == 0.0)
            else:
                sel = at[:, None] & (route == d)
                np.testing.assert_allclose(
                    res.destination_metal[d, t],
                    (t_2d * attrs[attr] * sel).sum(axis=0),
                    rtol=1e-12,
                    atol=1e-9,
                )
    assert res.verify() <= 1e-9
    assert res.objective <= res.lp_upper_bound + 1e-7 * max(1.0, abs(res.lp_upper_bound))


# ---------------------------------------------------------------------------------------------
# 1. Lane limiting/balancing cut-offs, marginal < breakeven, and monotone decay
# ---------------------------------------------------------------------------------------------


def test_lane_limiting_balancing_cutoffs_and_decay() -> None:
    """Verify gm, gh, gk (including the s <= T / K infinity guard), balancing cut-offs gmh/ghk/gmk,
    marginal < breakeven, and monotone decay of gh and cutoff_lane over a homogeneous reserve
    with zero fixed cost.

    Design note (docs/design/M3-cutoff-stockpiles-and-blending.md section 9):
    LaneCutoffSchedule outputs one entry per equal-rock reserve step rather than per calendar
    period; with discrete parcels the exact DP cut-off is not required to be monotone, and with
    F > 0 Lane's gh tends to (c + F / H) / (y s) rather than gm. With F = 0 on a homogeneous
    reserve, opportunity cost O_t = d * V_t decays monotonically to zero and gh decays to gm.
    """
    grades = np.linspace(0.1, 2.0, 20)
    tonnes = np.full(20, 500.0)
    cfg = ms.LaneConfig(
        price=12.0,
        selling_cost=2.0,
        milling_cost_per_t=6.0,
        mining_cost_per_t=1.5,
        fixed_cost_per_year=0.0,
        recovery=0.9,
        mining_capacity_tpy=1000.0,
        milling_capacity_tpy=450.0,
        refining_capacity_py=350.0,
        discount_rate=0.12,
    )
    res = ms.optimize_lane_cutoffs(tonnes, grades, cfg, num_reserve_steps=40)
    s = cfg.price - cfg.selling_cost
    y = cfg.recovery
    c = cfg.milling_cost_per_t
    m = cfg.mining_cost_per_t

    g_marg = c / (y * s)
    g_break = (m + c) / (y * s)
    assert g_marg < g_break
    np.testing.assert_allclose(res.gm, g_marg, rtol=1e-12)

    t_cost = cfg.fixed_cost_per_year + cfg.discount_rate * res.remaining_npv_dp
    np.testing.assert_allclose(res.gh, (c + t_cost / cfg.milling_capacity_tpy) / (y * s), rtol=1e-12)
    want_gk = np.where(
        s > t_cost / cfg.refining_capacity_py,
        c / (y * np.where(s > t_cost / cfg.refining_capacity_py, s - t_cost / cfg.refining_capacity_py, 1.0)),
        np.inf,
    )
    np.testing.assert_allclose(res.gk, want_gk, rtol=1e-12)

    # Check balancing cut-off formulas on step 0 (all steps have the same grade-tonnage curve).
    rock = float(tonnes.sum())
    cands = [np.inf, *sorted(grades, reverse=True)]
    ore_frac = [float(tonnes[grades >= g].sum()) / rock if np.isfinite(g) else 0.0 for g in cands]
    rec_per_rock = [
        float((tonnes * grades)[grades >= g].sum()) * y / rock if np.isfinite(g) else 0.0 for g in cands
    ]
    rec_per_ore = [
        (float((tonnes * grades)[grades >= g].sum()) * y / float(tonnes[grades >= g].sum()))
        if np.isfinite(g) and tonnes[grades >= g].sum() > 0
        else 0.0
        for g in cands
    ]
    want_gmh = (
        0.0
        if all(f <= cfg.milling_capacity_tpy / cfg.mining_capacity_tpy for f in ore_frac)
        else next(
            cands[i]
            for i in reversed(range(len(cands)))
            if ore_frac[i] <= cfg.milling_capacity_tpy / cfg.mining_capacity_tpy
        )
    )
    want_ghk = (
        0.0
        if all(
            rec_per_ore[i] * cfg.milling_capacity_tpy >= cfg.refining_capacity_py
            for i in range(1, len(cands))
        )
        else next(
            (
                cands[i]
                for i in reversed(range(1, len(cands)))
                if rec_per_ore[i] * cfg.milling_capacity_tpy >= cfg.refining_capacity_py
            ),
            np.inf,
        )
    )
    want_gmk = (
        0.0
        if all(r <= cfg.refining_capacity_py / cfg.mining_capacity_tpy for r in rec_per_rock)
        else next(
            cands[i]
            for i in reversed(range(len(cands)))
            if rec_per_rock[i] <= cfg.refining_capacity_py / cfg.mining_capacity_tpy
        )
    )
    np.testing.assert_allclose(res.gmh, want_gmh, rtol=1e-12)
    np.testing.assert_allclose(res.ghk, want_ghk, rtol=1e-12)
    np.testing.assert_allclose(res.gmk, want_gmk, rtol=1e-12)

    # Remaining NPV, gh, and Lane's cut-off decay monotonically as the deposit exhausts; gh -> gm.
    assert np.all(np.diff(res.remaining_npv_dp) <= 1e-12)
    assert np.all(np.diff(res.gh) <= 1e-12)
    assert np.all(np.diff(res.cutoff_lane) <= 1e-12)
    assert res.gh[0] > res.gh[-1]
    assert res.gh[-1] > g_marg
    assert res.gh[-1] - g_marg < 0.1 * (res.gh[0] - g_marg)
    assert res.npv_breakeven <= res.npv_lane_fixed_point + 1e-9 <= res.npv_dp + 2e-9

    # Tight refining capacity triggers s <= T / K -> gk == +inf.
    tight = ms.LaneConfig(
        price=12.0,
        selling_cost=2.0,
        milling_cost_per_t=6.0,
        mining_cost_per_t=1.5,
        fixed_cost_per_year=500.0,
        recovery=0.9,
        mining_capacity_tpy=1000.0,
        milling_capacity_tpy=450.0,
        refining_capacity_py=40.0,
        discount_rate=0.12,
    )
    res_tight = ms.optimize_lane_cutoffs(tonnes, grades, tight, num_reserve_steps=5)
    assert np.all(np.isinf(res_tight.gk))


# ---------------------------------------------------------------------------------------------
# 2. Multi-period open-pit scheduling with blending, precedence, and zero-denominator period
# ---------------------------------------------------------------------------------------------


def test_openpit_blending_precedence_and_zero_denominator_period() -> None:
    """Verify multi-period open-pit scheduling with head-grade blending [G_min, G_max] enforces
    slope precedence, mining/milling limits, closed tonnes/metal balance, LP bound, and handles
    a pure waste-stripping period (zero mill feed) without division-by-zero infeasibility."""
    # Part A: 2D pit with blending and stockpile: verify precedence (not checked in M3 tests).
    rng = np.random.default_rng(2026)
    nx, nz, T = 10, 4, 4
    n = nx * nz
    ix, iz = np.arange(n) % nx, np.arange(n) // nx
    coords = np.column_stack([ix * 10.0 + 5.0, np.full(n, 5.0), 100.0 - iz * 10.0 - 5.0])
    tonnes = np.full(n, 250.0)
    cu = rng.lognormal(np.log(0.55) + 0.08 * iz, 0.4)
    as_ppm = rng.uniform(50.0, 280.0, size=n)
    arcs = np.array(
        [
            (i, j)
            for i in range(n)
            if iz[i] > 0
            for j in range(n)
            if iz[j] == iz[i] - 1 and abs(ix[j] - ix[i]) <= 1
        ],
        dtype=np.int64,
    )
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    dests = _mill_waste(SP_PRICE, SP_REC, SP_PROC, SP_MINE)
    pile = ms.StockpileSpec("lg", "cu", num_bins=3, holding_cost_per_t=SP_HOLD, reclaim_cost_per_t=SP_RECLAIM)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[3000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1000.0] * T),
    ]
    blend = [
        ms.BlendingConstraint("mill", "cu", min_grade=0.50),
        ms.BlendingConstraint("mill", "as_ppm", max_grade=200.0),
    ]
    res = ms.schedule_openpit_stockpiles_blending(
        arcs,
        horizon,
        dests,
        [pile],
        caps,
        blend,
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": cu, "as_ppm": as_ppm},
    )
    _check_precedence(np.asarray(res.period), arcs)
    _check_stockpile_balance(res, tonnes, {"cu": cu, "as_ppm": as_ppm})
    tbl = res.table()
    for t in range(T):
        assert tbl["mined_tonnes"][t] <= 3000.0 + 1e-6
        feed = float(tbl["mill_direct_tonnes"][t] + tbl["mill_reclaim_tonnes"][t])
        assert feed <= 1000.0 + 1e-6
        if feed > 1e-6:
            assert tbl["mill_cu_grade"][t] >= 0.50 - 1e-7
            assert tbl["mill_as_ppm_grade"][t] <= 200.0 + 1e-5

    # Part B: Waste-over-ore 2-period tiny instance where period 0 must be 100% waste stripping
    # (zero mill feed) under hard [G_min, G_max] bounds, checked against brute-force enumeration.
    # Blocks 0, 1, 2 on top bench (pure waste, cu=0, as=500 > G_max=150); block 3 beneath all three (ore, cu=2.0, as=100).
    c2 = np.array([[0, 0, 20], [10, 0, 20], [20, 0, 20], [10, 0, 10]], dtype=float)
    t2 = np.array([100.0, 100.0, 100.0, 100.0])
    cu2 = np.array([0.0, 0.0, 0.0, 2.0])
    as2 = np.array([500.0, 500.0, 500.0, 100.0])
    a2 = np.array([[3, 0], [3, 1], [3, 2]], dtype=np.int64)
    h2 = ms.Horizon([1.0, 1.0], discount_rate=0.10)
    # Mining cap 300 t/period forces blocks 0,1,2 in period 0 (pure waste) and block 3 in period 1 (ore).
    caps2 = [ms.CapacityLimit("mining", "total_tonnes", upper=[300.0, 300.0])]
    blend2 = [
        ms.BlendingConstraint("mill", "cu", min_grade=1.0),
        ms.BlendingConstraint("mill", "as_ppm", max_grade=150.0),
    ]
    res2 = ms.schedule_openpit_stockpiles_blending(
        a2, h2, dests, [], caps2, blend2, coords=c2, tonnes=t2, attributes={"cu": cu2, "as_ppm": as2}
    )
    _check_precedence(np.asarray(res2.period), a2)
    _check_stockpile_balance(res2, t2, {"cu": cu2, "as_ppm": as2})
    tbl2 = res2.table()
    # Period 0 has zero mill feed (pure waste stripping), yet hard blending bounds hold without 0/0 failure.
    assert tbl2["mill_direct_tonnes"][0] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(tbl2["mill_cu_grade"][0])
    assert tbl2["mill_direct_tonnes"][1] == pytest.approx(100.0, rel=1e-9)
    assert tbl2["mill_cu_grade"][1] == pytest.approx(2.0, rel=1e-9)
    assert tbl2["mill_as_ppm_grade"][1] == pytest.approx(100.0, rel=1e-9)
    # Hand calculation of optimal NPV over all feasible schedules:
    # Option 1: mine nothing -> 0.
    # Option 2: mine 0,1,2 in period 0 (-3*200*d0), mine 3 in period 1 (100*(2*60*0.88 - 12 - 2)*d1 = 9160*d1).
    d0, d1 = h2.discount_factors
    best_hand = max(0.0, -600.0 * d0 + 100.0 * (2.0 * SP_PAY - SP_PROC - SP_MINE) * d1)
    assert res2.v_bin == pytest.approx(best_hand, rel=1e-9)
    assert res2.lp_upper_bound >= best_hand - 1e-7


# ---------------------------------------------------------------------------------------------
# 3. Expected extraction time monotonicity & sublevel phase closure (without repair)
# ---------------------------------------------------------------------------------------------


def test_tbar_all_threshold_sublevel_sets_closed_and_unmined_term() -> None:
    """Across 10 seeded LP-feasible schedules, verify t_bar = 1 + sum_t (1 - X_{bt}) satisfies
    t_bar_i >= t_bar_j on every slope arc, every distinct threshold cut S(tau) = {b : t_bar <= tau}
    is precedence-closed without repair and nested, and unmined/partial fractions count at T + 1."""
    for seed in range(10):
        model = ms.datasets.synthetic_section(10, 4, seed=100 + seed)
        arcs = ms.datasets.cone_arcs(model["count"])
        tonnes = model["columns"]["density"].ravel() * 1000.0
        cu = model["columns"]["cu"].ravel()
        T = 4
        horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
        cap = float(tonnes.sum()) * 0.22
        caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * T),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[cap * 0.55] * T),
        ]
        res = ms.schedule_openpit_dbs(
            arcs, horizon, _mill_waste(), caps, block_model=model, exact_threshold_block_periods=0, seed=seed
        )
        _check_precedence(np.asarray(res.period), arcs)
        _check_openpit_balance(res, tonnes, {"cu": cu})

        y = np.asarray(res.lp_fractions)
        assert np.all((y >= -1e-12) & (y <= 1.0 + 1e-12))
        assert np.all(np.diff(y, axis=1) >= -1e-12)
        tbar = np.asarray(res.expected_extraction_time)
        # Equivalent terminal-period form: sum_{t=1}^T t x_t + (T + 1)(1 - sum_t x_t) = 1 + sum_t (1 - X_t).
        x = np.diff(np.column_stack([np.zeros(len(tonnes)), y]), axis=1)
        periods_1 = np.arange(1.0, T + 1.0)
        tbar_explicit = x @ periods_1 + (T + 1.0) * (1.0 - x.sum(axis=1))
        np.testing.assert_allclose(tbar, tbar_explicit, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(tbar, 1.0 + np.sum(1.0 - y, axis=1), rtol=0.0, atol=1e-12)
        assert np.all(tbar[arcs[:, 0]] >= tbar[arcs[:, 1]] - 1e-12)

        # Quantize to 0.01 periods (monotone) and verify EVERY threshold sublevel set is closed without repair.
        q_tbar = np.floor(tbar * 100.0 + 0.5) / 100.0
        prev_set = np.zeros(len(tonnes), dtype=bool)
        for tau in np.unique(q_tbar):
            sub = q_tbar <= tau
            _check_closed_set(sub, arcs)
            assert np.all(sub | ~prev_set), "threshold sets must be nested"
            prev_set = sub


# ---------------------------------------------------------------------------------------------
# 4. Schedule-driven phase width enforcement: closure, nesting, deferral, and minimum bench width
# ---------------------------------------------------------------------------------------------


def _min_bench_run_width(mask_3d: np.ndarray) -> int:
    """Shortest contiguous run along x of True cells on any (z, y) row that contains a True cell."""
    nz, ny, nx = mask_3d.shape
    shortest = nx + 1
    for iz in range(nz):
        for iy in range(ny):
            row = mask_3d[iz, iy]
            run = 0
            for val in row:
                if val:
                    run += 1
                elif run > 0:
                    shortest = min(shortest, run)
                    run = 0
            if run > 0:
                shortest = min(shortest, run)
    return shortest


def test_width_enforcement_fixed_point_nesting_and_closure() -> None:
    """After width enforcement on schedule-driven phases, every cumulative phase S'_k must be
    precedence-closed, nested with deferral only (S'_{k-1} <= S'_k <= S_k U S'_{k-1}), and every
    contiguous increment run S'_k \\ S'_{k-1} on every bench must be at least W_pb wide (fixed point
    of bench opening plus precedence closure)."""
    # Targeted case: a 2D section where raw phase 1 has a 1-block peninsula on the top bench
    # directly above a 2-block-wide increment run on the bench below. A single opening + closure
    # pass drops the top block, then closure drops one of the two lower blocks, leaving a 1-block
    # run (< W_pb = 20 m = 2 blocks) unless opening + closure repeats to a fixed point.
    nx, nz = 8, 3
    size = 10.0
    model = ms.datasets.synthetic_section(nx, nz, seed=0, block_size=(size, size, size))
    cu = np.zeros((nz, 1, nx))
    # Phase 0 (period 0): top-bench blocks x=3,4,5 (iz=2).
    # Phase 1 (period 1): top-bench block x=2 (width 1 waste) and x=6,7 (width 2 ore), plus
    # middle-bench blocks x=3,4 (width 2 ore). Block (3, iz=1) needs (2, iz=2).
    cu[2, 0, 3:6] = 2.5
    cu[1, 0, 4] = 0.8  # moderate grade so iz=1 waits for period 1
    cu[1, 0, 3] = 2.0  # needs (2, iz=2), (3, iz=2), (4, iz=2)
    cu[2, 0, 2] = 0.0  # waste overburden for (3, iz=1), width 1 on iz=2 in phase 1
    cu[2, 0, 6:8] = 1.2  # width 2 on iz=2 in phase 1
    model["columns"]["density"] = np.full((nz, 1, nx), 2.5)
    model["columns"]["cu"] = cu
    arcs = ms.datasets.cone_arcs(model["count"])
    tonnes = model["columns"]["density"].ravel() * size**3
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.10)
    # Period 0 mines the 3 blocks (3,4,5) on top bench (7500 t); period 1 mines the rest.
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[7500.0, 25000.0])]
    res = ms.schedule_openpit_dbs(arcs, horizon, _mill_waste(), caps, block_model=model, seed=1)
    _check_openpit_balance(res, tonnes, {"cu": cu.ravel()})

    design = ms.generate_schedule_phases(
        res,
        arcs,
        block_model=model,
        min_mining_width_m=20.0,
        min_pushback_width_m=20.0,
        num_phases=2,
        phase_tonnes_bounds=(0.1, 5.0),
    )
    # Emptied phases are dropped; map each block back to its clustered phase.
    phase = np.where(design.phase_id >= 0, np.asarray(design.parent_phase)[design.phase_id], -1)
    tbar = np.asarray(res.expected_extraction_time)
    keep = tbar <= 2.5
    q = np.floor(tbar * 100.0 + 0.5) / 100.0
    raw_phase = np.where(keep, np.searchsorted(np.asarray(design.thresholds), q, side="left"), -1)

    prev = np.zeros(nx * nz, dtype=bool)
    for k in range(len(design.thresholds)):
        s_prime = (phase >= 0) & (phase <= k)
        s_raw = (raw_phase >= 0) & (raw_phase <= k)
        _check_closed_set(s_prime, arcs)
        assert np.all(s_prime | ~prev), f"phase {k} not nested"
        assert np.all(~s_prime | s_raw | prev), f"phase {k} expanded beyond S_k U S'_{{k-1}}"
        inc_3d = (phase == k).reshape(nz, 1, nx)
        if np.any(inc_3d):
            assert _min_bench_run_width(inc_3d) >= 2, (
                f"phase {k} increment has bench run narrower than W_pb=2 blocks: {inc_3d[:, 0, :].astype(int)}"
            )
        pit_3d = s_prime.reshape(nz, 1, nx)
        if np.any(pit_3d):
            assert _min_bench_run_width(pit_3d) >= 2, f"cumulative phase {k} violates W_m=2 blocks"
        prev = s_prime
    assert float(np.sum(design.phase_tonnes)) + design.width_loss_tonnes == pytest.approx(
        float(tonnes[keep].sum()), rel=1e-12
    )

    # Also test 10 seeded 14 x 5 sections with W_m = 20 m and W_pb in {20 m, 30 m}.
    for seed in range(10):
        m2 = ms.datasets.synthetic_section(14, 5, seed=500 + seed, block_size=(10.0, 10.0, 10.0))
        a2 = ms.datasets.cone_arcs(m2["count"])
        t2 = m2["columns"]["density"].ravel() * 1000.0
        h2 = ms.Horizon([1.0] * 4, discount_rate=0.10)
        c2 = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[35000.0] * 4),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[20000.0] * 4),
        ]
        r2 = ms.schedule_openpit_dbs(
            a2, h2, _mill_waste(), c2, block_model=m2, exact_threshold_block_periods=0, seed=seed
        )
        for w_pb_blocks in (2, 3):
            d2 = ms.generate_schedule_phases(
                r2,
                a2,
                block_model=m2,
                min_mining_width_m=20.0,
                min_pushback_width_m=10.0 * w_pb_blocks,
                phase_tonnes_bounds=(0.2, 4.0),
            )
            ph = np.where(d2.phase_id >= 0, np.asarray(d2.parent_phase)[d2.phase_id], -1)
            tb = np.asarray(r2.expected_extraction_time)
            kp = tb <= 4.5
            qv = np.floor(tb * 100.0 + 0.5) / 100.0
            rp = np.where(kp, np.searchsorted(np.asarray(d2.thresholds), qv, side="left"), -1)
            pr = np.zeros(70, dtype=bool)
            for k in range(len(d2.thresholds)):
                sp = (ph >= 0) & (ph <= k)
                sr = (rp >= 0) & (rp <= k)
                _check_closed_set(sp, a2)
                assert np.all(sp | ~pr)
                assert np.all(~sp | sr | pr)
                inc = (ph == k).reshape(5, 1, 14)
                if np.any(inc):
                    assert _min_bench_run_width(inc) >= w_pb_blocks, (
                        f"seed {seed}, w_pb={w_pb_blocks}, phase {k} broke minimum pushback width"
                    )
                pit = sp.reshape(5, 1, 14)
                if np.any(pit):
                    assert _min_bench_run_width(pit) >= 2
                pr = sp
            assert float(np.sum(d2.phase_tonnes)) + d2.width_loss_tonnes == pytest.approx(
                float(t2[kp].sum()), rel=1e-12
            )

    # W_pb < W_m is rejected before running.
    with pytest.raises(ms.InvalidInput, match="at least"):
        ms.generate_schedule_phases(
            res, arcs, block_model=model, min_mining_width_m=30.0, min_pushback_width_m=20.0
        )


# ---------------------------------------------------------------------------------------------
# 5. Multi-phase disconnected increment components preserve closure S'_{k-1} U C_{k,a}
# ---------------------------------------------------------------------------------------------


def test_increment_components_multiphase_closure() -> None:
    """On a two-zone section with K = 2 phases, verify every connected component C_{k,a} of
    each increment extends S'_{k-1} to a closed set and split_components orders them by mean t_bar."""
    nx, nz = 15, 3
    model = ms.datasets.synthetic_section(nx, nz, seed=0)
    cu = np.zeros((nz, 1, nx))
    # Shallow early ore pod in the middle (phase 0) plus two separate deep pods at the ends (phase 1).
    cu[2, 0, 6:9] = 3.0
    cu[0, 0, 2] = 3.5
    cu[0, 0, 12] = 2.8
    model["columns"]["cu"] = cu
    model["columns"]["density"] = np.full((nz, 1, nx), 2.5)
    arcs = ms.datasets.cone_arcs(model["count"])
    tonnes = model["columns"]["density"].ravel() * 1000.0
    horizon = ms.Horizon([1.0, 1.0, 1.0], discount_rate=0.10)
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[7500.0, 40000.0, 40000.0])]
    res = ms.schedule_openpit_dbs(arcs, horizon, _mill_waste(), caps, block_model=model, seed=1)
    _check_openpit_balance(res, tonnes, {"cu": cu.ravel()})

    whole = ms.generate_schedule_phases(
        res,
        arcs,
        block_model=model,
        min_mining_width_m=10.0,
        min_pushback_width_m=10.0,
        num_phases=2,
        phase_tonnes_bounds=(0.1, 5.0),
    )
    split = ms.generate_schedule_phases(
        res,
        arcs,
        block_model=model,
        min_mining_width_m=10.0,
        min_pushback_width_m=10.0,
        num_phases=2,
        phase_tonnes_bounds=(0.1, 5.0),
        split_components=True,
    )
    assert any(len(c) >= 2 for c in whole.component_tonnes), "expected a split increment"
    assert split.num_phases > whole.num_phases
    sub = np.asarray(split.phase_id)
    for k in range(split.num_phases):
        cum = (sub >= 0) & (sub <= k)
        _check_closed_set(cum, arcs)
    # Within each parent phase, sub-phases are ordered by tonnage-weighted mean t_bar.
    tbar = np.asarray(res.expected_extraction_time)
    for parent in range(whole.num_phases):
        children = [idx for idx, p in enumerate(split.parent_phase) if p == parent]
        means = [float(np.average(tbar[sub == c], weights=tonnes[sub == c])) for c in children]
        assert means == sorted(means)


# ---------------------------------------------------------------------------------------------
# 6. Stockpile conservative edges under mixing, FIFO, LIFO, empty bins, and soft blending
# ---------------------------------------------------------------------------------------------


def _simulate_reclaim_policy(
    res: ms.StockpileScheduleResult,
    tonnes: np.ndarray,
    attrs: dict[str, np.ndarray],
    policy: str,
) -> dict[str, object]:
    """Simulate perfect mixing, FIFO, or LIFO reclaim on a binned schedule's flows."""
    T, n = res.num_periods, res.num_blocks
    route, period, bin_of = np.asarray(res.routing_fractions), np.asarray(res.period), np.asarray(res.bin_of)
    reclaim = np.asarray(res.bin_reclaim_tonnes[0, :, 0, :])
    J = reclaim.shape[0]
    names = res.attribute_names
    nq = len(names)
    cu_i = names.index("cu")
    df = np.asarray(res.horizon.discount_factors)

    # Collect per-(bin, period) incoming parcels: list of (mass_t, grade_vec).
    in_parcels: list[list[list[tuple[float, np.ndarray]]]] = [[[] for _ in range(T)] for _ in range(J)]
    direct_t = np.zeros(T)
    direct_mass = np.zeros((T, nq))
    direct_cash = np.zeros(T)
    for i in range(n):
        t = int(period[i])
        if t < 0:
            continue
        m = float(tonnes[i])
        gvec = np.array([attrs[q][i] for q in names], dtype=float)
        direct_t[t] += route[i, 0] * m
        direct_mass[t] += route[i, 0] * m * gvec
        direct_cash[t] += (
            route[i, 0] * m * (attrs["cu"][i] * SP_PAY - SP_PROC - SP_MINE)
            - route[i, 1] * m * SP_MINE
            - route[i, 2] * m * SP_MINE
        )
        if bin_of[0, i] >= 0 and route[i, 2] > 0.0:
            in_parcels[int(bin_of[0, i])][t].append((route[i, 2] * m, gvec))

    rec_mass = np.zeros((J, T, nq))
    closing_t = np.zeros((J, T))
    for j in range(J):
        if policy == "mixing":
            avail_t = 0.0
            avail_m = np.zeros(nq)
            for t in range(T):
                for pt, pg in in_parcels[j][t]:
                    avail_t += pt
                    avail_m += pt * pg
                r = float(reclaim[j, t])
                if r > 0.0:
                    g_mix = avail_m / avail_t
                    rec_mass[j, t] = r * g_mix
                    avail_t = max(0.0, avail_t - r)
                    avail_m = np.maximum(0.0, avail_m - r * g_mix)
                closing_t[j, t] = avail_t
        else:
            # Parcel queue for FIFO (pop front) or stack for LIFO (pop back).
            parcels: list[list[object]] = []
            for t in range(T):
                for pt, pg in in_parcels[j][t]:
                    parcels.append([pt, pg])
                rem = float(reclaim[j, t])
                while rem > 1e-12:
                    idx = 0 if policy == "fifo" else -1
                    pt = float(parcels[idx][0])
                    pg = parcels[idx][1]
                    take = min(pt, rem)
                    rec_mass[j, t] += take * pg
                    rem -= take
                    if pt - take <= 1e-12:
                        parcels.pop(idx)
                    else:
                        parcels[idx][0] = pt - take
                closing_t[j, t] = sum(float(p[0]) for p in parcels)

    feed_t = direct_t + reclaim.sum(axis=0)
    feed_mass = direct_mass + rec_mass.sum(axis=0)
    cash = (
        direct_cash
        + (rec_mass[:, :, cu_i] * SP_PAY - reclaim * (SP_PROC + SP_RECLAIM)).sum(axis=0)
        - SP_HOLD * closing_t.sum(axis=0)
    )
    return {
        "npv": float(df @ cash),
        "feed_t": feed_t,
        "feed_mass": feed_mass,
        "rec_metal": rec_mass[:, :, cu_i],
    }


def test_stockpile_conservative_edges_all_policies_and_soft_blending() -> None:
    """Verify conservative bin edges guarantee blending feasibility and metal/value error bounds
    under perfect mixing, FIFO, and LIFO reclaim policies; also verify empty custom bins, empty
    mixed piles in SLP, and soft blending constraints against hand calculation."""
    rng = np.random.default_rng(20261119)
    nx, nz, T = 12, 4, 5
    n = nx * nz
    ix, iz = np.arange(n) % nx, np.arange(n) // nx
    coords = np.column_stack([ix * 10.0 + 5.0, np.full(n, 5.0), 100.0 - iz * 10.0 - 5.0])
    tonnes = np.full(n, 250.0)
    cu = rng.lognormal(np.log(0.45) + 0.08 * iz, 0.45)
    as_ppm = rng.uniform(40.0, 300.0, size=n)
    arcs = np.array(
        [
            (i, j)
            for i in range(n)
            if iz[i] > 0
            for j in range(n)
            if iz[j] == iz[i] - 1 and abs(ix[j] - ix[i]) <= 1
        ],
        dtype=np.int64,
    )
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    dests = _mill_waste(SP_PRICE, SP_REC, SP_PROC, SP_MINE)
    pile = ms.StockpileSpec("lg", "cu", num_bins=3, holding_cost_per_t=SP_HOLD, reclaim_cost_per_t=SP_RECLAIM)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[3500.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1000.0] * T),
    ]
    blend = [
        ms.BlendingConstraint("mill", "cu", min_grade=0.50),
        ms.BlendingConstraint("mill", "as_ppm", max_grade=200.0),
    ]
    res = ms.schedule_openpit_stockpiles_blending(
        arcs,
        horizon,
        dests,
        [pile],
        caps,
        blend,
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": cu, "as_ppm": as_ppm},
    )
    _check_precedence(np.asarray(res.period), arcs)
    _check_stockpile_balance(res, tonnes, {"cu": cu, "as_ppm": as_ppm})
    assert np.any(res.bin_reclaim_tonnes > 1.0)

    cu_i = res.attribute_names.index("cu")
    as_i = res.attribute_names.index("as_ppm")
    lo_cu = np.nan_to_num(res.bin_lower[0, :, cu_i])
    hi_cu = np.nan_to_num(res.bin_upper[0, :, cu_i])
    mid_cu = 0.5 * (lo_cu + hi_cu)
    h_cu = hi_cu - lo_cu
    reclaim = np.asarray(res.bin_reclaim_tonnes[0, :, 0, :])

    for policy in ("mixing", "fifo", "lifo"):
        sim = _simulate_reclaim_policy(res, tonnes, {"cu": cu, "as_ppm": as_ppm}, policy)
        on = sim["feed_t"] > 1e-6
        head_cu = sim["feed_mass"][on, cu_i] / sim["feed_t"][on]
        head_as = sim["feed_mass"][on, as_i] / sim["feed_t"][on]
        assert np.all(head_cu >= 0.50 - 1e-7), f"{policy} broke G_min"
        assert np.all(head_as <= 200.0 + 1e-5), f"{policy} broke G_max"
        # Metal bounds: 0 <= true - lower <= sum h_j r_j, and |true - midpoint| <= 0.5 sum h_j r_j.
        true_m = sim["rec_metal"].sum()
        lo_m = float((reclaim * lo_cu[:, None]).sum())
        mid_m = float((reclaim * mid_cu[:, None]).sum())
        bound_m = float((reclaim * h_cu[:, None]).sum())
        assert -1e-9 <= true_m - lo_m <= bound_m + 1e-9
        assert abs(true_m - mid_m) <= 0.5 * bound_m + 1e-9
        # Value error bound: 0 <= V_policy(P0) - V_bin(P0) <= Delta V(P0).
        assert -1e-7 <= sim["npv"] - res.v_bin <= res.delta_v_bound + 1e-7

    # Empty custom bin (no block has cu in [0.55, 0.85)) and empty mixed pile before inflow in SLP.
    g_gap = np.array([1.5, 1.2, 0.45, 0.35, 0.0, 0.0])
    t_gap = np.full(6, 250.0)
    c_gap = np.column_stack([np.arange(6.0) * 10.0, np.zeros(6), np.zeros(6)])
    p_gap = np.array([0, 0, 0, 0, 1, 1], dtype=np.int32)
    # Period 0 has inflow; add a 3rd period where bin 1 is completely empty (0 tonnes everywhere)
    # and bin 0 is empty in period 2 after full reclaim in period 1.
    h_gap = ms.Horizon([1.0, 1.0, 1.0], discount_rate=0.10)
    pile_gap = ms.StockpileSpec(
        "gap",
        "cu",
        bin_edges=[0.30, 0.55, 0.85, 2.0],
        min_grade=0.30,
        reclaim_cost_per_t=SP_RECLAIM,
    )
    res_gap = ms.schedule_openpit_stockpiles_blending(
        np.zeros((0, 2), dtype=np.int64),
        h_gap,
        dests,
        [pile_gap],
        [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[500.0, 500.0, 500.0])],
        coords=c_gap,
        tonnes=t_gap,
        attributes={"cu": g_gap},
        period=p_gap,
        run_mixing_pass=True,
    )
    _check_stockpile_balance(res_gap, t_gap, {"cu": g_gap})
    assert np.all(np.isnan(res_gap.bin_lower[0, 1, :]))
    assert np.isfinite(res_gap.v_bin) and np.isfinite(res_gap.v_true_of_binned_plan)
    assert res_gap.v_mix is not None and np.isfinite(res_gap.v_mix)
    assert res_gap.v_bin - 1e-9 <= res_gap.v_true_of_binned_plan <= res_gap.v_mix + 1e-9

    # Soft blending constraint on a tiny hand-checked fixed-period case.
    g_soft = np.array([1.2, 0.8, 0.4, 0.0])
    t_soft = np.full(4, 100.0)
    c_soft = np.column_stack([np.arange(4.0) * 10.0, np.zeros(4), np.zeros(4)])
    p_soft = np.array([0, 0, 0, 1], dtype=np.int32)
    h_soft = ms.Horizon([1.0, 1.0], discount_rate=0.10)
    pile_soft = ms.StockpileSpec("s", "cu", num_bins=1, min_grade=0.3, reclaim_cost_per_t=SP_RECLAIM)
    soft_blend = [ms.BlendingConstraint("mill", "cu", min_grade=0.9, soft_penalty_per_unit=10.0)]
    res_soft = ms.schedule_openpit_stockpiles_blending(
        np.zeros((0, 2), dtype=np.int64),
        h_soft,
        dests,
        [pile_soft],
        [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[200.0, 200.0])],
        soft_blend,
        coords=c_soft,
        tonnes=t_soft,
        attributes={"cu": g_soft},
        period=p_soft,
        run_mixing_pass=True,
    )
    _check_stockpile_balance(res_soft, t_soft, {"cu": g_soft})
    assert -1e-7 <= res_soft.v_true_of_binned_plan - res_soft.v_bin <= res_soft.delta_v_bound + 1e-7
    assert res_soft.v_mix is not None and res_soft.v_mix >= res_soft.v_true_of_binned_plan - 1e-7


# ---------------------------------------------------------------------------------------------
# 7. Design-set bound: panel schedule on a designed subset B_D bounded by block LP on B_D
# ---------------------------------------------------------------------------------------------


def test_design_set_panel_schedule_bounded_by_block_lp() -> None:
    """On 10 random 5 x 2 sections with a designed subset B_D (one block dropped, keeping only
    arcs with both ends in B_D and scaling design fractions), the phase-bench panel schedule on
    B_D never exceeds the block-level DBS schedule or its LP bound V_LP^D on B_D.

    Note: integrated parametric pit design and nested-shell benchmark reporting inside
    generate_schedule_phases are not in 0.1.0; this check verifies the panel-versus-block bound
    when scheduling a designed subset through schedule_phase_benches and schedule_openpit_dbs.
    """
    for seed in range(10):
        rng = np.random.default_rng(900 + seed)
        nx, nz = 5, 2
        model = ms.datasets.synthetic_section(nx, nz, seed=900 + seed)
        full_arcs = ms.datasets.cone_arcs(model["count"])
        coords = np.column_stack(
            [
                np.tile(np.arange(nx) * 10.0 + 5.0, nz),
                np.full(nx * nz, 5.0),
                np.repeat(np.arange(nz) * 10.0 + 5.0, nx),
            ]
        )
        tonnes = model["columns"]["density"].ravel() * 1000.0
        cu = model["columns"]["cu"].ravel()
        # Drop one bottom-bench block and scale surviving blocks by random design fractions in (0.5, 1.0].
        drop = int(rng.integers(0, nx))
        keep = [i for i in range(nx * nz) if i != drop]
        remap = {old: new for new, old in enumerate(keep)}
        arcs_d = np.array(
            [(remap[int(i)], remap[int(j)]) for i, j in full_arcs if int(i) in remap and int(j) in remap],
            dtype=np.int64,
        )
        frac = rng.uniform(0.5, 1.0, size=len(keep))
        t_d = tonnes[keep] * frac
        c_d = coords[keep]
        cu_d = cu[keep]
        horizon = ms.Horizon([1.0, 1.0], discount_rate=0.10)
        cap = float(t_d.sum()) * 0.55
        caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[cap, cap])]

        dbs = ms.schedule_openpit_dbs(
            arcs_d, horizon, _mill_waste(), caps, coords=c_d, tonnes=t_d, attributes={"cu": cu_d}, seed=seed
        )
        _check_openpit_balance(dbs, t_d, {"cu": cu_d})
        # Put all blocks of B_D in one phase (or two closed phases) and schedule as bench panels.
        phase_id = np.zeros(len(keep), dtype=np.int32)
        panels = ms.schedule_phase_benches(
            phase_id,
            arcs_d,
            horizon,
            _mill_waste(),
            caps,
            coords=c_d,
            tonnes=t_d,
            attributes={"cu": cu_d},
            seed=seed,
        )
        _check_precedence(np.asarray(panels.period), arcs_d)
        _check_openpit_balance(panels, t_d, {"cu": cu_d})
        assert panels.npv <= dbs.npv + 1e-6 * max(1.0, abs(dbs.npv))
        assert panels.npv <= dbs.lp_upper_bound + 1e-6 * max(1.0, abs(dbs.lp_upper_bound))


# ---------------------------------------------------------------------------------------------
# 8. Stochastic store validation (Inf / NaN) and Jensen's inequality on 200 blocks
# ---------------------------------------------------------------------------------------------


def test_stochastic_jensen_200_blocks_and_validation() -> None:
    """Over 200 random blocks with varying tonnes and grades across 10 scenarios, verify
    recourse_value >= first_stage_value >= v(E[t], E[m]) blockwise (with strict inequality on
    marginal blocks), value_of_recourse_information >= 0, and non-finite (Inf / NaN) validation."""
    rng = np.random.default_rng(1055)
    n, s = 200, 10
    tonnes = rng.uniform(80.0, 120.0, size=(n, s))
    cu = rng.lognormal(np.log(0.45), 0.7, size=(n, s))
    h = ms.Horizon([1.0], discount_rate=0.10)
    dests = _mill_waste(price=20.0, rec=0.9, proc=6.0, mine=2.0)

    res = ms.schedule_stochastic(
        n,
        s,
        np.zeros((0, 2), dtype=np.int64),
        h,
        dests,
        [],
        tonnes=tonnes,
        realizations={"cu": cu},
        destination_stage="both",
    )
    _check_stochastic_balance(res, tonnes, {"cu": cu}, ["cu", None])

    # Mean-attribute block value: v(E[t], E[m]) with m = t * g.
    mean_t = tonnes.mean(axis=1)
    mean_m = (tonnes * cu).mean(axis=1)
    v_mean_mill = mean_m * 0.9 * 20.0 - mean_t * (6.0 + 2.0)
    v_mean_waste = -mean_t * 2.0
    v_mean_attr = np.maximum(v_mean_mill, v_mean_waste)

    assert np.all(res.recourse_value >= res.first_stage_value - 1e-9)
    assert np.all(res.first_stage_value >= v_mean_attr - 1e-9)
    assert np.any(res.recourse_value > v_mean_attr + 1e-6)
    assert res.value_of_recourse_information is not None
    assert res.value_of_recourse_information > 0.0

    # Non-finite values (+inf, -inf, NaN) raise InvalidInput naming the scenario.
    for bad_val in (np.nan, np.inf, -np.inf):
        bad = cu[:5, :4].copy()
        bad[1, 2] = bad_val
        with pytest.raises(ms.InvalidInput, match="scenario 2"):
            ms.schedule_stochastic(
                5,
                4,
                np.zeros((0, 2), dtype=np.int64),
                h,
                dests,
                [],
                tonnes=tonnes[:5, :4],
                realizations={"cu": bad},
            )


# ---------------------------------------------------------------------------------------------
# 9. Stochastic auto-penalties, zero-RHS rejection, geological-risk shift, and tail warning
# ---------------------------------------------------------------------------------------------


def test_stochastic_auto_penalties_geological_risk_and_warnings() -> None:
    """Verify auto-scaled penalty resolution and zero-RHS rejection, default r_g == d,
    geological-risk rate r_g > d shifting uncertain blocks later (checked against brute force),
    and the small_tail_sample warning when alpha * S < 5."""
    dests = _mill_waste(price=20.0, rec=0.9, proc=6.0, mine=2.0)

    # Default geological_risk_rate equals discount_rate.
    h_def = ms.Horizon([1.0, 1.0], discount_rate=0.12)
    assert h_def.geological_risk_rate == pytest.approx(0.12)
    np.testing.assert_allclose(h_def.risk_discount_factors, h_def.discount_factors)

    # Auto penalty resolution: c = w * (0.1 / T) * sum(max(0, E[v_i])) / mean(bounds).
    tonnes = np.array([100.0, 100.0, 100.0])
    cu = np.array([[0.8, 1.2], [0.6, 1.0], [0.0, 0.0]])
    row_auto = ms.TargetDeviationRow(
        "mining",
        "total_tonnes",
        lower=[80.0, 120.0],
        upper=[150.0, 250.0],
        auto_penalty_weight=2.0,
    )
    res_auto = ms.schedule_stochastic(
        3,
        2,
        np.zeros((0, 2), dtype=np.int64),
        h_def,
        dests,
        [row_auto],
        tonnes=tonnes,
        realizations={"cu": cu},
    )
    _check_stochastic_balance(res_auto, tonnes, {"cu": cu}, ["cu", None])
    ev_pos = float(np.maximum(0.0, res_auto.expected_value).sum())
    rho = 0.1 / 2.0 * ev_pos
    lo_pen, up_pen = res_auto.resolved_penalties["mining"]
    assert lo_pen == pytest.approx(2.0 * rho / 100.0, rel=1e-12)
    assert up_pen == pytest.approx(2.0 * rho / 200.0, rel=1e-12)

    # Zero RHS under auto penalty raises InvalidInput asking for an explicit penalty.
    row_zero = ms.TargetDeviationRow("zero_cap", "total_tonnes", upper=[0.0, 0.0])
    with pytest.raises(ms.InvalidInput, match="zero surplus bounds"):
        ms.schedule_stochastic(
            3,
            2,
            np.zeros((0, 2), dtype=np.int64),
            h_def,
            dests,
            [row_zero],
            tonnes=tonnes,
            realizations={"cu": cu},
        )

    # Geological-risk shift: two independent 100 t blocks, two periods, two equal scenarios.
    # Block 0 (safe): ore in both scenarios (cu = [1.0, 1.0]), value = 100*(18-8) = 1000.
    # Block 1 (risky): waste in sc 0 (cu = 0.0, v = -200), rich ore in sc 1 (cu = 1.6667, v = 2200),
    #   same E[v] = 1000! Wait: give Block 1 slightly higher E[v] = 1020 so at r_g = 0 it goes first,
    #   while at high r_g its ore-tonnes shortfall penalty in sc 0 pushes it to period 1!
    t_rg = np.array([100.0, 100.0])
    # Mill value = 100 * (cu * 18 - 8); waste = -200.
    # Block 0: cu = [1.0, 1.0] -> v = [1000, 1000], E[v] = 1000, ore_t = [100, 100].
    # Block 1: cu = [0.0, 1.69] -> v = [-200, 2242], E[v] = 1021, ore_t = [0, 100].
    cu_rg = np.array([[1.0, 1.0], [0.0, 1.69]])
    rows_rg = [
        ms.TargetDeviationRow("mining", "total_tonnes", upper=[100.0, 100.0], surplus_penalty=1e6),
        ms.TargetDeviationRow("ore", "ore_tonnes:mill", lower=[100.0, 100.0], shortfall_penalty=5.0),
    ]
    # Schedule A (block 1 in P0, block 0 in P1):
    #   EV = 1021*d0 + 1000*d1; penalty in P0 (sc 0 shortfall 100 t) = 0.5 * 500 * rf0 = 250 * rf0.
    # Schedule B (block 0 in P0, block 1 in P1):
    #   EV = 1000*d0 + 1021*d1; penalty in P1 (sc 0 shortfall 100 t) = 250 * rf1.
    # Obj(B) - Obj(A) = -21*(d0 - d1) + 250*(rf0 - rf1).
    # With d = 0.10, r_g = 0.0: rf0 = rf1 = 1 -> Obj(B) - Obj(A) < 0 -> risky block 1 mined first!
    # With d = 0.10, r_g = 0.50: rf0 = 1/1.5, rf1 = 1/2.25 -> 250*(rf0 - rf1) = 55.6 > 21*(d0 - d1) = 1.73 -> safe block 0 mined first!
    h_low_rg = ms.Horizon([1.0, 1.0], discount_rate=0.10, geological_risk_rate=0.0)
    h_high_rg = ms.Horizon([1.0, 1.0], discount_rate=0.10, geological_risk_rate=0.50)
    res_low = ms.schedule_stochastic(
        2,
        2,
        np.zeros((0, 2), dtype=np.int64),
        h_low_rg,
        dests,
        rows_rg,
        tonnes=t_rg,
        realizations={"cu": cu_rg},
    )
    res_high = ms.schedule_stochastic(
        2,
        2,
        np.zeros((0, 2), dtype=np.int64),
        h_high_rg,
        dests,
        rows_rg,
        tonnes=t_rg,
        realizations={"cu": cu_rg},
    )
    _check_stochastic_balance(res_low, t_rg, {"cu": cu_rg}, ["cu", None])
    _check_stochastic_balance(res_high, t_rg, {"cu": cu_rg}, ["cu", None])
    assert res_low.period.tolist() == [1, 0], "at r_g=0, higher-EV risky block goes first"
    assert res_high.period.tolist() == [0, 1], "at r_g=0.50, high risk discount shifts risky block later"

    # Small tail sample warning when alpha * S < 5.
    res_small_tail = ms.schedule_stochastic(
        2,
        4,
        np.zeros((0, 2), dtype=np.int64),
        h_def,
        dests,
        [],
        tonnes=t_rg,
        realizations={"cu": np.tile(cu_rg, (1, 2))},
        period_cvar=ms.PeriodCvarConfig(alpha=0.25, weight=0.2),
    )
    assert any(code == "small_tail_sample" for _, code, _ in res_small_tail.warnings)
    res_ok_tail = ms.schedule_stochastic(
        2,
        10,
        np.zeros((0, 2), dtype=np.int64),
        h_def,
        dests,
        [],
        tonnes=t_rg,
        realizations={"cu": np.tile(cu_rg, (1, 5))},
        period_cvar=ms.PeriodCvarConfig(alpha=0.5, weight=0.2),
    )
    assert not any(code == "small_tail_sample" for _, code, _ in res_ok_tail.warnings)


# ---------------------------------------------------------------------------------------------
# 10. Stochastic heuristic over 8 seeds: LP feasibility, perturbations >= single moves, bounds
# ---------------------------------------------------------------------------------------------


def test_stochastic_heuristic_multi_seed_bounds_and_perturbations() -> None:
    """Across 8 seeds of a 4 x 2 stochastic section (T = 3, S = 4), verify 0 <= y_lp <= 1,
    single-unit moves plus seeded perturbations never score below single-unit moves alone,
    heuristic <= brute-force optimum <= lp_upper_bound, and closed per-scenario mass/metal balance.

    Design note (docs/design/M5-two-stage-stochastic-scheduling.md section 9):
    Above exact_threshold_unit_periods, schedule_stochastic uses TopoSort rounding followed by
    streamed single-unit moves and seeded perturbations rather than 2-period window MIPs.
    """
    nx, nz, T, S = 4, 2, 3, 4
    n = nx * nz
    arcs = ms.datasets.cone_arcs((nx, 1, nz))
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10, geological_risk_rate=0.15)
    dests = _mill_waste(price=20.0, rec=0.9, proc=6.0, mine=2.0)
    df = np.asarray(horizon.discount_factors)
    rf = np.asarray(horizon.risk_discount_factors)

    for seed in range(8):
        rng = np.random.default_rng(300 + seed)
        tonnes = rng.uniform(80.0, 120.0, size=(n, S))
        # Safe shallow bench (iz=1), deep risky bench (iz=0) with shared scenario factor.
        factor = rng.lognormal(0.0, 0.45, size=(1, S))
        cu = np.vstack([rng.uniform(0.6, 1.3, size=(nx, 1)) * factor, rng.uniform(0.3, 0.9, size=(nx, S))])
        cap = float(tonnes.sum(axis=0).mean()) / T * 0.7
        rows = [
            ms.TargetDeviationRow("mining", "total_tonnes", upper=[cap] * T, surplus_penalty=3.0),
            ms.TargetDeviationRow("ore", "ore_tonnes:mill", lower=[0.35 * cap] * T, shortfall_penalty=2.0),
        ]
        # Independent brute force over all closed schedules via DP over closed masks.
        v_mill = tonnes * (cu * 0.9 * 20.0 - 6.0 - 2.0)
        v_waste = -tonnes * 2.0
        to_mill = v_mill > v_waste
        val = np.where(to_mill, v_mill, v_waste)
        ore_t = np.where(to_mill, tonnes, 0.0)
        closed_masks = []
        for mask in range(1 << n):
            mem = np.array([(mask >> i) & 1 for i in range(n)], dtype=bool)
            if np.all(~mem[arcs[:, 0]] | mem[arcs[:, 1]]):
                closed_masks.append(mask)
        m_arr = np.array(closed_masks)
        bits = ((m_arr[:, None] >> np.arange(n)) & 1).astype(float)
        c_val = bits @ val
        c_ton = bits @ tonnes
        c_ore = bits @ ore_t
        subset = (m_arr[:, None] & ~m_arr[None, :]) == 0
        future = np.zeros(len(m_arr))
        for t in reversed(range(T)):
            dv = c_val[None, :, :] - c_val[:, None, :]
            dt = c_ton[None, :, :] - c_ton[:, None, :]
            do = c_ore[None, :, :] - c_ore[:, None, :]
            pen = 3.0 * np.maximum(0.0, dt - cap) + 2.0 * np.maximum(0.0, 0.35 * cap - do)
            step_obj = (df[t] * dv - rf[t] * pen).mean(axis=2)
            future = np.max(np.where(subset, step_obj + future[None, :], -np.inf), axis=1)
        brute_opt = float(future[0])

        single = ms.schedule_stochastic(
            n,
            S,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            exact_threshold_unit_periods=0,
            perturbations=0,
            seed=seed,
        )
        perturbed = ms.schedule_stochastic(
            n,
            S,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            exact_threshold_unit_periods=0,
            perturbations=8,
            seed=seed,
        )
        for res in (single, perturbed):
            assert res.method == "heuristic"
            _check_precedence(np.asarray(res.period), arcs)
            _check_stochastic_balance(res, tonnes, {"cu": cu}, ["cu", None])
            y = np.asarray(res.lp_fractions)
            assert np.all((y >= -1e-9) & (y <= 1.0 + 1e-9))
            assert res.objective <= brute_opt + 1e-6 * max(1.0, abs(brute_opt))
            assert res.lp_upper_bound >= brute_opt - 1e-6 * max(1.0, abs(brute_opt))
        assert perturbed.objective >= single.objective - 1e-7 * max(1.0, abs(single.objective))


# ---------------------------------------------------------------------------------------------
# 11. Underground duration from rate (rate_per_year + variable periods) & first-match table
# ---------------------------------------------------------------------------------------------


def test_ug_duration_from_rate_and_first_match_table() -> None:
    """Verify activity duration equals quantity / rate with rate_per_year scaled by variable
    horizon period lengths, first-match rate-table precedence, closed balance, and LP bound."""
    # Variable period lengths: 0.25 yr, 0.50 yr, 0.25 yr, 0.25 yr.
    horizon = ms.Horizon([0.25, 0.50, 0.25, 0.25], discount_rate=0.10)
    # First matching rule wins: deep drive (level <= -200) gets 200 m/yr; shallow drive gets 400 m/yr.
    rates = [
        ms.RateEntry("kind == 'drive' and level <= -200", rate_per_year=200.0),
        ms.RateEntry("kind == 'drive'", rate_per_year=400.0),
        ms.RateEntry("kind == 'stope'", rate_per_year=40000.0),
        ms.RateEntry("kind == 'backfill'", rate_per_year=40000.0),
    ]
    # Drive 0 (level -200, 150 m): 200 m/yr -> P0 allows 50 m (1/3), P1 allows 100 m (2/3) -> finishes in P1!
    # Drive 1 (level -100, 100 m): 400 m/yr -> P0 allows 100 m (1.0) -> finishes in P0!
    # Stope 0 (needs Drive 0, 10000 t): 40000 t/yr -> P2 allows 10000 t (1.0) -> runs in P2, fill in P3.
    # Stope 1 (needs Drive 1, 20000 t): 40000 t/yr -> P1 allows 20000 t (1.0) -> runs in P1, fill in P2.
    res = ms.schedule_underground_activities(
        horizon,
        rates,
        ms.UndergroundCapacity(),
        dev_kind=[2, 2],
        dev_level=[-200, -100],
        dev_length_m=[150.0, 100.0],
        dev_cost_per_m=[100.0, 100.0],
        stope_level=[-200, -100],
        stope_tonnes=[10000.0, 20000.0],
        stope_attributes={"au_gpt": np.array([3.0, 2.5])},
        stope_net_value=[1e6, 1e6],
        stope_backfill_m3=[4000.0, 8000.0],
        stope_backfill_cost=[1e4, 1e4],
        dev_to_stope_arcs=[[0, 0], [1, 1]],
    )
    np.testing.assert_allclose(
        res.rate_fractions[0], [50.0 / 150.0, 100.0 / 150.0, 50.0 / 150.0, 50.0 / 150.0], rtol=1e-12
    )
    np.testing.assert_allclose(res.rate_fractions[1], [1.0, 1.0, 1.0, 1.0], rtol=1e-12)
    assert res.start_period[:4].tolist() == [0, 0, 2, 1]
    assert res.finish_period[:4].tolist() == [1, 0, 2, 1]
    assert res.npv <= res.lp_upper_bound + 1e-6 * max(1.0, abs(res.lp_upper_bound))
    assert res.verify() <= TOL
    # Closed metal balance check.
    pt = res.period_table()
    assert float(np.sum(pt["hoisting_tonnes"])) == pytest.approx(30000.0, rel=1e-9)
    assert float(np.sum(pt["au_gpt_metal"])) == pytest.approx(10000.0 * 3.0 + 20000.0 * 2.5, rel=1e-9)


# ---------------------------------------------------------------------------------------------
# 12. Underground FS repair on heuristic path, AND-join, and underhand + cure-day conversion
# ---------------------------------------------------------------------------------------------


def test_ug_fs_repair_on_heuristic_path_and_underhand_hand_check() -> None:
    """Verify finish-to-start repair holds on the heuristic path (without full MIP), AND-join
    waits for the latest predecessor, and underhand progression with cure_lag_days matches hand
    calculation.

    Design note (docs/design/M2-underground-activity-scheduling.md section 9):
    The LP relaxation is solved directly by the in-house simplex solver after CPM fixing rather
    than by Bienstock-Zuckerberg decomposition, and stope_cure_lag_days converts conservatively
    with ceil(days / (365.25 * min(period_years)) - 1e-9).
    """
    horizon = ms.Horizon([1.0 / 12.0] * 10, discount_rate=0.10)
    rates = [
        ms.RateEntry("kind == 'drive'", rate_per_period=50.0),
        ms.RateEntry("kind == 'stope'", rate_per_period=1e9),
        ms.RateEntry("kind == 'backfill'", rate_per_period=1e9),
    ]
    # Drive 0 takes 1 period (50 m); Drive 1 takes 2 periods (100 m).
    # Upper stope 0 (level -100) needs BOTH Drive 0 and Drive 1 (AND-join -> waits for Drive 1 at P1 -> starts P2).
    # Lower stope 1 (level -200) is vertically beneath stope 0, underhand mode, 35-day cure lag -> ceil(35 / 30.4375) = 2 periods.
    # Stope 0 fills in P3 -> cure lag 2 -> Stope 1 starts in P6, fills in P7.
    cure_days = [35.0, 35.0]
    expected_lag = math.ceil(35.0 / (365.25 / 12.0) - 1e-9)
    assert expected_lag == 2

    for max_vars, want_method in ((0, "heuristic"), (600, "exact")):
        res = ms.schedule_underground_activities(
            horizon,
            rates,
            ms.UndergroundCapacity(),
            dev_kind=[2, 2],
            dev_level=[-100, -100],
            dev_length_m=[50.0, 100.0],
            dev_cost_per_m=[100.0, 100.0],
            stope_level=[-100, -200],
            stope_tonnes=[5000.0, 5000.0],
            stope_attributes={"au_gpt": np.array([2.0, 4.0])},
            stope_net_value=[1e6, 1e6],
            stope_backfill_m3=[2000.0, 2000.0],
            stope_backfill_cost=[1e4, 1e4],
            stope_cure_lag_days=cure_days,
            dev_to_stope_arcs=[[0, 0], [0, 1]],
            vertical_stope_arcs=[[0, 1]],
            level_progression="underhand",
            max_window_free_vars=max_vars,
            seed=42,
        )
        assert res.method == want_method
        # Activities: 0=Drive0, 1=Drive1, 2=Stope0(-100), 3=Stope1(-200), 4=Fill0, 5=Fill1.
        # Fill1 has negative value (-1e4) and no successors, so NPV maximization places it at T-1 = 9
        # while its CPM early_start is 7.
        assert res.finish_period[1] == 1
        assert res.start_period[2] == 2, "AND-join + FS requires waiting for the slower 2-period drive"
        assert res.finish_period[4] == 3
        assert res.start_period[3] == 3 + 1 + expected_lag
        assert res.early_start[5] == 3 + 1 + expected_lag + 1
        assert res.start_period[5] == 9 and res.finish_period[5] == 9
        df = horizon.discount_factors
        hand_npv = (
            -5000.0 * df[1]
            - 10000.0 * (0.5 * df[0] + 0.5 * df[1])
            + 1e6 * df[2]
            - 1e4 * df[3]
            + 1e6 * df[6]
            - 1e4 * df[9]
        )
        assert res.npv == pytest.approx(hand_npv, rel=1e-12)
        assert res.npv <= res.lp_upper_bound + 1e-6 * max(1.0, abs(res.lp_upper_bound))
        assert res.verify() <= TOL
        pt = res.period_table()
        assert float(np.sum(pt["hoisting_tonnes"])) == pytest.approx(10000.0, rel=1e-9)
        assert float(np.sum(pt["au_gpt_metal"])) == pytest.approx(5000.0 * 6.0, rel=1e-9)

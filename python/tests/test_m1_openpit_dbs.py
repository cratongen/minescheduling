"""M1 acceptance: cycle rejection, exact optimality on a toy section against an independent
brute force, expected extraction time monotonicity with phase closure, and mass and metal
balance on 30 seeded models checked independently in NumPy."""

from __future__ import annotations

import itertools

import minescheduling as ms
import numpy as np
import pytest

PRICE, RECOVERY, PROC, MINE = 40.0, 0.88, 12.0, 2.0


def _section(nx, nz, seed, size=10.0):
    model = ms.datasets.synthetic_section(nx, nz, seed=seed, block_size=(size, size, size))
    tonnes = model["columns"]["density"].ravel() * size**3
    grade = model["columns"]["cu"].ravel()
    return model, ms.datasets.cone_arcs(model["count"]), tonnes, grade


def _mill_waste():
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


def _values(tonnes, grade):
    """Best-destination value and mill flag, computed here, ties to waste."""
    mill = tonnes * (grade * RECOVERY * PRICE - PROC - MINE)
    waste = -tonnes * MINE
    to_mill = mill > waste
    return np.where(to_mill, mill, waste), to_mill


def _check_precedence(period, arcs):
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0), "a mined block has an unmined predecessor"
    assert np.all(period[j][mined] <= period[i][mined]), "a predecessor is mined later"


def _independent_npv(period, value, df):
    mined = period >= 0
    return float(np.sum(df[period[mined]] * value[mined]))


def _brute_force_optimum(nx, nz, arcs, tonnes, mill_t, value, df, cap_mine, cap_mill):
    """Exact optimum by dynamic programming over every precedence-closed set.

    The arcs hold each block's vertical predecessor, so a closed set is a top-down prefix
    of every column: enumerate all column depth profiles, keep those closed under the
    arcs, then V_t(S) = max over closed S' containing S with period t's increment within
    capacity of df[t] * value(S' minus S) + V_{t+1}(S').
    """
    n = nx * nz
    assert n <= 63
    bit = np.uint64(1) << np.arange(n, dtype=np.uint64)
    masks = []
    for depths in itertools.product(range(nz + 1), repeat=nx):
        m = np.uint64(0)
        for ix, d in enumerate(depths):
            for k in range(d):
                m |= bit[ix + nx * (nz - 1 - k)]
        masks.append(m)
    masks = np.array(masks, dtype=np.uint64)
    member = ((masks[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    closed = np.all(~member[:, arcs[:, 0]] | member[:, arcs[:, 1]], axis=1)
    member, masks = member[closed], masks[closed]
    ton, mil, val = member @ tonnes, member @ mill_t, member @ value
    subset = (masks[:, None] & ~masks[None, :]) == 0  # subset[s, s2]: S is inside S2
    d_ton, d_mil, d_val = (
        ton[None, :] - ton[:, None],
        mil[None, :] - mil[:, None],
        val[None, :] - val[:, None],
    )
    ok = subset & (d_ton <= cap_mine * (1 + 1e-9)) & (d_mil <= cap_mill * (1 + 1e-9))
    future = np.zeros(len(masks))
    for t in reversed(range(len(df))):
        future = np.max(np.where(ok, df[t] * d_val + future[None, :], -np.inf), axis=1)
    empty = int(np.flatnonzero(masks == 0)[0])
    return float(future[empty]), len(masks)


def _check_capacities(period, tonnes, mill_t, num_periods, cap_mine, cap_mill):
    for t in range(num_periods):
        sel = period == t
        assert tonnes[sel].sum() <= cap_mine * (1 + 1e-9)
        assert mill_t[sel].sum() <= cap_mill * (1 + 1e-9)


def _balance(res, tonnes, attrs, dest_names, cap_mine=None):
    """Independent per-period mass and metal balance against the result's period table."""
    period, dest = np.asarray(res.period), np.asarray(res.destination)
    table = res.period_table()
    mined = period >= 0
    assert np.all((dest >= 0) == mined)
    for t in range(res.num_periods):
        sel = period == t
        m_t = tonnes[sel].sum()
        assert table["mined_tonnes"][t] == pytest.approx(m_t, rel=1e-9, abs=1e-9)
        by_dest = [tonnes[sel & (dest == d)].sum() for d in range(len(dest_names))]
        assert sum(by_dest) == pytest.approx(m_t, rel=1e-9, abs=1e-9)
        for d, name in enumerate(dest_names):
            assert table[f"{name}_tonnes"][t] == pytest.approx(by_dest[d], rel=1e-9, abs=1e-9)
        if cap_mine is not None:
            assert m_t <= cap_mine * (1 + 1e-9)
        for attr, g in attrs.items():
            q_t = (tonnes * g)[sel].sum()
            assert table[f"mined_{attr}_metal"][t] == pytest.approx(q_t, rel=1e-9, abs=1e-9)
            q_d = [(tonnes * g)[sel & (dest == d)].sum() for d in range(len(dest_names))]
            assert sum(q_d) == pytest.approx(q_t, rel=1e-9, abs=1e-9)
            for d, name in enumerate(dest_names):
                assert table[f"{name}_{attr}_metal"][t] == pytest.approx(q_d[d], rel=1e-9, abs=1e-9)
    reserve = tonnes[mined].sum()
    assert np.sum(table["mined_tonnes"]) == pytest.approx(reserve, rel=1e-9, abs=1e-9)
    for attr, g in attrs.items():
        assert np.sum(table[f"mined_{attr}_metal"]) == pytest.approx(
            (tonnes * g)[mined].sum(), rel=1e-9, abs=1e-9
        )
    assert res.verify_balance() <= 1e-9


def test_tarjan_cycle_rejection():
    coords = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])
    arcs = np.array([[1, 3], [3, 4], [4, 1], [0, 2], [5, 0]])
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[1e9, 1e9])]
    with pytest.raises(ms.InvalidInput, match=r"\[1, 3, 4\]"):
        ms.schedule_openpit_dbs(
            arcs,
            horizon,
            _mill_waste(),
            caps,
            coords=coords,
            tonnes=np.full(6, 100.0),
            attributes={"cu": np.full(6, 1.0)},
        )


def test_dbs_matches_exact_mip_on_toy_section():
    nx, nz, num_periods = 6, 4, 4
    cap_mine, cap_mill = 6000.0, 2500.0
    # 7.2 m cubes of 2.7 t/m3 weigh about 1008 t.
    model, arcs, tonnes, grade = _section(nx, nz, seed=20261119, size=7.2)
    assert {(i, i + nx) for i in range(nx * (nz - 1))} <= set(map(tuple, arcs.tolist()))
    horizon = ms.Horizon([1.0] * num_periods, discount_rate=0.10)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[cap_mine] * num_periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[cap_mill] * num_periods),
    ]
    value, to_mill = _values(tonnes, grade)
    mill_t = np.where(to_mill, tonnes, 0.0)
    df = 1.1 ** -np.arange(1.0, num_periods + 1)
    assert 0 < to_mill.sum() < nx * nz
    best, num_closed = _brute_force_optimum(nx, nz, arcs, tonnes, mill_t, value, df, cap_mine, cap_mill)
    assert num_closed > nx * nz

    results = {}
    for name, threshold in (("exact", 2000), ("heuristic", 0)):
        res = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            _mill_waste(),
            caps,
            block_model=model,
            exact_threshold_block_periods=threshold,
            seed=20261119,
        )
        np.testing.assert_allclose(res.value, value, rtol=1e-12, atol=1e-9)
        period = np.asarray(res.period)
        _check_precedence(period, arcs)
        _check_capacities(period, tonnes, mill_t, num_periods, cap_mine, cap_mill)
        assert res.npv == pytest.approx(_independent_npv(period, value, df), rel=1e-12, abs=1e-9)
        assert res.npv <= res.lp_upper_bound + 1e-7
        assert res.npv <= best + 1e-7 * max(1.0, abs(best))
        _balance(res, tonnes, {"cu": grade}, ["mill", "waste"], cap_mine)
        results[name] = res

    exact, heuristic = results["exact"], results["heuristic"]
    assert exact.method == "exact"
    assert exact.npv == pytest.approx(best, rel=1e-7, abs=1e-7)
    assert heuristic.method == "heuristic"
    assert heuristic.npv <= exact.npv + 1e-7 * max(1.0, abs(best))
    assert exact.npv <= exact.lp_upper_bound + 1e-7


def _quantized_levels(tbar, tonnes, num_periods):
    keep = tbar <= num_periods + 0.5
    keys = np.floor(tbar[keep] * 100.0 + 0.5).astype(np.int64)
    levels, inverse = np.unique(keys, return_inverse=True)
    masses = np.bincount(inverse, weights=tonnes[keep], minlength=len(levels))
    return levels / 100.0, masses, float(tonnes[keep].sum())


def _brute_force_clustering(values, masses, k, lower, upper):
    """Least tonnage-weighted within-group variance over every choice of k - 1 cut positions."""
    n = len(values)
    cm = np.concatenate([[0.0], np.cumsum(masses)])
    best = np.inf
    for cuts in itertools.combinations(range(1, n), k - 1):
        bounds = (0, *cuts, n)
        cost = 0.0
        for a, b in itertools.pairwise(bounds):
            mass = cm[b] - cm[a]
            if mass < lower * (1 - 1e-12) or mass > upper * (1 + 1e-12):
                break
            mu = np.dot(values[a:b], masses[a:b]) / mass
            cost += float(np.dot(masses[a:b], (values[a:b] - mu) ** 2))
        else:
            best = min(best, cost)
    return best


def test_clustering_dp_matches_cut_enumeration():
    rng = np.random.default_rng(1040)
    feasible = 0
    for trial in range(40):
        n = int(rng.integers(3, 13))
        values = np.sort(rng.choice(np.arange(100, 600), size=n, replace=False)) / 100.0
        masses = rng.uniform(1.0, 10.0, n)
        k = int(rng.integers(1, min(n, 5) + 1))
        mean = masses.sum() / k
        lo, hi = rng.uniform(0.2, 0.9) * mean, rng.uniform(1.1, 2.5) * mean
        want = _brute_force_clustering(values, masses, k, lo, hi)
        if np.isfinite(want):
            ends, cost = ms._minescheduling._cluster_1d(values.tolist(), masses.tolist(), k, lo, hi)
            assert len(ends) == k and ends[-1] == n
            assert cost == pytest.approx(want, rel=1e-9, abs=1e-9), trial
            feasible += 1
        else:
            with pytest.raises(ms.InvalidInput, match="phase_tonnes_bounds"):
                ms._minescheduling._cluster_1d(values.tolist(), masses.tolist(), k, lo, hi)
    assert feasible >= 20


def test_tbar_monotonicity_and_phase_closure():
    nx, nz, num_periods = 14, 5, 5
    model, arcs, tonnes, grade = _section(nx, nz, seed=1040)
    rng = np.random.default_rng(1040)
    model["columns"]["density"] = 2.4 + 0.6 * rng.random(model["columns"]["density"].shape)
    tonnes = model["columns"]["density"].ravel() * 1000.0
    horizon = ms.Horizon([1.0] * num_periods, discount_rate=0.10)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * num_periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[18000.0] * num_periods),
    ]
    res = ms.schedule_openpit_dbs(
        arcs, horizon, _mill_waste(), caps, block_model=model, exact_threshold_block_periods=0, seed=1040
    )
    y = np.asarray(res.lp_fractions)
    assert y.shape == (nx * nz, num_periods)
    assert np.all(np.diff(y, axis=1) >= -1e-12)
    tbar = np.asarray(res.expected_extraction_time)
    np.testing.assert_allclose(tbar, 1.0 + np.sum(1.0 - y, axis=1), rtol=0, atol=1e-12)
    assert np.all(tbar[arcs[:, 0]] >= tbar[arcs[:, 1]] - 1e-12)
    assert res.npv <= res.lp_upper_bound + 1e-7

    width = 20.0  # two block widths
    design = ms.generate_schedule_phases(
        res, arcs, block_model=model, min_mining_width_m=width, min_pushback_width_m=width
    )
    values, masses, total = _quantized_levels(tbar, tonnes, num_periods)
    assert len(values) >= 4
    # The default phase count is the largest k <= min(T, levels) the tonnage bounds allow.
    costs = {
        k: _brute_force_clustering(values, masses, k, 0.5 * total / k, 2.0 * total / k)
        for k in range(1, min(num_periods, len(values)) + 1)
    }
    k = max(kk for kk, c in costs.items() if np.isfinite(c))
    assert design.num_phases == k
    want = costs[k]
    assert design.clustering_cost == pytest.approx(want, rel=1e-9, abs=1e-9)
    assert np.all(np.diff(design.thresholds) > 0)

    phase = np.asarray(design.phase_id)
    for kk in range(k):
        inside = (phase >= 0) & (phase <= kk)
        assert np.all(~inside[arcs[:, 0]] | inside[arcs[:, 1]]), f"phase {kk} is not precedence-closed"
    assert np.all(phase[tbar > num_periods + 0.5] == -1)
    assert float(np.sum(design.phase_tonnes)) + design.width_loss_tonnes == pytest.approx(total, rel=1e-12)
    for kk in range(k):
        assert design.phase_tonnes[kk] == pytest.approx(tonnes[phase == kk].sum(), rel=1e-12, abs=1e-9)
    assert design.v_lp == res.lp_upper_bound and design.v_dbs == res.npv

    big = [ms.CapacityLimit("mining", "total_tonnes", upper=[1e6] * num_periods)]
    panels = ms.schedule_phase_benches(
        phase, arcs, horizon, _mill_waste(), big, block_model=model, bench_lag=1
    )
    pp = np.asarray(panels.period)
    assert np.all(pp[phase == -1] == -1)
    _check_precedence(pp, arcs)
    assert panels.npv <= panels.lp_upper_bound + 1e-7
    _balance(panels, tonnes, {"cu": grade}, ["mill", "waste"], 1e6)


@pytest.mark.parametrize("case", range(30))
def test_m1_mass_and_metal_balance(case):
    rng = np.random.default_rng(7000 + case)
    nx, nz, num_periods = int(rng.integers(3, 7)), int(rng.integers(2, 5)), int(rng.integers(2, 5))
    model = ms.datasets.synthetic_section(nx, nz, seed=int(rng.integers(1 << 31)))
    rho = 2.0 + rng.random(model["columns"]["density"].shape)
    rho.flat[rng.integers(0, nx)] = np.nan  # one air block
    model["columns"]["density"] = rho
    tonnes = np.nan_to_num(rho.ravel()) * 1000.0
    cu = model["columns"]["cu"].ravel()
    au = rng.lognormal(0.0, 0.5, nx * nz)
    dests = [
        *_mill_waste()[:1],
        ms.DestinationRule(
            "leach",
            "leach",
            metal_attribute="cu",
            recovery=0.6,
            net_price=PRICE,
            processing_cost_per_t=4.0,
            mining_cost_per_t=MINE,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=MINE),
    ]
    cap_mine = float(tonnes.sum() / num_periods * rng.uniform(0.3, 1.0))
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[cap_mine] * num_periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[cap_mine * 0.4] * num_periods),
    ]
    res = ms.schedule_openpit_dbs(
        ms.datasets.cone_arcs(model["count"]),
        ms.Horizon([1.0] * num_periods, discount_rate=0.08),
        dests,
        caps,
        block_model=model,
        attributes={"au": au},
        exact_threshold_block_periods=2000 if case % 2 == 0 else 0,
        seed=case,
    )
    assert np.all(np.asarray(res.tonnes) == tonnes)
    _check_precedence(np.asarray(res.period), ms.datasets.cone_arcs(model["count"]))
    _balance(res, tonnes, {"cu": cu, "au": au}, ["mill", "leach", "waste"], cap_mine)
    assert res.npv <= res.lp_upper_bound + 1e-7 * max(1.0, abs(res.lp_upper_bound))


def _phase_section():
    nx, nz, num_periods = 14, 5, 5
    model, arcs, _, grade = _section(nx, nz, seed=1040)
    rng = np.random.default_rng(1040)
    model["columns"]["density"] = 2.4 + 0.6 * rng.random(model["columns"]["density"].shape)
    tonnes = model["columns"]["density"].ravel() * 1000.0
    horizon = ms.Horizon([1.0] * num_periods, discount_rate=0.10)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * num_periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[18000.0] * num_periods),
    ]
    res = ms.schedule_openpit_dbs(
        arcs, horizon, _mill_waste(), caps, block_model=model, exact_threshold_block_periods=0, seed=1040
    )
    return model, arcs, tonnes, grade, horizon, caps, res


def _undesigned_phases(tbar, num_periods, thresholds):
    """Clustered phase of every block before the width rule, rebuilt from the thresholds."""
    keep = tbar <= num_periods + 0.5
    values = np.floor(tbar * 100.0 + 0.5) / 100.0
    return np.where(keep, np.searchsorted(np.asarray(thresholds), values, side="left"), -1).astype(np.int32)


def test_v_sd_undesigned_is_the_pre_width_phase_bench_npv():
    model, arcs, tonnes, _, horizon, caps, res = _phase_section()
    num_periods = horizon.num_periods
    tbar = np.asarray(res.expected_extraction_time)
    design = ms.generate_schedule_phases(
        res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0, bench_lag=1
    )
    k = design.num_phases
    values, masses, total = _quantized_levels(tbar, tonnes, num_periods)
    tol = 1e-7 * max(1.0, abs(design.v_lp))

    def thresholds(kk):
        ends, _ = ms._minescheduling._cluster_1d(
            values.tolist(), masses.tolist(), kk, 0.5 * total / kk, 2.0 * total / kk
        )
        return values[np.asarray(ends) - 1]

    def rebuilt_npv(kk):
        phase = _undesigned_phases(tbar, num_periods, thresholds(kk))
        for p in range(kk):
            inside = (phase >= 0) & (phase <= p)
            assert np.all(~inside[arcs[:, 0]] | inside[arcs[:, 1]])
        panels = ms.schedule_phase_benches(
            phase, arcs, horizon, _mill_waste(), caps, block_model=model, bench_lag=1, seed=res.seed
        )
        _check_precedence(np.asarray(panels.period), arcs)
        mill_t = np.where(np.asarray(panels.destination) == 0, tonnes, 0.0)
        _check_capacities(np.asarray(panels.period), tonnes, mill_t, num_periods, 30000.0, 18000.0)
        return panels.npv

    np.testing.assert_array_equal(design.thresholds, thresholds(k))
    assert design.v_sd_undesigned == pytest.approx(rebuilt_npv(k), rel=1e-12, abs=1e-9)
    assert design.v_sd_undesigned <= design.v_lp + tol
    below, above = design.v_sd_undesigned_k_pm1
    assert k >= 2 and np.isfinite(below)
    assert below == pytest.approx(rebuilt_npv(k - 1), rel=1e-12, abs=1e-9)
    assert below <= design.v_lp + tol
    try:
        want = rebuilt_npv(k + 1)
    except ms.InvalidInput:
        assert np.isnan(above)
    else:
        assert above == pytest.approx(want, rel=1e-12, abs=1e-9)
        assert above <= design.v_lp + tol


def _two_pods():
    """A 13 x 3 section with one ore pod at each end of the bottom bench under waste."""
    nx, nz = 13, 3
    cu = np.zeros((nz, 1, nx))
    cu[0, 0, 1] = 3.0
    cu[0, 0, 11] = 2.5
    model = ms.datasets.synthetic_section(nx, nz, seed=0)
    model["columns"]["cu"] = cu
    return model, ms.datasets.cone_arcs(model["count"]), np.full(nx * nz, 2.7 * 1000.0)


def _components(members, arcs):
    """Connected components of the blocks in members, arcs taken as undirected edges."""
    adj = {int(b): set() for b in np.flatnonzero(members)}
    for i, j in arcs:
        if members[i] and members[j]:
            adj[int(i)].add(int(j))
            adj[int(j)].add(int(i))
    seen, out = set(), []
    for start in sorted(adj):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            b = stack.pop()
            comp.append(b)
            for c in adj[b] - seen:
                seen.add(c)
                stack.append(c)
        out.append(sorted(comp))
    return out


def test_split_components_on_two_pods():
    model, arcs, tonnes = _two_pods()
    horizon = ms.Horizon([1.0] * 2, discount_rate=0.10)
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[1e6] * 2)]
    res = ms.schedule_openpit_dbs(arcs, horizon, _mill_waste(), caps, block_model=model, seed=3)
    kw = {"block_model": model, "min_mining_width_m": 10.0, "min_pushback_width_m": 10.0, "num_phases": 1}
    whole = ms.generate_schedule_phases(res, arcs, **kw)
    split = ms.generate_schedule_phases(res, arcs, split_components=True, **kw)

    phase = np.asarray(whole.phase_id)
    comps = _components(phase == 0, arcs)
    assert len(comps) == 2
    assert whole.num_phases == 1 and list(whole.parent_phase) == [0]
    assert len(whole.component_tonnes) == 1 and len(whole.component_tonnes[0]) == 2
    assert sorted(whole.component_tonnes[0]) == pytest.approx(sorted(tonnes[c].sum() for c in comps))
    assert float(np.sum(whole.component_tonnes[0])) == pytest.approx(whole.phase_tonnes[0], rel=1e-12)

    sub = np.asarray(split.phase_id)
    assert split.num_phases == 2 and list(split.parent_phase) == [0, 0]
    np.testing.assert_array_equal(sub >= 0, phase >= 0)
    assert sorted(sorted(np.flatnonzero(sub == s).tolist()) for s in range(2)) == comps
    # Each sub-phase is one pod's cone; the richer west pod is mined no later, so it leads.
    tbar = np.asarray(res.expected_extraction_time)
    means = [np.average(tbar[sub == s], weights=tonnes[sub == s]) for s in range(2)]
    assert means[0] <= means[1]
    for s in range(2):
        inside = (sub >= 0) & (sub <= s)
        assert np.all(~inside[arcs[:, 0]] | inside[arcs[:, 1]]), f"sub-phase {s} is not precedence-closed"
        assert split.phase_tonnes[s] == pytest.approx(tonnes[sub == s].sum(), rel=1e-12)
    np.testing.assert_array_equal(split.component_tonnes[0], whole.component_tonnes[0])

    # One phase fewer than one is out of range, so that NPV is NaN; JSON keeps it.
    assert np.isnan(split.v_sd_undesigned_k_pm1[0])
    assert split.v_sd_undesigned <= split.v_lp + 1e-7 * max(1.0, abs(split.v_lp))
    assert ms.PhaseDesignResult.from_json(split.to_json()) == split
    with pytest.raises(ms.InvalidInput, match="split_components"):
        ms.generate_schedule_phases(res, arcs, split_components=1, **kw)

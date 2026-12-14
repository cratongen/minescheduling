"""M2 acceptance: primary/secondary colouring and odd cycles, finish-to-start completion
against the proportional relaxation, a hand-checked critical-path schedule of a two-level
mine, per-period capacity and balance checks recomputed in NumPy, and optimality against an
independent brute force over every start-period combination."""

from __future__ import annotations

import doctest
import math
import pickle
import re

import minescheduling as ms
import minescheduling._underground as ug
import numpy as np
import pytest

TOL = 1e-9


def _toposort_ok(n, arcs):
    """Kahn's algorithm, written here: True when the [succ, pred] arcs have no cycle."""
    indeg = np.zeros(n, dtype=int)
    succ = [[] for _ in range(n)]
    for s, p in arcs:
        indeg[s] += 1
        succ[p].append(s)
    queue = [a for a in range(n) if indeg[a] == 0]
    seen = 0
    while queue:
        a = queue.pop()
        seen += 1
        for s in succ[a]:
            indeg[s] -= 1
            if indeg[s] == 0:
                queue.append(s)
    return seen == n


def _rates(**per_period):
    return [ms.RateEntry(f"kind == '{k}'", rate_per_period=v) for k, v in per_period.items()]


# ---------------------------------------------------------------------------------------------
# 1. Colouring and odd cycles


def _grid(levels, per_level):
    faces, vertical = [], []
    for lv in range(levels):
        for k in range(per_level - 1):
            faces.append((lv * per_level + k, lv * per_level + k + 1))
        if lv:
            for k in range(per_level):
                vertical.append(((lv - 1) * per_level + k, lv * per_level + k))
    return np.array(faces), np.array(vertical)


def test_primary_secondary_colouring_and_odd_cycle():
    levels, per_level = 4, 7
    m = levels * per_level
    faces, vertical = _grid(levels, per_level)
    flags = ms.colour_primary_secondary_stopes(m, faces)
    assert flags.dtype == bool and flags.shape == (m,)
    assert np.all(flags[faces[:, 0]] != flags[faces[:, 1]]), "touching stopes share a colour"
    for lv in range(levels):
        assert flags[lv * per_level], "each level starts primary at its least stope"
    order = -np.arange(m, dtype=float)
    flipped = ms.colour_primary_secondary_stopes(m, faces, strike_order=order)
    assert np.all(flipped[faces[:, 0]] != flipped[faces[:, 1]])
    assert flipped[per_level - 1] and not flipped[per_level - 2]

    stope_level = np.repeat(np.arange(levels) * 100, per_level)
    horizon = ms.Horizon([0.25] * 3, discount_rate=0.1)
    for mode in ("overhand", "underhand"):
        res = ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1e9)],
            ms.UndergroundCapacity(),
            stope_level=stope_level,
            stope_tonnes=np.full(m, 1000.0),
            stope_net_value=np.full(m, 10.0),
            stope_cure_lag_periods=np.ones(m, dtype=int),
            shared_stope_faces=faces,
            vertical_stope_arcs=vertical,
            level_progression=mode,
        )
        assert np.array_equal(res.stope_is_primary, flags)
        arcs = res.precedence_arcs
        assert _toposort_ok(res.num_activities, arcs), f"P5 and P6 arcs cycle in {mode} mode"
        rules = np.array(res.arc_rule)
        p6 = arcs[rules == "P6"]
        upper_first = mode == "underhand"
        for s, p in p6:
            # No development: production rows are 0..m and backfill rows m..2m.
            assert (stope_level[s] < stope_level[p - m]) == upper_first
        assert np.count_nonzero(rules == "P5") == len(faces)
        res.verify()

    tri = np.array([[0, 1], [1, 2], [2, 0]])
    with pytest.raises(ms.InvalidInput) as err:
        ms.colour_primary_secondary_stopes(3, tri)
    named = sorted(int(x) for x in re.search(r"stopes \[([^\]]*)\]", str(err.value)).group(1).split(","))
    assert named == [0, 1, 2]
    with pytest.raises(ms.InvalidInput, match="odd cycle"):
        ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1e9)],
            ms.UndergroundCapacity(),
            stope_level=[0, 0, 0],
            stope_tonnes=[1.0, 1.0, 1.0],
            stope_net_value=[1.0, 1.0, 1.0],
            shared_stope_faces=tri,
        )
    with pytest.raises(ms.InvalidInput, match="both primary"):
        ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1e9)],
            ms.UndergroundCapacity(),
            stope_level=[0, 0],
            stope_tonnes=[1.0, 1.0],
            stope_net_value=[1.0, 1.0],
            shared_stope_faces=[[0, 1]],
            primary_flags=[True, True],
        )


# ---------------------------------------------------------------------------------------------
# 2. Finish-to-start completion against the proportional relaxation


def test_proportional_relaxation_needs_fs_repair():
    horizon = ms.Horizon([0.25] * 6, discount_rate=0.1)
    rates = _rates(drive=50.0, stope=1e9, backfill=1e9)
    drive_m, stope_t, value = 100.0, 5000.0, 1e6
    res = ms.schedule_underground_activities(
        horizon,
        rates,
        ms.UndergroundCapacity(),
        dev_kind=[2],
        dev_level=[0],
        dev_length_m=[drive_m],
        dev_cost_per_m=[100.0],
        stope_level=[0],
        stope_tonnes=[stope_t],
        stope_net_value=[value],
        dev_to_stope_arcs=[[0, 0]],
        seed=20261119,
    )
    # Proportional precedence W_stope[t] <= W_drive[t] lets the stope run in period 0 as far
    # as the drive does: the drive advances 50 m of 100 m, so W_drive[0] = 0.5 and, with an
    # unlimited stope rate and a positive value, the proportional optimum sets W_stope[0] = 0.5.
    proportional_stope_period0 = min(1.0, 50.0 / drive_m)
    assert proportional_stope_period0 == 0.5
    w = res.progress_fractions
    np.testing.assert_allclose(w[0, :2], [0.5, 0.5], rtol=0, atol=TOL)
    assert res.finish_period[0] == 1, "c[drive, 1] = 1: the drive completes in period 1"
    assert np.all(w[1, :2] == 0.0)
    assert res.start_period[1] == 2, "the stope waits for the complete drive"
    assert res.early_start[1] == 2.0
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    df = horizon.discount_factors
    expected = -drive_m * 100.0 * (0.5 * df[0] + 0.5 * df[1]) + value * df[2]
    assert res.npv == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------------------------
# 3. Two-level mine, hand-checked


def _two_level_mine():
    """4 decline segments, 2 level accesses, 4 ore drives, 6 stopes on two levels.

    Activities: D0..D3 = 0..3, upper access 4, lower access 5, upper drives 6 and 7, lower
    drives 8 and 9, stope production 10 + m, backfill 16 + m. Stopes 0, 1, 2 are on the lower
    level (-200), 3, 4, 5 above them (-100); faces (0, 1), (1, 2), (3, 4), (4, 5) make 0, 2,
    3, 5 primary and 1, 4 secondary.
    """
    dev_kind = [0, 0, 0, 0, 1, 1, 2, 2, 2, 2]
    dev_level = [0, -100, -150, -200, -100, -200, -100, -100, -200, -200]
    dev_length = [100.0, 100.0, 100.0, 100.0, 50.0, 50.0, 150.0, 150.0, 150.0, 150.0]
    dev_cost = [5000.0] * 4 + [5000.0, 5000.0] + [4000.0] * 4
    dev_arcs = [[1, 0], [2, 1], [3, 2], [4, 1], [5, 3], [6, 4], [7, 6], [8, 5], [9, 8]]
    access = [[0, 5], [0, 8], [1, 8], [2, 8], [2, 9], [3, 4], [3, 6], [4, 6], [5, 6], [5, 7]]
    stope_level = [-200, -200, -200, -100, -100, -100]
    tonnes = [20000.0, 20000.0, 40000.0, 20000.0, 20000.0, 20000.0]
    au = [3.1, 2.4, 4.0, 2.2, 1.9, 3.5]
    return {
        "dev_segment_id": np.arange(100, 110),
        "dev_kind": dev_kind,
        "dev_level": dev_level,
        "dev_length_m": dev_length,
        "dev_cost_per_m": dev_cost,
        "dev_precedence_arcs": dev_arcs,
        "stope_id": np.arange(6),
        "stope_level": stope_level,
        "stope_tonnes": tonnes,
        "stope_attributes": {"au_gpt": np.array(au)},
        "stope_net_value": [2.0e6, 2.0e6, 4.0e6, 2.0e6, 2.0e6, 2.0e6],
        "stope_backfill_m3": [8000.0] * 6,
        "stope_backfill_cost": [1.0e5] * 6,
        "stope_cure_lag_periods": [2] * 6,
        "dev_to_stope_arcs": access,
        "shared_stope_faces": [[0, 1], [1, 2], [3, 4], [4, 5]],
        "vertical_stope_arcs": [[3, 0], [4, 1], [5, 2]],
    }


MINE_RATES = _rates(decline=100.0, access=100.0, drive=100.0, stope=25000.0, backfill=10000.0)


def _expected_arcs(mine, primary, mode="overhand"):
    """The P1 to P6 arcs rebuilt here from the inputs, as a set of (succ, pred, lag)."""
    d = len(mine["dev_kind"])
    m = len(mine["stope_level"])
    lag = np.asarray(mine["stope_cure_lag_periods"])
    lvl = np.asarray(mine["stope_level"])
    out = {(s, p, 0) for s, p in mine["dev_precedence_arcs"]}
    out |= {(d + s, g, 0) for s, g in mine["dev_to_stope_arcs"]}
    out |= {(d + m + k, d + k, 0) for k in range(m)}
    for a, b in mine["shared_stope_faces"]:
        p, s = (a, b) if primary[a] else (b, a)
        out.add((d + s, d + m + p, int(lag[p])))
    for a, b in mine["vertical_stope_arcs"]:
        lower, upper = (a, b) if lvl[a] < lvl[b] else (b, a)
        first, second = (lower, upper) if mode == "overhand" else (upper, lower)
        out.add((d + second, d + m + first, int(lag[first])))
    return out


def _check_fs(res, arcs):
    for s, p, lag in arcs:
        if res.start_period[s] >= 0:
            assert res.finish_period[p] >= 0, f"activity {s} runs without predecessor {p}"
            assert res.start_period[s] >= res.finish_period[p] + 1 + lag, f"arc ({s}, {p}, lag {lag}) broken"


def test_ug_precedence_and_cure_lags_hand_checked():
    mine = _two_level_mine()
    horizon = ms.Horizon([1.0 / 12.0] * 20, discount_rate=0.10)
    caps = ms.UndergroundCapacity(
        development_metres=[350.0] * 20,
        hoisting_tonnes=[60000.0] * 20,
        backfill_m3=[35000.0] * 20,
        max_active_stopes_per_level=2,
    )
    res = ms.schedule_underground_activities(horizon, MINE_RATES, caps, seed=42, **mine)
    assert res.stope_is_primary.tolist() == [True, False, True, True, False, True]
    got = {(int(s), int(p), int(lag)) for (s, p), lag in zip(res.precedence_arcs, res.arc_lag_periods)}
    assert got == _expected_arcs(mine, res.stope_is_primary)
    _check_fs(res, got)

    # Hand-computed critical path. Value-earning activities and those that unlock them
    # start at their early start; costly activities with slack (the upper access and drives
    # and the backfills that gate nothing) move to their latest finish.
    #   D0..D3: 0, 1, 2, 3.  Lower access 4.  Lower drives [5, 6] and [7, 8] (150 m at 100 m).
    #   Stope 0 at 7, fill 8.  Stope 2 [9, 10] (40 kt at 25 kt), fill 11.
    #   Stope 1 waits for fill 2 + 1 + lag 2 = 14, fill 15.
    #   Stope 3 waits for fill 0 + 3 = 11; stope 5 for fill 2 + 3 = 14, fill 15.
    #   Stope 4 waits for fill 1 + 3 = 18 (also fills 3 and 5 + 3 = 18), fill 19.
    #   Upper drive 6 must finish by 10 -> [9, 10]; drive 7 by 13 -> [12, 13]; access 4 by 8.
    #   Fill 3 only gates stope 4 -> finishes at 18 - 3 = 15.
    start = [0, 1, 2, 3, 8, 4, 9, 12, 5, 7, 7, 14, 9, 11, 18, 14, 8, 15, 11, 15, 19, 15]
    finish = [0, 1, 2, 3, 8, 4, 10, 13, 6, 8, 7, 14, 10, 11, 18, 14, 8, 15, 11, 15, 19, 15]
    assert res.start_period.tolist() == start
    assert res.finish_period.tolist() == finish
    es = [0, 1, 2, 3, 2, 4, 3, 5, 5, 7, 7, 14, 9, 11, 18, 14, 8, 15, 11, 12, 19, 15]
    assert res.early_start.tolist() == es
    assert np.all(res.total_float >= 0)
    # Critical chain: D0..D3, lower access, lower drives, stope 2, fill 2, stope 1, fill 1,
    # stope 4, fill 4. Stope 0 and fill 0 can slip 3 periods: stope 1 waits for fill 2 anyway
    # and stope 3 only gates stope 4 through fill 3 (latest finish 15).
    np.testing.assert_array_equal(res.total_float[[0, 1, 2, 3, 5, 8, 9, 11, 12, 14, 17, 18, 20]], 0.0)
    np.testing.assert_array_equal(res.total_float[[10, 16]], 3.0)
    w = res.progress_fractions
    # A 150 m drive at 100 m per period advances 2/3 in a full period. Drives cost money, so
    # inside their fixed periods the short period comes first and the full one last.
    np.testing.assert_allclose(w[8, 5:7], [1.0 / 3.0, 2.0 / 3.0], rtol=0, atol=TOL)
    np.testing.assert_allclose(w[6, 9:11], [1.0 / 3.0, 2.0 / 3.0], rtol=0, atol=TOL)
    np.testing.assert_allclose(
        w[12, 9:11], [1.0 / 1.6, 1.0 - 1.0 / 1.6], rtol=0, atol=TOL
    )  # 40 kt stope, front
    for lv in (-200, -100):
        prod = np.flatnonzero((res.activity_kind == 3) & (res.level == lv))
        assert np.all((w[prod] > 0).sum(axis=0) <= 2)
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    assert res.method == "exact"
    res.verify()


# ---------------------------------------------------------------------------------------------
# 4. Balance under binding capacities, checked here


def test_m2_mass_and_metal_balance():
    mine = _two_level_mine()
    t = 24
    horizon = ms.Horizon([1.0 / 12.0] * t, discount_rate=0.10)
    dev_cap, hoist_cap, fill_cap = 120.0, 22000.0, 9000.0
    caps = ms.UndergroundCapacity(
        development_metres=[dev_cap] * t,
        hoisting_tonnes=[hoist_cap] * t,
        backfill_m3=[fill_cap] * t,
        max_active_stopes_per_level=1,
    )
    # A small node limit keeps the test fast; the balance holds for any returned schedule.
    res = ms.schedule_underground_activities(horizon, MINE_RATES, caps, seed=7, node_limit=30, **mine)
    assert res.method in ("exact", "exact_node_limit")
    w = res.progress_fractions
    q = res.quantity
    kind = res.activity_kind
    dev = kind <= 2
    prod = kind == 3
    fill = kind == 4
    dev_t = (q[dev, None] * w[dev]).sum(axis=0)
    hoist_t = (q[prod, None] * w[prod]).sum(axis=0)
    fill_t = (q[fill, None] * w[fill]).sum(axis=0)
    assert np.all(dev_t <= dev_cap + TOL * dev_cap)
    assert np.all(hoist_t <= hoist_cap + TOL * hoist_cap)
    assert np.all(fill_t <= fill_cap + TOL * fill_cap)
    assert dev_t.max() > dev_cap * 0.99, "the development limit should bind"
    for lv in (-200, -100):
        assert np.all((w[prod & (res.level == lv)] > 0).sum(axis=0) <= 1)
    assert np.all(w <= res.rate_fractions + TOL)

    table = res.period_table()
    np.testing.assert_allclose(table["development_metres"], dev_t, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(table["hoisting_tonnes"], hoist_t, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(table["backfill_m3"], fill_t, rtol=1e-12, atol=1e-9)

    scheduled = res.finish_period >= 0
    done = w.sum(axis=1)
    np.testing.assert_allclose(done[scheduled], 1.0, rtol=0, atol=TOL)
    assert np.all(done[~scheduled] == 0.0)
    au = np.asarray(mine["stope_attributes"]["au_gpt"])
    tonnes = np.asarray(mine["stope_tonnes"])
    mined = scheduled[prod]
    assert mined.any()
    d = res.num_dev
    m = res.num_stopes
    assert np.array_equal(scheduled[d + m :], mined), "every mined stope is filled, no other"
    metal_t = (tonnes[:, None] * au[:, None] * w[prod]).sum(axis=0)
    np.testing.assert_allclose(table["au_gpt_metal"], metal_t, rtol=1e-12, atol=1e-9)
    rel = lambda a, b: abs(a - b) / max(abs(b), 1.0)
    assert rel(hoist_t.sum(), tonnes[mined].sum()) <= TOL
    assert rel(metal_t.sum(), (tonnes * au)[mined].sum()) <= TOL
    assert rel(fill_t.sum(), np.asarray(mine["stope_backfill_m3"])[mined].sum()) <= TOL
    assert rel(dev_t.sum(), q[dev & scheduled].sum()) <= TOL
    _check_fs(res, _expected_arcs(mine, res.stope_is_primary))
    df = horizon.discount_factors
    npv = float((res.net_value[:, None] * w * df[None, :]).sum())
    assert rel(npv, res.npv) <= 1e-9
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    assert res.verify() <= TOL


# ---------------------------------------------------------------------------------------------
# 5. Optimality against an independent brute force


def _small_case(seed):
    rng = np.random.default_rng(seed)
    drive = float(rng.uniform(60.0, 150.0))
    tonnes = rng.uniform(8000.0, 30000.0, size=2)
    value = rng.uniform(-2.0e5, 1.5e6, size=2)
    return {
        "dev_kind": [0, 2],
        "dev_level": [0, 0],
        "dev_length_m": [100.0, drive],
        "dev_cost_per_m": [float(rng.uniform(500.0, 3000.0))] * 2,
        "dev_precedence_arcs": [[1, 0]],
        "stope_level": [0, 0],
        "stope_tonnes": tonnes,
        "stope_net_value": value,
        "stope_backfill_m3": [5000.0, 5000.0],
        "stope_backfill_cost": [float(rng.uniform(1e4, 2e5))] * 2,
        "stope_cure_lag_periods": [1, 1],
        "dev_to_stope_arcs": [[0, 1], [1, 1]],
        "shared_stope_faces": [[0, 1]],
    }


SMALL_RATES = _rates(decline=100.0, drive=80.0, stope=20000.0, backfill=10000.0)
SMALL_RATE = {0: 100.0, 1: 80.0, 2: 20000.0, 3: 20000.0, 4: 10000.0, 5: 10000.0}


def _brute_force(case, horizon, dev_cap=None):
    """Best NPV over every combination of start periods (or not scheduled), written here.

    Each scheduled activity runs at its full rate in consecutive periods, front-loaded when
    its value is >= 0 and back-loaded (partial period first) when it is negative. Without
    capacities this is exact: only start and finish periods couple activities, and within
    fixed periods front- (back-) loading is best for a positive (negative) value under
    decreasing discount factors. With a capacity it is a feasible lower bound.
    """
    t = horizon.num_periods
    df = horizon.discount_factors
    q = [100.0, case["dev_length_m"][1], *case["stope_tonnes"], 5000.0, 5000.0]
    cost = case["dev_cost_per_m"][0]
    v = [-100.0 * cost, -q[1] * cost, *case["stope_net_value"], *(-np.asarray(case["stope_backfill_cost"]))]
    lag = case["stope_cure_lag_periods"][0]
    # stope 0 is primary (least id): arcs (succ, pred, lag)
    preds = {0: [], 1: [(0, 0)], 2: [(1, 0)], 4: [(2, 0)], 3: [(1, 0), (4, lag)], 5: [(3, 0)]}
    order = [0, 1, 2, 4, 3, 5]
    profiles = {}
    for a in range(6):
        rho = min(1.0, SMALL_RATE[a] / q[a])
        dur = math.ceil(1.0 / rho - 1e-9)
        shape = [rho] * (dur - 1) + [1.0 - rho * (dur - 1)]
        if v[a] < 0:
            shape = shape[::-1]
        profiles[a] = [np.pad(shape, (s, t - s - dur)) for s in range(t - dur + 1)]
    best = -np.inf
    start = {}
    finish = {}

    def dfs(k, npv, dev_load):
        nonlocal best
        if k == len(order):
            if (2 in start) != (4 in start) or (3 in start) != (5 in start):
                return
            best = max(best, npv)
            return
        a = order[k]
        dfs(k + 1, npv, dev_load)  # not scheduled
        if any(p not in finish for p, _ in preds[a]):
            return
        earliest = max([finish[p] + 1 + lg for p, lg in preds[a]], default=0)
        for s, prof in enumerate(profiles[a]):
            if s < earliest:
                continue
            load = dev_load
            if a < 2 and dev_cap is not None:
                load = dev_load + q[a] * prof
                if np.any(load > dev_cap * (1 + 1e-12)):
                    continue
            start[a] = s
            finish[a] = int(np.flatnonzero(prof)[-1])
            dfs(k + 1, npv + v[a] * float(prof @ df), load)
            del start[a], finish[a]

    dfs(0, 0.0, np.zeros(t))
    return best


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_exact_against_brute_force(seed):
    case = _small_case(seed)
    horizon = ms.Horizon([0.25] * 6, discount_rate=0.12)
    res = ms.schedule_underground_activities(
        horizon, SMALL_RATES, ms.UndergroundCapacity(), seed=seed, **case
    )
    best = _brute_force(case, horizon)
    assert res.npv == pytest.approx(best, rel=1e-9, abs=1e-6)
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    res.verify()

    capped = ms.UndergroundCapacity(development_metres=[70.0] * 6)
    res = ms.schedule_underground_activities(horizon, SMALL_RATES, capped, seed=seed, **case)
    lower = _brute_force(case, horizon, dev_cap=70.0)
    assert res.npv >= lower - 1e-9 * max(1.0, abs(lower))
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    res.verify()


# ---------------------------------------------------------------------------------------------
# Interfaces: protocol tables, determinism, serialization, errors, docstrings


def test_protocol_tables_match_arrays():
    mine = _two_level_mine()
    horizon = ms.Horizon([1.0 / 12.0] * 20, discount_rate=0.10)
    caps = ms.UndergroundCapacity(development_metres=[200.0] * 20)
    base = ms.schedule_underground_activities(horizon, MINE_RATES, caps, **mine)

    names = np.array(["decline", "access", "drive"])[np.asarray(mine["dev_kind"])]
    dev_dict = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "segment_id": np.asarray(mine["dev_segment_id"], dtype=np.int64),
            "kind": names,
            "level": np.asarray(mine["dev_level"], dtype=np.int32),
            "length_m": np.asarray(mine["dev_length_m"]),
            "cost_per_m": np.asarray(mine["dev_cost_per_m"]),
        },
        "units": {"length_m": "m"},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }
    stope_dict = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "stope_id": np.arange(6, dtype=np.int32),
            "level": np.asarray(mine["stope_level"], dtype=np.int32),
            "diluted_tonnes": np.asarray(mine["stope_tonnes"]),
            "value": np.asarray(mine["stope_net_value"]),
            "backfill_volume_m3": np.asarray(mine["stope_backfill_m3"]),
            "backfill_cost": np.asarray(mine["stope_backfill_cost"]),
            "cure_lag_days": np.full(6, 2 * 365.25 / 12.0 - 1.0),
            "au_gpt": mine["stope_attributes"]["au_gpt"],
        },
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": None,
    }

    class Proto:
        def __init__(self, d):
            self._d = d

        def __minetypes__(self):
            return self._d

    via_tables = ms.schedule_underground_activities(
        horizon,
        MINE_RATES,
        caps,
        dev_table=Proto(dev_dict),
        stope_table=Proto(stope_dict),
        stope_attributes=Proto({**stope_dict, "columns": {"au_gpt": stope_dict["columns"]["au_gpt"]}}),
        dev_precedence_arcs=mine["dev_precedence_arcs"],
        dev_to_stope_arcs=mine["dev_to_stope_arcs"],
        shared_stope_faces=mine["shared_stope_faces"],
        vertical_stope_arcs=mine["vertical_stope_arcs"],
    )
    assert via_tables == base

    # The same segments as polylines, one straight feature per segment, lengths from geometry.
    lengths = np.asarray(mine["dev_length_m"])
    coords = np.zeros((2 * len(lengths), 3))
    coords[1::2, 0] = lengths
    poly = {
        "protocol": 1,
        "kind": "polylines",
        "coords": coords,
        "part_offsets": np.arange(0, 2 * len(lengths) + 1, 2, dtype=np.uint32),
        "feature_offsets": np.arange(len(lengths) + 1, dtype=np.uint32),
        "closed": np.zeros(len(lengths), dtype=bool),
        "vertex_columns": {},
        "vertex_units": {},
        "vertex_categories": {},
        "columns": {k: v for k, v in dev_dict["columns"].items() if k != "length_m"},
        "units": {},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }
    via_poly = ms.schedule_underground_activities(
        horizon,
        MINE_RATES,
        caps,
        dev_table=Proto(poly),
        stope_table=Proto(stope_dict),
        stope_attributes=mine["stope_attributes"],
        dev_precedence_arcs=mine["dev_precedence_arcs"],
        dev_to_stope_arcs=mine["dev_to_stope_arcs"],
        shared_stope_faces=mine["shared_stope_faces"],
        vertical_stope_arcs=mine["vertical_stope_arcs"],
    )
    assert via_poly == base

    out = base.__minetypes__()
    assert out["kind"] == "table" and out["protocol"] == 1
    assert list(out["columns"]) == list(base.column_names)


def test_sibling_table_type_is_accepted():
    mp = pytest.importorskip("mineplanning")
    if not hasattr(mp, "Table"):
        pytest.skip("mineplanning has no Table type")
    table = mp.Table({"level": np.array([0], dtype=np.int32), "tonnes": [1000.0], "net_value": [10.0]})
    res = ms.schedule_underground_activities(
        ms.Horizon([1.0] * 2, discount_rate=0.1),
        [ms.RateEntry("true", rate_per_period=1e9)],
        ms.UndergroundCapacity(),
        stope_table=table,
    )
    assert res.start_period.tolist() == [0, 1]


def test_deterministic_and_serializable():
    mine = _two_level_mine()
    horizon = ms.Horizon([1.0 / 12.0] * 24, discount_rate=0.10)
    caps = ms.UndergroundCapacity(development_metres=[150.0] * 24, max_active_stopes_per_level=1)
    a = ms.schedule_underground_activities(horizon, MINE_RATES, caps, seed=3, node_limit=20, **mine)
    b = ms.schedule_underground_activities(horizon, MINE_RATES, caps, seed=3, node_limit=20, **mine)
    assert a == b
    assert np.array_equal(a.progress_fractions, b.progress_fractions)
    assert ms.UndergroundActivityScheduleResult.from_json(a.to_json()) == a
    assert pickle.loads(pickle.dumps(a)) == a
    for obj in (MINE_RATES[0], caps):
        assert pickle.loads(pickle.dumps(obj)) == obj
        assert type(obj).from_json(obj.to_json()) == obj
    heuristic = ms.schedule_underground_activities(
        horizon, MINE_RATES, caps, max_window_free_vars=20, node_limit=20, **mine
    )
    assert heuristic.method == "heuristic"
    assert heuristic.npv <= a.lp_upper_bound * (1 + 1e-7) + 1e-6
    heuristic.verify()


def test_input_errors():
    horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    ok = {"stope_level": [0], "stope_tonnes": [1.0], "stope_net_value": [1.0]}
    with pytest.raises(ms.MissingColumn, match="no rate_table entry"):
        ms.schedule_underground_activities(horizon, _rates(drive=1.0), ms.UndergroundCapacity(), **ok)
    for bad in ("kind == 'shaft'", "depth > 2", "level <"):
        with pytest.raises(ms.InvalidInput):
            ms.RateEntry(bad, rate_per_period=1.0)
    with pytest.raises(ms.InvalidInput):
        ms.RateEntry("true")
    with pytest.raises(ms.InvalidInput):
        ms.RateEntry("true", 1.0, rate_per_period=1.0)
    with pytest.raises(ms.InvalidInput, match="3 periods"):
        ms.schedule_underground_activities(
            horizon, _rates(stope=1.0, backfill=1.0), ms.UndergroundCapacity(hoisting_tonnes=[1.0]), **ok
        )
    with pytest.raises(ms.InvalidInput, match="cycle"):
        ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1.0)],
            ms.UndergroundCapacity(),
            dev_kind=[0, 0],
            dev_level=[0, 0],
            dev_length_m=[1.0, 1.0],
            dev_precedence_arcs=[[0, 1], [1, 0]],
        )
    with pytest.raises(ms.InvalidInput, match="memory budget"):
        ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1.0)],
            ms.UndergroundCapacity(),
            max_memory_bytes=10,
            **ok,
        )
    with pytest.raises(ms.InvalidInput, match="not both"):
        ms.schedule_underground_activities(
            horizon,
            [ms.RateEntry("true", rate_per_period=1.0)],
            ms.UndergroundCapacity(),
            stope_cure_lag_periods=[1],
            stope_cure_lag_days=[1.0],
            **ok,
        )
    rate = ms.RateEntry("kind == 'stope' and level <= -300", rate_per_year=1.0)
    assert rate.filter_expr == "kind == 'stope' and level <= -300" and rate.rate_per_period is None


def test_docstring_examples_run():
    failures, _ = doctest.testmod(ug, optionflags=doctest.ELLIPSIS)
    assert failures == 0


# ---------------------------------------------------------------------------------------------
# Mixed overhand and underhand blocks, and the combined arc handoff (L09)


def _mixed_blocks():
    """Two mining blocks of one vertical pair each: stopes 0 (-200) and 1 (-100) go overhand,
    stopes 2 (-200) and 3 (-100) underhand. No development, so production is 0..3 and fill 4..7.
    """
    return {
        "stope_level": [-200, -100, -200, -100],
        "stope_tonnes": [1000.0, 2000.0, 1500.0, 2500.0],
        "stope_attributes": {"au_gpt": np.array([3.0, 2.0, 4.0, 1.5])},
        "stope_net_value": [1.0e5, 2.0e5, 1.5e5, 2.5e5],
        "stope_backfill_m3": [400.0, 800.0, 600.0, 1000.0],
        "stope_cure_lag_periods": [1, 1, 1, 1],
        "vertical_stope_arcs": [[0, 1], [3, 2]],
    }


def test_mixed_overhand_underhand_blocks_hand_checked():
    mine = _mixed_blocks()
    horizon = ms.Horizon([0.25] * 6, discount_rate=0.1)
    rates = [ms.RateEntry("true", rate_per_period=1e9)]
    res = ms.schedule_underground_activities(
        horizon, rates, ms.UndergroundCapacity(), level_progression=["overhand", "underhand"], **mine
    )
    rules = np.array(res.arc_rule)
    p6 = {
        (int(s), int(p), int(lag))
        for (s, p), lag in zip(res.precedence_arcs[rules == "P6"], res.arc_lag_periods[rules == "P6"])
    }
    # Overhand: upper stope 1 after fill 0 and its cure. Underhand: lower stope 2 after fill 3.
    assert p6 == {(1, 4, 1), (2, 7, 1)}
    assert _toposort_ok(res.num_activities, res.precedence_arcs)
    # Hand CPM, one period per activity: stopes 0 and 3 at 0, fills 0 and 3 at 1, stopes 1 and
    # 2 at 1 + 1 + 1 = 3, their fills at 4.
    assert res.early_start.tolist() == [0, 3, 3, 0, 1, 4, 4, 1]
    assert res.start_period[[0, 1, 2, 3, 4, 7]].tolist() == [0, 3, 3, 0, 1, 1]
    for s, p, lag in p6:
        assert res.start_period[s] >= res.finish_period[p] + 1 + lag
    # Mass, metal, and fill balance against the inputs.
    table = res.period_table()
    tonnes = np.asarray(mine["stope_tonnes"])
    au = mine["stope_attributes"]["au_gpt"]
    rel = lambda a, b: abs(a - b) / max(abs(b), 1.0)
    assert rel(float(np.sum(table["hoisting_tonnes"])), tonnes.sum()) <= TOL
    assert rel(float(np.sum(table["au_gpt_metal"])), float((tonnes * au).sum())) <= TOL
    assert rel(float(np.sum(table["backfill_m3"])), float(np.sum(mine["stope_backfill_m3"]))) <= TOL
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
    res.verify()
    # One mine-wide string still means every pair.
    over = ms.schedule_underground_activities(
        horizon, rates, ms.UndergroundCapacity(), level_progression="overhand", **mine
    )
    rules = np.array(over.arc_rule)
    assert {(int(s), int(p)) for s, p in over.precedence_arcs[rules == "P6"]} == {(1, 4), (3, 6)}


def test_mixed_progression_cycle_and_length_are_rejected():
    mine = _mixed_blocks()
    horizon = ms.Horizon([0.25] * 6, discount_rate=0.1)
    rates = [ms.RateEntry("true", rate_per_period=1e9)]
    caps = ms.UndergroundCapacity()
    # The same pair overhand in one row and underhand in another makes each stope wait for itself.
    mine["vertical_stope_arcs"] = [[0, 1], [1, 0]]
    with pytest.raises(ms.InvalidInput, match="cycle"):
        ms.schedule_underground_activities(
            horizon, rates, caps, level_progression=["overhand", "underhand"], **mine
        )
    with pytest.raises(ms.InvalidInput, match="level_progression has 3 entries"):
        ms.schedule_underground_activities(horizon, rates, caps, level_progression=["overhand"] * 3, **mine)
    with pytest.raises(ms.InvalidInput, match="level_progression must be"):
        ms.schedule_underground_activities(
            horizon, rates, caps, level_progression=["overhand", "sideways"], **mine
        )
    with pytest.raises(ms.InvalidInput, match="level_progression must be"):
        ms.schedule_underground_activities(horizon, rates, caps, level_progression=3, **mine)


def test_combined_precedence_arcs_match_the_split_arrays():
    mine = _two_level_mine()
    d = len(mine["dev_kind"])
    combined = np.array(mine["dev_precedence_arcs"] + [[d + s, g] for s, g in mine["dev_to_stope_arcs"]])
    horizon = ms.Horizon([1.0 / 12.0] * 20, discount_rate=0.10)
    caps = ms.UndergroundCapacity(max_active_stopes_per_level=2)
    split = ms.schedule_underground_activities(horizon, MINE_RATES, caps, seed=42, **mine)
    del mine["dev_precedence_arcs"], mine["dev_to_stope_arcs"]
    joined = ms.schedule_underground_activities(
        horizon, MINE_RATES, caps, seed=42, precedence_arcs=combined[::-1], **mine
    )
    assert np.array_equal(joined.precedence_arcs, split.precedence_arcs)
    assert np.array_equal(joined.start_period, split.start_period)
    assert joined.npv == split.npv
    joined.verify()
    with pytest.raises(ms.InvalidInput, match="not both"):
        ms.schedule_underground_activities(
            horizon, MINE_RATES, caps, precedence_arcs=combined, dev_to_stope_arcs=[[0, 5]], **mine
        )
    with pytest.raises(ms.InvalidInput, match="as predecessor"):
        ms.schedule_underground_activities(
            horizon, MINE_RATES, caps, precedence_arcs=np.vstack([combined, [[d + 1, d]]]), **mine
        )
    with pytest.raises(ms.InvalidInput, match="outside"):
        ms.schedule_underground_activities(horizon, MINE_RATES, caps, precedence_arcs=[[d + 6, 0]], **mine)

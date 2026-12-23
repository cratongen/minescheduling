"""Property-based end-to-end regression tests for historical bug fixes in minescheduling.

Every test uses a deterministic, zero-dependency NumPy Generator property runner
(:func:`run_property`) and cites the original git commit hash and bug summary it guards.
"""

from __future__ import annotations

import copy
import math
import pickle
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import minescheduling as ms
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
NO_ARCS = np.zeros((0, 2), dtype=np.int64)


def run_property(
    name: str,
    check: Callable[[np.random.Generator, int], None],
    *,
    trials: int,
    seed: int,
) -> None:
    """Run ``check(rng, trial)`` across ``trials`` deterministic spawned RNG streams.

    On failure, re-raises an ``AssertionError`` naming the property, trial index, base seed,
    and child ``SeedSequence`` coordinates for exact reproduction.
    """
    ss = np.random.SeedSequence(seed)
    children = ss.spawn(trials)
    for trial, child in enumerate(children):
        rng = np.random.default_rng(child)
        try:
            check(rng, trial)
        except Exception as exc:
            raise AssertionError(
                f"Property {name!r} failed on trial {trial}/{trials} "
                f"(base_seed={seed}, child_entropy={child.entropy}, spawn_key={child.spawn_key}): {exc}"
            ) from exc


class _ProtoDict:
    """Minimal ``__minetypes__`` protocol wrapper around a dict."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def __minetypes__(self) -> dict[str, Any]:
        return self._payload


def _mill_waste(
    *,
    net_price: float = 50.0,
    recovery: float = 0.9,
    processing_cost: float = 12.0,
    mining_cost: float = 2.0,
    attr: str = "cu",
) -> list[ms.DestinationRule]:
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute=attr,
            recovery=recovery,
            net_price=net_price,
            processing_cost_per_t=processing_cost,
            mining_cost_per_t=mining_cost,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=mining_cost),
    ]


def _check_openpit_precedence(period: np.ndarray, arcs: np.ndarray) -> None:
    if len(arcs) == 0:
        return
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0), "mined block has unmined predecessor"
    assert np.all(period[j][mined] <= period[i][mined]), "predecessor mined later than successor"


def _random_topological_order(rng: np.random.Generator, n: int, arcs: np.ndarray) -> np.ndarray:
    """Return a random topological ordering of nodes ``0..n-1`` for ``[succ, pred]`` arcs."""
    indeg = np.zeros(n, dtype=np.int64)
    succs: list[list[int]] = [[] for _ in range(n)]
    for i, j in arcs:
        indeg[int(i)] += 1
        succs[int(j)].append(int(i))
    ready = [u for u in range(n) if indeg[u] == 0]
    order: list[int] = []
    while ready:
        pick = int(rng.integers(0, len(ready)))
        u = ready.pop(pick)
        order.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    assert len(order) == n, "input precedence graph has a cycle"
    return np.array(order, dtype=np.int64)


def _make_block_model(
    rng: np.random.Generator,
    count: tuple[int, int, int],
    *,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: tuple[float, float, float] = (10.0, 10.0, 10.0),
    grade_lo: float = 0.05,
    grade_hi: float = 1.4,
    density_lo: float = 2.4,
    density_hi: float = 3.0,
) -> dict[str, Any]:
    nx, ny, nz = count
    shape = (nz, ny, nx)
    density = rng.uniform(density_lo, density_hi, size=shape)
    cu = rng.uniform(grade_lo, grade_hi, size=shape)
    return {
        "protocol": 1,
        "kind": "block_model",
        "layout": "regular",
        "origin": origin,
        "size": size,
        "count": count,
        "rotation": (0.0, 0.0, 0.0),
        "columns": {"density": density, "cu": cu},
        "units": {"density": "t/m3", "cu": "%"},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }


def _disc_opening_regular(
    mask: np.ndarray, count: tuple[int, int, int], size: tuple[float, float, float], width: float
) -> np.ndarray:
    """Independent Python implementation of bench-by-bench disc morphological opening."""
    nx, ny, nz = count
    wx = 1 if nx == 1 else max(1, min(nx, math.ceil(width / size[0] - 1e-9)))
    wy = 1 if ny == 1 else max(1, min(ny, math.ceil(width / size[1] - 1e-9)))
    r2 = (width / 2.0) ** 2 * (1.0 + 1e-12)
    offsets: list[tuple[int, int]] = []
    for a in range(wx):
        for b in range(wy):
            dx = (a + 0.5 - wx / 2.0) * size[0]
            dy = (b + 0.5 - wy / 2.0) * size[1]
            if dx * dx + dy * dy <= r2 or (wx == 1 and wy == 1):
                offsets.append((a, b))
    grid = mask.reshape(nz, ny, nx)
    out = np.zeros_like(grid, dtype=bool)
    for iz in range(nz):
        bench = grid[iz]
        out_b = out[iz]
        for iy in range(ny - wy + 1):
            for ix in range(nx - wx + 1):
                if all(bench[iy + b, ix + a] for a, b in offsets):
                    for a, b in offsets:
                        out_b[iy + b, ix + a] = True
    return out.reshape(-1)


# ---------------------------------------------------------------------------------------------
# 1. Commit d7cef0f: fix: meet tight lower limits with paced list schedules and paired cone moves
# ---------------------------------------------------------------------------------------------


def test_bugfix_d7cef0f_tight_lower_limits_heuristic_openpit() -> None:
    """Commit d7cef0f: fix: meet tight lower limits with paced list schedules and paired cone moves.

    Randomized 2D and 3D open-pit block models with tight feasible lower and upper mining and
    mill capacity limits through ``schedule_openpit_dbs(..., exact_threshold_block_periods=0)``
    must satisfy all lower/upper limits, precedence, ``npv <= lp_upper_bound + 1e-6``, and
    ``verify_balance() <= 1e-9``.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        is_3d = trial % 2 == 1
        nx = int(rng.integers(4, 7))
        ny = 2 if is_3d else 1
        nz = int(rng.integers(3, 5))
        t_periods = int(rng.integers(3, 5))
        count = (nx, ny, nz)
        model = _make_block_model(
            rng,
            count,
            size=(4.0, 4.0, 4.0),
            grade_lo=0.05,
            grade_hi=1.6,
        )
        arcs = ms.datasets.cone_arcs(count)
        dests = _mill_waste(net_price=50.0, recovery=0.9, processing_cost=12.0, mining_cost=2.0)
        tonnes = model["columns"]["density"].ravel() * 64.0
        cu = model["columns"]["cu"].ravel()
        # Best destination per block (mill iff cu * 0.9 * 50 - 12 > 0, ties to waste).
        is_mill = (cu * 0.9 * 50.0 - 12.0) > 0.0

        # Build a guaranteed-feasible topological schedule and bracket its period usages tightly.
        order = _random_topological_order(rng, len(tonnes), arcs)
        chunks = np.array_split(order, t_periods)
        mine_ref = np.array([tonnes[c].sum() for c in chunks], dtype=np.float64)
        mill_ref = np.array([tonnes[c][is_mill[c]].sum() for c in chunks], dtype=np.float64)

        lo_mine_f = float(rng.uniform(0.72, 0.86))
        hi_mine_f = float(rng.uniform(1.10, 1.22))
        lo_mill_f = float(rng.uniform(0.68, 0.84))
        hi_mill_f = float(rng.uniform(1.12, 1.25))

        mine_lo = [float(lo_mine_f * m) for m in mine_ref]
        mine_hi = [float(hi_mine_f * m) for m in mine_ref]
        mill_lo = [float(lo_mill_f * o) if o > 0.0 else None for o in mill_ref]
        mill_hi = [float(hi_mill_f * o) if o > 0.0 else None for o in mill_ref]

        horizon = ms.Horizon([1.0] * t_periods, discount_rate=float(rng.uniform(0.05, 0.15)))
        caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=mine_hi, lower=mine_lo),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=mill_hi, lower=mill_lo),
        ]
        res = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            dests,
            caps,
            block_model=model,
            exact_threshold_block_periods=0,
            bz_rel_tol=1e-7,
            seed=1000 + trial,
        )
        assert res.method == "heuristic"
        period = np.asarray(res.period)
        dest = np.asarray(res.destination)
        _check_openpit_precedence(period, arcs)

        mill_idx = res.destination_names.index("mill")
        for t in range(t_periods):
            sel = period == t
            m_used = float(tonnes[sel].sum())
            o_used = float(tonnes[sel & (dest == mill_idx)].sum())
            assert m_used >= mine_lo[t] * (1.0 - 1e-6) - 1e-6
            assert m_used <= mine_hi[t] * (1.0 + 1e-6) + 1e-6
            if mill_lo[t] is not None:
                assert o_used >= mill_lo[t] * (1.0 - 1e-6) - 1e-6
            if mill_hi[t] is not None:
                assert o_used <= mill_hi[t] * (1.0 + 1e-6) + 1e-6

        assert res.npv <= res.lp_upper_bound + 1e-6
        assert res.verify_balance() <= 1e-9

    run_property("d7cef0f_tight_lower_limits", check, trials=25, seed=20261215)


# ---------------------------------------------------------------------------------------------
# 2. Commit 36862d5: fix(openpit): repeat width opening and closure to a fixed point in phases
# ---------------------------------------------------------------------------------------------


def test_bugfix_36862d5_phase_width_opening_closure_fixed_point() -> None:
    """Commit 36862d5: fix(openpit): repeat width opening and closure to a fixed point in phase generation.

    Across randomized 3D block models through ``generate_schedule_phases``:
    - every cumulative phase is precedence-closed,
    - ``phase_tonnes`` matches exact sums of block tonnes per phase, and
    - every bench increment satisfies the width opening + closure fixed point (no narrow orphan
      run survives after precedence closure).
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        nx = int(rng.integers(5, 8))
        ny = int(rng.integers(4, 6))
        nz = int(rng.integers(2, 4))
        count = (nx, ny, nz)
        dx = float(rng.choice([10.0, 15.0]))
        size = (dx, dx, 10.0)
        model = _make_block_model(rng, count, size=size, grade_lo=0.35, grade_hi=1.8)
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * float(np.prod(size))
        t_periods = 3
        cap = float(tonnes.sum() / t_periods * rng.uniform(0.95, 1.15))
        horizon = ms.Horizon([1.0] * t_periods, discount_rate=0.1)
        dbs = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            _mill_waste(),
            [ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * t_periods)],
            block_model=model,
            exact_threshold_block_periods=0,
            seed=2000 + trial,
        )
        # Choose widths that exercise multi-cell disc openings while staying smaller than the pit.
        wm = dx * float(rng.choice([1.0, 1.5, 2.0]))
        wpb = wm if rng.random() < 0.5 else min(dx * 2.0, wm + 0.5 * dx)
        num_phases = int(rng.integers(2, 4))
        phases = ms.generate_schedule_phases(
            dbs,
            arcs,
            block_model=model,
            min_mining_width_m=wm,
            min_pushback_width_m=wpb,
            num_phases=num_phases,
            phase_tonnes_bounds=(0.15, 3.5),
        )
        pid = np.asarray(phases.phase_id)
        assert phases.num_phases >= 1
        assert np.all((pid >= -1) & (pid < phases.num_phases))

        for k in range(phases.num_phases):
            ring = pid == k
            pit = (pid >= 0) & (pid <= k)
            # Phase tonnage equals exact sum of blocks assigned to phase k.
            assert float(phases.phase_tonnes[k]) == pytest.approx(
                float(tonnes[ring].sum()), rel=1e-9, abs=1e-9
            )
            # Cumulative phase is precedence-closed.
            assert np.all(~pit[arcs[:, 0]] | pit[arcs[:, 1]]), f"phase {k} is not precedence-closed"
            # Width opening fixed-point: every block in the increment lies inside a wpb disc
            # completely contained in the increment, and inside a wm disc contained in pit_k.
            opened_ring = _disc_opening_regular(ring, count, size, wpb)
            opened_pit = _disc_opening_regular(pit, count, size, wm)
            assert np.array_equal(opened_ring, ring), f"phase {k} increment has narrow orphan run"
            assert np.all(~ring | opened_pit), f"phase {k} increment violates mining width"

    run_property("36862d5_phase_width_fixed_point", check, trials=20, seed=20261213)


# ---------------------------------------------------------------------------------------------
# 3. Commit e09e4a3: docs(design): fix milestone formulations, citations, and acceptance checks
# ---------------------------------------------------------------------------------------------


def test_bugfix_e09e4a3_m1_precedence_unmined_and_infeasible_lower() -> None:
    """Commit e09e4a3 (M1): Precedence with unmined blocks and infeasible lower bounds.

    Verifies that for mined blocks ``i``, every predecessor ``j`` satisfies
    ``0 <= period[j] <= period[i]`` while unmined blocks ``i`` may legally have mined
    predecessors ``j``, and that infeasible lower bounds always raise ``ms.InfeasibleSchedule``.
    """
    saw_unmined_with_mined_pred = False

    def check(rng: np.random.Generator, trial: int) -> None:
        nonlocal saw_unmined_with_mined_pred
        nx = int(rng.integers(4, 7))
        nz = int(rng.integers(3, 5))
        count = (nx, 1, nz)
        model = _make_block_model(rng, count, size=(5.0, 5.0, 5.0), grade_lo=0.0, grade_hi=0.5)
        # Put profitable ore near the top and barren waste at the bottom so bottom blocks stay unmined.
        cu = model["columns"]["cu"]
        cu[-1, 0, :] = rng.uniform(0.8, 1.5, size=nx)
        cu[0, 0, :] = 0.0
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * 125.0
        t_periods = int(rng.integers(2, 4))
        horizon = ms.Horizon([1.0] * t_periods, discount_rate=0.1)
        dests = _mill_waste()

        # Moderate upper cap: mines profitable top ore, leaves barren bottom unmined.
        cap = float(tonnes.sum() * rng.uniform(0.35, 0.65) / t_periods)
        exact_thr = 200 if trial % 6 == 0 else 0
        res = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            dests,
            [ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * t_periods)],
            block_model=model,
            exact_threshold_block_periods=exact_thr,
            seed=3000 + trial,
        )
        period = np.asarray(res.period)
        _check_openpit_precedence(period, arcs)
        if np.any((period[arcs[:, 0]] < 0) & (period[arcs[:, 1]] >= 0)):
            saw_unmined_with_mined_pred = True
        assert res.verify_balance() <= 1e-9

        # Infeasible lower bound (more than total available tonnes/ore in one period) must raise
        # InfeasibleSchedule. Each infeasible solve exhausts the solver's repair search (~1.8s),
        # so probe across a stratified subset of randomized trials covering both mining and mill.
        if trial in (0, 15):
            inf_count = (4, 1, 2)
            inf_model = _make_block_model(rng, inf_count, size=(5.0, 5.0, 5.0), grade_lo=0.1, grade_hi=1.2)
            inf_arcs = ms.datasets.cone_arcs(inf_count)
            inf_total = float(inf_model["columns"]["density"].sum() * 125.0)
            inf_horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
            bad_t = int(rng.integers(0, 2))
            lowers: list[float | None] = [None, None]
            lowers[bad_t] = inf_total * float(rng.uniform(1.05, 1.5))
            target = "total_tonnes" if trial == 0 else "destination_tonnes:mill"
            infeasible_caps = [
                ms.CapacityLimit("infeas_cap", target, upper=[inf_total * 2.0] * 2, lower=lowers)
            ]
            with pytest.raises(ms.InfeasibleSchedule) as err:
                ms.schedule_openpit_dbs(
                    inf_arcs,
                    inf_horizon,
                    dests,
                    infeasible_caps,
                    block_model=inf_model,
                    bz_max_iters=20,
                    seed=3000 + trial,
                )
            assert err.value.row is not None and err.value.violation > 0.0

    run_property("e09e4a3_m1_unmined_and_infeasible", check, trials=30, seed=20261119)
    assert saw_unmined_with_mined_pred, "expected trials to exercise unmined successors of mined blocks"


def test_bugfix_e09e4a3_m2_m4_cure_lag_and_nonuniform_rates() -> None:
    """Commit e09e4a3 (M2/M4): Cure-lag ceiling conversion, finish-to-start separation, and rate scaling.

    Across randomized non-uniform horizons:
    - ``stope_cure_lag_days`` converts via ``ceil(days / (365.25 * min(period_years)) - 1e-9)``
      in both M2 (activity) and M4 (strategic) schedulers,
    - every finish-to-start arc satisfies ``start[succ] >= finish[pred] + 1 + lag``, and
    - ``rate_per_year`` scales proportionally with ``period_years[t]`` while ``rate_per_period``
      stays invariant across period lengths.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        t_periods = int(rng.integers(7, 10))
        period_years = rng.uniform(0.15, 0.75, size=t_periods).tolist()
        horizon = ms.Horizon(period_years, discount_rate=float(rng.uniform(0.05, 0.15)))
        min_py = min(period_years)

        # 4 stopes on 2 levels: (0, 1) on level 0, (2, 3) on level 100.
        stope_level = np.array([0, 0, 100, 100], dtype=np.int64)
        stope_tonnes = rng.uniform(800.0, 2000.0, size=4)
        stope_value = rng.uniform(6e4, 1.5e5, size=4)
        fill_m3 = rng.uniform(200.0, 600.0, size=4)
        shared_faces = np.array([[0, 1], [2, 3]], dtype=np.int64)
        vertical_arcs = np.array([[0, 2], [1, 3]], dtype=np.int64)
        # Include values near exact multiples of 365.25 * min_py to exercise the -1e-9 ceiling guard.
        days = np.array(
            [
                0.0 if rng.random() < 0.3 else float(rng.integers(1, 3)) * 365.25 * min_py,
                float(rng.uniform(10.0, 90.0)),
                float(rng.uniform(5.0, 75.0)),
                float(rng.uniform(15.0, 100.0)),
            ],
            dtype=np.float64,
        )
        expected_lag = np.ceil(days / (365.25 * min_py) - 1e-9).clip(min=0).astype(np.int64)

        dev_len = np.array([float(rng.uniform(40.0, 120.0)), float(rng.uniform(40.0, 120.0))])
        rate_yr = float(rng.uniform(180.0, 360.0))
        rate_per = float(rng.uniform(60.0, 140.0))
        rates = [
            ms.RateEntry("kind == 'decline'", rate_per_year=rate_yr),
            ms.RateEntry("kind == 'drive'", rate_per_period=rate_per),
            ms.RateEntry("true", rate_per_period=1e9),
        ]
        res_m2 = ms.schedule_underground_activities(
            horizon,
            rates,
            ms.UndergroundCapacity(),
            dev_kind=[0, 2],
            dev_level=[0, 100],
            dev_length_m=dev_len,
            dev_cost_per_m=[10.0, 10.0],
            dev_precedence_arcs=[[1, 0]],
            stope_level=stope_level,
            stope_tonnes=stope_tonnes,
            stope_net_value=stope_value,
            stope_backfill_m3=fill_m3,
            stope_cure_lag_days=days,
            dev_to_stope_arcs=[[0, 0], [1, 0], [2, 1], [3, 1]],
            shared_stope_faces=shared_faces,
            vertical_stope_arcs=vertical_arcs,
            seed=3100 + trial,
        )
        assert res_m2.verify() <= 1e-9

        # Check rate_per_year vs rate_per_period scaling across the non-uniform horizon.
        py_arr = np.asarray(period_years)
        np.testing.assert_allclose(
            res_m2.rate_fractions[0], np.minimum(1.0, rate_yr * py_arr / dev_len[0]), rtol=1e-12
        )
        np.testing.assert_allclose(
            res_m2.rate_fractions[1], np.minimum(1.0, np.full(t_periods, rate_per / dev_len[1])), rtol=1e-12
        )

        # Check M2 cure lags on P5/P6 arcs and finish-to-start lag separation on all arcs.
        nd, ns = res_m2.num_dev, res_m2.num_stopes
        for (succ, pred), lag, rule in zip(
            res_m2.precedence_arcs, res_m2.arc_lag_periods, res_m2.arc_rule, strict=True
        ):
            if rule in ("P5", "P6"):
                pred_stope = int(pred) - nd - ns
                assert int(lag) == int(expected_lag[pred_stope])
            if res_m2.start_period[succ] >= 0:
                assert res_m2.finish_period[pred] >= 0
                assert int(res_m2.start_period[succ]) >= int(res_m2.finish_period[pred]) + 1 + int(lag)

        # Check M4 strategic cure-lag separation using cumulative elapsed time across period_years.
        levels = ms.LevelOpeningSpec([0, 100], capital_cost=[5e3, 5e3], access_metres=[50.0, 50.0])
        res_m4 = ms.schedule_underground_strategic(
            horizon,
            levels,
            _mill_waste(attr="au", net_price=40.0, processing_cost=8.0, mining_cost=2.0),
            ms.UndergroundCapacity(),
            stope_level=stope_level,
            stope_tonnes=stope_tonnes,
            stope_attributes={"au": rng.uniform(3.0, 8.0, size=4)},
            stope_backfill_m3=fill_m3,
            stope_cure_lag_days=days,
            shared_stope_faces=shared_faces,
            vertical_stope_arcs=vertical_arcs,
            seed=3200 + trial,
        )
        assert res_m4.verify() <= 1e-9
        tau = np.cumsum(py_arr)
        for succ, pred in res_m4.stope_arcs:
            if res_m4.stope_period[succ] >= 0:
                ps = int(res_m4.stope_period[succ])
                fp = int(res_m4.fill_period[pred])
                assert fp >= 0 and ps >= fp + 1
                if days[int(pred)] > 0.0:
                    elapsed_years = float(tau[ps - 1] - tau[fp])
                    assert elapsed_years >= float(days[int(pred)]) / 365.25 - 1e-9

    run_property("e09e4a3_m2_m4_cure_lag_and_rates", check, trials=30, seed=20261120)


def test_bugfix_e09e4a3_m3_lane_cutoff_fractional_and_tight_refining() -> None:
    """Commit e09e4a3 (M3): Lane cut-off fractional final period and tight refining guard.

    Randomized grade-tonnage curves with fractional final periods and tight ``refining_capacity_py``
    (so ``s <= T_t / K`` triggers) through ``ms.optimize_lane_cutoffs`` must return valid
    non-negative cutoffs, exact ``+inf`` for ``gk`` whenever ``s <= T_t / K``, finite NPVs, and
    ``npv_dp >= npv_lane_fixed_point`` and ``npv_dp >= npv_breakeven``.
    """
    saw_guard_triggered = False
    saw_fractional_life = False

    def check(rng: np.random.Generator, trial: int) -> None:
        nonlocal saw_guard_triggered, saw_fractional_life
        stages = int(rng.integers(1, 4))
        parcels = int(rng.integers(5, 13))
        grades = np.sort(rng.uniform(0.05, 2.5, size=(stages, parcels)), axis=1)
        tonnes = rng.uniform(80.0, 450.0, size=(stages, parcels))
        total_rock = float(tonnes.sum())

        price = float(rng.uniform(10.0, 25.0))
        selling = float(rng.uniform(0.5, 3.0))
        s = price - selling
        milling_cost = float(rng.uniform(2.0, 6.0))
        mining_cost = float(rng.uniform(0.5, 2.0))
        fixed_cost = float(rng.uniform(50.0, 500.0))
        recovery = float(rng.uniform(0.75, 0.96))
        # Pick capacities that produce a fractional mine life and trigger s <= T / K on most trials.
        mining_cap = total_rock / float(rng.uniform(2.3, 5.7))
        milling_cap = mining_cap * float(rng.uniform(0.35, 0.75))
        if trial % 3 != 0:
            # Force T / K >= s on at least the fixed-cost term so the s <= T / K guard triggers.
            refining_cap = fixed_cost / (s * float(rng.uniform(1.05, 2.5)))
        else:
            refining_cap = milling_cap * float(rng.uniform(0.2, 0.8))
        discount = float(rng.uniform(0.05, 0.18))

        cfg = ms.LaneConfig(
            price=price,
            selling_cost=selling,
            milling_cost_per_t=milling_cost,
            mining_cost_per_t=mining_cost,
            fixed_cost_per_year=fixed_cost,
            recovery=recovery,
            mining_capacity_tpy=mining_cap,
            milling_capacity_tpy=milling_cap,
            refining_capacity_py=refining_cap,
            discount_rate=discount,
        )
        steps = int(rng.integers(8, 25))
        res = ms.optimize_lane_cutoffs(tonnes, grades, cfg, num_reserve_steps=steps)

        assert math.isfinite(res.npv_dp)
        assert math.isfinite(res.npv_lane_fixed_point)
        assert math.isfinite(res.npv_breakeven)
        assert math.isfinite(res.mine_life_years_dp) and res.mine_life_years_dp >= 0.0
        if (
            res.mine_life_years_dp > 0.0
            and abs(res.mine_life_years_dp - round(res.mine_life_years_dp)) > 1e-4
        ):
            saw_fractional_life = True

        tol = 1e-8 * max(1.0, abs(res.npv_dp))
        assert res.npv_dp >= res.npv_lane_fixed_point - tol
        assert res.npv_dp >= res.npv_breakeven - tol

        t_cost = fixed_cost + discount * res.remaining_npv_dp
        guard = s <= t_cost / refining_cap
        if np.any(guard):
            saw_guard_triggered = True
            assert np.all(np.isposinf(res.gk[guard]))
        if np.any(~guard):
            want_gk = milling_cost / (recovery * (s - t_cost[~guard] / refining_cap))
            np.testing.assert_allclose(res.gk[~guard], want_gk, rtol=1e-10)

        # Open steps must have valid non-negative cutoffs (finite or +inf for mill-nothing, never < 0).
        open_dp = ~np.isnan(res.cutoff_dp)
        assert np.all(res.cutoff_dp[open_dp] >= 0.0)
        open_lane = ~np.isnan(res.cutoff_lane)
        assert np.all(res.cutoff_lane[open_lane] >= 0.0)
        for name in ("gm", "gh", "gk", "gmh", "ghk", "gmk"):
            arr = res.limiting_cutoffs[name]
            assert np.all(~np.isnan(arr))
            assert np.all(arr >= 0.0)

    run_property("e09e4a3_m3_lane_cutoffs", check, trials=100, seed=20261121)
    assert saw_guard_triggered, "expected tight refining guard s <= T / K to trigger"
    assert saw_fractional_life, "expected fractional mine life to be exercised"


def test_bugfix_e09e4a3_m5_stochastic_period_cvar_floors() -> None:
    """Commit e09e4a3 (M5): Stochastic scheduling with ``PeriodCvarConfig`` floors.

    Randomized stochastic problems with period CVaR floors must satisfy
    ``objective <= lp_upper_bound + 1e-6``, ``verify() <= 1e-6``, and each configured floor.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        n = int(rng.integers(5, 9))
        s = int(rng.integers(4, 7))
        t_periods = int(rng.integers(2, 4))
        tonnes = rng.uniform(60.0, 140.0, size=(n, s))
        cu = rng.lognormal(np.log(0.65), 0.45, size=(n, s))
        pairs = []
        for i in range(1, n):
            if rng.random() < 0.45:
                pairs.append((i, int(rng.integers(0, i))))
        arcs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        horizon = ms.Horizon(
            [1.0] * t_periods,
            discount_rate=float(rng.uniform(0.06, 0.12)),
            geological_risk_rate=float(rng.uniform(0.12, 0.25)),
        )
        dests = _mill_waste(net_price=22.0, recovery=0.9, processing_cost=6.0, mining_cost=2.0)
        cap = float(tonnes.sum(axis=0).mean() / t_periods * 0.75)
        rows = [
            ms.TargetDeviationRow("mining", "total_tonnes", upper=[cap] * t_periods, surplus_penalty=3.0),
            ms.TargetDeviationRow(
                "milling", "ore_tonnes:mill", lower=[0.35 * cap] * t_periods, shortfall_penalty=1.5
            ),
        ]
        alpha = float(rng.choice([0.2, 0.25, 0.35, 0.5]))
        weight = float(rng.uniform(0.15, 0.55))

        # Run without floors to obtain an achievable period CVaR profile, then apply active floors.
        base = ms.schedule_stochastic(
            n,
            s,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            period_cvar=ms.PeriodCvarConfig(alpha, weight=weight),
            bz_rel_tol=1e-9,
            seed=3400 + trial,
        )
        floors: list[float | None] = [
            float(c - rng.uniform(0.0, 20.0)) if rng.random() < 0.75 else None for c in base.period_cvar
        ]
        if all(f is None for f in floors):
            floors[0] = float(base.period_cvar[0])
        cvar_cfg = ms.PeriodCvarConfig(alpha, weight=weight, floor_per_period=floors)
        res = ms.schedule_stochastic(
            n,
            s,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            period_cvar=cvar_cfg,
            bz_rel_tol=1e-9,
            seed=3400 + trial,
        )
        assert res.objective <= res.lp_upper_bound + 1e-6
        assert res.verify() <= 1e-6
        for t, floor in enumerate(floors):
            if floor is not None:
                assert res.period_cvar[t] >= floor - 1e-6 * max(1.0, abs(floor))

    run_property("e09e4a3_m5_cvar_floors", check, trials=30, seed=20261122)


def test_bugfix_e09e4a3_m6_shortterm_lagged_arcs_and_availability() -> None:
    """Commit e09e4a3 (M6): Short-term scheduling with lagged arcs and availability calendar.

    Across randomized calendars with varying bucket hours, availability dips, positive bucket
    lags, and strict parent-period targets (both LP partial and MIP whole-polygon modes):
    - ``verify() <= 1e-6``,
    - cumulative extraction respects strict bucket lag ``y[p, b] <= y[q, b - lag]``,
    - parent-period units finish completely within their parent buckets with exact tonnage/metal
      reconciliation, and
    - equipment usage stays within ``hours * availability * max_units_active * rate``.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        allow_partial = trial % 2 == 0
        b_per_p = int(rng.integers(4, 6))
        num_buckets = 2 * b_per_p
        hours = rng.uniform(120.0, 200.0, size=num_buckets)
        parent_of_bucket = [0] * b_per_p + [1] * b_per_p
        avail = rng.uniform(0.45, 1.0, size=num_buckets)
        cal = ms.AvailabilityCalendar(
            [f"B{b}" for b in range(num_buckets)],
            hours.tolist(),
            parent_of_bucket,
            resource_availability={"shovel": avail.tolist()},
            discount_rate_annual=float(rng.uniform(0.05, 0.12)),
        )

        # 6 units: 3 in parent period 0 (0 -> 1 -> 2 with lags), 3 in parent period 1 (3 -> 4 -> 5).
        n_units = 6
        tonnes = rng.uniform(400.0, 900.0, size=n_units)
        cu = rng.uniform(0.2, 1.2, size=n_units)
        lag0 = int(rng.integers(1, 2))
        lag1 = int(rng.integers(1, 2))
        lag_cross = int(rng.integers(1, 3))
        arcs = np.array([[1, 0], [2, 1], [3, 0], [4, 3], [5, 4]], dtype=np.int64)
        lags = np.array([lag0, lag1, lag_cross, lag0, lag1], dtype=np.int64)

        dests = _mill_waste()
        # Size shovel rate so even the lowest-availability bucket can handle the largest unit.
        min_eff_h = float(np.min(hours * avail))
        rate_per_h = float(np.max(tonnes) * rng.uniform(1.3, 1.8) / min_eff_h)
        limits = [ms.EquipmentRateLimit("shovel", "total_tonnes", rate_per_h)]

        mask0 = np.array([True, True, True, False, False, False])
        mask1 = ~mask0
        targets = [
            ms.ParentPeriodTarget(0, mask0, strict_reconciliation=True),
            ms.ParentPeriodTarget(1, mask1, strict_reconciliation=True),
        ]

        res = ms.schedule_shortterm(
            arcs,
            cal,
            dests,
            limits,
            tonnes=tonnes,
            attributes={"cu": cu},
            parent_targets=targets,
            arc_lag_buckets=lags,
            allow_partial_polygons=allow_partial,
            seed=3500 + trial,
        )
        assert res.verify() <= 1e-6

        ext = res.extraction_fractions
        y = np.cumsum(ext, axis=1)
        for (p, q), lag in zip(arcs, lags, strict=True):
            for b in range(num_buckets):
                prev = float(y[q, b - lag]) if b >= lag else 0.0
                assert float(y[p, b]) <= prev + 1e-6
            if not allow_partial:
                assert int(res.bucket[p]) >= int(res.bucket[q]) + int(lag)

        # Strict parent-period reconciliation: mined completely inside assigned parent buckets.
        np.testing.assert_allclose(ext[:3, :b_per_p].sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(ext[:3, b_per_p:], 0.0, atol=1e-6)
        np.testing.assert_allclose(ext[3:, b_per_p:].sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(ext[3:, :b_per_p], 0.0, atol=1e-6)

        cap_b = hours * avail * rate_per_h
        used_b = (tonnes[:, None] * ext).sum(axis=0)
        assert np.all(used_b <= cap_b * (1.0 + 1e-6) + 1e-6)

    run_property("e09e4a3_m6_shortterm_lags_avail", check, trials=50, seed=20261123)


# ---------------------------------------------------------------------------------------------
# 4. Commits 60ee2f6 / 7482c61: __minetypes__ protocol & grid convention
# ---------------------------------------------------------------------------------------------


def test_bugfix_60ee2f6_7482c61_minetypes_protocol_and_grid_convention() -> None:
    """Commits 60ee2f6 / 7482c61: ``__minetypes__`` protocol exchange and grid convention.

    Verifies across randomized regular and masked block models:
    - ``origin`` is the min corner of cell (0, 0, 0), linear index is ``x``-fastest
      ``ix + nx * (iy + ny * iz)``, and 3D columns are shaped ``(nz, ny, nx)``,
    - ``to_block_model`` preserves ``(nz, ny, nx)`` on regular models and 1D on masked models
      without mutating caller input dicts or arrays, and
    - CRS clashes, non-metre ``length_unit``, and ``subblocked`` layout always raise
      ``ms.InvalidInput``.
    """
    bad_units = ("ft", "cm", "km", "mm", "in", "yd")
    crs_pairs = (("EPSG:32619", "EPSG:32719"), ("EPSG:4326", "EPSG:3857"), ("EPSG:26911", "EPSG:26912"))

    def check(rng: np.random.Generator, trial: int) -> None:
        nx = int(rng.integers(2, 5))
        ny = int(rng.integers(2, 4))
        nz = int(rng.integers(2, 4))
        count = (nx, ny, nz)
        origin = tuple(float(v) for v in rng.uniform(-500.0, 500.0, size=3))
        size = tuple(float(v) for v in rng.uniform(5.0, 25.0, size=3))
        crs_a, crs_b = crs_pairs[trial % len(crs_pairs)]

        model = _make_block_model(rng, count, origin=origin, size=size)
        model["crs"] = crs_a
        arcs = ms.datasets.cone_arcs(count)
        horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
        dests = _mill_waste()
        total_t = float(model["columns"]["density"].sum() * np.prod(size))
        caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[total_t] * 2)]

        # Snapshot caller input to prove zero mutation.
        orig_keys = set(model.keys())
        orig_col_keys = set(model["columns"].keys())
        orig_density = model["columns"]["density"].copy()
        orig_cu = model["columns"]["cu"].copy()

        source: Any = _ProtoDict(model) if trial % 2 == 0 else model
        res = ms.schedule_openpit_dbs(arcs, horizon, dests, caps, block_model=source, seed=4000 + trial)

        # Verify origin at min corner and x-fastest indexing for every cell (ix, iy, iz).
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    idx = ix + nx * (iy + ny * iz)
                    want = np.array(
                        [
                            origin[0] + (ix + 0.5) * size[0],
                            origin[1] + (iy + 0.5) * size[1],
                            origin[2] + (iz + 0.5) * size[2],
                        ]
                    )
                    np.testing.assert_allclose(res.coords[idx], want, rtol=1e-12, atol=1e-12)

        out = res.to_block_model(source)
        assert out["kind"] == "block_model" and out["layout"] == "regular"
        for col_name in ("period", "destination", "expected_extraction_time"):
            assert out["columns"][col_name].shape == (nz, ny, nx)
            np.testing.assert_array_equal(out["columns"][col_name].ravel(), getattr(res, col_name))
        # Caller's dict and arrays remain untouched.
        assert set(model.keys()) == orig_keys
        assert set(model["columns"].keys()) == orig_col_keys
        np.testing.assert_array_equal(model["columns"]["density"], orig_density)
        np.testing.assert_array_equal(model["columns"]["cu"], orig_cu)

        # Masked model with a random subset of linear indices (no arcs needed to test geometry/export).
        n_total = nx * ny * nz
        k_keep = int(rng.integers(max(2, n_total // 3), n_total))
        keep = np.sort(rng.choice(n_total, size=k_keep, replace=False)).astype(np.uint64)
        masked = {
            **model,
            "layout": "masked",
            "index": keep,
            "columns": {
                "density": orig_density.ravel()[keep].copy(),
                "cu": orig_cu.ravel()[keep].copy(),
            },
        }
        masked_snapshot = copy.deepcopy(masked)
        m_source: Any = _ProtoDict(masked) if trial % 2 == 1 else masked
        m_res = ms.schedule_openpit_dbs(
            NO_ARCS, horizon, dests, caps, block_model=m_source, seed=4000 + trial
        )
        np.testing.assert_allclose(m_res.coords, res.coords[keep], rtol=1e-12, atol=1e-12)
        m_out = m_res.to_block_model(m_source)
        assert m_out["layout"] == "masked"
        for col_name in ("period", "destination", "expected_extraction_time"):
            assert m_out["columns"][col_name].shape == (k_keep,)
        assert set(masked["columns"].keys()) == set(masked_snapshot["columns"].keys())
        np.testing.assert_array_equal(masked["columns"]["density"], masked_snapshot["columns"]["density"])

        # Randomized CRS clash between block_model and attribute table raises InvalidInput.
        clashing_table = _ProtoDict(
            {
                "protocol": 1,
                "kind": "table",
                "columns": {"cu": orig_cu.ravel().copy()},
                "units": {},
                "categories": {},
                "crs": crs_b,
                "length_unit": None,
            }
        )
        no_cu_model = {**model, "columns": {"density": orig_density}}
        with pytest.raises(ms.InvalidInput, match="CRS"):
            ms.schedule_openpit_dbs(
                arcs, horizon, dests, caps, block_model=no_cu_model, attributes=clashing_table
            )

        # Randomized non-metre length_unit raises InvalidInput.
        bad_unit = bad_units[int(rng.integers(0, len(bad_units)))]
        with pytest.raises(ms.InvalidInput, match="metres"):
            ms.schedule_openpit_dbs(
                arcs, horizon, dests, caps, block_model={**model, "length_unit": bad_unit}
            )

        # Sub-blocked layout always raises InvalidInput.
        with pytest.raises(ms.InvalidInput, match="sub-blocked"):
            ms.schedule_openpit_dbs(arcs, horizon, dests, caps, block_model={**model, "layout": "subblocked"})

    run_property("60ee2f6_7482c61_protocol_grid", check, trials=50, seed=20261122)


# ---------------------------------------------------------------------------------------------
# 5. Commit 2b52599: test: add conformance checks for schedules, balances and LP bounds
# ---------------------------------------------------------------------------------------------


def test_bugfix_2b52599_conformance_roundtrip_and_period_tables() -> None:
    """Commit 2b52599: test: add conformance checks for schedules, balances and LP bounds.

    Randomized schedules across open-pit DBS, stockpile, underground strategic, and stochastic:
    - JSON (``to_json``/``from_json``) and ``pickle`` (``dumps``/``loads``) round-trips are exact
      (``==``),
    - ``verify()`` / ``verify_balance() <= 1e-9``, and
    - ``period_table()`` / ``table()`` mass and metal totals match raw block/stope arrays.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        # 1) Open-pit DBS
        count = (int(rng.integers(4, 6)), 1, int(rng.integers(2, 4)))
        model = _make_block_model(rng, count, size=(8.0, 8.0, 8.0), grade_lo=0.1, grade_hi=1.5)
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * 512.0
        cu = model["columns"]["cu"].ravel()
        t_p = int(rng.integers(2, 4))
        h = ms.Horizon([1.0] * t_p, discount_rate=0.1)
        dests = _mill_waste()
        cap = float(tonnes.sum() / t_p * rng.uniform(0.8, 1.1))
        dbs = ms.schedule_openpit_dbs(
            arcs,
            h,
            dests,
            [ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * t_p)],
            block_model=model,
            seed=5000 + trial,
        )
        assert ms.OpenPitScheduleResult.from_json(dbs.to_json()) == dbs
        assert pickle.loads(pickle.dumps(dbs)) == dbs
        assert dbs.verify_balance() <= 1e-9
        pt_dbs = dbs.period_table()
        for t in range(t_p):
            sel = dbs.period == t
            assert float(pt_dbs["mined_tonnes"][t]) == pytest.approx(float(tonnes[sel].sum()), rel=1e-9)
            assert float(pt_dbs["mined_cu_metal"][t]) == pytest.approx(
                float((tonnes * cu)[sel].sum()), rel=1e-9
            )

        # 2) Stockpile & blending
        pile = ms.StockpileSpec("sp", "cu", num_bins=2, reclaim_cost_per_t=0.8, holding_cost_per_t=0.1)
        sp_caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[cap * 1.2] * t_p),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[cap * 0.65] * t_p),
        ]
        sp = ms.schedule_openpit_stockpiles_blending(
            arcs, h, dests, [pile], sp_caps, block_model=model, seed=5100 + trial
        )
        assert ms.StockpileScheduleResult.from_json(sp.to_json()) == sp
        assert pickle.loads(pickle.dumps(sp)) == sp
        assert sp.verify_balance() <= 1e-9
        pt_sp = sp.table()
        route = sp.routing_fractions
        for t in range(t_p):
            sel = sp.period == t
            assert float(pt_sp["mined_tonnes"][t]) == pytest.approx(float(tonnes[sel].sum()), rel=1e-9)
            assert float(pt_sp["mill_direct_tonnes"][t]) == pytest.approx(
                float((tonnes * route[:, 0])[sel].sum()), rel=1e-9
            )

        # 3) Underground strategic
        m_stopes = int(rng.integers(3, 6))
        s_tonnes = rng.uniform(500.0, 1500.0, size=m_stopes)
        s_au = rng.uniform(2.0, 6.0, size=m_stopes)
        s_fill = rng.uniform(150.0, 450.0, size=m_stopes)
        h_ug = ms.Horizon([1.0] * 4, discount_rate=0.1)
        levels = ms.LevelOpeningSpec([0], capital_cost=[1e4], access_metres=[100.0])
        ug_dests = _mill_waste(attr="au", net_price=40.0, processing_cost=10.0, mining_cost=2.0)
        ug = ms.schedule_underground_strategic(
            h_ug,
            levels,
            ug_dests,
            ms.UndergroundCapacity(hoisting_tonnes=[float(s_tonnes.sum() * 0.6)] * 4),
            stope_level=np.zeros(m_stopes, dtype=np.int64),
            stope_tonnes=s_tonnes,
            stope_attributes={"au": s_au},
            stope_backfill_m3=s_fill,
            seed=5200 + trial,
        )
        assert ms.UndergroundStrategicScheduleResult.from_json(ug.to_json()) == ug
        assert pickle.loads(pickle.dumps(ug)) == ug
        assert ug.verify() <= 1e-9
        pt_ug = ug.period_table()
        for t in range(4):
            sel = ug.stope_period == t
            assert float(pt_ug["hoisting_tonnes"][t]) == pytest.approx(float(s_tonnes[sel].sum()), rel=1e-9)
            assert float(pt_ug["mined_tonnes"][t]) == pytest.approx(float(s_tonnes[sel].sum()), rel=1e-9)

        # 4) Stochastic
        n_u, n_s = 5, 4
        st_tonnes = rng.uniform(80.0, 160.0, size=(n_u, n_s))
        st_cu = rng.uniform(0.1, 1.4, size=(n_u, n_s))
        st_rows = [
            ms.TargetDeviationRow(
                "mining",
                "total_tonnes",
                upper=[float(st_tonnes.sum(axis=0).mean() * 0.6)] * 2,
                surplus_penalty=3.0,
            )
        ]
        st = ms.schedule_stochastic(
            n_u,
            n_s,
            NO_ARCS,
            ms.Horizon([1.0, 1.0], discount_rate=0.1),
            dests,
            st_rows,
            tonnes=st_tonnes,
            realizations={"cu": st_cu},
            seed=5300 + trial,
        )
        assert ms.StochasticScheduleResult.from_json(st.to_json()) == st
        assert pickle.loads(pickle.dumps(st)) == st
        assert st.verify() <= 1e-9
        pt_st = st.table()
        for t in range(2):
            sel = st.period == t
            for sc in range(n_s):
                row_idx = t * n_s + sc
                assert float(pt_st["mined_tonnes"][row_idx]) == pytest.approx(
                    float(st_tonnes[sel, sc].sum()), rel=1e-9
                )
                mill_sel = sel & (st.destination_by_scenario[:, sc] == 0)
                assert float(pt_st["mill_metal"][row_idx]) == pytest.approx(
                    float((st_tonnes[:, sc] * st_cu[:, sc])[mill_sel].sum()), rel=1e-9
                )

    run_property("2b52599_conformance_roundtrip_tables", check, trials=20, seed=20261213)


# ---------------------------------------------------------------------------------------------
# 6. Commits 5fcb76c / 9471bc6: stochastic stockpile recourse, scenario subsets, fixed evaluation
# ---------------------------------------------------------------------------------------------


def test_bugfix_5fcb76c_9471bc6_stochastic_fixed_eval_and_scenario_subset() -> None:
    """Commits 5fcb76c / 9471bc6: Stochastic stockpile recourse, scenario subsets, and fixed evaluation.

    Across randomized stochastic models (both with and without stockpile recourse):
    - ``evaluate_fixed_schedule`` reproduces ``schedule_stochastic``'s ``objective``,
      ``expected_npv``, and ``period_cash_flow_by_scenario`` (plus bin closing tonnes when
      stockpiles are present), and
    - ``schedule_stochastic(..., scenarios=subset)`` matches manually slicing realizations and
      renormalizing scenario probabilities, while preserving only the subset's warnings.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        n = int(rng.integers(5, 8))
        s = int(rng.integers(4, 7))
        t_periods = int(rng.integers(2, 4))
        tonnes = rng.uniform(70.0, 150.0, size=(n, s))
        cu = rng.lognormal(np.log(0.6), 0.5, size=(n, s))
        raw_p = rng.uniform(0.2, 2.0, size=s)
        probs = raw_p / raw_p.sum()
        pairs = [(i, int(rng.integers(0, i))) for i in range(1, n) if rng.random() < 0.4]
        arcs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        horizon = ms.Horizon([1.0] * t_periods, discount_rate=0.1, geological_risk_rate=0.2)
        dests = _mill_waste(net_price=25.0, recovery=0.9, processing_cost=6.0, mining_cost=2.0)
        cap = float(tonnes.sum(axis=0).mean() / t_periods * 0.7)
        rows = [
            ms.TargetDeviationRow("mining", "total_tonnes", upper=[cap] * t_periods, surplus_penalty=3.0),
            ms.TargetDeviationRow(
                "milling", "ore_tonnes:mill", upper=[0.6 * cap] * t_periods, surplus_penalty=2.5
            ),
        ]
        use_stockpile = trial % 2 == 0
        piles = (
            [ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=0.5, holding_cost_per_t=0.1)]
            if use_stockpile
            else []
        )

        res = ms.schedule_stochastic(
            n,
            s,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            scenario_probabilities=probs,
            stockpiles=piles,
            seed=6000 + trial,
        )
        assert res.verify() <= 1e-9

        fixed = ms.evaluate_fixed_schedule(
            res.period,
            s,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            scenario_probabilities=probs,
            stockpiles=piles,
        )
        assert fixed.method == "fixed"
        assert fixed.verify() <= 1e-9
        assert fixed.objective == pytest.approx(res.objective, rel=1e-9, abs=1e-9)
        assert fixed.expected_npv == pytest.approx(res.expected_npv, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(
            fixed.period_cash_flow_by_scenario, res.period_cash_flow_by_scenario, rtol=1e-9, atol=1e-9
        )
        if use_stockpile:
            np.testing.assert_allclose(fixed.v_bin, res.v_bin, rtol=1e-9, atol=1e-9)
            np.testing.assert_allclose(
                fixed.v_true_of_binned_plan, res.v_true_of_binned_plan, rtol=1e-9, atol=1e-9
            )
            np.testing.assert_allclose(fixed.bin_closing_tonnes, res.bin_closing_tonnes, rtol=1e-9, atol=1e-9)

        # Scenario subset via API must match manually sliced realizations and renormalized probs.
        sub_k = int(rng.integers(2, s))
        subset = [int(idx) for idx in rng.choice(s, size=sub_k, replace=False)]
        all_warnings = [(k, "qc", f"note-{k}") for k in range(s)]
        sub_api = ms.schedule_stochastic(
            n,
            s,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes,
            realizations={"cu": cu},
            scenario_probabilities=probs,
            stockpiles=piles,
            scenarios=subset,
            scenario_warnings=all_warnings,
            seed=6100 + trial,
        )
        sub_probs = probs[subset] / probs[subset].sum()
        sub_manual = ms.schedule_stochastic(
            n,
            sub_k,
            arcs,
            horizon,
            dests,
            rows,
            tonnes=tonnes[:, subset],
            realizations={"cu": cu[:, subset]},
            scenario_probabilities=sub_probs,
            stockpiles=piles,
            seed=6100 + trial,
        )
        assert sub_api.scenario_ids.tolist() == subset
        assert sorted(k for k, _, _ in sub_api.scenario_warnings) == sorted(subset)
        np.testing.assert_array_equal(sub_api.period, sub_manual.period)
        assert sub_api.objective == pytest.approx(sub_manual.objective, rel=1e-9, abs=1e-9)
        np.testing.assert_allclose(
            sub_api.period_cash_flow_by_scenario,
            sub_manual.period_cash_flow_by_scenario,
            rtol=1e-9,
            atol=1e-9,
        )

    run_property("5fcb76c_9471bc6_stochastic_eval_subset", check, trials=30, seed=20261214)


# ---------------------------------------------------------------------------------------------
# 7. Commit fee479a: capacity probing, Diamond cuts, and restricted MILPs for stockpiles
# ---------------------------------------------------------------------------------------------


def test_bugfix_fee479a_probing_and_diamond_cuts_tighten_openpit_lp() -> None:
    """Commit fee479a: Capacity probing and Diamond cuts on open-pit DBS LP relaxations.

    Across randomized 2D and 3D open-pit models with ``capacity_probing=True, diamond_cuts=True``:
    - ``lp_upper_bound(cuts) <= lp_upper_bound(plain) + 1e-6``,
    - ``cuts.npv <= cuts.lp_upper_bound + 1e-6`` and ``plain.npv <= cuts.lp_upper_bound + 1e-6``,
    - ``cuts.verify_balance() <= 1e-9``.
    """

    def check(rng: np.random.Generator, trial: int) -> None:
        is_3d = trial % 2 == 1
        nx = int(rng.integers(4, 7))
        ny = 2 if is_3d else 1
        nz = int(rng.integers(3, 5))
        count = (nx, ny, nz)
        model = _make_block_model(rng, count, size=(3.0, 3.0, 3.0), grade_lo=0.1, grade_hi=1.6)
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * 27.0
        t_periods = int(rng.integers(3, 5))
        horizon = ms.Horizon([1.0] * t_periods, discount_rate=float(rng.uniform(0.08, 0.15)))
        dests = _mill_waste()
        mine_cap = float(tonnes.sum() / t_periods * rng.uniform(0.55, 0.85))
        mill_cap = float(mine_cap * rng.uniform(0.5, 0.85))
        caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[mine_cap] * t_periods),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[mill_cap] * t_periods),
        ]
        sinking = int(rng.integers(1, 3)) if rng.random() < 0.4 else None

        plain = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            dests,
            caps,
            block_model=model,
            sinking_rate_benches_per_period=sinking,
            exact_threshold_block_periods=0,
            bz_rel_tol=1e-8,
            seed=7000 + trial,
        )
        cuts = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            dests,
            caps,
            block_model=model,
            sinking_rate_benches_per_period=sinking,
            exact_threshold_block_periods=0,
            bz_rel_tol=1e-8,
            capacity_probing=True,
            diamond_cuts=True,
            seed=7000 + trial,
        )
        assert cuts.lp_upper_bound <= plain.lp_upper_bound + 1e-6
        assert cuts.npv <= cuts.lp_upper_bound + 1e-6
        assert plain.npv <= cuts.lp_upper_bound + 1e-6
        assert cuts.verify_balance() <= 1e-9
        _check_openpit_precedence(np.asarray(cuts.period), arcs)

    run_property("fee479a_probing_diamond_cuts", check, trials=20, seed=20261216)


def test_bugfix_fee479a_restricted_milp_stockpile_schedules() -> None:
    """Commit fee479a: Restricted MILPs for grade-binned stockpile & blending schedules.

    Across randomized stockpile schedules with every ``restricted_milp`` mode and positive
    ``milp_node_limit``:
    - ``verify_balance() <= 1e-9``,
    - ``v_bin <= lp_upper_bound + 1e-6``,
    - ``v_bin`` is at least the plain rounding baseline, and precedence holds.
    """
    modes = ("time_window", "one_dest", "stockpile_dest", "waste_dest")

    def check(rng: np.random.Generator, trial: int) -> None:
        nx = int(rng.integers(4, 6))
        nz = int(rng.integers(2, 4))
        count = (nx, 1, nz)
        model = _make_block_model(rng, count, size=(3.0, 3.0, 3.0), grade_lo=0.1, grade_hi=1.6)
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * 27.0
        t_periods = int(rng.integers(2, 4))
        horizon = ms.Horizon([1.0] * t_periods, discount_rate=0.1)
        dests = _mill_waste()
        pile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=0.8, holding_cost_per_t=0.1)
        mine_cap = float(tonnes.sum() / t_periods * rng.uniform(0.75, 1.05))
        mill_cap = float(mine_cap * rng.uniform(0.45, 0.75))
        caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[mine_cap] * t_periods),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[mill_cap] * t_periods),
        ]
        blending = [ms.BlendingConstraint("mill", "cu", min_grade=0.35)] if rng.random() < 0.5 else []

        plain = ms.schedule_openpit_stockpiles_blending(
            arcs, horizon, dests, [pile], caps, blending, block_model=model, seed=7500 + trial
        )
        mode = modes[trial % len(modes)]
        node_limit = int(rng.integers(200, 800))
        res = ms.schedule_openpit_stockpiles_blending(
            arcs,
            horizon,
            dests,
            [pile],
            caps,
            blending,
            block_model=model,
            restricted_milp=mode,
            milp_node_limit=node_limit,
            seed=7500 + trial,
        )
        _check_openpit_precedence(np.asarray(res.period), arcs)
        assert res.verify_balance() <= 1e-9
        assert res.v_bin <= res.lp_upper_bound + 1e-6
        assert res.v_bin >= plain.v_bin - 1e-6 * max(1.0, abs(plain.v_bin))
        assert res.milp_status in ("optimal", "node_limit", "infeasible")

    run_property("fee479a_restricted_milp_stockpiles", check, trials=30, seed=20261217)


# ---------------------------------------------------------------------------------------------
# 8. Commit a277019: fix(build): refresh the cached wheel before test-wheel installs it
# ---------------------------------------------------------------------------------------------


def test_bugfix_a277019_mise_test_wheel_refreshes_cached_package() -> None:
    """Commit a277019: fix(build): refresh the cached wheel before test-wheel installs it.

    Guards ``mise.toml``'s ``test-wheel`` task so ``--refresh-package minescheduling`` is never
    accidentally dropped and stale cached wheels in uv's cache are never silently tested.
    """
    mise_path = ROOT / "mise.toml"
    assert mise_path.is_file(), f"expected {mise_path} to exist"
    config = tomllib.loads(mise_path.read_text(encoding="utf-8"))
    test_wheel = config["tasks"]["test-wheel"]
    run_cmd = test_wheel["run"]
    assert isinstance(run_cmd, str)
    assert "--refresh-package" in run_cmd, "mise.toml test-wheel task must pass --refresh-package"
    assert "'--refresh-package', 'minescheduling'" in run_cmd or "--refresh-package minescheduling" in run_cmd
    assert run_cmd.index("--refresh-package") < run_cmd.index("--find-links")


# ---------------------------------------------------------------------------------------------
# 9. Literature audit regressions (Lane Eq. 6.26b, BZ overburden big-M, global stockpile bound,
#    non-uniform horizon cumulative-time cure lag)
# ---------------------------------------------------------------------------------------------


def test_audit_p0_1_lane_refinery_bottleneck_hustrulid_eq_6_26b() -> None:
    """P0-1: Lane mill-refinery pairwise rule follows Hustrulid Eq. (6.26b) and clamps
    unconstrained balancing cut-offs to 0.0."""
    stages = 8
    grades_row = [0.25, 0.50, 0.90, 1.40, 2.00]
    tonnes = np.full((stages, len(grades_row)), 20.0)
    grades = np.tile(grades_row, (stages, 1))
    for mill_cap in (float("inf"), 90.0, 120.0):
        cfg = ms.LaneConfig(
            price=10.0,
            selling_cost=1.0,
            milling_cost_per_t=2.0,
            mining_cost_per_t=0.5,
            fixed_cost_per_year=20.0,
            recovery=1.0,
            mining_capacity_tpy=100.0,
            milling_capacity_tpy=mill_cap,
            refining_capacity_py=30.0,
            discount_rate=0.10,
        )
        res = ms.optimize_lane_cutoffs(tonnes, grades, cfg, num_reserve_steps=stages)
        assert res.npv_lane_fixed_point > res.npv_breakeven + 80.0
        assert res.npv_lane_fixed_point <= res.npv_dp + 1e-9
        assert res.cutoff_lane[0] > 0.55
        assert res.ghk[0] == 0.0


def test_audit_p0_2_bz_hard_lower_limit_under_heavy_overburden() -> None:
    """P0-2: Core BZ hard lower-limit big-M accounts for zero-consumption overburden blocks."""
    dests = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=1.0,
            net_price=10.0,
            processing_cost_per_t=0.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]
    # Block 0: 100,000 t waste (-200,000, q_mill = 0). Block 1: 10 t ore (+20, q_mill = 10).
    res = ms.schedule_openpit_dbs(
        np.array([[1, 0]], dtype=np.int64),
        ms.Horizon([1.0], discount_rate=0.10),
        dests,
        [ms.CapacityLimit("mill", "destination_tonnes:mill", upper=[10.0], lower=[10.0])],
        coords=np.array([[0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]),
        tonnes=np.array([100_000.0, 10.0]),
        attributes={"cu": np.array([0.0, 0.40])},
    )
    want = (-200_000.0 + 20.0) / 1.1
    np.testing.assert_allclose(res.lp_fractions, [[1.0], [1.0]], atol=1e-9)
    assert res.lp_upper_bound == pytest.approx(want, rel=1e-9)
    assert res.master_lower_bound == pytest.approx(want, rel=1e-9)
    assert res.npv == pytest.approx(want, rel=1e-9)


def test_audit_p1_1_stockpile_lp_upper_bound_bounds_true_and_mixed_values() -> None:
    """P1-1: StockpileSchedule.lp_upper_bound uses optimistic bin edges when stockpiles exist,
    so v_bin <= v_true_of_binned_plan <= v_mix <= v_mix_upper_bound <= lp_upper_bound."""
    dests = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.88,
            net_price=60.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]
    res = ms.schedule_openpit_stockpiles_blending(
        np.array([[0, 1]], dtype=np.int64),
        ms.Horizon([1.0, 1.0], discount_rate=0.10),
        dests,
        [ms.StockpileSpec("lg", "cu", num_bins=1, min_grade=0.4, reclaim_cost_per_t=0.6)],
        [
            ms.CapacityLimit("mining", "total_tonnes", upper=[2000.0, 0.0]),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1000.0, 1000.0]),
        ],
        coords=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 10.0]]),
        tonnes=np.array([1000.0, 1000.0, 1000.0]),
        attributes={"cu": np.array([2.0, 1.5, 0.45])},
        run_mixing_pass=True,
    )
    assert res.v_mix is not None
    tol = 1e-7 * max(1.0, abs(res.lp_upper_bound))
    assert res.v_bin <= res.v_true_of_binned_plan + tol
    assert res.v_true_of_binned_plan <= res.v_mix + tol
    assert res.v_mix <= res.v_mix_upper_bound + tol
    assert res.v_true_of_binned_plan <= res.lp_upper_bound + tol
    assert res.v_mix <= res.lp_upper_bound + tol


def test_audit_p1_3_strategic_nonuniform_horizon_cure_lag_days() -> None:
    """P1-3: stope_cure_lag_days uses cumulative Horizon.period_years instead of min(period_years)."""
    horizon = ms.Horizon([0.1, 0.5, 1.0, 1.0, 1.0], discount_rate=0.10)
    levels = ms.LevelOpeningSpec([0], capital_cost=[1e5], access_metres=[200.0])
    res = ms.schedule_underground_strategic(
        horizon,
        levels,
        _mill_waste(attr="au", net_price=40.0, processing_cost=10.0, mining_cost=2.0),
        ms.UndergroundCapacity(),
        stope_level=[0, 0],
        stope_tonnes=[10_000.0, 10_000.0],
        stope_attributes={"au": np.array([5.0, 4.0])},
        stope_backfill_m3=[3000.0, 3000.0],
        stope_cure_lag_days=[60.0, 60.0],
        shared_stope_faces=[[0, 1]],
    )
    assert res.stope_period.tolist() == [0, 3]
    assert res.fill_period.tolist() == [1, 4]
    assert res.verify() <= 1e-9

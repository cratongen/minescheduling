"""Phases from realization ensembles and stochastic schedules, the exact width MIP, emptied
phases, width-loss value, and the designed-phase and nested-shell benchmark (issue L07).

Invariants: the mean expected extraction time never decreases down an arc and gives closed,
nested phases; both width modes keep closure, nesting, deferral without expansion, and the
minimum bench widths; phase tonnes plus width loss equal the in-horizon tonnes; and on each
designed set the phase-bench NPV stays below the DBS LP bound while tonnes and metal close.
"""

from __future__ import annotations

import itertools
import pickle

import minescheduling as ms
import numpy as np
import pytest

T = 4
REL = 1e-9


def _mill_waste():
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.88,
            net_price=40.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]


def _caps(mine=35000.0, mill=20000.0, periods=T):
    return [
        ms.CapacityLimit("mining", "total_tonnes", upper=[mine] * periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[mill] * periods),
    ]


def _section(seed):
    model = ms.datasets.synthetic_section(14, 5, seed=seed, block_size=(10.0, 10.0, 10.0))
    return model, ms.datasets.cone_arcs(model["count"]), ms.Horizon([1.0] * T, discount_rate=0.10)


def _closed(mask, arcs):
    return bool(np.all(~mask[arcs[:, 0]] | mask[arcs[:, 1]]))


def _min_run(mask_3d):
    """Shortest run along x of True cells on any (z, y) row."""
    shortest = mask_3d.shape[2] + 1
    for row in mask_3d.reshape(-1, mask_3d.shape[2]):
        run = 0
        for v in [*row, False]:
            if v:
                run += 1
            elif run:
                shortest, run = min(shortest, run), 0
    return shortest


def _check_design(design, tbar, tonnes, value, arcs, shape, w_pb, w_m):
    """Closure, nesting, deferral only, bench widths in blocks, and tonnes and value balance."""
    n = len(tbar)
    parent = np.asarray(design.parent_phase)
    k_all = len(design.thresholds)
    assert design.num_phases == len(parent) == k_all - len(design.empty_phases)
    assert sorted(set(parent.tolist()) | set(design.empty_phases.tolist())) == list(range(k_all))
    phase = np.asarray(design.phase_id)
    assert set(np.unique(phase[phase >= 0]).tolist()) == set(range(design.num_phases)), "a phase is empty"
    clustered = np.where(phase >= 0, parent[phase], -1)
    keep = tbar <= T + 0.5
    raw = np.where(keep, np.searchsorted(design.thresholds, np.floor(tbar * 100.0 + 0.5) / 100.0), -1)
    prev = np.zeros(n, dtype=bool)
    for k in range(k_all):
        cum = (clustered >= 0) & (clustered <= k)
        assert _closed(cum, arcs), f"phase {k} is not precedence-closed"
        assert np.all(cum | ~prev), f"phase {k} is not nested"
        assert np.all(~cum | ((raw >= 0) & (raw <= k)) | prev), f"phase {k} expanded"
        inc = (clustered == k).reshape(shape)
        if inc.any():
            assert _min_run(inc) >= w_pb, f"phase {k} increment narrower than {w_pb} blocks"
            assert _min_run(cum.reshape(shape)) >= w_m, f"pit {k} narrower than {w_m} blocks"
        prev = cum
    lost = keep & (phase < 0)
    assert float(np.sum(design.phase_tonnes)) + design.width_loss_tonnes == pytest.approx(
        float(tonnes[keep].sum()), rel=1e-12
    )
    assert design.width_loss_tonnes == pytest.approx(float(tonnes[lost].sum()), rel=1e-12, abs=1e-9)
    assert design.width_loss_value == pytest.approx(float(value[lost].sum()), rel=1e-9, abs=1e-6)
    for k in range(design.num_phases):
        assert design.phase_tonnes[k] == pytest.approx(float(tonnes[phase == k].sum()), rel=1e-12)


@pytest.mark.parametrize("exact", [False, True], ids=["opening", "exact_mip"])
def test_width_modes_keep_closure_nesting_widths_and_balance(exact):
    for seed in range(6):
        model, arcs, horizon = _section(500 + seed)
        res = ms.schedule_openpit_dbs(
            arcs,
            horizon,
            _mill_waste(),
            _caps(),
            block_model=model,
            exact_threshold_block_periods=0,
            seed=seed,
        )
        tbar, tonnes, value = res.expected_extraction_time, res.tonnes, res.value
        for w_pb in (2, 3):
            design = ms.generate_schedule_phases(
                res,
                arcs,
                block_model=model,
                min_mining_width_m=20.0,
                min_pushback_width_m=10.0 * w_pb,
                phase_tonnes_bounds=(0.2, 4.0),
                exact_width_mip=exact,
            )
            _check_design(design, tbar, tonnes, value, arcs, (5, 1, 14), w_pb, 2)
            assert design.width_mip_optimal is (True if exact else None)
            assert ms.PhaseDesignResult.from_json(design.to_json()) == design


def test_exact_width_mip_defers_by_assignment_cost():
    """On seed 505 the clustered phase 0 holds blocks at t = 1.0 and 1.9 (mean 1.72) and phase 1
    sits at t = 2.0. Keeping a 1.9 block costs |1.9 - 1.72| per tonne, deferring it |1.9 - 2.0|,
    so the MIP defers all of phase 0 where the opening keeps three blocks. The emptied phase is
    reported and dropped."""
    model, arcs, horizon = _section(505)
    res = ms.schedule_openpit_dbs(
        arcs, horizon, _mill_waste(), _caps(), block_model=model, exact_threshold_block_periods=0, seed=5
    )
    kw = {
        "block_model": model,
        "min_mining_width_m": 20.0,
        "min_pushback_width_m": 20.0,
        "phase_tonnes_bounds": (0.2, 4.0),
    }
    opened = ms.generate_schedule_phases(res, arcs, **kw)
    exact = ms.generate_schedule_phases(res, arcs, exact_width_mip=True, **kw)
    assert 0 not in opened.empty_phases.tolist()
    assert 0 in exact.empty_phases.tolist()
    assert np.count_nonzero(opened.phase_id != exact.phase_id) > 0


def test_split_components_skip_emptied_phases():
    model, arcs, horizon = _section(502)
    res = ms.schedule_openpit_dbs(
        arcs, horizon, _mill_waste(), _caps(), block_model=model, exact_threshold_block_periods=0, seed=2
    )
    kw = {
        "block_model": model,
        "min_mining_width_m": 20.0,
        "min_pushback_width_m": 30.0,
        "phase_tonnes_bounds": (0.2, 4.0),
    }
    whole = ms.generate_schedule_phases(res, arcs, **kw)
    split = ms.generate_schedule_phases(res, arcs, split_components=True, **kw)
    assert len(whole.empty_phases) > 0
    np.testing.assert_array_equal(split.empty_phases, whole.empty_phases)
    assert not set(split.parent_phase.tolist()) & set(whole.empty_phases.tolist())
    for ph in whole.empty_phases:
        assert len(whole.component_tonnes[ph]) == 0
    with pytest.raises(ms.InvalidInput, match="no block in any"):
        ms.generate_schedule_phases(
            res, arcs, block_model=model, min_mining_width_m=150.0, min_pushback_width_m=150.0
        )


def _realizations(model, arcs, horizon, count, seed):
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(count):
        m = {**model, "columns": {**model["columns"]}}
        m["columns"]["cu"] = model["columns"]["cu"] * rng.lognormal(
            0.0, 0.4, size=model["columns"]["cu"].shape
        )
        runs.append(
            ms.schedule_openpit_dbs(
                arcs,
                horizon,
                _mill_waste(),
                _caps(),
                block_model=m,
                exact_threshold_block_periods=0,
                seed=seed,
            )
        )
    return runs


def test_ensemble_mean_tbar_phases_are_closed():
    model, arcs, horizon = _section(1040)
    runs = _realizations(model, arcs, horizon, 3, 11)
    tbar = np.mean([r.expected_extraction_time for r in runs], axis=0)
    assert np.all(tbar[arcs[:, 0]] >= tbar[arcs[:, 1]] - 1e-12)
    kw = {"block_model": model, "min_mining_width_m": 20.0, "min_pushback_width_m": 20.0}
    design = ms.generate_schedule_phases(runs, arcs, **kw)
    value = np.mean([r.value for r in runs], axis=0)
    _check_design(design, tbar, runs[0].tonnes, value, arcs, (5, 1, 14), 2, 2)
    assert np.all(design.phase_id[tbar > T + 0.5] == -1)
    assert design.v_lp == pytest.approx(np.mean([r.lp_upper_bound for r in runs]), rel=1e-12)
    assert design.v_dbs == pytest.approx(np.mean([r.npv for r in runs]), rel=1e-12)
    for v in (design.v_sd_undesigned, *design.v_sd_undesigned_k_pm1):
        assert np.isnan(v) or v <= design.v_lp + 1e-6 * abs(design.v_lp)
    assert not np.isnan(design.v_sd_undesigned)
    # One run in a list is the run itself.
    assert ms.generate_schedule_phases([runs[0]], arcs, **kw) == ms.generate_schedule_phases(
        runs[0], arcs, **kw
    )
    other = ms.datasets.synthetic_section(14, 5, seed=7, block_size=(12.0, 12.0, 12.0))
    other_res = _realizations(other, arcs, horizon, 1, 3)[0]
    with pytest.raises(ms.InvalidInput, match="schedule 1 has"):
        ms.generate_schedule_phases([runs[0], other_res], arcs, **kw)
    with pytest.raises(ms.InvalidInput, match="dbs_result"):
        ms.generate_schedule_phases([], arcs, **kw)


def _stochastic(evaluate=False):
    nx, nz, s = 10, 5, 6
    n = nx * nz
    arcs = np.array(
        [
            (k * nx + i, (k - 1) * nx + i + d)
            for k in range(1, nz)
            for i in range(nx)
            for d in (-1, 0, 1)
            if 0 <= i + d < nx
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(2026)
    # A rich pod in the west and poor rock in the east, so the LP mines the west early.
    pod = np.where(np.tile(np.arange(nx), nz) < 4, 2.5, 0.3)
    cu = ((0.25 + 0.12 * np.repeat(np.arange(nz), nx)) * pod)[:, None] * rng.lognormal(0.0, 0.5, size=(n, s))
    tonnes = np.full(n, 1000.0)
    horizon = ms.Horizon([1.0] * T, discount_rate=0.08)
    dests = [
        ms.DestinationRule(
            "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=60.0, processing_cost_per_t=12.0
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
    ]
    rows = [ms.TargetDeviationRow("mining", "total_tonnes", upper=[14000.0] * T, surplus_penalty=50.0)]
    res = ms.schedule_stochastic(
        n,
        s,
        arcs,
        horizon,
        dests,
        rows,
        tonnes=tonnes,
        realizations={"cu": cu},
        exact_threshold_unit_periods=0,
        seed=42,
    )
    if evaluate:
        res = ms.evaluate_fixed_schedule(
            res.period, s, horizon, dests, rows, tonnes=tonnes, realizations={"cu": cu}
        )
    return res, arcs, tonnes, (nx, 1, nz)


def test_stochastic_first_stage_tbar_phases_are_closed():
    res, arcs, tonnes, grid = _stochastic()
    tbar = 1.0 + np.sum(1.0 - res.lp_fractions, axis=1)
    assert np.all(tbar[arcs[:, 0]] >= tbar[arcs[:, 1]] - 1e-12)
    kw = {
        "grid_dims": grid,
        "block_size": (10.0, 10.0, 10.0),
        "min_mining_width_m": 20.0,
        "min_pushback_width_m": 20.0,
    }
    design = ms.generate_schedule_phases(res, arcs, tonnes=tonnes, **kw)
    _check_design(design, tbar, tonnes, res.expected_value, arcs, (5, 1, 10), 2, 2)
    assert len(design.thresholds) > 1
    assert design.v_lp == res.lp_upper_bound and design.v_dbs == res.objective
    assert np.isnan(design.v_sd_undesigned) and np.all(np.isnan(design.v_sd_undesigned_k_pm1))
    with pytest.raises(ms.InvalidInput, match="tonnes"):
        ms.generate_schedule_phases(res, arcs, **kw)
    with pytest.raises(ms.InvalidInput, match="centroids"):
        ms.generate_schedule_phases(
            res, arcs, tonnes=tonnes, min_mining_width_m=20.0, min_pushback_width_m=20.0
        )
    evaluated, *_ = _stochastic(evaluate=True)
    with pytest.raises(ms.InvalidInput, match="evaluated"):
        ms.generate_schedule_phases(evaluated, arcs, tonnes=tonnes, **kw)


def _check_path(sched, blocks, fraction, tonnes, cu, arcs, total):
    """Designed-set tonnes, precedence on the kept arcs, and closed mass and metal balance."""
    sub = sched.tonnes
    np.testing.assert_allclose(sub, fraction[blocks] * tonnes[blocks], rtol=1e-12)
    assert float(sub.sum()) == pytest.approx(total, rel=1e-12)
    np.testing.assert_allclose(sched.attribute("cu"), cu[blocks], rtol=0.0)
    index = np.full(len(tonnes), -1)
    index[blocks] = np.arange(len(blocks))
    kept = arcs[(index[arcs[:, 0]] >= 0) & (index[arcs[:, 1]] >= 0)]
    period = sched.period
    i, j = index[kept[:, 0]], index[kept[:, 1]]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
    table = sched.period_table()
    mill = sched.destination_names.index("mill")
    for t in range(sched.num_periods):
        s = period == t
        assert table["mined_tonnes"][t] == pytest.approx(float(sub[s].sum()), rel=REL, abs=1e-9)
        assert table["mill_cu_metal"][t] == pytest.approx(
            float((sub * cu[blocks])[s & (sched.destination == mill)].sum()), rel=REL, abs=1e-9
        )
    assert float(np.sum(table["mined_tonnes"])) + float(sub[period < 0].sum()) == pytest.approx(
        total, rel=1e-12
    )
    assert sched.verify_balance() <= REL


def test_designed_and_nested_shell_benchmark():
    model, arcs, horizon = _section(1040)
    res = ms.schedule_openpit_dbs(
        arcs, horizon, _mill_waste(), _caps(), block_model=model, exact_threshold_block_periods=0, seed=1040
    )
    design = ms.generate_schedule_phases(
        res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0
    )
    rng = np.random.default_rng(1059)
    fraction = rng.uniform(0.6, 1.0, size=res.num_blocks)
    inside = np.flatnonzero(design.phase_id >= 0)
    fraction[inside[len(inside) // 2]] = 0.0  # the design removes one block
    # Nested stand-in for shells: the cumulative period sets of the block schedule.
    shells = np.asarray(res.period, dtype=np.int32)
    bench = ms.benchmark_designed_phases(
        res, arcs, design.phase_id, shells, design_fraction=fraction, bench_lag=1
    )
    tol = 1e-6 * max(1.0, abs(bench.v_lp_design))
    assert bench.v_sd <= bench.v_lp_design + tol
    assert bench.v_ns <= bench.v_lp_design_ns + 1e-6 * max(1.0, abs(bench.v_lp_design_ns))
    assert bench.v_lp == res.lp_upper_bound
    assert bench.design_effect == pytest.approx(bench.v_lp_design - bench.v_lp, rel=1e-12)
    blocks = np.flatnonzero((design.phase_id >= 0) & (fraction > 0))
    np.testing.assert_array_equal(bench.design_blocks, blocks)
    np.testing.assert_array_equal(bench.nested_shell_blocks, np.flatnonzero(shells >= 0))
    cu = model["columns"]["cu"].ravel()
    total = float((fraction * res.tonnes)[blocks].sum())
    assert bench.design_tonnes == pytest.approx(total, rel=1e-12)
    _check_path(bench.design_schedule, blocks, fraction, res.tonnes, cu, arcs, total)
    ns_blocks = bench.nested_shell_blocks
    ns_total = float(res.tonnes[ns_blocks].sum())
    _check_path(
        bench.nested_shell_schedule, ns_blocks, np.ones(res.num_blocks), res.tonnes, cu, arcs, ns_total
    )
    # A closed design set whole: every schedule on it is a schedule of the full set.
    whole = ms.benchmark_designed_phases(res, arcs, design.phase_id, shells)
    assert whole.design_effect <= 1e-6 * max(1.0, abs(whole.v_lp))
    assert whole.v_sd <= whole.v_lp_design + tol
    assert ms.PhaseBenchmarkResult.from_json(bench.to_json()) == bench
    assert pickle.loads(pickle.dumps(bench)) == bench
    with pytest.raises(ms.InvalidInput, match=r"outside \[0, 1\]"):
        ms.benchmark_designed_phases(res, arcs, design.phase_id, shells, design_fraction=fraction + 0.5)
    with pytest.raises(ms.InvalidInput, match="no block"):
        ms.benchmark_designed_phases(res, arcs, np.full(res.num_blocks, -1, dtype=np.int32), shells)
    with pytest.raises(ms.InvalidInput, match="below -1"):
        ms.benchmark_designed_phases(res, arcs, design.phase_id - 5, shells)


def test_design_set_bound_against_enumeration():
    """Test 13 of the conformance specification: on random 2 x 5 sections with one block removed
    by design, the panel schedule on B_D is at most the best block schedule on B_D, found by
    enumerating every period assignment."""
    nx, nz, periods, cap = 5, 2, 2, 4
    model = ms.datasets.synthetic_section(nx, nz, seed=0, block_size=(10.0, 10.0, 10.0))
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0] * periods, discount_rate=0.10)
    rng = np.random.default_rng(1059)
    n = nx * nz
    phase = np.array([0 if x < 3 else 1 for z in range(nz) for x in range(nx)], dtype=np.int32)
    every = np.array(list(itertools.product(range(periods + 1), repeat=n)))  # period index, periods = unmined
    for _ in range(5):
        cu = rng.uniform(0.0, 2.5, size=(nz, 1, nx))
        model["columns"]["cu"] = cu
        model["columns"]["density"] = np.full((nz, 1, nx), 2.5)
        caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[cap * 2500.0] * periods)]
        res = ms.schedule_openpit_dbs(arcs, horizon, _mill_waste(), caps, block_model=model, seed=1)
        fraction = np.ones(n)
        fraction[rng.integers(0, n)] = 0.0
        bench = ms.benchmark_designed_phases(res, arcs, phase, phase, design_fraction=fraction, bench_lag=0)
        keep = fraction > 0
        ok = np.all(every[:, ~keep] == periods, axis=1)
        for i, j in arcs:
            if keep[i] and keep[j]:
                ok &= every[:, j] <= every[:, i]
        for t in range(periods):
            ok &= np.sum(every == t, axis=1) <= cap
        df = np.append(1.1 ** -np.asarray(horizon.cumulative_years), 0.0)
        best = float(np.max((df[every[ok]] * res.value[None, :]).sum(axis=1)))
        assert bench.v_sd <= best + 1e-6 * max(1.0, abs(best))
        assert best <= bench.v_lp_design + 1e-6 * max(1.0, abs(best))

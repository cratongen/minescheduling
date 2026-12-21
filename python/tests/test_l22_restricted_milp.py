"""L22: restricted MILPs for schedules with blending (LP time windowing and the 1-Dest
models of Rudge, Hill, Place and Poblete, Strategic Mine Planning 2026, pp. 489-491), and
capacity probing and Diamond cuts for the LP relaxation of block and bench schedules.

The five clusters have the structure of the source's Fig 6 with numbers of our own: no
rounding and no fixed-destination model finds a schedule, and time windowing finds the
best one, which is checked here against every assignment of the clusters to periods. The
bench models are cut from seeded sections. Every plan is checked in NumPy: precedence, the
limits, the head-grade floor, the balance and the LP bound. The tightened LP bounds are
checked against the best panel schedule by enumeration."""

from __future__ import annotations

import itertools
import json
import os
import pickle
import subprocess
import sys

import minescheduling as ms
import numpy as np
import pytest

MODES = ("time_window", "one_dest", "stockpile_dest", "waste_dest")


def _dests():
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.9,
            net_price=40.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]


# Clusters A, B, C on top, E under the three, D beside them with sulphur and no copper.
TONNES = np.array([1000.0, 1000.0, 1000.0, 500.0, 1000.0])
SULPHUR = np.array([2.0, 2.0, 2.0, 8.0, 6.0])
NEEDS = np.array([[4, 0], [4, 1], [4, 2]])


def _five(**kw):
    return ms.schedule_openpit_stockpiles_blending(
        NEEDS,
        ms.Horizon([1.0] * 3, discount_rate=0.10),
        _dests(),
        [],
        [
            ms.CapacityLimit("mining", "total_tonnes", upper=[2500.0] * 3),
            ms.CapacityLimit(
                "mill feed", "destination_tonnes:mill", upper=[None] * 3, lower=[1000.0, 1000.0, None]
            ),
        ],
        [ms.BlendingConstraint("mill", "s", min_grade=3.0)],
        coords=np.array([[0.0, 0, 10], [10, 0, 10], [20, 0, 10], [30, 0, 10], [10, 0, 0]]),
        tonnes=TONNES,
        attributes={"cu": np.array([1.0, 1.0, 1.0, 0.0, 3.0]), "s": SULPHUR},
        **kw,
    )


def test_time_windowing_finds_the_best_schedule_where_fixed_destinations_find_none():
    # Thresholds round the extraction before any destination is picked: no schedule.
    with pytest.raises(ms.InfeasibleSchedule):
        _five()
    # The LP never mines D, so the 1-Dest models send it to waste: no feed at grade in year 1.
    for mode in ("one_dest", "waste_dest", "stockpile_dest"):
        with pytest.raises(ms.InfeasibleSchedule):
            _five(restricted_milp=mode)
    res = _five(restricted_milp="time_window")
    assert (res.method, res.milp_status) == ("milp_time_window", "optimal")
    assert res.toposort_threshold is None and res.toposort_variant is None

    # Every assignment of the five clusters to a period or to none, routed by the LP.
    best = -np.inf
    for period in itertools.product(range(-1, 3), repeat=5):
        try:
            best = max(best, _five(period=np.array(period, dtype=np.int32)).v_bin)
        except (ms.InvalidInput, ms.InfeasibleSchedule):
            continue
    assert res.v_bin == pytest.approx(best, rel=1e-9)
    assert res.v_bin <= res.lp_upper_bound * (1 + 1e-9)

    period, to_mill = np.asarray(res.period), TONNES * res.routing_fractions[:, 0]
    assert np.all(period[NEEDS[:, 1]] <= period[4]) and np.all(period >= 0)
    for t in range(2):
        mined = period == t
        assert TONNES[mined].sum() <= 2500.0 * (1 + 1e-9)
        assert to_mill[mined].sum() >= 1000.0 * (1 - 1e-9)
        assert (to_mill * SULPHUR)[mined].sum() >= 3.0 * to_mill[mined].sum() * (1 - 1e-9)
    assert period[3] == 0 and to_mill[3] == pytest.approx(400.0)  # D lifts two top clusters
    assert res.verify_balance() <= 1e-9
    assert _five(restricted_milp="time_window") == res
    assert ms.StockpileScheduleResult.from_json(res.to_json()) == res
    assert pickle.loads(pickle.dumps(res)).milp_status == "optimal"


NX, NZ, PHASES, T, SEED, FLOOR = 30, 6, 10, 6, 22, 0.6


def _section():
    model = ms.datasets.synthetic_section(NX, NZ, seed=SEED)
    iz, ix = (a.ravel() for a in np.meshgrid(np.arange(NZ), np.arange(NX), indexing="ij"))
    tonnes = model["columns"]["density"].ravel() * 1000.0
    phase = (ix * PHASES // NX).astype(np.int32)
    return model, ms.datasets.cone_arcs(model["count"]), tonnes, phase, NZ - 1 - iz


def _caps(tonnes, periods=T):
    mining, milling = 1.3 * tonnes.sum() / periods, 0.5 * tonnes.sum() / periods
    return (
        mining,
        milling,
        [
            ms.CapacityLimit("mining", "total_tonnes", upper=[mining] * periods),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[milling] * periods),
        ],
    )


def _panels():
    """The (phase, bench) panels of the section as units at their mean grade."""
    model, block_arcs, tonnes, phase, bench = _section()
    panel = phase * NZ + bench
    panel_tonnes = np.bincount(panel, tonnes)
    cu = np.bincount(panel, tonnes * model["columns"]["cu"].ravel()) / panel_tonnes
    arcs = np.unique(np.stack([panel[block_arcs[:, 0]], panel[block_arcs[:, 1]]], axis=1), axis=0)
    coords = np.array([[30.0 * (u // NZ), 0.0, -10.0 * (u % NZ)] for u in range(panel_tonnes.size)])
    return arcs[arcs[:, 0] != arcs[:, 1]], coords, panel_tonnes, cu


def _benches(**kw):
    arcs, coords, tonnes, cu = _panels()
    return ms.schedule_openpit_stockpiles_blending(
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        _dests(),
        [ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=1.0)],
        _caps(tonnes)[2],
        [ms.BlendingConstraint("mill", "cu", min_grade=FLOOR)],
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": cu},
        **kw,
    )


def _check_benches(res):
    """Precedence, both limits, the head-grade floor at true grades, the balance, the bound."""
    arcs, _, tonnes, cu = _panels()
    mining, milling, _ = _caps(tonnes)
    period = np.asarray(res.period)
    mined = period[arcs[:, 0]] >= 0
    assert np.all(period[arcs[:, 1]][mined] >= 0)
    assert np.all(period[arcs[:, 1]][mined] <= period[arcs[:, 0]][mined])
    to_mill = tonnes * res.routing_fractions[:, 0]
    reclaim = res.bin_reclaim_tonnes[:, :, 0, :]
    grade = np.nan_to_num(res.mixed_grade)[:, :, :, 0]
    for t in range(T):
        now = period == t
        assert tonnes[now].sum() <= mining * (1 + 1e-9)
        feed = to_mill[now].sum() + reclaim[:, :, t].sum()
        metal = (to_mill * cu)[now].sum() + (reclaim[:, :, t] * grade[:, :, t]).sum()
        assert feed <= milling * (1 + 1e-7)
        assert metal >= FLOOR * feed * (1 - 1e-7)
    assert res.verify_balance() <= 1e-9
    assert res.v_bin <= res.lp_upper_bound * (1 + 1e-9)


def test_every_mode_schedules_a_bench_model_with_a_grade_floor_and_a_stockpile():
    plain = _benches()
    _check_benches(plain)
    assert plain.milp_status is None and plain.method == "lp_toposort"
    for mode in MODES:
        res = _benches(restricted_milp=mode)
        _check_benches(res)
        assert res.milp_status == "optimal"
        assert res.method == f"milp_{mode}"
        assert res.lp_upper_bound == plain.lp_upper_bound
        # The candidates hold the thresholds, and on this model each MILP beats them.
        assert res.v_bin > plain.v_bin
        assert _benches(restricted_milp=mode) == res
    # One node is no search: the thresholds stand, and the status says why.
    short = _benches(restricted_milp="one_dest", milp_node_limit=1)
    _check_benches(short)
    assert short.milp_status in ("node_limit", "optimal") and short.v_bin >= plain.v_bin


def _fingerprint(threads: str) -> list[str]:
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); import test_l22_restricted_milp as t; "
        "print(json.dumps([t._benches(restricted_milp=m).to_json() for m in t.MODES]"
        " + [t._phase_benches(capacity_probing=True, diamond_cuts=True).to_json()]))"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        env=dict(os.environ, RAYON_NUM_THREADS=threads),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_results_do_not_depend_on_the_thread_count():
    assert _fingerprint("1") == _fingerprint("4")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"restricted_milp": "windows"}, "time_window"),
        ({"restricted_milp": 1}, "must be a string or None"),
        ({"restricted_milp": "time_window", "period": np.full(60, -1, dtype=np.int32)}, "without period"),
        ({"restricted_milp": "time_window", "milp_node_limit": -1}, "milp_node_limit"),
    ],
)
def test_restricted_milp_inputs_are_checked(options, message):
    with pytest.raises(ms.InvalidInput, match=message):
        _benches(**options)


def _phase_benches(**kw):
    model, arcs, tonnes, phase, _ = _section()
    return ms.schedule_phase_benches(
        phase,
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        _dests(),
        _caps(tonnes)[2],
        block_model=model,
        bench_lag=0,
        seed=SEED,
        **kw,
    )


def test_probing_and_diamond_cuts_tighten_the_bound_of_a_phase_bench_schedule():
    _, arcs, tonnes, _, _ = _section()
    mining, milling, _ = _caps(tonnes)
    plain = _phase_benches()
    probed = _phase_benches(capacity_probing=True)
    cut = _phase_benches(capacity_probing=True, diamond_cuts=True)
    alone = _phase_benches(diamond_cuts=True)
    for res in (plain, probed, cut, alone):
        period = np.asarray(res.period)
        mined = period[arcs[:, 0]] >= 0
        assert np.all(period[arcs[:, 1]][mined] >= 0)
        assert np.all(period[arcs[:, 1]][mined] <= period[arcs[:, 0]][mined])
        to_mill = np.asarray(res.destination) == 0
        for t in range(T):
            assert tonnes[period == t].sum() <= mining * (1 + 1e-9)
            assert tonnes[(period == t) & to_mill].sum() <= milling * (1 + 1e-9)
        assert res.verify_balance() <= 1e-9
        assert res.npv <= res.lp_upper_bound * (1 + 1e-9)
        # Every run closes its tree here, so each proves the same optimum.
        assert res.method == "exact" and res.npv == pytest.approx(plain.npv, rel=1e-9)
    tol = 1e-6 * plain.lp_upper_bound
    assert cut.lp_upper_bound <= probed.lp_upper_bound + tol
    assert probed.lp_upper_bound < 0.95 * plain.lp_upper_bound
    assert cut.lp_upper_bound < probed.lp_upper_bound - 1e-3 * plain.lp_upper_bound
    assert alone.lp_upper_bound <= plain.lp_upper_bound + tol
    assert _phase_benches(capacity_probing=True, diamond_cuts=True) == cut


def test_tightened_bounds_stay_above_the_best_panel_schedule_by_enumeration():
    """Nine panels over three periods: every schedule, in NumPy."""
    nx, nz, phases, periods = 9, 3, 3, 3
    for seed in range(4):
        model = ms.datasets.synthetic_section(nx, nz, seed=seed)
        arcs = ms.datasets.cone_arcs(model["count"])
        iz, ix = (a.ravel() for a in np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij"))
        phase, bench = (ix * phases // nx).astype(np.int32), nz - 1 - iz
        tonnes = model["columns"]["density"].ravel() * 1000.0
        mining, milling = 0.8 * tonnes.sum() / periods, 0.3 * tonnes.sum() / periods
        horizon = ms.Horizon([1.0] * periods, discount_rate=0.10)
        caps = [
            ms.CapacityLimit("mining", "total_tonnes", upper=[mining] * periods),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[milling] * periods),
        ]

        def run(horizon=horizon, caps=caps, model=model, arcs=arcs, phase=phase, **kw):
            return ms.schedule_phase_benches(
                phase, arcs, horizon, _dests(), caps, block_model=model, bench_lag=0, **kw
            )

        plain = run()
        panel = phase * nz + bench
        n = phases * nz
        value = np.bincount(panel, plain.value, n)
        mass = np.bincount(panel, tonnes, n)
        ore = np.bincount(panel, tonnes * (plain.value > -2.0 * tonnes + 1e-9), n)
        pairs = {(panel[i], panel[j]) for i, j in arcs if panel[i] != panel[j]}
        pairs |= {(k * nz + b, (k - 1) * nz + b) for k in range(1, phases) for b in range(nz)}
        grid = np.array(list(itertools.product(range(-1, periods), repeat=n)))
        ok = np.ones(len(grid), dtype=bool)
        for i, j in pairs:
            ok &= (grid[:, i] < 0) | ((grid[:, j] >= 0) & (grid[:, j] <= grid[:, i]))
        for t in range(periods):
            ok &= (grid == t) @ mass <= mining * (1 + 1e-9)
            ok &= (grid == t) @ ore <= milling * (1 + 1e-9)
        df = np.append(horizon.discount_factors, 0.0)
        best = (df[grid[ok]] * value).sum(axis=1).max()
        assert plain.method == "exact" and plain.npv == pytest.approx(best, rel=1e-9)
        bound = plain.lp_upper_bound
        for options in ({"capacity_probing": True}, {"capacity_probing": True, "diamond_cuts": True}):
            res = run(**options)
            assert res.npv == pytest.approx(best, rel=1e-9)
            assert best <= res.lp_upper_bound * (1 + 1e-9)
            assert res.lp_upper_bound <= bound * (1 + 1e-6)
            bound = res.lp_upper_bound


def test_block_schedule_takes_probing_and_cuts():
    model = ms.datasets.synthetic_section(10, 4, seed=3)
    arcs = ms.datasets.cone_arcs(model["count"])
    tonnes = model["columns"]["density"].ravel() * 1000.0
    horizon = ms.Horizon([1.0] * 4, discount_rate=0.10)
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[0.2 * tonnes.sum()] * 4)]

    def run(**kw):
        return ms.schedule_openpit_dbs(arcs, horizon, _dests(), caps, block_model=model, **kw)

    plain, tight = run(), run(capacity_probing=True, diamond_cuts=True)
    assert tight.verify_balance() <= 1e-9
    assert tight.npv <= tight.lp_upper_bound * (1 + 1e-9)
    assert tight.lp_upper_bound < plain.lp_upper_bound
    assert plain.method == tight.method == "exact"
    assert tight.npv == pytest.approx(plain.npv, rel=1e-9)
    period = np.asarray(tight.period)
    for t in range(4):
        assert tonnes[period == t].sum() <= 0.2 * tonnes.sum() * (1 + 1e-9)


def test_probing_and_cut_inputs_are_checked():
    _, _, _, phase, _ = _section()
    with pytest.raises(ms.InvalidInput, match="must be a bool"):
        _phase_benches(capacity_probing=1)
    with pytest.raises(ms.InvalidInput, match="must be a bool"):
        _phase_benches(diamond_cuts="yes")
    for options in ({"capacity_probing": True}, {"diamond_cuts": True}):
        with pytest.raises(ms.InvalidInput, match="sequenced bins"):
            _phase_benches(bin_sequence=np.zeros(phase.size, dtype=np.int32), **options)
    with pytest.raises(ms.InvalidInput, match="Diamond cuts"):
        _phase_benches(diamond_cuts=True, max_memory_bytes=64)

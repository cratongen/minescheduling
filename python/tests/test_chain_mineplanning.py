"""Cross-library chain: a seeded block model goes through mineplanning slope precedence,
ultimate pit, and pushbacks into minescheduling open-pit schedules. Rock tonnes, ore tonnes,
and contained metal close between the block model inside the pit, the mineplanning reserve
tables, and the sum over schedule periods. A second chain takes a pit solved on 2 m SMUs into
10 m units with slope precedence built on the unit lattice. Run ``mise run py:mineplanning`` to install the
sibling checkout; without it the module skips."""

from __future__ import annotations

import minescheduling as ms
import numpy as np
import pytest

mp = pytest.importorskip("mineplanning")

NX, NY, NZ, B = 20, 16, 6, 10.0
PRICE, RECOVERY, PROC, MINE = 40.0, 0.88, 12.0, 2.0
T = 6
REL = 1e-9


def _model():
    rng = np.random.default_rng(7)
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    core = np.exp(-(((x - 9.5) / 5.0) ** 2) - ((y - 7.5) / 4.0) ** 2)
    cu = core * (0.4 + 0.12 * z) * rng.lognormal(0.0, 0.3, size=(NZ, NY, NX))
    density = 2.6 + 0.2 * rng.random((NZ, NY, NX))
    centroids = np.column_stack([((a.ravel() + 0.5) * B) for a in (x, y, z)])
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (B, B, B),
        "count": (NX, NY, NZ),
        "columns": {"density": density, "cu": cu, "domain": np.zeros((NZ, NY, NX), dtype=np.int32)},
    }
    return model, centroids, density.ravel() * B**3, cu.ravel()


def _close(a, b):
    assert a == pytest.approx(b, rel=REL, abs=0.0)


def _check_schedule(res, arcs, tonnes, grade, ore, mined_mask, phase=None):
    """Every masked block mined, precedence held, and per-period and total balance closed."""
    period, dest = np.asarray(res.period), np.asarray(res.destination)
    assert np.array_equal(period >= 0, mined_mask), "the schedule does not mine exactly the pit"
    i, j = arcs[:, 0], arcs[:, 1]
    sel = period[i] >= 0
    assert np.all(period[j][sel] >= 0) and np.all(period[j][sel] <= period[i][sel])
    mill = res.destination_names.index("mill")
    assert np.array_equal(dest == mill, ore & mined_mask), "routing differs from mineplanning's"
    table = res.period_table()
    for t in range(T):
        s = period == t
        _close(table["mined_tonnes"][t], tonnes[s].sum())
        _close(table["mill_tonnes"][t], tonnes[s & ore].sum())
        _close(table["mill_cu_metal"][t], (tonnes * grade)[s & ore].sum())
    assert res.verify_balance() <= REL
    return (
        float(np.sum(table["mined_tonnes"])),
        float(np.sum(table["mill_tonnes"])),
        float(np.sum(table["mill_cu_metal"])),
    )


def test_block_model_to_pit_to_openpit_schedule_balance():
    model, centroids, tonnes, grade = _model()
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(0, 0.0, 70.0, B, 5.0, 4.0)])
    graph = mp.build_slope_precedence(model, slopes, max_bench_span=2)
    arcs = np.asarray(graph.arcs, dtype=np.int64)
    assert np.all(centroids[arcs[:, 1], 2] > centroids[arcs[:, 0], 2]), "arcs must point up"
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=MINE),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="cu",
                price=PRICE,
                recovery=RECOVERY,
                mining_cost_per_t=MINE,
                processing_cost_per_t=PROC,
            ),
        ]
    )
    pit = mp.solve_ultimate_pit(model, graph, econ)
    mask = np.asarray(pit.mask)
    ore = np.asarray(pit.destination_idx) == 1
    assert 0 < mask.sum() < mask.size and (ore & mask).any() and (~ore & mask).any()

    # Block model inside the pit, computed here from the arrays.
    bm = (tonnes[mask].sum(), tonnes[mask & ore].sum(), (tonnes * grade)[mask & ore].sum())
    _close(pit.total_tonnes, bm[0])
    _close(pit.ore_tonnes, bm[1])
    by_phase, _, _ = mp.evaluate_pit_reserves(model, econ, np.where(mask, 0, -1).astype(np.int32))
    reserve = tuple(float(np.sum(by_phase[c])) for c in ("rock_tonnes", "ore_tonnes", "contained_metal"))
    for got, want in zip(reserve, bm, strict=True):
        _close(got, want)

    # One-block widths keep every pit block in a pushback, so the phases tile the pit.
    shells = mp.solve_nested_shells(model, graph, econ, revenue_factors=np.linspace(0.4, 1.0, 7))
    rules = mp.PushbackRules(num_phases=3, min_mining_width_m=B, min_pushback_width_m=B)
    pb = mp.select_pushbacks(model, graph, econ, rules, shells=shells)
    phase = np.asarray(pb.phase_of_block)
    assert np.array_equal(phase >= 0, mask) and pb.width_loss_tonnes == 0.0
    assert len(np.unique(phase[mask])) == pb.num_phases > 1
    for k in range(pb.num_phases):
        sk = phase == k
        _close(pb.by_phase["rock_tonnes"][k], tonnes[sk].sum())
        _close(pb.by_phase["ore_tonnes"][k], tonnes[sk & ore].sum())
        _close(pb.by_phase["contained_metal"][k], (tonnes * grade)[sk & ore].sum())

    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    dests = [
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

    # Pushbacks into phase-bench scheduling; each panel must fit one period.
    cap = 1.5 * max(bm[0] / T, float(np.max(pb.by_panel["rock_tonnes"])))
    benches = ms.schedule_phase_benches(
        phase,
        arcs,
        horizon,
        dests,
        [ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * T)],
        block_model=model,
        bench_lag=1,
    )
    for got, want in zip(_check_schedule(benches, arcs, tonnes, grade, ore, mask), bm, strict=True):
        _close(got, want)

    # Ultimate pit blocks into direct block scheduling.
    idx = np.flatnonzero(mask)
    renum = np.full(mask.size, -1, dtype=np.int64)
    renum[idx] = np.arange(idx.size)
    assert np.all(mask[arcs[mask[arcs[:, 0]], 1]]), "the pit is not precedence-closed"
    sub_arcs = renum[arcs[mask[arcs[:, 0]]]]
    dbs = ms.schedule_openpit_dbs(
        sub_arcs,
        horizon,
        dests,
        [ms.CapacityLimit("mining", "total_tonnes", upper=[1.3 * bm[0] / T] * T)],
        coords=centroids[idx],
        tonnes=tonnes[idx],
        attributes={"cu": grade[idx]},
        exact_threshold_block_periods=0,
        seed=3,
    )
    assert dbs.npv <= dbs.lp_upper_bound * (1 + 1e-7) + 1e-6
    sums = _check_schedule(dbs, sub_arcs, tonnes[idx], grade[idx], ore[idx], np.ones(idx.size, bool))
    for got, want in zip(sums, bm, strict=True):
        _close(got, want)


def test_smu_pit_to_reblocked_units_with_slope_precedence_on_the_unit_lattice():
    nx, ny, nz, smu, f = 40, 30, 20, 2.0, 5
    rng = np.random.default_rng(11)
    z, y, x = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    core = np.exp(-(((x - 19.5) / 9.0) ** 2) - ((y - 14.5) / 7.0) ** 2)
    cu = core * (1.3 - 0.04 * z) * rng.lognormal(0.0, 0.5, size=core.shape)
    density = 2.6 + 0.2 * rng.random(core.shape)
    model = {
        "origin": (0.0, 0.0, 0.0),
        "size": (smu, smu, smu),
        "count": (nx, ny, nz),
        "columns": {"density": density, "cu": cu, "domain": np.zeros(core.shape, dtype=np.int32)},
    }
    tonnes, grade = density.ravel() * smu**3, cu.ravel()
    slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(0, 0.0, 70.0, 10.0, 5.0, 4.0)])
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=MINE),
            mp.Destination(
                "mill",
                kind="process",
                grade_attr="cu",
                price=PRICE,
                recovery=RECOVERY,
                mining_cost_per_t=MINE,
                processing_cost_per_t=PROC,
            ),
        ]
    )
    pit = mp.solve_ultimate_pit(model, mp.build_slope_precedence(model, slopes), econ)
    mask = np.asarray(pit.mask)
    ore = np.asarray(pit.destination_idx) == 1
    assert 0 < mask.sum() < mask.size and (ore & mask).any() and (~ore & mask).any()

    dests = [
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
    units = ms.reblock_smus(model, dests, factor=(f, f, f), in_pit=mask)
    # The SMUs of the units are the pit, routed as mineplanning routes them.
    assert np.array_equal(units.smu_cell, np.flatnonzero(mask))
    assert np.array_equal(units.smu_destination == 0, ore[mask])
    bm = (tonnes[mask].sum(), tonnes[mask & ore].sum(), (tonnes * grade)[mask & ore].sum())
    _close(pit.total_tonnes, bm[0])
    _close(units.tonnes.sum(), bm[0])
    _close(units.destination_tonnes[:, 0].sum(), bm[1])
    _close(units.destination_metal("cu")[:, 0].sum(), bm[2])
    assert units.verify_balance() <= REL
    assert np.bincount(units.smu_unit).min() < f**3, "the pit shell cuts no unit"

    # The same slope table on the unit lattice; cells without a unit are air.
    lattice = units.unit_model()
    lattice["columns"]["domain"] = np.zeros(lattice["columns"]["density"].shape, dtype=np.int32)
    arcs = np.asarray(mp.build_slope_precedence(lattice, slopes, max_bench_span=3).arcs, dtype=np.int64)
    unit_arcs = units.unit_arcs(arcs)
    centres = units.unit_centres
    assert unit_arcs.size and np.all(centres[unit_arcs[:, 1], 2] > centres[unit_arcs[:, 0], 2])

    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[1.3 * bm[0] / T] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1.3 * bm[1] / T] * T),
    ]
    res = ms.schedule_reblocked_units(units, arcs, horizon, caps, seed=3)
    period = np.asarray(res.period)
    unit_period = period[np.unique(units.smu_unit, return_index=True)[1]]
    assert np.array_equal(period, units.to_smus(unit_period)) and np.any(period >= 0)
    i, j = unit_arcs[:, 0], unit_arcs[:, 1]
    sel = unit_period[i] >= 0
    assert np.all((unit_period[j][sel] >= 0) & (unit_period[j][sel] <= unit_period[i][sel]))

    smu_t, smu_g, smu_ore = tonnes[mask], grade[mask], ore[mask]
    table = res.period_table()
    for t in range(T):
        s = period == t
        _close(table["mined_tonnes"][t], smu_t[s].sum())
        _close(table["mill_tonnes"][t], smu_t[s & smu_ore].sum())
        _close(table["mill_cu_metal"][t], (smu_t * smu_g)[s & smu_ore].sum())
        assert table["mill_tonnes"][t] <= 1.3 * bm[1] / T * (1 + REL)
    assert res.verify_balance() <= REL
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6

"""L17: scheduling units reblocked from SMUs keep the SMU detail. Unit sums are checked against
NumPy sums over the SMUs, per unit and per realization, and a unit size of one SMU must give
the block schedule."""

from __future__ import annotations

import pickle

import minescheduling as ms
import numpy as np
import pytest

NX, NY, NZ, SMU = 12, 10, 8, 2.0
T, S = 4, 6
REL = 1e-9


def _dests():
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.9,
            net_price=50.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]


def _model(air: bool = True):
    """A seeded SMU model: grades that vary inside a 10 m unit, and air above an uneven surface."""
    rng = np.random.default_rng(17)
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    cu = rng.lognormal(-1.3, 0.8, size=(NZ, NY, NX))
    density = 2.5 + 0.3 * rng.random((NZ, NY, NX))
    if air:
        density[z >= NZ - 1 - (x + y) % 3] = 0.0
    return {
        "origin": (100.0, 200.0, 50.0),
        "size": (SMU, SMU, SMU),
        "count": (NX, NY, NZ),
        "columns": {"density": density, "cu": cu, "hours": 0.02 + 0.01 * rng.random((NZ, NY, NX))},
    }


def _pit(model):
    """A cone-shaped pit mask, so the shell cuts units."""
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    return (np.abs(x - 5.5) + np.abs(y - 4.5)) <= 2.5 + z


def _smu_columns(model, units):
    cell = units.smu_cell
    tonnes = (model["columns"]["density"].ravel() * SMU**3)[cell]
    return tonnes, model["columns"]["cu"].ravel()[cell], model["columns"]["hours"].ravel()[cell]


def _value(tonnes, cu):
    """Mill and waste value of the destination rules above."""
    return np.stack([tonnes * (cu * 0.9 * 50.0 - 12.0 - 2.0), -2.0 * tonnes], axis=-1)


def _close(a, b):
    np.testing.assert_allclose(a, b, rtol=REL, atol=1e-9)


def test_units_balance_against_the_smus_and_cut_units_keep_part_of_the_tonnes():
    model = _model()
    pit = _pit(model)
    units = ms.reblock_smus(model, _dests(), factor=(5, 5, 5), in_pit=pit, attributes={"hours": "hours"})
    keep = pit.ravel() & (model["columns"]["density"].ravel() > 0)
    assert np.array_equal(units.smu_cell, np.flatnonzero(keep))
    tonnes, cu, hours = _smu_columns(model, units)
    _close(units.smu_tonnes, tonnes)

    # Each SMU sits in the unit lattice cell that contains it.
    ix, iy, iz = units.smu_cell % NX, (units.smu_cell // NX) % NY, units.smu_cell // (NX * NY)
    ux, uy, _ = units.unit_count
    assert units.unit_count == (3, 2, 2) and units.unit_size == (10.0, 10.0, 10.0)
    want_cell = ix // 5 + ux * (iy // 5 + uy * (iz // 5))
    assert np.array_equal(units.unit_cell[units.smu_unit], want_cell)
    assert np.all(np.diff(units.unit_cell) > 0)

    value = _value(tonnes, cu)
    dest = np.where(value[:, 0] > value[:, 1], 0, 1)
    assert np.array_equal(units.smu_destination, dest)
    assert 0 < (dest == 0).sum() < dest.size
    u, d = units.smu_unit, units.num_units
    _close(units.tonnes, np.bincount(u, tonnes, d))
    _close(units.value, np.bincount(u, value.max(axis=1), d))
    for k in range(2):
        sel = dest == k
        _close(units.destination_tonnes[:, k], np.bincount(u[sel], tonnes[sel], d))
        _close(units.destination_metal("cu")[:, k], np.bincount(u[sel], (tonnes * cu)[sel], d))
        _close(units.destination_metal("hours")[:, k], np.bincount(u[sel], (tonnes * hours)[sel], d))
    _close(units.attribute("cu"), np.bincount(u, tonnes * cu, d) / np.bincount(u, tonnes, d))
    assert units.verify_balance() <= REL

    # A unit holds ore and waste SMUs at once, and the pit shell and the surface cut units.
    assert np.any((units.destination_tonnes > 0).all(axis=1))
    members = np.bincount(u, minlength=d)
    assert members.min() < members.max() <= 125
    full = float(np.max(units.tonnes))
    assert units.tonnes.min() < 0.5 * full

    um = units.unit_model()
    assert um["count"] == units.unit_count and um["origin"] == (100.0, 200.0, 50.0)
    _close(um["columns"]["tonnes"].ravel()[units.unit_cell], units.tonnes)
    assert np.count_nonzero(um["columns"]["density"]) == units.num_units

    assert ms.ReblockedUnits.from_json(units.to_json()) == units
    assert pickle.loads(pickle.dumps(units)) == units
    assert "units of 5 x 5 x 5" in repr(units)


def test_unit_size_one_gives_the_block_schedule():
    model = _model(air=False)
    dests = _dests()
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0] * T, discount_rate=0.1)
    total = float(model["columns"]["density"].sum() * SMU**3)
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[0.3 * total] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[0.08 * total] * T),
        ms.CapacityLimit("metal", "metal:cu", upper=[0.05 * total] * T),
    ]
    units = ms.reblock_smus(model, dests, factor=(1, 1, 1))
    assert units.num_units == units.num_smus == NX * NY * NZ
    for kwargs in ({"exact_threshold_block_periods": 0}, {"sinking_rate_benches_per_period": 3, "seed": 5}):
        got = ms.schedule_reblocked_units(units, arcs, horizon, caps, **kwargs)
        want = ms.schedule_openpit_dbs(arcs, horizon, dests, caps, block_model=model, **kwargs)
        assert got == want
        assert np.any(np.asarray(got.period) >= 0)


def test_reblocked_schedule_maps_back_to_the_smus_and_balances():
    model = _model()
    units = ms.reblock_smus(model, _dests(), factor=(3, 5, 2), in_pit=_pit(model))
    tonnes, cu, _ = _smu_columns(model, units)
    arcs = ms.datasets.cone_arcs(units.unit_count)
    horizon = ms.Horizon([1.0] * T, discount_rate=0.1)
    total = float(tonnes.sum())
    mill_total = float(units.destination_tonnes[:, 0].sum())
    caps = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[0.4 * total] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[0.4 * mill_total] * T),
    ]
    res = ms.schedule_reblocked_units(units, arcs, horizon, caps)
    period = np.asarray(res.period)
    assert res.num_blocks == units.num_smus and np.any(period >= 0)

    # One period per unit, precedence between units, and SMU destinations kept.
    first = np.unique(units.smu_unit, return_index=True)[1]
    unit_period = period[first]
    assert np.array_equal(period, units.to_smus(unit_period))
    ua = units.unit_arcs(arcs)
    i, j = ua[:, 0], ua[:, 1]
    sel = unit_period[i] >= 0
    assert ua.size and np.all((unit_period[j][sel] >= 0) & (unit_period[j][sel] <= unit_period[i][sel]))
    mined = period >= 0
    assert np.array_equal(np.asarray(res.destination)[mined], units.smu_destination[mined])

    # Period tonnes are SMU sums: the mill takes the ore SMUs only.
    table = res.period_table()
    ore = units.smu_destination == 0
    for t in range(T):
        s = period == t
        _close(table["mined_tonnes"][t], tonnes[s].sum())
        _close(table["mill_tonnes"][t], tonnes[s & ore].sum())
        _close(table["mill_cu_metal"][t], (tonnes * cu)[s & ore].sum())
        assert table["mined_tonnes"][t] <= 0.4 * total * (1 + REL)
        assert table["mill_tonnes"][t] <= 0.4 * mill_total * (1 + REL)
    assert res.verify_balance() <= REL
    assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6


def test_arcs_through_empty_cells_reach_the_units_above():
    model = _model(air=False)
    # A pit of two columns of SMUs that leaves the middle unit of a 3 x 1 x 3 lattice empty.
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
    pit = (y < 4) & (z < 6) & ~((x >= 4) & (x < 8) & (z >= 2) & (z < 4))
    units = ms.reblock_smus(model, _dests(), factor=(4, 4, 2), in_pit=pit)
    nx, ny, _ = units.unit_count

    def cell(ix, iz):
        return ix + nx * ny * iz

    assert cell(1, 1) not in units.unit_cell
    # Vertical chain in the middle column: bottom needs the empty cell, which needs the top.
    arcs = np.array([[cell(1, 0), cell(1, 1)], [cell(1, 1), cell(1, 2)]])
    ua = units.unit_arcs(arcs)
    unit_of = {int(c): k for k, c in enumerate(units.unit_cell)}
    assert ua.tolist() == [[unit_of[cell(1, 0)], unit_of[cell(1, 2)]]]
    with pytest.raises(ms.InvalidInput, match="outside the unit lattice"):
        units.unit_arcs(np.array([[0, 10_000]]))


def _realized(model, units, s=S):
    """Seeded copper realizations for two SMUs in three."""
    _, cu, _ = _smu_columns(model, units)
    rng = np.random.default_rng(23)
    smu = np.flatnonzero(np.arange(units.num_smus) % 3 != 0)
    return smu, cu[smu, None] * rng.lognormal(0.0, 0.5, size=(smu.size, s))


def test_realizations_balance_per_realization_and_chunks_do_not_change_them():
    model = _model()
    units = ms.reblock_smus(
        model, _dests(), factor=(5, 5, 5), in_pit=_pit(model), attributes={"hours": "hours"}
    )
    tonnes, cu, hours = _smu_columns(model, units)
    smu, real = _realized(model, units)
    reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": real})])
    assert (reals.num_units, reals.num_scenarios, reals.num_destinations) == (units.num_units, S, 2)
    assert reals.realized_smus == smu.size < units.num_smus
    assert reals.verify_balance() <= REL

    # Streamed in three chunks, in another order, the sums are the same.
    parts = [slice(200, None), slice(0, 50), slice(50, 200)]
    split = ms.aggregate_smu_realizations(units, ((smu[p], {"cu": real[p]}) for p in parts))
    _close(split.tonnes, reals.tonnes)
    _close(split.metal("cu"), reals.metal("cu"))
    _close(split.value, reals.value)

    u, d = units.smu_unit, units.num_units
    for s in range(S):
        cu_s = cu.copy()
        cu_s[smu] = real[:, s]
        value = _value(tonnes, cu_s)
        dest = np.where(value[:, 0] > value[:, 1], 0, 1)
        _close(reals.value[:, s], np.bincount(u, value.max(axis=1), d))
        for k in range(2):
            sel = dest == k
            _close(reals.tonnes[:, s, k], np.bincount(u[sel], tonnes[sel], d))
            _close(reals.metal("cu")[:, s, k], np.bincount(u[sel], (tonnes * cu_s)[sel], d))
            _close(reals.metal("hours")[:, s, k], np.bincount(u[sel], (tonnes * hours)[sel], d))
        # Mass, metal, and value totals of the realization.
        _close(reals.tonnes[:, s].sum(), tonnes.sum())
        _close(reals.metal("cu")[:, s].sum(), (tonnes * cu_s).sum())
        _close(reals.value[:, s].sum(), value.max(axis=1).sum())
    # The realizations move SMUs between the mill and the dump.
    assert np.ptp(reals.tonnes[:, :, 0].sum(axis=0)) > 0

    assert ms.UnitRealizations.from_json(reals.to_json()) == reals
    assert pickle.loads(pickle.dumps(reals)) == reals


def _rows(total):
    return [
        ms.TargetDeviationRow("mining", "total_tonnes", upper=[0.4 * total] * T, surplus_penalty=4.0),
        ms.TargetDeviationRow(
            "ore",
            "ore_tonnes:mill",
            lower=[0.02 * total] * T,
            upper=[0.12 * total] * T,
            shortfall_penalty=3.0,
            surplus_penalty=2.0,
        ),
        ms.TargetDeviationRow("head", "grade:mill:cu", lower=[0.5] * T, shortfall_penalty=2.0),
    ]


def test_stochastic_unit_size_one_gives_the_block_schedule():
    model = _model(air=False)
    dests = _dests()
    units = ms.reblock_smus(model, dests, factor=(1, 1, 1))
    n = units.num_smus
    tonnes, cu, _ = _smu_columns(model, units)
    real = cu[:, None] * np.random.default_rng(29).lognormal(0.0, 0.5, size=(n, S))
    reals = ms.aggregate_smu_realizations(units, [(np.arange(n), {"cu": real})])
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0] * T, discount_rate=0.1, geological_risk_rate=0.2)
    rows = _rows(float(tonnes.sum()))
    cvar = ms.PeriodCvarConfig(alpha=0.3, weight=0.2)
    got = ms.schedule_reblocked_stochastic(units, reals, arcs, horizon, rows, period_cvar=cvar, seed=7)
    want = ms.schedule_stochastic(
        n, S, arcs, horizon, dests, rows, tonnes=tonnes, realizations={"cu": real}, period_cvar=cvar, seed=7
    )
    assert np.any(np.asarray(got.period) >= 0)
    assert np.array_equal(got.period, want.period)
    assert np.array_equal(got.destination_by_scenario, want.destination_by_scenario)
    assert got.objective == want.objective and got.lp_upper_bound == want.lp_upper_bound
    for name in ("period_cash_flow_by_scenario", "mined_tonnes", "destination_tonnes", "destination_metal"):
        assert np.array_equal(getattr(got, name), getattr(want, name)), name
    assert got.verify() <= 1e-6


def test_stochastic_report_sums_the_routed_smus():
    model = _model()
    units = ms.reblock_smus(model, _dests(), factor=(3, 5, 2), in_pit=_pit(model))
    tonnes, cu, _ = _smu_columns(model, units)
    smu, real = _realized(model, units)
    reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": real})])
    arcs = ms.datasets.cone_arcs(units.unit_count)
    horizon = ms.Horizon([1.0] * T, discount_rate=0.1)
    res = ms.schedule_reblocked_stochastic(units, reals, arcs, horizon, _rows(float(tonnes.sum())))
    assert res.num_units == units.num_units and res.verify() <= 1e-6
    unit_period = np.asarray(res.period)
    ua = units.unit_arcs(arcs)
    sel = unit_period[ua[:, 0]] >= 0
    assert np.all((unit_period[ua[sel, 1]] >= 0) & (unit_period[ua[sel, 1]] <= unit_period[ua[sel, 0]]))

    period = units.to_smus(unit_period)
    assert period.shape == (units.num_smus,) and np.any(period >= 0)
    dt = np.asarray(res.destination_tonnes).reshape(2, T, S)
    dm = np.asarray(res.destination_metal).reshape(2, T, S)
    for s in range(S):
        cu_s = cu.copy()
        cu_s[smu] = real[:, s]
        value = _value(tonnes, cu_s)
        mill = value[:, 0] > value[:, 1]
        for t in range(T):
            m = period == t
            _close(dt[0, t, s], tonnes[m & mill].sum())
            _close(dt[1, t, s], tonnes[m & ~mill].sum())
            _close(dm[0, t, s], (tonnes * cu_s)[m & mill].sum())


def test_caller_values_route_the_smus_and_realizations_need_them_too():
    model = _model()
    dests = _dests()
    n = NX * NY * NZ
    tonnes = model["columns"]["density"].ravel() * SMU**3
    cu = model["columns"]["cu"].ravel()
    # Recovery rises with the grade, so the rule's fixed recovery cannot give these values.
    recovery = 0.95 * cu / (cu + 0.15)
    values = np.stack([tonnes * (cu * recovery * 50.0 - 14.0), -2.0 * tonnes], axis=1)
    units = ms.reblock_smus(model, dests, factor=(5, 5, 5), values=values)
    cell = units.smu_cell
    assert np.array_equal(units.smu_destination, np.where(values[cell, 0] > values[cell, 1], 0, 1))
    _close(units.smu_value, values[cell].max(axis=1))
    _close(units.value.sum(), values[cell].max(axis=1).sum())
    plain = ms.reblock_smus(model, dests, factor=(5, 5, 5))
    assert not np.array_equal(plain.smu_destination, units.smu_destination)

    smu = np.arange(0, units.num_smus, 2)
    rng = np.random.default_rng(31)
    real = cu[cell][smu, None] * rng.lognormal(0.0, 0.4, size=(smu.size, S))
    rec = 0.95 * real / (real + 0.15)
    t = tonnes[cell][smu, None]
    vals = np.stack([t * (real * rec * 50.0 - 14.0), np.broadcast_to(-2.0 * t, real.shape)], axis=2)
    reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": real}, vals)])
    best = vals.max(axis=2).sum(axis=0) + np.delete(units.smu_value, smu).sum()
    _close(reals.value.sum(axis=0), best)
    assert reals.verify_balance() <= REL
    with pytest.raises(ms.InvalidInput, match="needs values too"):
        ms.aggregate_smu_realizations(units, [(smu, {"cu": real})])
    with pytest.raises(ms.InvalidInput, match="pass values to both or to neither"):
        ms.aggregate_smu_realizations(plain, [(smu, {"cu": real}, vals)])
    assert n == cell.size + int((tonnes == 0).sum())


def test_bad_input_is_named():
    model = _model()
    dests = _dests()
    units = ms.reblock_smus(model, dests, factor=(5, 5, 5))
    with pytest.raises(ms.InvalidInput, match="factor"):
        ms.reblock_smus(model, dests, factor=(5, 0, 5))
    with pytest.raises(ms.InvalidInput, match="factor must be three whole numbers"):
        ms.reblock_smus(model, dests, factor=(2.5, 5, 5))
    with pytest.raises(ms.InvalidInput, match="in_pit must be a boolean array"):
        ms.reblock_smus(model, dests, in_pit=np.ones(7, dtype=bool))
    with pytest.raises(ms.InvalidInput, match="values has shape"):
        ms.reblock_smus(model, dests, values=np.zeros((NX * NY * NZ, 3)))
    with pytest.raises(ms.InvalidInput):
        ms.reblock_smus(model, dests, in_pit=np.zeros(NX * NY * NZ, dtype=bool))
    with pytest.raises(ms.MissingColumn):
        ms.reblock_smus({**model, "columns": {"density": model["columns"]["density"]}}, dests)

    horizon = ms.Horizon([1.0] * T, discount_rate=0.1)
    with pytest.raises(ms.InvalidInput, match="units must be the ReblockedUnits"):
        ms.schedule_reblocked_units(model, np.zeros((0, 2), dtype=np.int64), horizon, [])
    cyc = np.array([[0, 1], [1, 0]])
    with pytest.raises(ms.InvalidInput):
        ms.schedule_reblocked_units(units, cyc, horizon, [])

    smu = np.arange(4)
    cu = np.full((4, S), 0.5)
    with pytest.raises(ms.InvalidInput, match="chunks is empty"):
        ms.aggregate_smu_realizations(units, [])
    with pytest.raises(ms.InvalidInput, match="two chunks"):
        ms.aggregate_smu_realizations(units, [(smu, {"cu": cu}), (smu[:1], {"cu": cu[:1]})])
    with pytest.raises(ms.InvalidInput, match="expected \\(4, 6\\)"):
        ms.aggregate_smu_realizations(units, [(smu, {"cu": cu}), (smu + 4, {"cu": cu[:, :3]})])
    with pytest.raises(ms.InvalidInput, match="names SMU"):
        ms.aggregate_smu_realizations(units, [(smu + units.num_smus, {"cu": cu})])
    with pytest.raises(ms.MissingColumn, match="au"):
        ms.aggregate_smu_realizations(units, [(smu, {"au": cu})])
    with pytest.raises(ms.InvalidInput, match="must be finite and >= 0"):
        ms.aggregate_smu_realizations(units, [(smu, {"cu": -cu})])
    with pytest.raises(ms.InvalidInput, match="budget|memory"):
        ms.aggregate_smu_realizations(units, [(smu, {"cu": cu})], max_memory_bytes=8)

    reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": cu})])
    other = ms.reblock_smus(model, dests, factor=(2, 2, 2))
    with pytest.raises(ms.InvalidInput, match="not aggregated on these units"):
        ms.schedule_reblocked_stochastic(other, reals, np.zeros((0, 2), dtype=np.int64), horizon, [])
    with pytest.raises(ms.InvalidInput, match="scenario_probabilities has shape"):
        ms.schedule_reblocked_stochastic(
            units, reals, np.zeros((0, 2), dtype=np.int64), horizon, [], scenario_probabilities=[0.5, 0.5]
        )

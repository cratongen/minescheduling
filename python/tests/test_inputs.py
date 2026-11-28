"""Inputs, errors, serialization, and exports of the open-pit scheduler."""

from __future__ import annotations

import pickle

import minescheduling as ms
import numpy as np
import pytest

T = 3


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


def _caps(upper=9000.0):
    return [ms.CapacityLimit("mining", "total_tonnes", upper=[upper] * T)]


def _horizon():
    return ms.Horizon([1.0] * T, discount_rate=0.1)


@pytest.fixture
def model():
    return ms.datasets.synthetic_section(6, 3, seed=5)


@pytest.fixture
def arcs(model):
    return ms.datasets.cone_arcs(model["count"])


class _Wrapped:
    """A protocol object around a plain dict."""

    def __init__(self, d):
        self._d = d

    def __minetypes__(self):
        return self._d


def _run(model, arcs, **kw):
    return ms.schedule_openpit_dbs(
        arcs, _horizon(), _dests(), kw.pop("caps", _caps()), block_model=model, **kw
    )


def test_protocol_object_mapping_and_raw_arrays_agree(model, arcs):
    a = _run(model, arcs)
    b = _run(_Wrapped(model), arcs)
    tonnes = model["columns"]["density"].ravel() * 1000.0
    c = ms.schedule_openpit_dbs(
        arcs,
        _horizon(),
        _dests(),
        _caps(),
        coords=a.coords,
        tonnes=tonnes,
        attributes={"cu": model["columns"]["cu"].ravel()},
    )
    for r in (b, c):
        np.testing.assert_array_equal(r.period, a.period)
        assert r.npv == a.npv
    assert a.coords[0].tolist() == [5.0, 5.0, 5.0]
    assert a.coords[6].tolist() == [5.0, 5.0, 15.0]


def test_masked_model_and_table_attributes(model, arcs):
    full = _run(model, arcs)
    keep = np.arange(18)[6:]  # drop the bottom bench
    masked = dict(model)
    masked["layout"] = "masked"
    masked["index"] = keep
    masked["columns"] = {k: v.ravel()[keep] for k, v in model["columns"].items()}
    sub = ms.datasets.cone_arcs((6, 1, 2))
    res = ms.schedule_openpit_dbs(sub, _horizon(), _dests(), _caps(), block_model=masked)
    np.testing.assert_allclose(res.coords, full.coords[keep])
    cu = ms.Table({"cu": model["columns"]["cu"].ravel()[keep]})
    raw = dict(masked)
    raw["columns"] = {"density": masked["columns"]["density"]}
    via_table = ms.schedule_openpit_dbs(sub, _horizon(), _dests(), _caps(), block_model=raw, attributes=cu)
    np.testing.assert_array_equal(via_table.period, res.period)


def test_air_blocks_have_no_tonnes(model, arcs):
    m = dict(model)
    rho = model["columns"]["density"].copy()
    rho[2, 0, :] = np.nan
    m["columns"] = {"density": rho, "cu": model["columns"]["cu"]}
    res = _run(m, arcs)
    assert np.all(res.tonnes[12:] == 0.0)
    assert np.all(res.value[12:] == 0.0)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"layout": "subblocked"}, "sub-blocked"),
        ({"rotation": (10.0, 0.0, 0.0)}, "rotated"),
        ({"length_unit": "ft"}, "metres"),
        ({"kind": "mesh"}, "not a block model"),
    ],
)
def test_bad_block_models(model, arcs, change, match):
    with pytest.raises(ms.InvalidInput, match=match):
        _run({**model, **change}, arcs)


def test_bad_arguments(model, arcs):
    with pytest.raises(ms.InvalidInput, match="shape"):
        _run(model, arcs[:, :1])
    with pytest.raises(ms.InvalidInput, match="outside"):
        _run(model, arcs + 100)
    with pytest.raises(ms.InvalidInput, match="Horizon"):
        ms.schedule_openpit_dbs(arcs, 3, _dests(), _caps(), block_model=model)
    with pytest.raises(ms.InvalidInput, match="coords"):
        ms.schedule_openpit_dbs(arcs, _horizon(), _dests(), _caps())
    with pytest.raises(ms.InvalidInput):
        ms.Horizon([1.0, -1.0], discount_rate=0.1)
    with pytest.raises(ms.InvalidInput):
        ms.DestinationRule("mill", "smelter")
    with pytest.raises(ms.InvalidInput):
        ms.CapacityLimit("m", "total_tonnes", upper=[10.0], lower=[20.0])
    with pytest.raises(ms.InvalidInput):
        ms.CapacityLimit("m", "rock", upper=[10.0])


def test_missing_attribute(model, arcs):
    m = {**model, "columns": {"density": model["columns"]["density"]}}
    with pytest.raises(ms.MissingColumn, match="cu"):
        _run(m, arcs)


def test_infeasible_lower_bound(model, arcs):
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[1e9] * T, lower=[1e8] * T)]
    with pytest.raises(ms.InfeasibleSchedule) as err:
        _run(model, arcs, caps=caps)
    assert err.value.row is not None and err.value.violation > 0


def test_memory_budget(model, arcs):
    with pytest.raises(ms.InvalidInput, match="max_memory_bytes"):
        _run(model, arcs, max_memory_bytes=1)


def test_sinking_rate(model, arcs):
    res = _run(model, arcs, caps=_caps(1e9), sinking_rate_benches_per_period=1)
    bench_from_top = 2 - (np.asarray(res.coords[:, 2]) // 10).astype(int)
    mined = res.period >= 0
    assert np.all(res.period[mined] >= bench_from_top[mined])


def test_same_seed_same_schedule(model, arcs):
    a = _run(model, arcs, exact_threshold_block_periods=0, seed=3)
    b = _run(model, arcs, exact_threshold_block_periods=0, seed=3)
    assert a == b and a.to_json() == b.to_json()


def test_round_trips(model, arcs):
    res = _run(model, arcs)
    for obj in (_horizon(), *_dests(), *_caps(), res):
        assert type(obj).from_json(obj.to_json()) == obj
        assert pickle.loads(pickle.dumps(obj)) == obj
    design = ms.generate_schedule_phases(
        res,
        arcs,
        block_model=model,
        min_mining_width_m=10.0,
        min_pushback_width_m=10.0,
        phase_tonnes_bounds=(0, 10),
    )
    again = pickle.loads(pickle.dumps(design))
    assert again == design and np.array_equal(again.phase_id, design.phase_id)
    with pytest.raises(ms.InvalidInput):
        ms.OpenPitScheduleResult.from_json(res.to_json().replace('"period":[', '"period":[7,', 1))


def test_arrays_are_read_only(model, arcs):
    res = _run(model, arcs)
    with pytest.raises(ValueError):
        res.period[0] = 2


def test_table_exports(model, arcs):
    res = _run(model, arcs)
    d = res.__minetypes__()
    assert d["kind"] == "table" and d["protocol"] == 1
    assert {"x", "y", "z", "tonnes", "period", "destination", "expected_extraction_time", "cu"} <= set(
        d["columns"]
    )
    pt = res.period_table()
    assert pt.__minetypes__()["kind"] == "table" and len(pt) == T
    assert list(pt["period"]) == ["P1", "P2", "P3"]
    np.testing.assert_allclose(np.sum(pt["discounted_cash_flow"]), res.npv, rtol=1e-12)


def test_arrow_export(model, arcs):
    pa = pytest.importorskip("pyarrow")
    res = _run(model, arcs)
    table = pa.table(res)
    assert table.num_rows == res.num_blocks
    assert table.column("period").to_pylist() == res.period.tolist()


def test_to_block_model_leaves_base_unchanged(model, arcs):
    res = _run(model, arcs)
    before = set(model["columns"])
    out = res.to_block_model(model)
    assert set(model["columns"]) == before
    assert out["kind"] == "block_model"
    assert out["columns"]["period"].shape == (3, 1, 6)
    np.testing.assert_array_equal(out["columns"]["period"].ravel(), res.period)
    with pytest.raises(ms.InvalidInput):
        res.to_block_model(ms.datasets.synthetic_section(2, 2))


def test_phase_grid_sources_agree(model, arcs):
    res = _run(model, arcs, caps=_caps(20000.0))
    kw = {"min_mining_width_m": 20.0, "min_pushback_width_m": 20.0, "phase_tonnes_bounds": (0.0, 10.0)}
    a = ms.generate_schedule_phases(res, arcs, block_model=model, **kw)
    b = ms.generate_schedule_phases(res, arcs, grid_dims=(6, 1, 3), block_size=(10.0, 10.0, 10.0), **kw)
    c = ms.generate_schedule_phases(res, arcs, **kw)
    assert a == b == c
    with pytest.raises(ms.InvalidInput, match="at least"):
        ms.generate_schedule_phases(
            res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=10.0
        )


def test_phase_benches_reject_outside_predecessor(model, arcs):
    phase = np.full(18, -1, dtype=np.int32)
    phase[:6] = 0  # bottom bench only: its predecessors lie outside every phase
    with pytest.raises(ms.InvalidInput, match="outside every phase"):
        ms.schedule_phase_benches(phase, arcs, _horizon(), _dests(), _caps(), block_model=model)

"""Waste dump placement after a fixed pit schedule (issue L12).

The oracle is mining-kb `literature/kb/scheduling-extensions/py/test_landform_dump_mip.py`
(AASMP ch. 39): two-phase simplex over the three lift-opening periods of its toy. Its optima are
OP productivity 30.380952..., TB change of work 15.7, and Combo total work plus change 133.9
(its Combo objective leaves out the constant 5.0 of growth medium hauled to the stockpile).

Invariants: every source sends its volume in its period, no dump block exceeds its capacity, no
upper lift takes material before its lower lifts are full, stockpiles stay within capacity and
end empty, deadlines hold, and every unit of pit volume ends in a dump block.
"""

from __future__ import annotations

import pickle

import minescheduling as ms
import numpy as np
import pytest

NAN = np.nan
TOL = 1e-7


def _toy():
    """Blocks TSF, A1, A2, B1, the growth-medium (GM) stockpile, and the GM cap on A2.

    Sources are waste and GM. TSF fills by the end of period 1, B1 sits in a restriction zone
    for periods 0 and 1, A2 and the GM cap open once A1 is full, and GM rehandles from the
    stockpile to the cap from period 2 on.
    """
    volume = np.array([[10.0, 14.0, 12.0, 8.0], [3.0, 2.0, 0.0, 0.0]])
    capacity = np.array([12.0, 14.0, 12.0, 14.0, 10.0, 5.0])
    distance = np.full((2, 6, 4), NAN)
    distance[0, :4, :] = np.array([2.0, 1.2, 2.8, 3.5])[:, None]
    distance[0, 3, :2] = NAN
    distance[1, 4, :] = 1.0
    rehandle = np.full((6, 6, 4), NAN)
    rehandle[4, 5, 2:] = 2.5
    return {
        "volume": volume,
        "capacity": capacity,
        "distance": distance,
        "lifts": np.array([[1, 2], [1, 5]]),
        "full_by": np.array([1, -1, -1, -1, -1, -1]),
        "stockpile": np.array([False, False, False, False, True, False]),
        "rehandle_distance": rehandle,
    }


def _seeded(seed):
    """Two dumps of three lifts each, a tailings wall due by period 2, a stockpile, and three
    sources over five periods."""
    rng = np.random.default_rng(seed)
    s, t = 3, 5
    capacity = np.array([20.0, 15.0, 20.0, 35.0, 25.0, 15.0, 25.0, 20.0, 12.0])
    volume = rng.uniform(8.0, 16.0, size=(s, t))
    volume[2] = rng.uniform(0.0, 2.0, size=t)
    distance = rng.uniform(1.0, 4.0, size=(s, 9, t))
    distance[:2, 7, :] = NAN
    distance[2, :, :] = NAN
    distance[2, 7, :] = 0.5
    distance[:, 3, :1] = NAN
    rehandle = np.full((9, 9, t), NAN)
    rehandle[7, 8, :] = 1.5
    rehandle[7, 2, :] = 2.0
    return {
        "volume": volume,
        "capacity": capacity,
        "distance": distance,
        "lifts": np.array([[0, 1], [1, 2], [3, 4], [4, 5], [2, 8]]),
        "full_by": np.array([-1, -1, -1, -1, -1, -1, 2, -1, -1]),
        "stockpile": np.array([False] * 7 + [True, False]),
        "rehandle_distance": rehandle,
    }


def _run(inputs, objective, **kw):
    args = {k: v for k, v in inputs.items() if k not in ("volume", "capacity", "distance")}
    return ms.schedule_waste_dumps(
        inputs["volume"], inputs["capacity"], inputs["distance"], objective=objective, **args, **kw
    )


def _check(res, inputs):
    """Independent recheck of the placement against the inputs."""
    vol, cap, dist = inputs["volume"], inputs["capacity"], inputs["distance"]
    pile, rd = inputs["stockpile"], inputs["rehandle_distance"]
    scale = max(1.0, float(vol.max()), float(cap.max()))
    x, r = res.flow, res.rehandle
    assert np.all(x >= -TOL * scale) and np.all(r >= -TOL * scale)
    assert np.all(x[~np.isfinite(dist)] == 0.0) and np.all(r[~np.isfinite(rd)] == 0.0)
    # Volume balance per source and period.
    np.testing.assert_allclose(x.sum(axis=1), vol, rtol=0.0, atol=TOL * scale)
    placed = x.sum(axis=0) + r.sum(axis=0)
    out = r.sum(axis=1)
    content = np.cumsum(placed - out, axis=1)
    np.testing.assert_allclose(res.placed, placed, rtol=0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(res.content, content, rtol=0.0, atol=1e-12 * scale)
    # Dump capacity, stockpile inventory, and empty stockpiles at the end.
    assert np.all(content <= cap[:, None] + TOL * scale)
    assert np.all(content >= -TOL * scale)
    assert np.all(np.abs(content[pile, -1]) <= TOL * scale)
    # Deadlines.
    for j, p in enumerate(inputs["full_by"]):
        if p >= 0:
            assert content[j, p] >= cap[j] - TOL * scale
    # Lift order: an upper lift takes nothing until its lower lift is full the period before.
    for lower, upper in inputs["lifts"]:
        for t in range(vol.shape[1]):
            if placed[upper, t] > TOL * scale:
                assert t > 0 and content[lower, t - 1] >= cap[lower] - TOL * scale
            if res.open_period[upper] < 0 or t < res.open_period[upper]:
                assert placed[upper, t] <= TOL * scale
    # Mass balance: every unit of pit volume ends in a dump block.
    assert float(content[~pile, -1].sum()) == pytest.approx(float(vol.sum()), rel=1e-9, abs=TOL * scale)
    work = np.nansum(np.where(np.isfinite(dist), dist * x, 0.0), axis=(0, 1)) + np.nansum(
        np.where(np.isfinite(rd), rd * r, 0.0), axis=(0, 1)
    )
    np.testing.assert_allclose(res.work, work, rtol=1e-12, atol=1e-12 * scale)
    assert res.total_deviation == pytest.approx(float(np.abs(np.diff(work)).sum()), rel=1e-12, abs=1e-12)
    assert res.verify() <= 1e-9
    assert res.status == "optimal"


@pytest.fixture(scope="module")
def toy_runs():
    inputs = _toy()
    runs = {o: _run(inputs, o) for o in ("productivity", "balance", "weighted", "work")}
    return inputs, runs


def test_toy_matches_the_kb_check(toy_runs) -> None:
    inputs, runs = toy_runs
    for res in runs.values():
        _check(res, inputs)
        # A2 and the GM cap open in period 3 (1-based period 4 in the KB check).
        assert res.open_period.tolist() == [0, 0, 3, 0, 0, 3]
        assert res.objective_value == pytest.approx(res.bound, rel=1e-9, abs=1e-9)
    op, tb, cb, work = runs["productivity"], runs["balance"], runs["weighted"], runs["work"]
    assert op.productivity == pytest.approx(30.380952380952383, rel=1e-12)
    assert op.objective_value == pytest.approx(op.productivity, rel=1e-12)
    assert tb.total_deviation == pytest.approx(15.7, rel=1e-12)
    assert tb.objective_value == pytest.approx(15.7, rel=1e-12)
    assert cb.total_work + cb.total_deviation == pytest.approx(133.9, rel=1e-12)
    assert cb.objective_value == pytest.approx(133.9, rel=1e-12)
    # The Pareto ordering of the KB check.
    assert tb.total_deviation < op.total_deviation - 1e-6
    assert op.productivity >= tb.productivity - 1e-6
    assert cb.total_work <= tb.total_work + 1e-6
    assert cb.total_deviation <= op.total_deviation + 1e-6
    for res in runs.values():
        assert work.total_work <= res.total_work + 1e-9
    # Growth medium leaves the stockpile in full, onto the cap.
    assert float(work.rehandle[4, 5].sum()) == pytest.approx(5.0, rel=1e-12)


@pytest.mark.parametrize("seed", [3, 17, 2026])
def test_seeded_lifts_stockpile_and_deadline(seed) -> None:
    inputs = _seeded(seed)
    runs = {o: _run(inputs, o, seed=seed) for o in ("work", "balance", "weighted", "productivity")}
    for res in runs.values():
        _check(res, inputs)
    w, b, c = runs["work"], runs["balance"], runs["weighted"]
    assert w.total_work <= b.total_work + 1e-7 and w.total_work <= c.total_work + 1e-7
    assert b.total_deviation <= w.total_deviation + 1e-7 and b.total_deviation <= c.total_deviation + 1e-7
    assert c.objective_value <= w.total_work + w.total_deviation + 1e-7
    again = _run(inputs, "weighted", seed=seed + 1)
    assert again.objective_value == pytest.approx(c.objective_value, rel=1e-9)


def test_balance_weight_trades_work_for_smoothness() -> None:
    inputs = _seeded(5)
    light = _run(inputs, "weighted", balance_weight=0.0)
    heavy = _run(inputs, "weighted", balance_weight=50.0)
    assert light.total_work <= heavy.total_work + 1e-7
    assert heavy.total_deviation <= light.total_deviation + 1e-7
    assert light.objective_value == pytest.approx(_run(inputs, "work").objective_value, rel=1e-9)


def test_round_trips_and_table(toy_runs) -> None:
    _, runs = toy_runs
    res = runs["weighted"]
    back = ms.DumpScheduleResult.from_json(res.to_json())
    assert back == res and pickle.loads(pickle.dumps(res)) == res
    assert pickle.loads(pickle.dumps(res._inner)) == res._inner
    tbl = res.table()
    assert tbl.column_names == ("period", "placed_volume", "rehandled_volume", "haulage_work", "work_change")
    np.testing.assert_allclose(tbl["placed_volume"], [13.0, 16.0, 12.0, 8.0], rtol=1e-12)
    np.testing.assert_allclose(tbl["rehandled_volume"], res.rehandle.sum(axis=(0, 1)), rtol=1e-12)
    assert float(np.abs(tbl["work_change"]).sum()) == pytest.approx(res.total_deviation, rel=1e-12)
    assert res.flow.flags.writeable is False


def test_deterministic_across_runs() -> None:
    inputs = _seeded(11)
    a, b = _run(inputs, "balance"), _run(inputs, "balance")
    assert a == b


def test_bad_inputs_raise() -> None:
    inputs = _toy()
    with pytest.raises(ms.InvalidInput, match="cycle"):
        _run({**inputs, "lifts": np.array([[1, 2], [2, 1]])}, "work")
    with pytest.raises(ms.InvalidInput, match="stockpile"):
        _run({**inputs, "lifts": np.array([[1, 4]])}, "work")
    with pytest.raises(ms.InvalidInput, match="rehandle_distance"):
        _run({**inputs, "rehandle_distance": None}, "work")
    bad = inputs["distance"].copy()
    bad[0, 0, 0] = -1.0
    with pytest.raises(ms.InvalidInput, match="distance"):
        _run({**inputs, "distance": bad}, "work")
    zero = inputs["distance"].copy()
    zero[0, 0, 0] = 0.0
    _check(_run({**inputs, "distance": zero}, "work"), {**inputs, "distance": zero})
    with pytest.raises(ms.InvalidInput, match="productivity"):
        _run({**inputs, "distance": zero}, "productivity")
    closed = inputs["distance"].copy()
    closed[0, :, 0] = NAN
    with pytest.raises(ms.InvalidInput, match="no dump block"):
        _run({**inputs, "distance": closed}, "work")
    with pytest.raises(ms.InvalidInput, match="objective"):
        _run(inputs, "trucks")
    with pytest.raises(ms.InvalidInput, match="full_by"):
        _run({**inputs, "full_by": np.array([1, -1, -1, -1, 0, -1])}, "work")
    with pytest.raises(ms.InvalidInput, match="memory budget"):
        _run(inputs, "work", max_memory_bytes=1)
    small = inputs["capacity"].copy()
    small[3] = 0.0
    with pytest.raises(ms.InfeasibleSchedule):
        _run({**inputs, "capacity": small}, "work")

"""L19: sequenced bins in phase-bench scheduling. A panel is a cluster of bins mined along a
mining direction, in one period or in two consecutive ones. The integer optimum is checked
against an enumeration of every panel schedule written here in NumPy, and the default path
against the schedule it gave before the keyword existed."""

from __future__ import annotations

import itertools

import minescheduling as ms
import numpy as np
import pytest

NX, NY, NZ, T, BINS = 8, 2, 3, 4, 4
PRICE, RECOVERY, PROC, MINE = 40.0, 0.9, 12.0, 2.0
MINING, MILLING = 13000.0, 9000.0


def _dests():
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


def _caps(mining=MINING, milling=MILLING, periods=T):
    return [
        ms.CapacityLimit("mining", "total_tonnes", upper=[mining] * periods),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[milling] * periods),
    ]


def _model(seed):
    """Two phases side by side, three benches, four bins of two blocks in every panel."""
    rng = np.random.default_rng(seed)
    iz, iy, ix = (a.ravel() for a in np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij"))
    n = ix.size
    coords = np.stack([5.0 + 10.0 * ix, 5.0 + 10.0 * iy, 5.0 + 10.0 * iz], axis=1)
    tonnes = 1000.0 * rng.uniform(0.9, 1.1, n)
    cu = np.where(rng.random(n) < 0.5, rng.uniform(0.3, 1.5, n), 0.05)
    below = np.flatnonzero(iz < NZ - 1)
    arcs = np.stack([below, below + NX * NY], axis=1)  # each block needs the block above it
    phase = (ix // BINS).astype(np.int32)
    sequence = (ix % BINS).astype(np.int32)  # both phases advance east
    bench = NZ - 1 - iz  # 0 at the top
    return coords, tonnes, cu, arcs, phase, sequence, bench


def _run(model, *, bins=True, caps=None, periods=T, **kw):
    coords, tonnes, cu, arcs, phase, sequence, _ = model
    return ms.schedule_phase_benches(
        phase,
        arcs,
        ms.Horizon([1.0] * periods, discount_rate=0.10),
        _dests(),
        _caps(periods=periods) if caps is None else caps,
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": cu},
        bench_lag=1,
        bin_sequence=sequence if bins else None,
        **kw,
    )


def _bins(model):
    """Value, rock tonnes and mill tonnes of every bin, indexed (phase, bench, bin)."""
    _, tonnes, cu, _, phase, sequence, bench = model
    mill = tonnes * (cu * RECOVERY * PRICE - PROC - MINE)
    waste = -tonnes * MINE
    shape = (2, NZ, BINS)
    value, rock, ore = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(value, (phase, bench, sequence), np.maximum(mill, waste))
    np.add.at(rock, (phase, bench, sequence), tonnes)
    np.add.at(ore, (phase, bench, sequence), np.where(mill > waste, tonnes, 0.0))
    return value, rock, ore


def _enumerate(model, periods, mining, milling):
    """Best NPV over every sequenced panel schedule.

    A panel stays, or starts in period ``s`` with its first ``k`` bins there and the rest in
    ``s + 1`` (nothing after the last period). It starts once the bench above and, for phase 1,
    the lead bench of phase 0 are finished.
    """
    value, rock, ore = _bins(model)
    df = 1.1 ** -np.arange(1, periods + 1)
    options = [(-1, 0)] + [(s, k) for s in range(periods) for k in range(1, BINS + 1)]
    best = -np.inf
    used = np.zeros((2, periods + 1))
    finish = {}

    def go(i, npv):
        nonlocal best
        if i == len(panels):
            best = max(best, npv)
            return
        p, b = panels[i]
        needs = [(p, b - 1)] if b > 0 else []
        if p == 1:
            needs.append((0, min(b + 1, NZ - 1)))
        ready = max((finish[q] for q in needs), default=0)
        for s, k in options:
            if s < 0:
                finish[(p, b)] = periods  # never finished: nothing below can start
                go(i + 1, npv)
                continue
            if s < ready:
                continue
            tail = k < BINS and s + 1 < periods
            add = np.zeros((2, periods + 1))
            add[0, s], add[1, s] = rock[p, b, :k].sum(), ore[p, b, :k].sum()
            gain = df[s] * value[p, b, :k].sum()
            if tail:
                add[0, s + 1], add[1, s + 1] = rock[p, b, k:].sum(), ore[p, b, k:].sum()
                gain += df[s + 1] * value[p, b, k:].sum()
            if np.any(used[0] + add[0] > mining + 1e-6) or np.any(used[1] + add[1] > milling + 1e-6):
                continue
            used[:] += add
            finish[(p, b)] = s if k == BINS else s + 1 if tail else periods
            go(i + 1, npv + gain)
            used[:] -= add

    # Phase 1 needs lead benches of phase 0, so phase 0 goes first.
    panels = [(0, b) for b in range(NZ)] + [(1, b) for b in range(NZ)]
    go(0, 0.0)
    return best


def _check_sequence(model, period, periods):
    """Each panel: its mined bins are a prefix, in one period or two consecutive ones."""
    _, _, _, _, phase, sequence, bench = model
    split = 0
    for p, b in itertools.product(range(2), range(NZ)):
        inside = (phase == p) & (bench == b)
        by_bin = [np.unique(period[inside & (sequence == k)]) for k in range(BINS)]
        assert all(len(u) == 1 for u in by_bin), "a bin is split between periods"
        t = np.array([u[0] for u in by_bin])
        mined = int(np.sum(t >= 0))
        assert np.all(t[:mined] >= 0) and np.all(t[mined:] < 0), "the mined bins are no prefix"
        if mined == 0:
            continue
        assert np.all(np.diff(t[:mined]) >= 0), "bins out of sequence"
        assert t[mined - 1] - t[0] <= 1, "a panel over three periods"
        assert mined == BINS or t[0] == periods - 1, "a panel left unfinished before the last period"
        split += int(t[mined - 1] > t[0])
    return split


@pytest.mark.parametrize("seed", range(4))
def test_sequenced_schedule_is_the_enumerated_optimum(seed):
    model = _model(1900 + seed)
    _, tonnes, cu, arcs, _, _, _ = model
    res = _run(model)
    assert res.method == "exact"
    period = np.asarray(res.period)
    _check_sequence(model, period, T)
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
    want = _enumerate(model, T, MINING, MILLING)
    assert res.npv == pytest.approx(want, rel=1e-6)
    assert res.npv <= res.lp_upper_bound * (1 + 1e-9)

    # Mass and metal balance, recomputed from the blocks.
    assert res.verify_balance() <= 1e-9
    table = res.period_table()
    to_mill = np.asarray(res.destination) == 0
    for t in range(T):
        here = period == t
        assert table["mined_tonnes"][t] == pytest.approx(tonnes[here].sum(), rel=1e-9, abs=1e-9)
        assert table["mill_tonnes"][t] == pytest.approx(tonnes[here & to_mill].sum(), rel=1e-9, abs=1e-9)
        assert tonnes[here].sum() <= MINING * (1 + 1e-9)
        assert tonnes[here & to_mill].sum() <= MILLING * (1 + 1e-9)
    metal = float(np.sum((tonnes * cu)[period >= 0]))
    assert float(np.sum(table["mined_cu_metal"])) == pytest.approx(metal, rel=1e-9)


def test_a_panel_too_large_for_one_period_is_split_where_the_panel_schedule_leaves_it():
    model = _model(1907)
    periods = 8
    caps = _caps(6500.0, 4500.0, periods)  # a panel holds about 8,000 t
    whole = _run(model, bins=False, caps=caps, periods=periods)
    assert np.all(np.asarray(whole.period) == -1)
    res = _run(model, caps=caps, periods=periods)
    assert _check_sequence(model, np.asarray(res.period), periods) >= 3
    assert res.npv > 0 and res.npv <= res.lp_upper_bound * (1 + 1e-9)
    assert res.verify_balance() <= 1e-9


def test_one_bin_per_panel_is_the_panel_schedule():
    model = _model(1911)
    whole = _run(model, bins=False)
    one = ms.schedule_phase_benches(
        model[4],
        model[3],
        ms.Horizon([1.0] * T, discount_rate=0.10),
        _dests(),
        _caps(),
        coords=model[0],
        tonnes=model[1],
        attributes={"cu": model[2]},
        bench_lag=1,
        bin_sequence=np.zeros(len(model[1]), dtype=np.int64),
    )
    assert whole.method == one.method == "exact"
    assert one.npv == pytest.approx(whole.npv, rel=1e-6)
    assert one.lp_upper_bound == pytest.approx(whole.lp_upper_bound, rel=2e-6)


def test_list_schedule_above_the_exact_threshold_keeps_the_invariants():
    model = _model(1913)
    caps = _caps(6500.0, 4500.0, 8)
    res = _run(model, caps=caps, periods=8, exact_threshold_block_periods=0)
    assert res.method == "heuristic"
    assert _check_sequence(model, np.asarray(res.period), 8) >= 1
    assert 0 < res.npv <= res.lp_upper_bound * (1 + 1e-9)
    assert res.verify_balance() <= 1e-9
    again = _run(model, caps=caps, periods=8, exact_threshold_block_periods=0)
    assert np.array_equal(res.period, again.period) and res.npv == again.npv


def test_bin_sequence_inputs_are_checked():
    model = _model(1917)
    coords, tonnes, cu, arcs, phase, sequence, _ = model
    kw = {"coords": coords, "tonnes": tonnes, "attributes": {"cu": cu}, "bench_lag": 1}
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    with pytest.raises(ms.InvalidInput, match="bin_sequence must be an integer array"):
        ms.schedule_phase_benches(phase, arcs, horizon, _dests(), _caps(), bin_sequence=sequence[:-1], **kw)
    with pytest.raises(ms.InvalidInput, match="bin_sequence must be an integer array"):
        ms.schedule_phase_benches(
            phase, arcs, horizon, _dests(), _caps(), bin_sequence=sequence.astype(float), **kw
        )
    floor = [ms.CapacityLimit("mining", "total_tonnes", upper=[MINING] * T, lower=[1000.0] * T)]
    with pytest.raises(ms.InvalidInput, match="upper limits only"):
        ms.schedule_phase_benches(phase, arcs, horizon, _dests(), floor, bin_sequence=sequence, **kw)
    # Block 1 needs block 0 of its own panel, so it cannot come first.
    inner = np.vstack([arcs, [[1, 0]]])
    backwards = sequence.copy()
    backwards[[0, 1]] = backwards[[1, 0]]
    with pytest.raises(ms.InvalidInput, match="before block 0 of the same panel"):
        ms.schedule_phase_benches(phase, inner, horizon, _dests(), _caps(), bin_sequence=backwards, **kw)

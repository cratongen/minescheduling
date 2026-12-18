"""L20: the TopoSort variants of Rudge, Hill, Place and Poblete (Strategic Mine Planning 2026,
pp. 485-488) in the rounding of the block schedule and of the multi-destination schedule.

The pit is a seeded section of 240 blocks with two barren benches over the ore, a mining limit
and a mill limit, over eight periods. Every variant is run alone through the routing LP (its
Optimised-Destinations pass) and its plan is checked here in NumPy: precedence, both limits,
the balance and the LP bound. The portfolio is checked against each variant and against the
run without variants, and the results against the thread count."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import minescheduling as ms
import numpy as np
import pytest

NX, NZ, T, SEED = 30, 8, 8, 2020
ALL = range(1, 15)


def _dests():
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


def _pit():
    """Model, arcs, tonnes, and the mining and mill limits of a period."""
    model = ms.datasets.synthetic_section(NX, NZ, seed=SEED)
    model["columns"]["cu"][NZ - 2 :] = 0.02  # z rises with the index: the two top benches
    tonnes = model["columns"]["density"].ravel() * 1000.0
    ore = model["columns"]["cu"].ravel() * 0.88 * 40.0 > 12.0
    mining = 0.9 * tonnes.sum() / T
    milling = 0.8 * tonnes[ore].sum() / T
    return model, ms.datasets.cone_arcs(model["count"]), tonnes, mining, milling


def _caps(mining, milling):
    return [
        ms.CapacityLimit("mining", "total_tonnes", upper=[mining] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[milling] * T),
    ]


def _routed(*, pile=False, **kw):
    model, arcs, _, mining, milling = _pit()
    piles = [ms.StockpileSpec("low_grade", "cu", num_bins=3, reclaim_cost_per_t=0.5)] if pile else []
    return ms.schedule_openpit_stockpiles_blending(
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        _dests(),
        piles,
        _caps(mining, milling),
        block_model=model,
        seed=SEED,
        **kw,
    )


def _dbs(**kw):
    model, arcs, _, mining, milling = _pit()
    return ms.schedule_openpit_dbs(
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        _dests(),
        _caps(mining, milling),
        block_model=model,
        exact_threshold_block_periods=0,
        seed=SEED,
        **kw,
    )


def _check_precedence(period):
    _, arcs, _, _, _ = _pit()
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])


def _check_routed(res):
    """Precedence, both limits from the routing arrays, the balance, and the LP bound."""
    _, _, tonnes, mining, milling = _pit()
    period = np.asarray(res.period)
    _check_precedence(period)
    to_mill = tonnes * res.routing_fractions[:, 0]
    reclaim = res.bin_reclaim_tonnes[:, :, 0, :].sum(axis=(0, 1)) if res.stockpile_names else np.zeros(T)
    for t in range(T):
        assert tonnes[period == t].sum() <= mining * (1 + 1e-9)
        assert to_mill[period == t].sum() + reclaim[t] <= milling * (1 + 1e-7)
    assert res.verify_balance() <= 1e-9
    assert res.v_bin <= res.lp_upper_bound * (1 + 1e-9)


@pytest.fixture(scope="module")
def alone():
    """Each Table 3 variant as the only source of periods, without stockpiles."""
    return [_routed(alpha_points=(), toposort_variants=[k]) for k in ALL]


def test_every_variant_gives_a_feasible_plan_after_the_destination_pass(alone):
    for k, res in zip(ALL, alone, strict=True):
        assert (res.method, res.toposort_variant, res.toposort_threshold) == ("toposort_variant", 0, None), k
        assert np.any(res.period >= 0), k
        _check_routed(res)
    # Variant 1 alone leaves a gap of more than 2% to the LP bound.
    assert alone[0].v_bin < 0.98 * alone[0].lp_upper_bound
    # Rearranging destinations changes the periods of variant 2, and the extraction-only
    # variants mine what the mill limit would hold back.
    assert not np.array_equal(alone[1].period, alone[2].period)
    assert len({res.period.tobytes() for res in alone}) >= 8


def test_the_portfolio_is_no_worse_than_any_variant_or_than_no_variants(alone):
    plain = _routed()
    best = _routed(toposort_variants=ALL)
    _check_routed(best)
    assert plain.toposort_variant is None and plain.method == "lp_toposort"
    assert best.lp_upper_bound == plain.lp_upper_bound
    assert best.v_bin >= max(plain.v_bin, *(res.v_bin for res in alone))
    assert best.v_bin >= alone[0].v_bin
    # On this pit a variant wins, and the result names it.
    assert best.method == "toposort_variant"
    assert best.v_bin == alone[best.toposort_variant].v_bin > plain.v_bin
    assert np.array_equal(best.period, alone[best.toposort_variant].period)
    again = _routed(toposort_variants=ALL)
    assert again == best and ms.StockpileScheduleResult.from_json(best.to_json()) == best


def test_variants_with_a_stockpile():
    plain = _routed(pile=True)
    best = _routed(pile=True, toposort_variants=ALL)
    _check_routed(best)
    assert best.v_bin >= plain.v_bin
    for k in (3, 6):  # rearranged destinations, and extraction limits alone
        res = _routed(pile=True, alpha_points=(), toposort_variants=[k])
        assert res.method == "toposort_variant"
        _check_routed(res)
        assert res.v_bin <= best.v_bin


def test_block_schedule_with_variants_keeps_the_invariants():
    _, _, tonnes, mining, milling = _pit()
    custom = [{"weighting": "middle", "capacity": "lp_guided", "guide": True, "ore_first": True}]
    for variants in (ALL, custom):
        res = _dbs(toposort_variants=variants)
        period = np.asarray(res.period)
        _check_precedence(period)
        to_mill = np.asarray(res.destination) == 0
        for t in range(T):
            assert tonnes[period == t].sum() <= mining * (1 + 1e-9)
            assert tonnes[(period == t) & to_mill].sum() <= milling * (1 + 1e-9)
        assert res.verify_balance() <= 1e-9
        assert 0 < res.npv <= res.lp_upper_bound * (1 + 1e-9)
        assert _dbs(toposort_variants=variants) == res
    assert _dbs(toposort_variants=()) == _dbs()


def _fingerprint(threads: str) -> list[str]:
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); import test_l20_toposort_variants as t; "
        "print(json.dumps([t._routed(toposort_variants=t.ALL).to_json(), t._dbs(toposort_variants=t.ALL).to_json()]))"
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
    one, two, eight = _fingerprint("1"), _fingerprint("2"), _fingerprint("8")
    assert one == two == eight


@pytest.mark.parametrize(
    ("variants", "message"),
    [
        ([0], "row numbers from 1"),
        ([15], "numbered 1 to 14"),
        ([True], "row numbers from 1"),
        (3, "must be a sequence"),
        ("table3", "must be a sequence"),
        ([{"weight": "max"}], "unknown keys"),
        ([{"weighting": "last"}], "TopoSort weighting"),
        ([{"capacity": "guided"}], "TopoSort capacity"),
        ([{"guide": True}], "guide capacity needs"),
        ([{"ore_first": 1}], "must be a bool"),
    ],
)
def test_variant_inputs_are_checked(variants, message):
    with pytest.raises(ms.InvalidInput, match=message):
        _dbs(toposort_variants=variants)
    with pytest.raises(ms.InvalidInput, match=message):
        _routed(toposort_variants=variants)


def test_thresholds_may_be_empty_only_with_variants():
    with pytest.raises(ms.InvalidInput, match="non-empty without toposort_variants"):
        _routed(alpha_points=())

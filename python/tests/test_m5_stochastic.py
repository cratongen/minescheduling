"""M5: two-stage stochastic production scheduling.

The oracles are independent of the solver: a NumPy brute force over every period
assignment with the recourse routing, the target deviations, and the lower-tail CVaR in
closed form; the Rockafellar-Uryasev maximum over its breakpoints; the deterministic M2
scheduler with a hard capacity; and the reduction of S identical realizations to one.
"""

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

MINE = 2.0
PROC = 6.0
REC = 0.9
PRICE = 20.0
NO_ARCS = np.zeros((0, 2), dtype=np.int64)


def _dests() -> list[ms.DestinationRule]:
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=REC,
            net_price=PRICE,
            processing_cost_per_t=PROC,
            mining_cost_per_t=MINE,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=MINE),
    ]


def _horizon(t: int) -> ms.Horizon:
    return ms.Horizon([1.0] * t, discount_rate=0.1, geological_risk_rate=0.25)


class _Case:
    """A stochastic instance as plain arrays, shared by the solver call and the oracle."""

    def __init__(self, seed: int, n: int, t: int, s: int, rows: bool = True, arcs: bool = True) -> None:
        rng = np.random.default_rng(seed)
        self.n, self.T, self.S = n, t, s
        self.tonnes = rng.uniform(50.0, 150.0, size=(n, s))
        self.cu = rng.lognormal(np.log(0.5), 0.6, size=(n, s))
        pairs = []
        if arcs:
            for i in range(1, n):
                for j in rng.choice(i, size=min(i, 2), replace=False):
                    if rng.random() < 0.5:
                        pairs.append((i, int(j)))
        self.arcs = np.array(pairs, dtype=np.int64).reshape(-1, 2)
        cap = self.tonnes.sum(axis=0).mean() / t
        self.rows = (
            [
                ms.TargetDeviationRow("mining", "total_tonnes", upper=[0.6 * cap] * t, surplus_penalty=3.0),
                ms.TargetDeviationRow(
                    "milling", "ore_tonnes:mill", lower=[0.3 * cap] * t, shortfall_penalty=1.5
                ),
                ms.TargetDeviationRow("copper", "metal:cu", upper=[0.25 * cap] * t, surplus_penalty=4.0),
                ms.TargetDeviationRow(
                    "head",
                    "grade:mill:cu",
                    lower=[0.6] * t,
                    upper=[1.0] * t,
                    shortfall_penalty=8.0,
                    surplus_penalty=2.0,
                ),
            ]
            if rows
            else []
        )

    def run(self, **kw: object) -> ms.StochasticScheduleResult:
        args: dict[str, object] = {"tonnes": self.tonnes, "realizations": {"cu": self.cu}}
        args.update(kw)
        rows = args.pop("target_rows", self.rows)
        return ms.schedule_stochastic(self.n, self.S, self.arcs, _horizon(self.T), _dests(), rows, **args)


def _values(tonnes: np.ndarray, cu: np.ndarray) -> np.ndarray:
    """Unit value per destination (mill, waste), shape (2, N, S)."""
    mill = tonnes * (cu * REC * PRICE - PROC - MINE)
    waste = -tonnes * MINE
    return np.stack([mill, waste])


def _routing(case: _Case, stage: str) -> np.ndarray:
    """Destination per unit and scenario: per-scenario argmax, or the argmax in expectation.

    Ties go to waste first, then to list order.
    """
    v = _values(case.tonnes, case.cu)
    p = np.full(case.S, 1.0 / case.S)
    if stage == "first_stage":
        ev = v @ p
        dest = np.where(ev[0] > ev[1], 0, 1)
        return np.repeat(dest[:, None], case.S, axis=1)
    return np.where(v[0] > v[1], 0, 1)


def _lower_tail(x: np.ndarray, p: np.ndarray, alpha: float) -> float:
    order = np.argsort(x, kind="stable")
    acc, total = 0.0, 0.0
    for k in order:
        take = min(p[k], alpha - acc)
        if take <= 0:
            break
        total += take * x[k]
        acc += take
    return total / alpha


def _evaluate(
    case: _Case, period: np.ndarray, *, stage: str = "recourse", cvar=None
) -> dict[str, np.ndarray]:
    """Cash flow (T, S), period CVaR, and objective of a schedule, from first principles."""
    h = _horizon(case.T)
    df, rf = np.asarray(h.discount_factors), np.asarray(h.risk_discount_factors)
    dest = _routing(case, stage)
    v = _values(case.tonnes, case.cu)
    value = np.where(dest == 0, v[0], v[1])
    p = np.full(case.S, 1.0 / case.S)
    cf = np.zeros((case.T, case.S))
    before: dict[str, np.ndarray] = {}
    for t in range(case.T):
        at = (period == t)[:, None]
        mill = at & (dest == 0)
        cf[t] = df[t] * (value * at).sum(axis=0)
        for row in case.rows:
            kind = row.kind
            if kind == "total_tonnes":
                a, b = (case.tonnes * at).sum(axis=0), None
            elif kind.startswith("attribute:"):
                _, name, *where = kind.split(":")
                sent = at if not where else at & (dest == ["mill", "waste"].index(where[0]))
                a, b = (case.tonnes * getattr(case, name) * sent).sum(axis=0), None
            elif kind == "ore_tonnes:mill":
                a, b = (case.tonnes * mill).sum(axis=0), None
            elif kind == "metal:cu":
                a, b = (case.tonnes * case.cu * mill).sum(axis=0), None
            else:
                a, b = (case.tonnes * case.cu * mill).sum(axis=0), (case.tonnes * mill).sum(axis=0)
            up = row.upper[t] if row.upper else None
            lo = row.lower[t] if row.lower else None
            if row.smooth:
                change = a - before.get(row.name, a)
                before[row.name] = a
                sur, sho = np.maximum(0.0, change), np.maximum(0.0, -change)
            elif b is None:
                sur = np.maximum(0.0, a - up) if up is not None else 0.0
                sho = np.maximum(0.0, lo - a) if lo is not None and lo > 0 else 0.0
            else:
                sur = np.maximum(0.0, a - up * b) if up is not None else 0.0
                sho = np.maximum(0.0, lo * b - a) if lo is not None and lo > 0 else 0.0
            cf[t] -= rf[t] * ((row.surplus_penalty or 0.0) * sur + (row.shortfall_penalty or 0.0) * sho)
    lam = 0.0 if cvar is None else cvar.weight
    alpha = 1.0 if cvar is None else cvar.alpha
    tail = np.array([_lower_tail(cf[t], p, alpha) for t in range(case.T)])
    objective = float(((1 - lam) * (cf @ p) + lam * tail).sum())
    return {"cash_flow": cf, "cvar": tail, "objective": objective}


def _feasible(case: _Case, period: np.ndarray) -> bool:
    for i, j in case.arcs:
        if period[i] >= 0 and (period[j] < 0 or period[j] > period[i]):
            return False
    return True


def _brute(case: _Case, **kw: object) -> tuple[float, np.ndarray]:
    best, arg = -np.inf, None
    for combo in itertools.product(range(-1, case.T), repeat=case.n):
        period = np.array(combo)
        if not _feasible(case, period):
            continue
        obj = _evaluate(case, period, **kw)["objective"]
        if obj > best:
            best, arg = obj, period
    return best, arg


def _close(a: float, b: float, rtol: float = 1e-7) -> bool:
    return abs(a - b) <= rtol * max(1.0, abs(a), abs(b))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize(
    "cvar", [None, ms.PeriodCvarConfig(0.25, weight=0.5), ms.PeriodCvarConfig(0.4, weight=0.3)]
)
def test_exact_schedule_matches_brute_force(seed: int, cvar: ms.PeriodCvarConfig | None) -> None:
    case = _Case(seed, n=5, t=2, s=4)
    best, _ = _brute(case, cvar=cvar)
    res = case.run(period_cvar=cvar)
    assert res.method == "exact"
    assert _close(res.objective, best, 1e-6)
    assert _close(_evaluate(case, np.asarray(res.period), cvar=cvar)["objective"], res.objective)
    assert res.lp_upper_bound >= best - 1e-6 * max(1.0, abs(best))
    assert res.master_lower_bound <= res.lp_upper_bound + 1e-9
    assert res.verify() <= 1e-9
    np.testing.assert_allclose(
        res.period_cash_flow_by_scenario,
        _evaluate(case, np.asarray(res.period), cvar=cvar)["cash_flow"],
        rtol=1e-9,
        atol=1e-7,
    )


def test_heuristic_schedule_is_bounded_and_exactly_evaluated() -> None:
    case = _Case(4, n=6, t=2, s=4)
    best, _ = _brute(case)
    res = case.run(exact_threshold_unit_periods=0)
    assert res.method == "heuristic"
    ev = _evaluate(case, np.asarray(res.period))["objective"]
    assert _close(ev, res.objective)
    assert res.objective <= best + 1e-6 * abs(best)
    assert res.lp_upper_bound >= best - 1e-6 * abs(best)


@pytest.mark.parametrize("seed", [5, 6])
def test_lp_bound_is_tight_without_target_rows(seed: int) -> None:
    case = _Case(seed, n=6, t=3, s=3, rows=False)
    best, _ = _brute(case)
    res = case.run()
    assert _close(res.lp_upper_bound, best, 1e-6)
    assert _close(res.objective, best, 1e-6)


@pytest.mark.parametrize("threshold", [2000, 0])
def test_identical_realizations_reduce_to_one(threshold: int) -> None:
    one = _Case(7, n=8, t=3, s=1)
    many = _Case(7, n=8, t=3, s=1)
    many.S = 5
    many.tonnes = np.repeat(one.tonnes, 5, axis=1)
    many.cu = np.repeat(one.cu, 5, axis=1)
    cvar = ms.PeriodCvarConfig(0.3, weight=0.4)
    a = one.run(period_cvar=cvar, exact_threshold_unit_periods=threshold)
    b = many.run(period_cvar=cvar, exact_threshold_unit_periods=threshold)
    assert np.array_equal(a.period, b.period)
    assert _close(a.objective, b.objective, 1e-9)
    assert _close(a.lp_upper_bound, b.lp_upper_bound, 1e-6)
    np.testing.assert_allclose(b.period_cvar, a.period_cvar, rtol=1e-9, atol=1e-9)


def test_single_realization_with_a_large_penalty_matches_the_hard_capacity_schedule() -> None:
    rng = np.random.default_rng(11)
    n, t = 10, 3
    tonnes = rng.uniform(50.0, 150.0, size=n)
    cu = rng.lognormal(np.log(0.6), 0.5, size=n)
    arcs = np.array([(i, i - 1) for i in range(1, n, 2)], dtype=np.int64)
    cap = 0.5 * tonnes.sum() / t
    coords = np.column_stack([np.arange(n, dtype=np.float64), np.zeros(n), np.zeros(n)])
    hard = ms.schedule_openpit_dbs(
        arcs,
        _horizon(t),
        _dests(),
        [ms.CapacityLimit("mining", "total_tonnes", upper=[cap] * t)],
        coords=coords,
        tonnes=tonnes,
        attributes={"cu": cu},
    )
    soft = ms.schedule_stochastic(
        n,
        1,
        arcs,
        _horizon(t),
        _dests(),
        [ms.TargetDeviationRow("mining", "total_tonnes", upper=[cap] * t, surplus_penalty=1e8)],
        tonnes=tonnes,
        realizations={"cu": cu[:, None]},
    )
    assert soft.method == "exact" and hard.method == "exact"
    assert _close(soft.lp_upper_bound, hard.lp_upper_bound, 1e-6)
    assert _close(soft.objective, hard.npv, 1e-9)
    assert soft.surplus("mining").max() <= 1e-9


def test_recourse_dominates_first_stage() -> None:
    case = _Case(8, n=6, t=2, s=6)
    case.rows = [case.rows[0]]
    rec = case.run(destination_stage="recourse")
    first = case.run(destination_stage="first_stage")
    both = case.run(destination_stage="both")
    assert np.all(both.recourse_value >= both.first_stage_value - 1e-9)
    assert rec.objective >= first.objective - 1e-9
    assert _close(_brute(case, stage="first_stage")[0], first.objective, 1e-6)
    assert _close(both.objective, rec.objective, 1e-9)
    df = np.asarray(_horizon(case.T).discount_factors)
    mined = both.period >= 0
    vri = (df[both.period[mined]] * (both.recourse_value - both.first_stage_value)[mined]).sum()
    assert both.value_of_recourse_information is not None
    assert _close(both.value_of_recourse_information, float(vri), 1e-9)
    assert both.value_of_recourse_information >= 0.0
    assert rec.value_of_recourse_information is None
    route = first.destination_by_scenario
    assert np.all((route == route[:, :1]) | (route < 0))


def test_first_stage_equals_the_mean_grade_problem() -> None:
    case = _Case(9, n=7, t=2, s=5)
    case.tonnes = np.repeat(case.tonnes[:, :1], case.S, axis=1)
    case.rows = [case.rows[0]]
    first = case.run(destination_stage="first_stage")
    mean = ms.schedule_stochastic(
        case.n,
        1,
        case.arcs,
        _horizon(case.T),
        _dests(),
        case.rows,
        tonnes=case.tonnes[:, 0],
        realizations={"cu": case.cu.mean(axis=1, keepdims=True)},
    )
    assert _close(first.objective, mean.objective, 1e-9)


@pytest.mark.parametrize("alpha", [0.1, 0.25, 1.0 / 3.0, 0.5, 1.0])
def test_period_cvar_is_the_rockafellar_uryasev_maximum(alpha: float) -> None:
    case = _Case(10, n=8, t=3, s=6)
    res = case.run(period_cvar=ms.PeriodCvarConfig(alpha, weight=0.2))
    p = res.scenario_probabilities
    cf = res.period_cash_flow_by_scenario
    for t in range(case.T):
        ru = max(eta - (p * np.maximum(0.0, eta - cf[t])).sum() / alpha for eta in cf[t])
        assert _close(res.period_cvar[t], ru, 1e-9)
        assert res.period_var[t] in cf[t]
    assert _close(res.cvar_term, 0.2 * res.period_cvar.sum(), 1e-9)


def test_cvar_weight_trades_expected_value_for_tail() -> None:
    case = _Case(12, n=6, t=2, s=8)
    lo = case.run(period_cvar=ms.PeriodCvarConfig(0.25, weight=0.0))
    hi = case.run(period_cvar=ms.PeriodCvarConfig(0.25, weight=0.5))
    assert lo.method == "exact" and hi.method == "exact"
    e_lo = lo.expected_npv - lo.expected_deviation_penalty
    e_hi = hi.expected_npv - hi.expected_deviation_penalty
    assert hi.period_cvar.sum() >= lo.period_cvar.sum() - 1e-7
    assert e_hi <= e_lo + 1e-7


def test_cvar_floor_matches_constrained_brute_force() -> None:
    case = _Case(21, n=5, t=2, s=4)
    free = ms.PeriodCvarConfig(0.25, weight=0.2)
    evals = []
    for combo in itertools.product(range(-1, case.T), repeat=case.n):
        period = np.array(combo)
        if _feasible(case, period):
            evals.append(_evaluate(case, period, cvar=free))
    best = max(evals, key=lambda e: e["objective"])
    top = max(e["cvar"][0] for e in evals)
    assert top > best["cvar"][0] + 1e-6
    floor = 0.5 * (best["cvar"][0] + top)
    bound = max(e["objective"] for e in evals if e["cvar"][0] >= floor)
    res = case.run(period_cvar=ms.PeriodCvarConfig(0.25, weight=0.2, floor_per_period=[floor, None]))
    assert res.method == "exact"
    assert res.period_cvar[0] >= floor - 1e-9
    assert _close(res.objective, bound, 1e-6)
    assert res.lp_upper_bound >= bound - 1e-6 * abs(bound)


def test_cvar_floor_that_cannot_be_met_raises() -> None:
    case = _Case(13, n=5, t=2, s=4)
    with pytest.raises(ms.InfeasibleSchedule):
        case.run(period_cvar=ms.PeriodCvarConfig(0.25, floor_per_period=[1e9, None]))


def test_mass_and_metal_balance_per_period_and_scenario() -> None:
    case = _Case(14, n=12, t=3, s=5)
    res = case.run(exact_threshold_unit_periods=0)
    route = res.destination_by_scenario
    assert np.array_equal(route, np.where(res.period[:, None] >= 0, _routing(case, "recourse"), -1))
    for t in range(case.T):
        at = res.period == t
        np.testing.assert_allclose(res.mined_tonnes[t], case.tonnes[at].sum(axis=0), rtol=1e-12)
        np.testing.assert_allclose(res.destination_tonnes[:, t].sum(axis=0), res.mined_tonnes[t], rtol=1e-12)
        mill = at[:, None] & (route == 0)
        np.testing.assert_allclose(
            res.destination_metal[0, t], (case.tonnes * case.cu * mill).sum(axis=0), rtol=1e-12
        )
        assert np.all(res.destination_metal[1, t] == 0.0)
    for row in case.rows:
        assert np.all(res.surplus(row.name) >= 0.0) and np.all(res.shortfall(row.name) >= 0.0)
    up = case.rows[0].upper[0]
    np.testing.assert_allclose(res.surplus("mining"), np.maximum(0.0, res.mined_tonnes - up), atol=1e-9)
    table = res.table()
    assert len(table) == case.T * case.S
    assert _close(float((table["cash_flow"] * table["probability"]).sum()), res.objective, 1e-9)


def test_domains_restrict_destinations() -> None:
    case = _Case(15, n=6, t=2, s=3, rows=False)
    domains = np.zeros((case.n, case.S), dtype=np.int32)
    domains[0] = 1
    domains[1, 1] = -1
    case.cu[0] = 5.0
    res = case.run(domains=domains, domain_destinations={1: ["waste"]})
    route = res.destination_by_scenario
    assert np.all(route[0] != 0)
    assert np.array_equal(route[1:], np.where(res.period[1:, None] >= 0, _routing(case, "recourse")[1:], -1))
    with pytest.raises(ms.InvalidInput, match="dump"):
        case.run(domains=domains, domain_destinations={1: ["dump"]})


def test_input_errors() -> None:
    case = _Case(16, n=5, t=2, s=4)
    bad = case.cu.copy()
    bad[2, 3] = np.nan
    with pytest.raises(ms.InvalidInput, match="scenario 3"):
        case.run(realizations={"cu": bad})
    with pytest.raises(ms.InvalidInput, match="sum to"):
        case.run(scenario_probabilities=[0.5, 0.2, 0.2, 0.2])
    with pytest.raises(ms.InvalidInput, match="expected"):
        case.run(realizations={"cu": case.cu[:, :3]})
    with pytest.raises(ms.MissingColumn):
        case.run(realizations={"au": case.cu})
    with pytest.raises(ms.InvalidInput, match="memory budget"):
        case.run(max_memory_bytes=1000)
    with pytest.raises(ms.InvalidInput, match="cycle"):
        ms.schedule_stochastic(
            2,
            4,
            np.array([[0, 1], [1, 0]]),
            _horizon(2),
            _dests(),
            [],
            tonnes=case.tonnes[:2],
            realizations={"cu": case.cu[:2]},
        )
    with pytest.raises(ms.InvalidInput, match="explicit"):
        case.run(target_rows=[ms.TargetDeviationRow("g", "grade:mill:cu", upper=[1.0, 1.0])])
    with pytest.raises(ms.InvalidInput, match="destination_stage"):
        case.run(destination_stage="later")
    with pytest.raises(ms.InvalidInput):
        ms.TargetDeviationRow("x", "total_tonnes")
    with pytest.raises(ms.InvalidInput):
        ms.PeriodCvarConfig(0.0)


def _fleet_case(seed: int, n: int, t: int, s: int) -> _Case:
    """A case whose rows are truck hours (tonnes times hours per tonne) and smoothed tonnes."""
    case = _Case(seed, n=n, t=t, s=s)
    case.hours = np.random.default_rng(seed + 100).uniform(0.02, 0.06, size=(n, s))
    cap = case.tonnes.sum(axis=0).mean() / t
    case.rows = [
        ms.TargetDeviationRow(
            "fleet", "attribute:hours", smooth=True, shortfall_penalty=40.0, surplus_penalty=10.0
        ),
        ms.TargetDeviationRow(
            "waste_haul", "attribute:hours:waste", upper=[0.01 * cap] * t, surplus_penalty=30.0
        ),
        ms.TargetDeviationRow("ramp", "total_tonnes", smooth=True, shortfall_penalty=0.5),
        ms.TargetDeviationRow(
            "mill_haul", "attribute:hours:mill", lower=[0.01 * cap] * t, shortfall_penalty=20.0
        ),
    ]
    return case


@pytest.mark.parametrize("seed", [8, 9])
def test_attribute_and_smooth_rows_match_brute_force(seed: int) -> None:
    case = _fleet_case(seed, n=5, t=3, s=4)
    reals = {"cu": case.cu, "hours": case.hours}
    best, _ = _brute(case)
    res = case.run(realizations=reals)
    assert res.method == "exact"
    assert _close(res.objective, best, 1e-6)
    assert res.lp_upper_bound >= best - 1e-6 * max(1.0, abs(best))
    assert res.verify() <= 1e-9
    want = _evaluate(case, np.asarray(res.period))
    np.testing.assert_allclose(res.period_cash_flow_by_scenario, want["cash_flow"], rtol=1e-9, atol=1e-7)
    heur = case.run(realizations=reals, exact_threshold_unit_periods=0)
    assert heur.method == "heuristic"
    assert _close(_evaluate(case, np.asarray(heur.period))["objective"], heur.objective)
    assert heur.objective <= best + 1e-6 * max(1.0, abs(best))
    assert heur.lp_upper_bound >= best - 1e-6 * max(1.0, abs(best))


def test_smooth_row_is_zero_on_a_flat_profile() -> None:
    n, t, s = 6, 3, 2
    tonnes = np.full((n, s), 100.0)
    reals = {"cu": np.full((n, s), 0.8), "hours": np.full((n, s), 0.05)}
    rows = [
        ms.TargetDeviationRow(
            "fleet", "attribute:hours", smooth=True, shortfall_penalty=4.0, surplus_penalty=1.0
        ),
        ms.TargetDeviationRow("ramp", "total_tonnes", smooth=True, surplus_penalty=2.0),
    ]

    def run(period: list[int]) -> ms.StochasticScheduleResult:
        return ms.evaluate_fixed_schedule(
            np.array(period), s, _horizon(t), _dests(), rows, tonnes=tonnes, realizations=reals
        )

    flat = run([0, 0, 1, 1, 2, 2])
    np.testing.assert_allclose(flat.row_quantity("ramp"), 200.0)
    np.testing.assert_allclose(flat.row_quantity("fleet"), 10.0)
    for name in ("fleet", "ramp"):
        assert np.all(flat.surplus(name) == 0.0) and np.all(flat.shortfall(name) == 0.0)
    assert flat.expected_deviation_penalty == 0.0
    rise = run([0, 1, 1, 2, 2, 2])
    np.testing.assert_allclose(rise.row_quantity("ramp")[:, 0], [100.0, 200.0, 300.0])
    np.testing.assert_allclose(rise.surplus("ramp")[:, 0], [0.0, 100.0, 100.0])
    np.testing.assert_allclose(rise.shortfall("fleet"), 0.0)
    fall = run([0, 0, 0, 1, 1, 2])
    np.testing.assert_allclose(fall.shortfall("fleet")[:, 1], [0.0, 5.0, 5.0])
    np.testing.assert_allclose(fall.surplus("ramp"), 0.0)
    rf = np.asarray(_horizon(t).risk_discount_factors)
    assert _close(fall.expected_deviation_penalty, 4.0 * 5.0 * (rf[1] + rf[2]), 1e-12)


def test_attribute_and_smooth_row_inputs() -> None:
    row = ms.TargetDeviationRow("fleet", "attribute:hours:mill", smooth=True, shortfall_penalty=1.0)
    assert row.smooth and ms.TargetDeviationRow.from_json(row.to_json()) == row
    old = json.loads(ms.TargetDeviationRow("cap", "total_tonnes", upper=[1.0]).to_json())
    del old["smooth"]
    assert not ms.TargetDeviationRow.from_json(json.dumps(old)).smooth
    for kind in ("attribute:", "attribute::mill", "attribute:hours:"):
        with pytest.raises(ms.InvalidInput, match="attribute"):
            ms.TargetDeviationRow("x", kind, upper=[1.0])
    with pytest.raises(ms.InvalidInput, match="grade row"):
        ms.TargetDeviationRow("x", "grade:mill:cu", smooth=True, shortfall_penalty=1.0)
    with pytest.raises(ms.InvalidInput, match="no lower or upper"):
        ms.TargetDeviationRow("x", "total_tonnes", smooth=True, upper=[1.0], surplus_penalty=1.0)
    with pytest.raises(ms.InvalidInput, match="needs shortfall_penalty or surplus_penalty"):
        ms.TargetDeviationRow("x", "total_tonnes", smooth=True)
    case = _fleet_case(19, n=5, t=2, s=3)
    with pytest.raises(ms.MissingColumn):
        case.run()
    with pytest.raises(ms.InvalidInput, match="dump"):
        case.run(
            realizations={"cu": case.cu, "hours": case.hours},
            target_rows=[ms.TargetDeviationRow("x", "attribute:hours:dump", upper=[1.0, 1.0])],
        )
    with pytest.raises(ms.InvalidInput, match="not supported with stockpiles"):
        case.run(realizations={"cu": case.cu, "hours": case.hours}, stockpiles=[ms.StockpileSpec("lg", "cu")])


def test_attribute_rows_balance_with_a_stockpile() -> None:
    case = _Case(20, n=8, t=3, s=4, rows=False)
    case.hours = np.random.default_rng(20).uniform(0.02, 0.06, size=(case.n, case.S))
    case.rows = [
        ms.TargetDeviationRow("haul", "attribute:hours", upper=[30.0] * 3, surplus_penalty=5.0),
        ms.TargetDeviationRow("mill_haul", "attribute:hours:mill", lower=[15.0] * 3, shortfall_penalty=5.0),
    ]
    pile = ms.StockpileSpec("lg", "cu", num_bins=2, min_grade=0.3, max_grade=1.5, reclaim_cost_per_t=0.5)
    res = case.run(realizations={"cu": case.cu, "hours": case.hours}, stockpiles=[pile])
    assert res.verify() <= 1e-9
    # Every mined unit counts in the row without a destination, wherever its tonnes go.
    for t in range(case.T):
        at = (np.asarray(res.period) == t)[:, None]
        np.testing.assert_allclose(res.row_quantity("haul")[t], (case.tonnes * case.hours * at).sum(axis=0))


def test_probabilities_weight_the_scenarios() -> None:
    case = _Case(17, n=5, t=2, s=2, rows=False)
    p = np.array([0.8, 0.2])
    res = case.run(scenario_probabilities=p)
    cf = res.period_cash_flow_by_scenario
    assert _close(float((cf @ p).sum()), res.objective, 1e-9)
    dup = _Case(17, n=5, t=2, s=2, rows=False)
    dup.S = 5
    dup.tonnes = case.tonnes[:, [0, 0, 0, 0, 1]]
    dup.cu = case.cu[:, [0, 0, 0, 0, 1]]
    assert _close(dup.run().objective, res.objective, 1e-9)


def test_round_trips() -> None:
    case = _Case(18, n=6, t=2, s=3)
    res = case.run(period_cvar=ms.PeriodCvarConfig(0.3, weight=0.2), destination_stage="both")
    assert ms.StochasticScheduleResult.from_json(res.to_json()) == res
    assert pickle.loads(pickle.dumps(res)) == res
    for obj in (case.rows[3], ms.PeriodCvarConfig(0.3, weight=0.2, floor_per_period=[None, 5.0])):
        assert pickle.loads(pickle.dumps(obj)) == obj
        assert type(obj).from_json(obj.to_json()) == obj
    d = res.__minetypes__()
    assert d["kind"] == "table" and len(d["columns"]["cash_flow"]) == case.T * case.S


def test_block_model_protocol_input() -> None:
    case = _Case(19, n=6, t=2, s=3)
    density = np.linspace(2.0, 3.0, case.n)
    case.tonnes = np.repeat((density * 1000.0)[:, None], case.S, axis=1) / 10.0
    columns = {"density": density.reshape(1, 2, 3)}
    for k in range(case.S):
        columns[f"cu_{k}"] = case.cu[:, k].reshape(1, 2, 3)

    class _Model:
        def __minetypes__(self) -> dict[str, object]:
            return {
                "protocol": 1,
                "kind": "block_model",
                "origin": (0.0, 0.0, 0.0),
                "size": (10.0, 10.0, 1.0),
                "count": (3, 2, 1),
                "columns": columns,
                "units": {"density": "t/m3"},
            }

    by_model = ms.schedule_stochastic(
        case.n, case.S, case.arcs, _horizon(2), _dests(), case.rows, block_model=_Model()
    )
    by_arrays = case.run(tonnes=density * 100.0)
    assert by_model == by_arrays


def _supplier(case: _Case, size: int):
    def chunks():
        for a in range(0, case.n, size):
            b = min(case.n, a + size)
            yield ms.RealizationChunk(a, case.tonnes[a:b], {"cu": case.cu[a:b]})

    return chunks


def _fingerprint(threads: str, chunk: int, supplier: bool) -> list[object]:
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); import test_m5_stochastic as t; "
        f"print(json.dumps(t._run_for_fingerprint({chunk}, {supplier})))"
    )
    env = dict(os.environ, RAYON_NUM_THREADS=threads)
    run = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout.strip().splitlines()[-1])


def _run_for_fingerprint(chunk: int, supplier: bool) -> list[object]:
    case = _Case(20, n=40, t=3, s=6)
    kw: dict[str, object] = {
        "period_cvar": ms.PeriodCvarConfig(0.2, weight=0.3),
        "exact_threshold_unit_periods": 0,
    }
    if supplier:
        res = ms.schedule_stochastic(
            case.n,
            case.S,
            case.arcs,
            _horizon(case.T),
            _dests(),
            case.rows,
            chunk_supplier=_supplier(case, 7),
            **kw,
        )
    else:
        res = case.run(chunk_blocks=chunk, **kw)
    return [res.period.tolist(), res.objective.hex(), res.lp_upper_bound.hex(), res.bz_iterations]


def test_result_does_not_depend_on_threads_or_chunks() -> None:
    runs = [
        _fingerprint("1", 1024, False),
        _fingerprint("2", 3, False),
        _fingerprint("8", 1024, False),
        _fingerprint("2", 0, True),
    ]
    assert all(r == runs[0] for r in runs[1:])


# ---------------------------------------------------------------------------------------------
# Fixed schedules evaluated on the realizations (L10)


def _fixed(case: _Case, period: object, **kw: object) -> ms.StochasticScheduleResult:
    args: dict[str, object] = {"tonnes": case.tonnes, "realizations": {"cu": case.cu}}
    args.update(kw)
    rows = args.pop("target_rows", case.rows)
    return ms.evaluate_fixed_schedule(period, case.S, _horizon(case.T), _dests(), rows, **args)


@pytest.mark.parametrize("threshold", [2000, 0])
def test_fixed_schedule_reproduces_its_own_cash_flows(threshold: int) -> None:
    case = _Case(30, n=12, t=3, s=6)
    auto = ms.TargetDeviationRow("feed", "ore_tonnes:mill", lower=[200.0] * case.T)
    rows = [*case.rows, auto]
    kw: dict[str, object] = {
        "period_cvar": ms.PeriodCvarConfig(0.3, weight=0.2),
        "destination_stage": "both",
        "target_rows": rows,
    }
    res = case.run(exact_threshold_unit_periods=threshold, **kw)
    ev = _fixed(case, res.period, chunk_blocks=5, **kw)
    assert ev.method == "fixed" and np.isnan(ev.lp_upper_bound) and np.isnan(ev.gap_abs)
    np.testing.assert_array_equal(ev.period_cash_flow_by_scenario, res.period_cash_flow_by_scenario)
    np.testing.assert_array_equal(ev.destination_by_scenario, res.destination_by_scenario)
    np.testing.assert_array_equal(ev.destination_metal, res.destination_metal)
    for name in ev.row_names:
        np.testing.assert_array_equal(ev.surplus(name), res.surplus(name))
        np.testing.assert_array_equal(ev.shortfall(name), res.shortfall(name))
    np.testing.assert_array_equal(ev.period_cvar, res.period_cvar)
    assert ev.objective == res.objective
    assert ev.value_of_recourse_information == res.value_of_recourse_information
    assert ev.resolved_penalties == res.resolved_penalties
    cum = ev.lp_fractions
    assert np.array_equal(cum.sum(axis=1), np.where(res.period >= 0, case.T - res.period, 0))
    assert ev.verify() <= 1e-9
    assert ms.StochasticScheduleResult.from_json(ev.to_json()) == ev
    assert pickle.loads(pickle.dumps(ev)) == ev


def test_fixed_schedule_matches_the_oracle_for_any_period() -> None:
    case = _Case(31, n=7, t=3, s=5)
    rng = np.random.default_rng(31)
    cvar = ms.PeriodCvarConfig(0.4, weight=0.5)
    for _ in range(3):
        period = rng.integers(-1, case.T, size=case.n)
        ev = _fixed(case, period, period_cvar=cvar)
        want = _evaluate(case, period, cvar=cvar)
        np.testing.assert_allclose(ev.period_cash_flow_by_scenario, want["cash_flow"], rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(ev.period_cvar, want["cvar"], rtol=1e-9, atol=1e-7)
        assert _close(ev.objective, want["objective"])


def test_stochastic_schedule_beats_the_mean_model_within_its_gap() -> None:
    case = _Case(32, n=10, t=3, s=8)
    res = case.run()
    mean = _Case(32, n=10, t=3, s=1)
    mean.tonnes = case.tonnes.mean(axis=1, keepdims=True)
    mean.cu = (case.tonnes * case.cu).mean(axis=1, keepdims=True) / mean.tonnes
    conventional = mean.run()
    ev = _fixed(case, conventional.period)
    tol = 1e-7 * max(1.0, abs(res.lp_upper_bound))
    assert ev.objective <= res.objective + res.gap_abs + tol
    if res.method == "exact":
        assert ev.objective <= res.objective + tol


def test_fixed_schedule_balances_mass_and_metal_per_scenario() -> None:
    case = _Case(33, n=9, t=3, s=5)
    period = np.random.default_rng(33).integers(-1, case.T, size=case.n)
    ev = _fixed(case, period)
    route = ev.destination_by_scenario
    assert np.all((route >= 0) == (period >= 0)[:, None])
    metal = case.tonnes * case.cu
    for t in range(case.T):
        at = (period == t)[:, None]
        mined = (case.tonnes * at).sum(axis=0)
        np.testing.assert_allclose(ev.mined_tonnes[t], mined, rtol=1e-12)
        np.testing.assert_allclose(ev.destination_tonnes[:, t].sum(axis=0), mined, rtol=1e-12)
        to_mill = (metal * (at & (route == 0))).sum(axis=0)
        to_waste = (metal * (at & (route == 1))).sum(axis=0)
        np.testing.assert_allclose(ev.destination_metal[0, t], to_mill, rtol=1e-12)
        assert np.all(ev.destination_metal[1, t] == 0.0)
        np.testing.assert_allclose(to_mill + to_waste, (metal * at).sum(axis=0), rtol=1e-12)
    rep = ms.summarize_period_schedule(ev, destinations=_dests())
    assert rep.balance_error <= 1e-9
    p = ev.scenario_probabilities
    cum = np.cumsum(ev.period_cash_flow_by_scenario, axis=0)
    for name, x in (
        ("ore_mined_tonnes", ev.destination_tonnes[0]),
        ("ore_cu_metal", ev.destination_metal[0]),
        ("cumulative_npv", cum),
    ):
        stats = np.stack([rep[f"{name}_{k}"] for k in ("min", "p10", "p50", "p90", "max")])
        assert np.all(np.diff(stats, axis=0) >= 0)
        np.testing.assert_allclose(stats[0], x.min(axis=1))
        np.testing.assert_allclose(stats[-1], x.max(axis=1))
        np.testing.assert_allclose(rep[f"{name}_mean"], x @ p, rtol=1e-12)
    np.testing.assert_allclose(rep["cumulative_npv_mean"], rep["cumulative_npv"], rtol=1e-9)


def test_fixed_schedule_reports_a_missed_cvar_floor_and_checks_its_inputs() -> None:
    case = _Case(34, n=5, t=2, s=4)
    period = np.zeros(case.n, dtype=np.int64)
    floor = ms.PeriodCvarConfig(0.25, floor_per_period=[1e9, None])
    ev = _fixed(case, period, period_cvar=floor)
    assert [(w[0], w[1]) for w in ev.warnings if w[1] == "cvar_floor"] == [(0, "cvar_floor")]
    with pytest.raises(ms.InvalidInput, match="period values"):
        _fixed(case, np.full(case.n, case.T))
    with pytest.raises(ms.InvalidInput, match="integer"):
        _fixed(case, np.zeros(case.n))
    with pytest.raises(ms.InvalidInput, match="expected"):
        _fixed(case, np.zeros(case.n + 1, dtype=np.int64))
    with pytest.raises(ms.InvalidInput, match="scenario 3"):
        bad = case.cu.copy()
        bad[1, 3] = np.inf
        _fixed(case, period, realizations={"cu": bad})


# ---------------------------------------------------------------------------------------------
# Stockpiles as second-stage recourse, scenario subsets and warnings, provenance (L08)


def _pile(**kw: object) -> ms.StockpileSpec:
    args: dict[str, object] = {"num_bins": 3, "min_grade": 0.35, "max_grade": 0.9, "reclaim_cost_per_t": 0.5}
    args.update(kw)
    return ms.StockpileSpec("lg", "cu", **args)


def test_stockpile_recourse_matches_the_hand_optimum() -> None:
    """Units B (low grade), A (needs B), C (needs A, 200 t); a 200 t/period mining cap leaves
    A and B in period 0 and C in period 1, where the mill has room. Diverting B and reclaiming
    it in period 1 saves the period-0 surplus penalty of 10 per tonne in both realizations.
    The LP relaxation with the stockpile columns bounds this optimum (L15)."""
    cu = np.array([[0.8, 0.6], [2.0, 2.0], [1.5, 1.5]])
    tonnes = np.array([100.0, 100.0, 200.0])
    arcs = np.array([[1, 0], [2, 1]])
    rows = [
        ms.TargetDeviationRow("mining", "total_tonnes", upper=[200.0, 200.0], surplus_penalty=1e5),
        ms.TargetDeviationRow("feed", "ore_tonnes:mill", upper=[100.0, 300.0], surplus_penalty=10.0),
    ]
    h = ms.Horizon([1.0, 1.0], discount_rate=0.1, geological_risk_rate=0.1)
    pile = ms.StockpileSpec("lg", "cu", num_bins=1, min_grade=0.5, max_grade=1.0, reclaim_cost_per_t=0.5)
    kw: dict[str, object] = {"tonnes": tonnes, "realizations": {"cu": cu}}
    plain = ms.schedule_stochastic(3, 2, arcs, h, _dests(), rows, **kw)
    res = ms.schedule_stochastic(3, 2, arcs, h, _dests(), rows, stockpiles=[pile], **kw)
    assert plain.period.tolist() == [0, 0, 1] and res.period.tolist() == [0, 0, 1]
    df = np.asarray(h.discount_factors)
    unit = REC * PRICE
    g = cu[0]
    # Period 0: A to the mill, B mined into the pile at the mill's mining cost. Period 1: C and
    # the reclaimed B, valued at B's own grade (a one-member bin has equal edges).
    want = df[0] * (100 * (2.0 * unit - PROC - MINE) - 100 * MINE) + df[1] * (
        200 * (1.5 * unit - PROC - MINE) + 100 * (g * unit - PROC - 0.5)
    )
    np.testing.assert_allclose(res.v_bin, want, rtol=1e-12)
    np.testing.assert_allclose(res.v_true_of_binned_plan, res.v_bin, rtol=1e-12)
    assert np.all(res.delta_v_bound == 0.0) and res.mean_delta_v_bound == 0.0
    assert _close(res.objective, float(want.mean()), 1e-12)
    np.testing.assert_allclose(res.stockpile_fraction[0, 0, 0], 1.0)
    np.testing.assert_allclose(res.bin_reclaim_tonnes[0, 0, 0, 1], 100.0)
    np.testing.assert_allclose(res.bin_closing_tonnes[0, 0, 0], 100.0)
    np.testing.assert_allclose(res.destination_tonnes[0], [[100.0, 100.0], [300.0, 300.0]])
    assert np.all(res.surplus("feed") <= 1e-9)
    np.testing.assert_array_equal(res.bin_edges[0], [0.6, 0.8])
    # The stockpile-free relaxation does not bound the stockpile recourse; the relaxation with the
    # stockpile columns does.
    assert res.objective > plain.lp_upper_bound
    # One member per bin, so the optimistic and conservative edges agree; the bound meets the optimum.
    assert want.mean() <= res.lp_upper_bound + 1e-9 * abs(want.mean())
    assert _close(res.lp_upper_bound, float(want.mean()), 1e-9)
    assert res.warnings == []
    assert res.verify() <= 1e-9
    table = res.table()
    assert np.allclose(table["lg_inflow_tonnes"], [100.0, 100.0, 0.0, 0.0])


def _bin_oracle(case: _Case, res: ms.StochasticScheduleResult, pile: ms.StockpileSpec) -> np.ndarray:
    """Bin of every unit in every realization under the global edges, -1 outside: grade window
    and edges, a_j <= g < a_{j+1} with the last bin closed."""
    edges = res.bin_edges[0]
    lo, hi = pile.min_grade, pile.max_grade
    inside = (case.cu >= max(lo, edges[0])) & (case.cu <= min(hi, edges[-1])) & (case.tonnes > 0)
    j = np.searchsorted(edges[1:-1], case.cu, side="right")
    return np.where(inside, j, -1)


def test_stockpile_balances_and_brackets_per_realization() -> None:
    case = _Case(45, n=14, t=3, s=5)
    cap = case.tonnes.sum(axis=0).mean() / case.T
    case.rows.append(
        ms.TargetDeviationRow(
            "band",
            "ore_tonnes:mill",
            lower=[0.4 * cap] * case.T,
            upper=[0.4 * cap] * case.T,
            shortfall_penalty=12.0,
            surplus_penalty=12.0,
        )
    )
    pile = _pile(num_bins=2, max_capacity_tonnes=0.5 * cap, holding_cost_per_t=0.05)
    kw: dict[str, object] = {
        "exact_threshold_unit_periods": 0,
        "period_cvar": ms.PeriodCvarConfig(0.4, weight=0.2),
    }
    res = case.run(stockpiles=[pile], **kw)
    plain = _fixed(case, res.period, period_cvar=kw["period_cvar"])
    assert res.bin_inflow_tonnes.sum() > 0.0 and res.bin_reclaim_tonnes.sum() > 0.0
    assert res.verify() <= 1e-9
    assert res.objective <= res.lp_upper_bound + 1e-9 * abs(res.lp_upper_bound)
    # No stockpile use is one recourse plan, so each realization's LP does no worse.
    without = plain.period_cash_flow_by_scenario.sum(axis=0)
    assert np.all(res.v_bin >= without - 1e-9 * np.abs(without).max())
    np.testing.assert_allclose(res.period_cash_flow_by_scenario.sum(axis=0), res.v_bin, rtol=1e-12)
    gap = res.v_true_of_binned_plan - res.v_bin
    tol = 1e-9 * np.abs(res.v_bin).max()
    assert np.all(gap >= -tol) and np.all(gap <= res.delta_v_bound + tol)
    # The bracket is not trivial: some realizations reclaim from bins with a grade spread.
    assert np.any(res.delta_v_bound > 0.0) and gap.max() > 0.0
    assert _close(res.mean_delta_v_bound, float(res.delta_v_bound @ res.scenario_probabilities), 1e-12)

    route = res.destination_by_scenario
    member = _bin_oracle(case, res, pile)
    theta = res.stockpile_fraction[0]  # (J, T, S)
    inflow, reclaim, closing = res.bin_inflow_tonnes[0], res.bin_reclaim_tonnes[0], res.bin_closing_tonnes[0]
    in_cu, close_cu = res.bin_inflow_metal[0, :, 0], res.bin_closing_metal[0, :, 0]
    metal = case.tonnes * case.cu
    assert np.all(closing >= -1e-9) and np.all(closing.sum(axis=0) <= 0.5 * cap + 1e-6)
    total_mined_cu = np.zeros(case.S)
    total_out_cu = np.zeros(case.S)
    for t in range(case.T):
        at = (res.period == t)[:, None]
        share = np.zeros_like(case.tonnes)
        for j in range(theta.shape[0]):
            share += np.where(at & (member == j), theta[j, t][None, :], 0.0)
        np.testing.assert_allclose(
            inflow[:, t].sum(axis=0), (case.tonnes * share).sum(axis=0), rtol=1e-12, atol=1e-9
        )
        np.testing.assert_allclose(
            in_cu[:, t].sum(axis=0), (metal * share).sum(axis=0), rtol=1e-12, atol=1e-9
        )
        opening = closing[:, t - 1] if t else 0.0
        np.testing.assert_allclose(
            closing[:, t], opening + inflow[:, t] - reclaim[:, :, t].sum(axis=1), atol=1e-9
        )
        reclaimed_cu = (close_cu[:, t - 1] if t else 0.0) + in_cu[:, t] - close_cu[:, t]
        direct = case.tonnes * (1.0 - share) * at
        mined = (case.tonnes * at).sum(axis=0)
        np.testing.assert_allclose(res.mined_tonnes[t], mined, rtol=1e-12)
        for d in range(2):
            want = (direct * (route == d)).sum(axis=0) + reclaim[:, d, t].sum(axis=0)
            np.testing.assert_allclose(res.destination_tonnes[d, t], want, rtol=1e-12, atol=1e-9)
        # Mass: what leaves the pit reaches a destination or the stockpile.
        np.testing.assert_allclose(
            res.destination_tonnes[:, t].sum(axis=0)
            + inflow[:, t].sum(axis=0)
            - reclaim[:, :, t].sum(axis=(0, 1)),
            mined,
            rtol=1e-12,
        )
        # Metal: the mill gets its direct metal and the reclaimed metal at the mixed grade.
        mill_cu = (direct * case.cu * (route == 0)).sum(axis=0) + reclaimed_cu.sum(axis=0)
        np.testing.assert_allclose(res.destination_metal[0, t], mill_cu, rtol=1e-12, atol=1e-9)
        total_mined_cu += (metal * at).sum(axis=0)
        total_out_cu += mill_cu + (direct * case.cu * (route == 1)).sum(axis=0)
    np.testing.assert_allclose(total_mined_cu, total_out_cu + close_cu[:, -1].sum(axis=0), rtol=1e-12)
    assert ms.StochasticScheduleResult.from_json(res.to_json()) == res
    assert pickle.loads(pickle.dumps(res)) == res

    # The same periods replayed with the stockpile give the same second stage (L15).
    again = _fixed(case, res.period, period_cvar=kw["period_cvar"], stockpiles=[pile])
    np.testing.assert_array_equal(again.period_cash_flow_by_scenario, res.period_cash_flow_by_scenario)
    np.testing.assert_array_equal(again.bin_inflow_tonnes, res.bin_inflow_tonnes)
    np.testing.assert_array_equal(again.bin_reclaim_tonnes, res.bin_reclaim_tonnes)
    assert again.method == "fixed" and np.isnan(again.lp_upper_bound) and again.verify() <= 1e-9

    # Period report: expected flows close on the expected mined tonnes, and each stockpile
    # quantity has its risk profile over the realizations.
    p = res.scenario_probabilities
    report = ms.summarize_period_schedule(res, destinations=_dests())
    assert report.balance_error <= 1e-9
    inflow_s = res.bin_inflow_tonnes[0].sum(axis=0)
    reclaim_s = res.bin_reclaim_tonnes[0].sum(axis=(0, 1))
    closing_s = res.bin_closing_tonnes[0].sum(axis=0)
    for name, x in (("inflow", inflow_s), ("reclaim", reclaim_s), ("closing", closing_s)):
        col = f"lg_{name}_tonnes"
        np.testing.assert_allclose(report[col], x @ p, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(report[f"{col}_mean"], x @ p, rtol=1e-12, atol=1e-9)
        np.testing.assert_array_equal(report[f"{col}_min"], x.min(axis=1))
        np.testing.assert_array_equal(report[f"{col}_max"], x.max(axis=1))
        assert np.all(report[f"{col}_p10"] <= report[f"{col}_p90"])
    np.testing.assert_allclose(
        report["ore_mined_tonnes"] + report["waste_mined_tonnes"] + report["lg_inflow_tonnes"],
        res.mined_tonnes @ p,
        rtol=1e-12,
    )
    np.testing.assert_allclose(report["ore_mined_tonnes"], report["ore_mined_tonnes_mean"], rtol=1e-12)
    np.testing.assert_allclose(report["mill_tonnes"], res.destination_tonnes[0] @ p, rtol=1e-12)
    np.testing.assert_allclose(report["recovered_cu_metal"], REC * (res.destination_metal[0] @ p), rtol=1e-12)
    np.testing.assert_allclose(
        report["lg_closing_tonnes"],
        np.cumsum(report["lg_inflow_tonnes"] - report["lg_reclaim_tonnes"]),
        rtol=1e-9,
        atol=1e-9,
    )
    assert np.all(report["lp_upper_bound"] == res.lp_upper_bound)


def test_stockpile_input_errors() -> None:
    case = _Case(41, n=5, t=2, s=3)
    with pytest.raises(ms.InvalidInput, match="recourse"):
        case.run(stockpiles=[_pile()], destination_stage="first_stage")
    with pytest.raises(ms.InvalidInput, match="floor"):
        case.run(stockpiles=[_pile()], period_cvar=ms.PeriodCvarConfig(0.3, floor_per_period=[0.0, None]))
    with pytest.raises(ms.InvalidInput, match="waste"):
        case.run(stockpiles=[_pile(reclaim_destinations=["waste"])])
    with pytest.raises(ms.InvalidInput, match="repeats"):
        case.run(stockpiles=[ms.StockpileSpec("mill", "cu")])
    with pytest.raises(ms.MissingColumn):
        case.run(stockpiles=[ms.StockpileSpec("au_pile", "au")])


def test_scenario_warnings_follow_the_scenarios_used() -> None:
    case = _Case(42, n=6, t=2, s=5)
    warns = [
        (3, "variogram_misfit", "scenario 3 misses the model variogram"),
        (4, "low_mean", "mean below the data"),
    ]
    full = case.run(scenario_warnings=warns)
    assert full.scenario_warnings == warns
    assert full.scenario_ids.tolist() == [0, 1, 2, 3, 4]
    assert case.run(scenarios=[0, 1, 2], scenario_warnings=warns).scenario_warnings == []
    sub = case.run(scenarios=[4, 1], scenario_warnings=warns)
    assert sub.scenario_ids.tolist() == [4, 1] and sub.scenario_warnings == [warns[1]]
    assert sub.num_scenarios == 2
    # A subset run is the run on the sliced realizations with renormalized probabilities.
    p = np.array([0.1, 0.3, 0.2, 0.15, 0.25])
    sub = case.run(scenarios=[4, 1], scenario_probabilities=p)
    sliced = _Case(42, n=6, t=2, s=5)
    sliced.S, sliced.tonnes, sliced.cu = 2, case.tonnes[:, [4, 1]], case.cu[:, [4, 1]]
    direct = sliced.run(scenario_probabilities=p[[4, 1]] / p[[4, 1]].sum())
    assert np.array_equal(sub.period, direct.period)
    assert _close(sub.objective, direct.objective, 1e-12)
    np.testing.assert_allclose(sub.scenario_probabilities, [0.25 / 0.55, 0.3 / 0.55], rtol=1e-12)
    np.testing.assert_allclose(
        sub.period_cash_flow_by_scenario, direct.period_cash_flow_by_scenario, rtol=1e-12
    )
    with pytest.raises(ms.InvalidInput, match="twice"):
        case.run(scenarios=[1, 1])
    with pytest.raises(ms.InvalidInput, match="outside"):
        case.run(scenarios=[5])
    with pytest.raises(ms.InvalidInput, match="non-negative"):
        case.run(scenarios=[-1])
    with pytest.raises(ms.InvalidInput, match="names scenario 7"):
        case.run(scenario_warnings=[(7, "x", "y")])
    with pytest.raises(ms.InvalidInput, match="tuples"):
        case.run(scenario_warnings=[(1, "x")])


def test_provenance_echoes_every_parameter() -> None:
    case = _Case(43, n=6, t=2, s=4)
    cvar = ms.PeriodCvarConfig(0.5, weight=0.25)
    pile = _pile()
    res = case.run(
        scenarios=[2, 0, 3],
        scenario_probabilities=[0.4, 0.1, 0.2, 0.3],
        stockpiles=[pile],
        period_cvar=cvar,
        destination_stage="both",
        domain_destinations={7: ["waste"]},
        chunk_blocks=5,
        bz_rel_tol=1e-5,
        bz_max_iters=150,
        alpha_points=(0.3, 0.6),
        exact_threshold_unit_periods=7,
        node_limit=900,
        perturbations=3,
        max_memory_bytes=1 << 30,
        seed=11,
    )
    prov = res.provenance
    assert prov["num_units"] == 6 and prov["num_scenarios"] == 4 and prov["scenarios"] == [2, 0, 3]
    np.testing.assert_allclose(prov["scenario_probabilities"], np.array([0.2, 0.4, 0.3]) / 0.9, rtol=1e-12)
    assert prov["attribute_names"] == ["cu"] and prov["num_precedence_arcs"] == len(case.arcs)
    assert prov["horizon"]["discount_rate"] == 0.1 and prov["horizon"]["period_years"] == [1.0, 1.0]
    assert [d["name"] for d in prov["destinations"]] == ["mill", "waste"]
    assert [r["name"] for r in prov["target_rows"]] == [r.name for r in case.rows]
    assert prov["stockpiles"] == [json.loads(pile.to_json())]
    assert prov["period_cvar"] == json.loads(cvar.to_json())
    assert prov["destination_stage"] == "both" and prov["domain_destinations"] == {"7": ["waste"]}
    settings = {
        "chunk_blocks": 5,
        "bz_rel_tol": 1e-5,
        "bz_max_iters": 150,
        "alpha_points": [0.3, 0.6],
        "exact_threshold_unit_periods": 7,
        "node_limit": 900,
        "perturbations": 3,
        "max_memory_bytes": 1 << 30,
        "seed": 11,
    }
    assert {k: prov[k] for k in settings} == settings
    back = ms.StochasticScheduleResult.from_json(res.to_json())
    assert back == res and back.provenance == prov
    assert pickle.loads(pickle.dumps(res)).provenance == prov
    ev = _fixed(case, res.period)
    assert ev.provenance["bz_rel_tol"] is None and ev.provenance["seed"] is None
    assert ev.provenance["chunk_blocks"] == 8192 and ev.provenance["scenarios"] == [0, 1, 2, 3]


# ---------------------------------------------------------------------------------------------
# Lagged finish-to-start precedence (L09)


def _lagged_ok(case: _Case, period: np.ndarray, lags: np.ndarray) -> bool:
    for (i, j), lag in zip(case.arcs, lags, strict=True):
        if period[i] >= 0 and (period[j] < 0 or period[i] < period[j] + 1 + lag):
            return False
    return True


def _lagged_brute(case: _Case, lags: np.ndarray) -> float:
    best = -np.inf
    for combo in itertools.product(range(-1, case.T), repeat=case.n):
        period = np.array(combo)
        if _lagged_ok(case, period, lags):
            best = max(best, _evaluate(case, period)["objective"])
    return best


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lagged_precedence_matches_brute_force(seed: int) -> None:
    case = _Case(seed, n=5, t=3, s=3)
    assert len(case.arcs) > 0
    lags = np.random.default_rng(seed).integers(0, 2, size=len(case.arcs))
    best = _lagged_brute(case, lags)
    res = case.run(arc_lag_periods=lags)
    assert res.method == "exact"
    assert _close(res.objective, best, 1e-6)
    assert _lagged_ok(case, np.asarray(res.period), lags)
    assert res.lp_upper_bound >= best - 1e-6 * max(1.0, abs(best))
    assert res.verify() <= 1e-9
    assert res.provenance["lagged_precedence"] is True
    heur = case.run(arc_lag_periods=lags, exact_threshold_unit_periods=0)
    assert heur.method == "heuristic"
    assert _lagged_ok(case, np.asarray(heur.period), lags)
    assert _close(_evaluate(case, np.asarray(heur.period))["objective"], heur.objective)
    assert heur.objective <= best + 1e-6 * max(1.0, abs(best))
    # Plain arcs allow the same period, so the unlagged optimum is at least as good.
    assert case.run().objective >= res.objective - 1e-6 * max(1.0, abs(best))


def test_cure_lags_delay_a_stope_chain_by_hand() -> None:
    """Stope 1 waits for stope 0 plus a 1-period cure, stope 2 for stope 1 plus none."""
    tonnes = np.full((3, 2), 100.0)
    cu = np.array([[1.0, 1.2], [1.1, 0.9], [1.3, 1.1]])
    arcs = np.array([[1, 0], [2, 1]])
    res = ms.schedule_stochastic(
        3, 2, arcs, _horizon(5), _dests(), [], tonnes=tonnes, realizations={"cu": cu}, arc_lag_periods=[1, 0]
    )
    # Every stope pays, so each goes as early as its arcs allow: 0, then 0 + 1 + 1, then 2 + 1.
    assert res.period.tolist() == [0, 2, 3]
    short = ms.schedule_stochastic(
        3, 2, arcs, _horizon(3), _dests(), [], tonnes=tonnes, realizations={"cu": cu}, arc_lag_periods=[1, 0]
    )
    assert short.period.tolist() == [0, 2, -1], "a stope whose chain ends past the horizon stays unmined"


def test_lagged_schedule_balances_mass_and_metal() -> None:
    case = _Case(14, n=12, t=4, s=5)
    lags = np.ones(len(case.arcs), dtype=np.int64)
    res = case.run(arc_lag_periods=lags, exact_threshold_unit_periods=0)
    assert _lagged_ok(case, np.asarray(res.period), lags)
    route = res.destination_by_scenario
    for t in range(case.T):
        at = res.period == t
        np.testing.assert_allclose(res.mined_tonnes[t], case.tonnes[at].sum(axis=0), rtol=1e-12)
        np.testing.assert_allclose(res.destination_tonnes[:, t].sum(axis=0), res.mined_tonnes[t], rtol=1e-12)
        mill = at[:, None] & (route == 0)
        np.testing.assert_allclose(
            res.destination_metal[0, t], (case.tonnes * case.cu * mill).sum(axis=0), rtol=1e-12
        )
    mined = res.period >= 0
    np.testing.assert_allclose(res.mined_tonnes.sum(axis=0), case.tonnes[mined].sum(axis=0), rtol=1e-12)
    assert res.objective <= res.lp_upper_bound + 1e-7 * max(1.0, abs(res.lp_upper_bound))
    assert res.verify() <= 1e-9


def test_lagged_precedence_input_errors() -> None:
    case = _Case(1, n=5, t=2, s=2)
    e = len(case.arcs)
    with pytest.raises(ms.InvalidInput, match="arc_lag_periods"):
        case.run(arc_lag_periods=np.zeros(e + 1, dtype=np.int64))
    with pytest.raises(ms.InvalidInput, match="arc_lag_periods"):
        case.run(arc_lag_periods=-np.ones(e, dtype=np.int64))
    with pytest.raises(ms.InvalidInput, match="arc_lag_periods"):
        case.run(arc_lag_periods=np.zeros(e))

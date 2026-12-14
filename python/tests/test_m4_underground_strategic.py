"""M4: strategic period scheduling of underground stopes and levels.

The oracles are independent of the solver: a brute-force enumeration of every stope
mining and fill period and every level opening period, with the per-period mill and waste
routing solved in closed form as a fractional knapsack under the mill limit.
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

MINE = 5.0
PROC = 15.0
REC = 0.9
PRICE = 40.0


def _dests() -> list[ms.DestinationRule]:
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="au",
            recovery=REC,
            net_price=PRICE,
            processing_cost_per_t=PROC,
            mining_cost_per_t=MINE,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=MINE),
    ]


class _Case:
    """A strategic instance as plain arrays, shared by the solver call and the oracle."""

    def __init__(self, **kw: object) -> None:
        self.__dict__.update(kw)
        m = len(self.level)
        self.m = m
        self.cure = np.asarray(self.__dict__.get("cure", np.zeros(m, dtype=np.int64)))
        self.faces = np.asarray(self.__dict__.get("faces", np.zeros((0, 2))), dtype=np.int64).reshape(-1, 2)
        self.vertical = np.asarray(self.__dict__.get("vertical", np.zeros((0, 2))), dtype=np.int64).reshape(
            -1, 2
        )
        self.primary = np.asarray(self.__dict__.get("primary", np.ones(m, dtype=bool)))
        self.max_levels = self.__dict__.get("max_levels")
        self.progression = self.__dict__.get("progression", "overhand")

    def horizon(self) -> ms.Horizon:
        return ms.Horizon([1.0] * self.T, discount_rate=0.1)

    def levels(self) -> ms.LevelOpeningSpec:
        return ms.LevelOpeningSpec(
            list(self.level_id),
            list(self.capital),
            list(self.access),
            list(self.level_preds),
            max_levels_opened_per_period=self.max_open,
        )

    def capacity(self) -> ms.UndergroundCapacity:
        return ms.UndergroundCapacity(
            development_metres=self.dev_cap,
            hoisting_tonnes=self.hoist_cap,
            backfill_m3=self.fill_cap,
            max_active_stopes_per_level=self.max_active,
        )

    def run(self, **kw: object) -> ms.UndergroundStrategicScheduleResult:
        limits = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[self.mill_cap] * self.T)]
        args: dict[str, object] = {
            "stope_level": self.level,
            "stope_tonnes": self.tonnes,
            "stope_attributes": {"au": self.au},
            "stope_mining_cost_per_t": self.mining_cost,
            "stope_backfill_m3": self.fill_m3,
            "stope_backfill_cost_per_m3": np.full(self.m, self.fill_cost),
            "stope_drive_metres": self.drive,
            "stope_cure_lag_periods": self.cure,
            "shared_stope_faces": self.faces,
            "vertical_stope_arcs": self.vertical,
            "primary_flags": self.primary,
            "destination_limits": limits,
            "drive_cost_per_m": self.drive_cost,
            "max_active_levels_per_period": self.max_levels,
            "level_progression": self.progression,
        }
        args.update(kw)
        return ms.schedule_underground_strategic(
            self.horizon(), self.levels(), _dests(), self.capacity(), **args
        )

    # -- independent rules -------------------------------------------------------------

    def arcs(self) -> list[tuple[int, int, int]]:
        """(succ, pred, lag) from the shared faces (P5) and the vertical pairs (P6), each pair
        overhand or underhand as ``progression`` says."""
        out: dict[tuple[int, int], int] = {}
        for a, b in self.faces:
            p, s = (a, b) if self.primary[a] else (b, a)
            out[(s, p)] = max(out.get((s, p), 0), int(self.cure[p]))
        modes = (
            [self.progression] * len(self.vertical) if isinstance(self.progression, str) else self.progression
        )
        for (a, b), mode in zip(self.vertical, modes, strict=True):
            lower, upper = (a, b) if self.level[a] < self.level[b] else (b, a)
            first, second = (lower, upper) if mode == "overhand" else (upper, lower)
            out[(second, first)] = max(out.get((second, first), 0), int(self.cure[first]))
        return [(s, p, lag) for (s, p), lag in out.items()]

    def knapsack(self, stopes: list[int]) -> float:
        """Undiscounted routing value of the stopes mined in one period."""
        tonnes = np.asarray(self.tonnes, dtype=float)
        au = np.asarray(self.au, dtype=float)
        value = -sum(tonnes[k] * MINE for k in stopes)
        delta = {k: au[k] * REC * PRICE - PROC for k in stopes}
        room = self.mill_cap
        for k in sorted(stopes, key=lambda k: -delta[k]):
            if delta[k] <= 0 or room <= 0:
                break
            take = min(tonnes[k], room)
            value += take * delta[k]
            room -= take
        return value

    def brute_force(self) -> float:
        """Best NPV over every stope (period, fill period) choice and every level opening."""
        m, tt = self.m, self.T
        df = self.horizon().discount_factors
        opts = [(-1, -1)] + [(p, f) for p in range(tt) for f in range(p + 1, tt)]
        combos = np.array(list(itertools.product(range(len(opts)), repeat=m)), dtype=np.int64)
        table = np.array(opts)
        p = table[combos, 0]
        f = table[combos, 1]
        mined = p >= 0
        tonnes = np.asarray(self.tonnes, dtype=float)
        ok = np.ones(len(combos), dtype=bool)
        for s, pr, lag in self.arcs():
            ok &= ~mined[:, s] | (mined[:, pr] & (p[:, s] >= f[:, pr] + 1 + lag))
        cash = np.zeros(len(combos))
        bits = (mined[:, :, None] & (p[:, :, None] == np.arange(tt))).astype(np.int64)
        weights = 1 << np.arange(m)
        k_table = np.array([self.knapsack([k for k in range(m) if mask >> k & 1]) for mask in range(1 << m)])
        stope_cost = tonnes * np.asarray(self.mining_cost) + np.asarray(self.drive) * self.drive_cost
        fill_cost = np.asarray(self.fill_m3) * self.fill_cost
        for t in range(tt):
            mask = (bits[:, :, t] * weights).sum(axis=1)
            cash += df[t] * k_table[mask]
            at_p = p == t
            at_f = f == t
            cash -= df[t] * (at_p * stope_cost).sum(axis=1) + df[t] * (at_f * fill_cost).sum(axis=1)
            ok &= (at_p * tonnes).sum(axis=1) <= self.cap(self.hoist_cap, t) + 1e-9
            ok &= (at_f * np.asarray(self.fill_m3)).sum(axis=1) <= self.cap(self.fill_cap, t) + 1e-9
            if self.max_active is not None:
                for lid in self.level_id:
                    ok &= (at_p & (np.asarray(self.level) == lid)).sum(axis=1) <= self.max_active
            if self.max_levels is not None:
                busy = sum((at_p & (np.asarray(self.level) == lid)).any(axis=1) for lid in self.level_id)
                ok &= busy <= self.max_levels
        drive_t = [(np.asarray(p == t) * np.asarray(self.drive)).sum(axis=1) for t in range(tt)]
        nl = len(self.level_id)
        index = {lid: i for i, lid in enumerate(self.level_id)}
        stope_level = np.array([index[v] for v in self.level])
        best = -np.inf
        for opening in itertools.product(range(-1, tt), repeat=nl):
            o = np.array(opening)
            good = True
            for s, pr in self.level_preds:
                os_, op = o[index[s]], o[index[pr]]
                if os_ >= 0 and (op < 0 or op > os_):
                    good = False
            if not good:
                continue
            lvl_ok = ok.copy()
            capital = 0.0
            for i in range(nl):
                if o[i] >= 0:
                    capital += df[o[i]] * self.capital[i]
            for t in range(tt):
                opened = o == t
                if self.max_open is not None and opened.sum() > self.max_open:
                    good = False
                dev = np.asarray(self.access)[opened].sum() + drive_t[t]
                lvl_ok &= dev <= self.cap(self.dev_cap, t) + 1e-9
            if not good:
                continue
            open_at = o[stope_level]
            lvl_ok &= (~mined | ((open_at >= 0) & (open_at <= p))).all(axis=1)
            if lvl_ok.any():
                best = max(best, float(cash[lvl_ok].max()) - capital)
        return best

    @staticmethod
    def cap(limits: list[float | None] | None, t: int) -> float:
        if limits is None or limits[t] is None:
            return np.inf
        return float(limits[t])

    def check(self, res: ms.UndergroundStrategicScheduleResult) -> float:
        """Assert every rule on the schedule and return its NPV recomputed from the arrays."""
        tt, df = self.T, self.horizon().discount_factors
        p, f, o = res.stope_period, res.fill_period, res.level_open_period
        index = {lid: i for i, lid in enumerate(self.level_id)}
        for k in range(self.m):
            if p[k] < 0:
                assert f[k] == -1
                continue
            assert 0 <= p[k] < f[k] < tt
            ol = o[index[self.level[k]]]
            assert 0 <= ol <= p[k]
        for s, pr in self.level_preds:
            if o[index[s]] >= 0:
                assert 0 <= o[index[pr]] <= o[index[s]]
        for s, pr, lag in self.arcs():
            if p[s] >= 0:
                assert p[pr] >= 0 and p[s] >= f[pr] + 1 + lag
        tonnes = np.asarray(self.tonnes, dtype=float)
        value = 0.0
        stope_cost = tonnes * np.asarray(self.mining_cost) + np.asarray(self.drive) * self.drive_cost
        for t in range(tt):
            at = p == t
            assert tonnes[at].sum() <= self.cap(self.hoist_cap, t) + 1e-6
            assert np.asarray(self.fill_m3)[f == t].sum() <= self.cap(self.fill_cap, t) + 1e-6
            dev = np.asarray(self.access)[o == t].sum() + np.asarray(self.drive)[at].sum()
            assert dev <= self.cap(self.dev_cap, t) + 1e-6
            if self.max_open is not None:
                assert (o == t).sum() <= self.max_open
            if self.max_active is not None:
                for lid in self.level_id:
                    assert (at & (np.asarray(self.level) == lid)).sum() <= self.max_active
            if self.max_levels is not None:
                assert len(set(np.asarray(self.level)[at].tolist())) <= self.max_levels
            value += df[t] * self.knapsack([k for k in range(self.m) if at[k]])
            value -= df[t] * (
                stope_cost[at].sum() + (np.asarray(self.fill_m3)[f == t] * self.fill_cost).sum()
            )
            value -= df[t] * np.asarray(self.capital)[o == t].sum()
        return value


def _three_levels() -> _Case:
    return _Case(
        T=4,
        level_id=[0, 1, 2],
        capital=[2.0e5, 3.0e5, 4.0e5],
        access=[100.0, 150.0, 150.0],
        level_preds=[(1, 0), (2, 1)],
        max_open=1,
        level=[0, 0, 1, 1, 2, 2],
        tonnes=[1000.0, 1200.0, 900.0, 1100.0, 800.0, 1000.0],
        au=[6.0, 3.0, 8.0, 2.0, 5.0, 1.0],
        mining_cost=[12.0, 12.0, 15.0, 15.0, 18.0, 18.0],
        fill_m3=[400.0, 500.0, 350.0, 450.0, 300.0, 400.0],
        fill_cost=20.0,
        drive=[30.0, 40.0, 30.0, 40.0, 30.0, 40.0],
        drive_cost=500.0,
        cure=np.array([0, 0, 1, 0, 0, 0]),
        faces=[[0, 1], [2, 3], [4, 5]],
        primary=np.array([True, False, True, False, True, False]),
        vertical=[[0, 2]],
        dev_cap=[250.0] * 4,
        hoist_cap=[2200.0] * 4,
        fill_cap=[900.0] * 4,
        max_active=1,
        mill_cap=1500.0,
    )


def _three_levels_loose() -> _Case:
    case = _three_levels()
    case.capital = [5.0e4, 5.0e4, 5.0e4]
    case.mill_cap = 2500.0
    case.max_active = None
    return case


def _three_levels_one_active() -> _Case:
    case = _three_levels_loose()
    case.max_levels = 1
    return case


def _mixed_blocks() -> _Case:
    """Block A (stopes 0 and 2) goes overhand, block B (stopes 3 and 5) underhand."""
    case = _three_levels_loose()
    case.vertical = np.array([[0, 2], [3, 5]])
    case.progression = ["overhand", "underhand"]
    case.cure = np.array([0, 0, 1, 0, 0, 1])
    return case


@pytest.mark.parametrize(
    "make", [_three_levels, _three_levels_loose, _three_levels_one_active, _mixed_blocks]
)
def test_exact_matches_brute_force(make: object) -> None:
    case = make()  # type: ignore[operator]
    res = case.run()
    assert res.method == "exact" and res.exact_optimal
    best = case.brute_force()
    scale = max(1.0, abs(best))
    assert abs(res.npv - best) <= 1e-7 * scale, (res.npv, best)
    assert abs(case.check(res) - res.npv) <= 1e-7 * scale
    assert res.lp_upper_bound >= res.npv - 1e-7 * scale
    res.verify()


def _deep_level() -> _Case:
    return _Case(
        T=3,
        level_id=[10, 20],
        capital=[1.0e5, 5.0e6],
        access=[100.0, 100.0],
        level_preds=[(20, 10)],
        max_open=None,
        level=[10, 10, 20, 20],
        tonnes=[2000.0, 2000.0, 1500.0, 1500.0],
        au=[5.0, 4.0, 3.0, 3.0],
        mining_cost=[10.0] * 4,
        fill_m3=[500.0] * 4,
        fill_cost=10.0,
        drive=[0.0] * 4,
        drive_cost=0.0,
        dev_cap=None,
        hoist_cap=None,
        fill_cap=None,
        max_active=None,
        mill_cap=1e9,
    )


@pytest.mark.parametrize("threshold", [2000, 0])
def test_unprofitable_deep_level_stays_closed(threshold: int) -> None:
    case = _deep_level()
    res = case.run(exact_threshold_stope_periods=threshold)
    assert res.level_open_period.tolist()[1] == -1
    assert (res.stope_period[2:] == -1).all()
    best = case.brute_force()
    assert abs(case.check(res) - res.npv) <= 1e-7 * abs(best)
    assert res.npv <= best + 1e-7 * abs(best)
    if threshold:
        assert res.method == "exact"
        assert abs(res.npv - best) <= 1e-7 * abs(best)
    else:
        assert res.method == "heuristic"
    # Level 20's stopes earn less than its capital, so the best schedule mines level 10 only.
    df = case.horizon().discount_factors
    assert abs(best - (case.brute_force_level10(df))) <= 1e-7 * abs(best)


def _level10_value(self: _Case, df: np.ndarray) -> float:
    """Closed form: both level-10 stopes in period 0, filled in the last period, level opened in 0."""
    value = df[0] * (self.knapsack([0, 1]) - 4000.0 * 10.0 - self.capital[0])
    return value - df[2] * 1000.0 * self.fill_cost


_Case.brute_force_level10 = _level10_value  # type: ignore[attr-defined]


def _random_case(seed: int) -> _Case:
    rng = np.random.default_rng(seed)
    nl, per, tt = 4, 3, 5
    m = nl * per
    level = np.repeat(np.arange(nl), per)
    faces = [[i * per + j, i * per + j + 1] for i in range(nl) for j in range(per - 1)]
    primary = np.array([j % 2 == 0 for _ in range(nl) for j in range(per)])
    vertical = [[i * per, (i + 1) * per] for i in range(nl - 1)]
    return _Case(
        T=tt,
        level_id=list(range(nl)),
        capital=list(rng.uniform(1e5, 4e5, nl)),
        access=list(rng.uniform(50.0, 150.0, nl)),
        level_preds=[(i + 1, i) for i in range(nl - 1)],
        max_open=1,
        level=level,
        tonnes=rng.uniform(3000.0, 6000.0, m),
        au=rng.uniform(0.5, 9.0, m),
        mining_cost=np.full(m, 12.0),
        fill_m3=rng.uniform(1000.0, 2000.0, m),
        fill_cost=15.0,
        drive=rng.uniform(10.0, 40.0, m),
        drive_cost=400.0,
        cure=rng.integers(0, 2, m),
        faces=faces,
        primary=primary,
        vertical=vertical,
        dev_cap=[220.0] * tt,
        hoist_cap=[11000.0] * tt,
        fill_cap=[4000.0] * tt,
        max_active=2,
        mill_cap=9000.0,
    )


def test_heuristic_is_feasible_and_bounded_by_exact_and_lp() -> None:
    case = _random_case(7)
    exact = case.run()
    heur = case.run(exact_threshold_stope_periods=0)
    assert heur.method == "heuristic"
    for res in (exact, heur):
        scale = max(1.0, abs(res.npv))
        assert abs(case.check(res) - res.npv) <= 1e-7 * scale
        res.verify()
    scale = max(1.0, abs(exact.lp_upper_bound))
    assert heur.npv <= exact.npv + 1e-7 * scale
    assert exact.npv <= exact.lp_upper_bound + 1e-7 * scale
    assert abs(exact.lp_upper_bound - heur.lp_upper_bound) <= 1e-7 * scale
    assert heur.npv > 0


def test_active_level_limit_holds_on_both_paths() -> None:
    case = _random_case(7)
    case.max_levels = 1
    exact = case.run()
    heur = case.run(exact_threshold_stope_periods=0)
    for res in (exact, heur):
        scale = max(1.0, abs(res.npv))
        assert abs(case.check(res) - res.npv) <= 1e-7 * scale
        res.verify()
    assert heur.npv <= exact.npv + 1e-7 * scale
    assert exact.npv <= exact.lp_upper_bound + 1e-7 * scale


def test_mass_and_metal_balance_with_stockpile() -> None:
    horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    levels = ms.LevelOpeningSpec([0], [1e4], [50.0])
    tonnes = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    au = np.array([6.0, 1.2, 0.9, 5.0])
    pile = ms.StockpileSpec("lg", "au", num_bins=2, min_grade=0.5, max_grade=2.0, reclaim_cost_per_t=0.5)
    limits = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[1200.0] * 3)]
    res = ms.schedule_underground_strategic(
        horizon,
        levels,
        _dests(),
        ms.UndergroundCapacity(hoisting_tonnes=[2000.0] * 3),
        stope_level=[0, 0, 0, 0],
        stope_tonnes=tonnes,
        stope_attributes={"au": au},
        stope_backfill_m3=np.full(4, 300.0),
        stockpiles=[pile],
        destination_limits=limits,
    )
    res.verify()
    route = res.routing_fractions
    p = res.stope_period
    mined = p >= 0
    assert np.allclose(route[mined].sum(axis=1), 1.0)
    assert np.allclose(route[~mined], 0.0)
    table = res.period_table()
    for t in range(3):
        at = p == t
        direct = sum(table[f"{d}_direct_tonnes"][t] for d in ("mill", "waste"))
        inflow = table["lg_inflow_tonnes"][t]
        assert abs(tonnes[at].sum() - direct - inflow) <= 1e-6 * 4000
        assert abs(table["mined_tonnes"][t] - tonnes[at].sum()) <= 1e-6 * 4000
        before = table["lg_closing_tonnes"][t - 1] if t else 0.0
        assert (
            abs(before + inflow - table["lg_reclaim_tonnes"][t] - table["lg_closing_tonnes"][t])
            <= 1e-6 * 4000
        )
        metal = (tonnes * au * route.sum(axis=1))[at].sum()
        assert abs(metal - (tonnes * au)[at].sum()) <= 1e-6 * metal + 1e-9
    assert table["hoisting_tonnes"].max() <= 2000.0 + 1e-6
    assert abs(table["discounted_cash_flow"].sum() - res.npv) <= 1e-6 * abs(res.npv)


class _StopeTable:
    """A stope table carried through the protocol, as a sibling planning library would hand it over."""

    def __init__(self, columns: dict[str, np.ndarray]) -> None:
        self._columns = columns

    def __minetypes__(self) -> dict[str, object]:
        return {"protocol": 1, "kind": "table", "columns": self._columns}


def test_protocol_table_input_matches_arrays() -> None:
    case = _deep_level()
    by_arrays = case.run()
    columns = {
        "stope_id": np.arange(case.m),
        "level": np.asarray(case.level),
        "tonnes": np.asarray(case.tonnes),
        "au": np.asarray(case.au),
        "mining_cost_per_t": np.asarray(case.mining_cost),
        "backfill_m3": np.asarray(case.fill_m3),
        "backfill_cost_per_m3": np.full(case.m, case.fill_cost),
        "drive_metres": np.asarray(case.drive),
        "cure_lag_periods": np.zeros(case.m, dtype=np.int64),
        "is_primary": np.ones(case.m, dtype=bool),
    }
    limits = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[case.mill_cap] * case.T)]
    by_table = ms.schedule_underground_strategic(
        case.horizon(),
        case.levels(),
        _dests(),
        case.capacity(),
        stope_table=_StopeTable(columns),
        destination_limits=limits,
    )
    assert by_table == by_arrays
    d = by_table.__minetypes__()
    assert d["kind"] == "table" and list(d["columns"]["stope_period"]) == list(by_table.stope_period)


def test_round_trips_and_determinism() -> None:
    case = _three_levels()
    a, b = case.run(), case.run()
    assert a == b
    assert ms.UndergroundStrategicScheduleResult.from_json(a.to_json()) == a
    assert pickle.loads(pickle.dumps(a)) == a
    spec = case.levels()
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert ms.LevelOpeningSpec.from_json(spec.to_json()) == spec
    assert len(a.level_table()) == 3
    assert a.routing.verify_balance() <= 1e-9


def test_result_does_not_depend_on_thread_count() -> None:
    code = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); import test_m4_underground_strategic as t; "
        "print(json.dumps(t._random_case(7).run(exact_threshold_stope_periods=0).stope_period.tolist()))"
    )
    here = os.path.dirname(__file__)
    out = []
    for threads in ("1", "3"):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        run = subprocess.run(
            [sys.executable, "-c", code, here], env=env, capture_output=True, text=True, check=True
        )
        out.append(json.loads(run.stdout.strip().splitlines()[-1]))
    assert out[0] == out[1]


def test_input_errors() -> None:
    case = _deep_level()
    with pytest.raises(ms.InvalidInput, match="not in the LevelOpeningSpec"):
        case.run(stope_level=[10, 10, 20, 30])
    with pytest.raises(ms.InvalidInput, match="cycle"):
        ms.LevelOpeningSpec([0, 1], [0.0, 0.0], [0.0, 0.0], [(0, 1), (1, 0)])
    with pytest.raises(ms.InvalidInput, match="same level"):
        case.run(vertical_stope_arcs=[[0, 1]])
    with pytest.raises(ms.InvalidInput, match="cycle"):
        case.run(vertical_stope_arcs=[[0, 2], [2, 0]], level_progression=["overhand", "underhand"])
    with pytest.raises(ms.InvalidInput, match="level_progression has 0 entries"):
        case.run(vertical_stope_arcs=[[0, 2], [1, 3]], level_progression=[])
    with pytest.raises(ms.InvalidInput, match="not both"):
        case.run(stope_cure_lag_days=[0.0] * 4)
    with pytest.raises(ms.InvalidInput, match="memory budget"):
        case.run(max_memory_bytes=1000)
    with pytest.raises(ms.InvalidInput, match="share a face"):
        case.run(shared_stope_faces=[[0, 1]], primary_flags=[True, True, True, True])

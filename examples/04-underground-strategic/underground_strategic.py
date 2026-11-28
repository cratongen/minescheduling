"""Choose the mining and fill period of each stope and the opening period of each level.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

import minescheduling as ms
import numpy as np

T = 6
horizon = ms.Horizon([1.0] * T, discount_rate=0.08)  # yearly periods

# Three levels, deepest first: level -300 opens first and each level above waits for the
# one below it (overhand). Opening a level spends its capital and its access metres.
levels = ms.LevelOpeningSpec(
    level_id=[-300, -250, -200],
    capital_cost=[1.5e6, 1.5e6, 4.0e6],
    access_metres=[400.0, 350.0, 350.0],
    predecessor_levels=[(-250, -300), (-200, -250)],
    max_levels_opened_per_period=1,
)

# Four stopes per level in a row along strike: neighbours share a face and alternate
# primary and secondary. Each stope also sits above the stope with the same index on the
# level below.
rng = np.random.default_rng(2026)
per = 4
level = np.repeat([-300, -250, -200], per)
m = level.size
au = np.round(rng.uniform(1.5, 7.0, m), 2)
au[8:] = np.round(rng.uniform(0.5, 1.4, per), 2)  # a poor upper level
faces = [[i * per + j, i * per + j + 1] for i in range(3) for j in range(per - 1)]
vertical = [[i * per + j, (i + 1) * per + j] for i in range(2) for j in range(per)]
stopes = {
    "stope_level": level,
    "stope_tonnes": np.full(m, 60000.0),
    "stope_attributes": {"au": au},
    "stope_mining_cost_per_t": np.full(m, 25.0),
    "stope_backfill_m3": np.full(m, 22000.0),
    "stope_backfill_cost_per_m3": np.full(m, 12.0),
    "stope_drive_metres": np.full(m, 120.0),
    "stope_cure_lag_days": np.full(m, 120.0),  # 120 days of curing: one yearly period
    "shared_stope_faces": faces,
    "vertical_stope_arcs": vertical,
}
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="au", recovery=0.92, net_price=45.0, processing_cost_per_t=22.0
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
lg = ms.StockpileSpec("lg", "au", num_bins=2, min_grade=0.8, max_grade=2.5, reclaim_cost_per_t=1.5)
mill_limit = [ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[150000.0] * T)]
caps = ms.UndergroundCapacity(
    development_metres=[700.0] * T,
    hoisting_tonnes=[180000.0] * T,
    backfill_m3=[50000.0] * T,
    max_active_stopes_per_level=2,
)

res = ms.schedule_underground_strategic(
    horizon,
    levels,
    destinations,
    caps,
    stockpiles=[lg],
    destination_limits=mill_limit,
    drive_cost_per_m=3000.0,
    max_active_levels_per_period=2,
    seed=42,
    **stopes,
)
print(res)
print("level opening periods", res.level_open_period.tolist())
for k in range(m):
    kind = "primary" if res.is_primary[k] else "secondary"
    print(
        f"stope {k:>2} level {level[k]} {kind:>9} au {au[k]:.2f}: mined {res.stope_period[k]:>2},"
        f" filled {res.fill_period[k]:>2}"
    )

# Level order and access.
open_at = dict(zip(res.level_id.tolist(), res.level_open_period.tolist(), strict=True))
for succ, pred in levels.predecessor_levels:
    if open_at[succ] >= 0:
        assert 0 <= open_at[pred] <= open_at[succ]
p, f = res.stope_period, res.fill_period
for k in np.flatnonzero(p >= 0):
    assert 0 <= open_at[int(level[k])] <= p[k] < f[k] < T
# A successor stope is mined after its predecessor's fill plus the cure lag.
for (s, q), lag in zip(res.stope_arcs, res.arc_lag_periods, strict=True):
    if p[s] >= 0:
        assert p[q] >= 0 and p[s] >= f[q] + 1 + lag

# Period limits, and the mass balance of the hoisted tonnes.
table = res.period_table()
assert np.all(table["development_metres"] <= 700.0 * (1 + 1e-9))
assert np.all(table["hoisting_tonnes"] <= 180000.0 * (1 + 1e-9))
assert np.all(table["backfill_m3"] <= 50000.0 * (1 + 1e-9))
assert np.all(table["active_levels"] <= 2)
mined = p >= 0
np.testing.assert_allclose(table["hoisting_tonnes"].sum(), 60000.0 * mined.sum(), rtol=1e-9)
sent = table["mill_direct_tonnes"] + table["waste_direct_tonnes"] + table["lg_inflow_tonnes"]
np.testing.assert_allclose(sent, table["mined_tonnes"], rtol=1e-9, atol=1e-6)
assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
res.verify()
print(f"NPV {res.npv:,.0f}, LP upper bound {res.lp_upper_bound:,.0f}, method {res.method}")

"""Open-pit to underground transition depth on a seeded vein section (AASMP ch. 37 and ch. 19).

Three nested shells deepen a pit over a steep gold vein. Under each shell a crown pillar two levels
thick crosses the vein, and the stopes of one layout below it are mined after the pit. The study
schedules both mines over 10 realizations and prints the value of each candidate depth.
"""

import minescheduling as ms
import numpy as np

nx, nz, s = 16, 12, 10  # columns, levels (0 at the top), realizations
rng = np.random.default_rng(20261214)
x, z = np.meshgrid(np.arange(nx), np.arange(nz))
x, z = x.ravel(), z.ravel()
vein = (x >= 6) & (x <= 9)
mean = np.where(vein, 1.6 + 0.12 * z, 0.05)
au = mean[:, None] * rng.lognormal(-0.08, 0.4, size=(nx * nz, s))
tonnes = np.full(nx * nz, 10.0)  # kt

# 45-degree slopes: a block needs the three blocks above it.
arcs = [
    (i, (z[i] - 1) * nx + x[i] + dx)
    for i in range(nx * nz)
    if z[i] > 0
    for dx in (-1, 0, 1)
    if 0 <= x[i] + dx < nx
]
# Shell k bottoms at level 2 + 2k with a 4-block floor on the vein.
bottoms = [2, 4, 6]
shell = np.full(nx * nz, -1)
for k in reversed(range(len(bottoms))):
    reach = bottoms[k] - z
    shell[(z <= bottoms[k]) & (x >= 6 - reach) & (x <= 9 + reach)] = k
pillars = np.array([vein & (z > b) & (z <= b + 2) for b in bottoms])
# Stopes: two columns by two levels of vein below level 3, primary on the left.
stope = np.where(vein & (z >= 3), (z - 3) // 2 * 2 + (x >= 8), -1)
v = stope.max() + 1
stope_arcs = [(j, j - 1) for j in range(1, v, 2)]  # each secondary waits for its primary

horizon = ms.Horizon([1.0] * 8, discount_rate=0.08)
mill = ms.DestinationRule(
    "mill", "mill", metal_attribute="au", recovery=0.9, net_price=40.0, processing_cost_per_t=30.0
)
waste = ms.DestinationRule("waste", "waste")
op_rows = [ms.TargetDeviationRow("op_mining", "total_tonnes", upper=[600.0] * 8, surplus_penalty=1e4)]
ug_rows = [
    ms.TargetDeviationRow("ug_mining", "total_tonnes", upper=[120.0] * 8, surplus_penalty=1e4),
    ms.TargetDeviationRow("ug_mill", "ore_tonnes:mill", lower=[80.0] * 8, shortfall_penalty=5.0),
]
study = ms.optimize_transition_depth(
    tonnes,
    {"au": au},
    arcs,
    shell,
    pillars,
    transition_capital=[9000.0, 7000.0, 5500.0],  # k$, a shorter decline under a deeper pit
    transition_periods=[2, 3, 4],
    stope_of_block=stope,
    horizon=horizon,
    destinations=[mill, waste],
    op_target_rows=op_rows,
    ug_target_rows=ug_rows,
    block_cost=tonnes * (2.0 + 3.0 * z),  # haulage grows with depth
    stope_cost=np.bincount(stope[stope >= 0], weights=tonnes[stope >= 0]) * 15.0,
    stope_precedence_arcs=stope_arcs,
    stope_arc_lag_periods=[0] * len(stope_arcs),
    seed=7,
)

t = study.table()
print("shell  bottom  u  stopes   E[OP]   E[UG]  capital   E[NPV]     P10     P90  (k$)")
for k in range(study.num_candidates):
    print(
        f"{k:5d} {bottoms[k]:7d} {t['transition_period'][k]:2d} {t['scheduled_stopes'][k]:7d} "
        f"{t['op_value'][k]:7.0f} {t['ug_value'][k]:7.0f} {t['transition_capital'][k]:8.0f} "
        f"{t['expected_npv'][k]:8.0f} {t['npv_p10'][k]:7.0f} {t['npv_p90'][k]:7.0f}"
    )
print(f"best transition: shell {study.best_candidate}, pit bottom at level {bottoms[study.best_candidate]}")
bal = study.balance
for name in ("pit", "pillar", "stope", "other"):
    print(f"{name:>6} kt by shell: {bal[name + '_tonnes'][:, 0].tolist()}")
print("open pit mines the whole shell:", bool(np.allclose(bal["op_mined_tonnes"], bal["pit_tonnes"])))
print("sets close on every block and the schedules check out:", study.verify() <= 1e-9)

"""Schedule under a head-grade floor with restricted MILPs, and tighten a bench schedule's LP.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

import minescheduling as ms
import numpy as np

destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.9,
        net_price=40.0,  # $ per % grade per tonne
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
MODES = ("one_dest", "waste_dest", "stockpile_dest", "time_window")

# 1. Five clusters. A, B and C lie on top, E under the three, D beside them. The mill wants
# 1,000 t or more in the first two periods at 3% sulphur or more, and the mine moves 2,500 t
# a period. D carries sulphur and no copper, so on its own it loses money.
names = "ABCDE"
tonnes = np.array([1000.0, 1000.0, 1000.0, 500.0, 1000.0])
grades = {"cu": np.array([1.0, 1.0, 1.0, 0.0, 3.0]), "s": np.array([2.0, 2.0, 2.0, 8.0, 6.0])}
coords = np.array(
    [[0.0, 0.0, 10.0], [10.0, 0.0, 10.0], [20.0, 0.0, 10.0], [30.0, 0.0, 10.0], [10.0, 0.0, 0.0]]
)
needs = np.array([[4, 0], [4, 1], [4, 2]])  # E needs A, B and C
three_years = ms.Horizon([1.0] * 3, discount_rate=0.10)
limits = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[2500.0] * 3),
    ms.CapacityLimit("mill feed", "destination_tonnes:mill", upper=[None] * 3, lower=[1000.0, 1000.0, None]),
]
sulphur_floor = [ms.BlendingConstraint("mill", "s", min_grade=3.0)]


def five(**options):
    return ms.schedule_openpit_stockpiles_blending(
        needs,
        three_years,
        destinations,
        [],
        limits,
        sulphur_floor,
        coords=coords,
        tonnes=tonnes,
        attributes=grades,
        **options,
    )


print("five clusters")
for mode in (None, *MODES):
    try:
        plan = five(restricted_milp=mode)
    except ms.errors.InfeasibleSchedule:
        print(f"{mode or 'thresholds':>15}: no schedule")
        continue
    assert plan.method == "milp_time_window" and plan.milp_status == "optimal"
    assert plan.verify_balance() <= 1e-9
    assert plan.v_bin <= plan.lp_upper_bound * (1 + 1e-9)
    table = plan.table()
    assert np.all(table["mined_tonnes"] <= 2500.0 * (1 + 1e-9))
    assert np.all(table["mill_direct_tonnes"][:2] >= 1000.0 * (1 - 1e-9))
    assert np.all(table["mill_s_grade"][:2] >= 3.0 * (1 - 1e-9))
    print(f"{mode:>15}: value {plan.v_bin:,.0f} $, LP bound {plan.lp_upper_bound:,.0f} $")
    for t in range(2):
        mined = " ".join(names[i] for i in np.flatnonzero(plan.period == t))
        milled = (tonnes * plan.routing_fractions[:, 0])[plan.period == t].sum()
        print(
            f"{'':>15}  year {t + 1}: mines {mined}, mills {milled:,.0f} t at {table['mill_s_grade'][t]:.1f}% S"
        )

# 2. A bench model: 10 phases of 6 benches cut from a seeded section, one unit per panel at
# the panel's mean grade. A stockpile, a mill limit and a copper head-grade floor at the mill.
NX, NZ, PHASES, T, SEED = 30, 6, 10, 6, 22
FLOOR = 0.6
model = ms.datasets.synthetic_section(NX, NZ, seed=SEED)
block_arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 blocks above it
iz, ix = (a.ravel() for a in np.meshgrid(np.arange(NZ), np.arange(NX), indexing="ij"))
bench = NZ - 1 - iz  # 0 at the top
phase = (ix * PHASES // NX).astype(np.int32)
block_tonnes = model["columns"]["density"].ravel() * 1000.0
panel = phase * NZ + bench
panel_tonnes = np.bincount(panel, block_tonnes)
panel_cu = np.bincount(panel, block_tonnes * model["columns"]["cu"].ravel()) / panel_tonnes
panel_coords = np.array([[30.0 * (u // NZ), 0.0, -10.0 * (u % NZ)] for u in range(panel.max() + 1)])
panel_arcs = np.unique(np.stack([panel[block_arcs[:, 0]], panel[block_arcs[:, 1]]], axis=1), axis=0)
panel_arcs = panel_arcs[panel_arcs[:, 0] != panel_arcs[:, 1]]
six_years = ms.Horizon([1.0] * T, discount_rate=0.10)
MINING = 1.3 * block_tonnes.sum() / T
MILLING = 0.5 * block_tonnes.sum() / T
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[MINING] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[MILLING] * T),
]
stockpile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=1.0)
copper_floor = [ms.BlendingConstraint("mill", "cu", min_grade=FLOOR)]


def benches(**options):
    return ms.schedule_openpit_stockpiles_blending(
        panel_arcs,
        six_years,
        destinations,
        [stockpile],
        capacities,
        copper_floor,
        coords=panel_coords,
        tonnes=panel_tonnes,
        attributes={"cu": panel_cu},
        **options,
    )


def check(plan):
    """Precedence, both limits, the head-grade floor, the balance, and the LP bound."""
    period = plan.period
    i, j = panel_arcs[:, 0], panel_arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
    table = plan.table()
    assert np.all(table["mined_tonnes"] <= MINING * (1 + 1e-9))
    feed = table["mill_direct_tonnes"] + table["mill_reclaim_tonnes"]
    assert np.all(feed <= MILLING * (1 + 1e-7))
    assert np.all(table["mill_cu_grade"][feed > 1.0] >= FLOOR * (1 - 1e-7))
    assert plan.verify_balance() <= 1e-9
    assert plan.v_bin <= plan.lp_upper_bound * (1 + 1e-9)


plain = benches()
check(plain)
print(
    f"{panel_tonnes.size} panels of {panel_tonnes[0] / 1e3:.1f} kt, LP bound {plain.lp_upper_bound / 1e3:,.0f} k$"
)
print(f"{'periods from':>15} {'value k$':>9} {'gap %':>6} {'panels mined':>13}  MILP")
gap = 100.0 * (1.0 - plain.v_bin / plain.lp_upper_bound)
print(f"{'thresholds':>15} {plain.v_bin / 1e3:9,.0f} {gap:6.1f} {int(np.sum(plain.period >= 0)):13d}")
for mode in MODES:
    plan = benches(restricted_milp=mode)
    check(plan)
    assert plan.v_bin >= plain.v_bin * (1 - 1e-9)  # the candidates hold the thresholds
    assert plan.method == f"milp_{mode}"
    gap = 100.0 * (1.0 - plan.v_bin / plan.lp_upper_bound)
    print(
        f"{mode:>15} {plan.v_bin / 1e3:9,.0f} {gap:6.1f} {int(np.sum(plan.period >= 0)):13d}  {plan.milp_status}"
    )

# 3. The same phases as a phase-bench schedule, each block at its best destination. Capacity
# probing and Diamond cuts tighten the LP relaxation; no schedule within the limits breaks them.
print(f"{'phase benches':>15} {'NPV k$':>9} {'LP bound k$':>12} {'gap %':>6}  method")
bound = np.inf
for label, options in (
    ("plain", {}),
    ("probing", {"capacity_probing": True}),
    ("and cuts", {"capacity_probing": True, "diamond_cuts": True}),
):
    res = ms.schedule_phase_benches(
        phase,
        block_arcs,
        six_years,
        destinations,
        capacities,
        block_model=model,
        bench_lag=0,
        seed=SEED,
        **options,
    )
    table = res.period_table()
    assert np.all(table["mined_tonnes"] <= MINING * (1 + 1e-9))
    assert np.all(table["mill_tonnes"] <= MILLING * (1 + 1e-9))
    assert res.verify_balance() <= 1e-9
    assert res.npv <= res.lp_upper_bound * (1 + 1e-9)
    assert res.lp_upper_bound <= bound * (1 + 1e-9)  # each option tightens the bound or keeps it
    bound = res.lp_upper_bound
    print(
        f"{label:>15} {res.npv / 1e3:9,.0f} {res.lp_upper_bound / 1e3:12,.0f} {100 * res.gap_rel:6.1f}  {res.method}"
    )

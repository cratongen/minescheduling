"""Choose a cut-off policy with Lane's three capacities, then route a seeded pit through a
grade-binned stockpile under head-grade limits.

Run with ``mise run examples``. The asserts are the invariants every result must meet.
"""

import minescheduling as ms
import numpy as np

# --- Lane's cut-off policy on a five-stage reserve -------------------------------------
rng = np.random.default_rng(1059)
stage_grades = rng.lognormal(mean=-0.3, sigma=0.7, size=(5, 12))
weights = rng.uniform(0.5, 1.5, size=(5, 12))
stage_tonnes = weights / weights.sum(axis=1, keepdims=True) * 2000.0
config = ms.LaneConfig(
    price=12.0,
    selling_cost=2.0,
    milling_cost_per_t=6.0,
    mining_cost_per_t=1.5,
    fixed_cost_per_year=400.0,
    recovery=0.9,
    mining_capacity_tpy=1000.0,
    milling_capacity_tpy=450.0,
    refining_capacity_py=300.0,
    discount_rate=0.12,
)
lane = ms.optimize_lane_cutoffs(stage_tonnes, stage_grades, config, num_reserve_steps=200)
print(lane)
# The DP is exact over threshold policies, so neither Lane's fixed point nor breakeven beats it.
assert lane.npv_dp >= lane.npv_lane_fixed_point - 1e-9
assert lane.npv_dp >= lane.npv_breakeven - 1e-9
open_steps = ~np.isnan(lane.cutoff_dp)
print("DP cut-off, first 5 steps:", np.round(lane.cutoff_dp[:5], 3))
print("Lane cut-off, first 5 steps:", np.round(lane.cutoff_lane[:5], 3))
print(f"mine life {lane.mine_life_years_dp:.2f} years over {open_steps.sum()} open steps")

# --- Stockpile bin edges ---------------------------------------------------------------
grades = np.round(rng.lognormal(-0.5, 0.6, size=200), 3)
tonnes = rng.uniform(100.0, 400.0, size=200)
edges, proxy = ms.stockpile_bin_edges(grades, tonnes, 4)
_, quantile_proxy = ms.stockpile_bin_edges(grades, tonnes, 4, method="quantile")
print("DP edges", np.round(edges, 3), f"proxy {proxy:,.0f} vs quantile {quantile_proxy:,.0f}")
assert proxy <= quantile_proxy + 1e-9

# --- Routing with a stockpile and blending ---------------------------------------------
T = 5
model = ms.datasets.synthetic_section(14, 5, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])
arsenic = np.random.default_rng(7).uniform(40.0, 320.0, size=int(np.prod(model["count"])))
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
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
stockpile = ms.StockpileSpec("low_grade", "cu", num_bins=4, holding_cost_per_t=0.1, reclaim_cost_per_t=0.6)
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[12000.0] * T),
]
blending = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)]
res = ms.schedule_openpit_stockpiles_blending(
    arcs,
    horizon,
    destinations,
    [stockpile],
    capacities,
    blending,
    block_model=model,
    attributes={"arsenic_ppm": arsenic},
    run_mixing_pass=True,
    seed=1040,
)
print(res)
print(
    f"V_bin {res.v_bin:,.0f} <= V_true {res.v_true_of_binned_plan:,.0f} <= V_bin + dV "
    f"{res.v_bin + res.delta_v_bound:,.0f}; V_mix {res.v_mix:,.0f} <= {res.v_mix_upper_bound:,.0f}; "
    f"LP bound {res.lp_upper_bound:,.0f}"
)
scale = 1e-9 * abs(res.v_bin)
assert res.v_bin <= res.v_true_of_binned_plan + scale
assert res.v_true_of_binned_plan <= res.v_bin + res.delta_v_bound + scale
assert res.v_true_of_binned_plan <= res.v_mix + scale
assert res.v_mix <= res.v_mix_upper_bound + 1e-6 * abs(res.v_mix_upper_bound)
assert res.v_bin <= res.lp_upper_bound + 1e-6 * abs(res.lp_upper_bound)

# Precedence, capacity, the head-grade limit at true mixed grades, and the balances.
period = res.period
i, j = arcs[:, 0], arcs[:, 1]
mined = period[i] >= 0
assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
table = res.table()
feed = table["mill_direct_tonnes"] + table["mill_reclaim_tonnes"]
assert np.all(table["mined_tonnes"] <= 30000.0 * (1 + 1e-9))
assert np.all(feed <= 12000.0 * (1 + 1e-9))
assert np.all(np.nan_to_num(table["mill_arsenic_ppm_grade"]) <= 200.0 + 1e-6)
assert res.verify_balance() <= 1e-9
for name in table.column_names:
    values = table[name]
    shown = values if values.dtype.kind == "U" else np.round(values, 2)
    print(f"{name:>28}: {shown}")

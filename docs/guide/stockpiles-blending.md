# Cut-off policy, stockpiles and blending

`optimize_lane_cutoffs` finds optimal dynamic cut-off grades across mining, milling, and
refining bottlenecks. `stockpile_bin_edges` partitions eligible ore into grade bins, and
`schedule_openpit_stockpiles_blending` schedules extraction, stockpile inflow and reclaim, and
mill head-grade blending under provable binning bounds.

## Lane cut-off policy

`optimize_lane_cutoffs` takes an ordered reserve as stage grade-tonnage curves
(`increment_tonnes`, `increment_grades`) and splits total rock into `num_reserve_steps` equal
rock steps. Milling every parcel at or above cut-off grade `v` in a step with `R` rock tonnes,
`O` ore tonnes, and `A` metal units runs at rock rate:

$$Q = \min\left(M,\ \frac{H R}{O},\ \frac{K R}{y A}\right)$$

The step takes $\tau = R / Q$ years and earns $s y A - c O - m R - F \tau$ with net price
$s = \text{price} - \text{selling\_cost}$. Backward dynamic programming evaluates every distinct
parcel grade plus closing the mine:

$$V(k) = \max\left(0,\ \max_v \left(\text{cash}(k, v) + V(k + 1)\right)(1 + d)^{-\tau(k, v)}\right)$$

Alongside the exact DP policy (`npv_dp`), the result computes Lane's limiting cut-offs (`gm`,
`gh`, `gk` with opportunity cost $T = F + d V$), balancing cut-offs (`gmh`, `ghk`, `gmk`),
pairwise medians (Hustrulid, Kuchta, and Martin, 3rd ed., Vol. 1, Eq. 6.26a-c), and fixed-point
iteration (`npv_lane_fixed_point`). Because Lane uses discrete $T = F + d V$ while the backward
DP discounts continuously by $(1 + d)^{-\tau}$, `npv_dp` is never below `npv_lane_fixed_point`
or `npv_breakeven`.

## Grade-binned stockpiles and blending

A `StockpileSpec` accepts blocks whose binning grade falls inside `[min_grade, max_grade]`. When
`min_grade` is omitted, the floor defaults to the reclaim breakeven grade
`(processing + reclaim cost) / (recovery * net_price)`. `edge_method="dp"` chooses bin edges
that minimize the grade-range-times-tonnes proxy $\sum_j h_j m_j$ over all splits of sorted
distinct grades; `"quantile"` cuts equal-tonnage bins. `stockpile_bin_edges` runs this split
standalone.

`schedule_openpit_stockpiles_blending` tracks closing inventory
`s[t] = s[t-1] + inflow[t] - reclaim[t] >= 0` for every bin. Reclaimed material enters each row
at a conservative bin edge: the lowest grade in the bin where higher grade helps (payable metal
and lower grade bounds) and the highest grade where higher grade hurts (upper contaminant or
grade bounds). Under perfect mixing, FIFO, or LIFO, true reclaimed grades stay inside those
edges, guaranteeing feasibility at true grades and certifying:

$$V_\text{bin} \le V_\text{true}(P_0) \le V_\text{bin} + \Delta V(P_0)$$

where `delta_v_bound` sums discounted payable value (and soft penalties) times bin width times
reclaimed tonnes.

When you omit `period`, simplex solves the joint extraction-and-routing LP. With stockpiles
present, `lp_upper_bound` comes from the mass-conserving bin relaxation and globally bounds
`v_bin`, `v_true_of_binned_plan`, and `v_mix`. TopoSort rounds the LP fractions at each
threshold in `alpha_points`, repairs `total_tonnes` limits, and solves the routing LP for each
candidate (`method == "lp_toposort"`). If no rounding meets mining limits, periods fall back to
`schedule_openpit_dbs` (`method == "dbs_fallback"`). Pass `period` to route a fixed mining
sequence directly.

Set `run_mixing_pass=True` to hold extraction periods fixed and run a successive-LP trust-region
pass around perfect-mixing ratios `(A / P) r`. Exact forward simulation accepts a step only when
true NPV rises and all hard blending limits hold at true grades, yielding:

$$V_\text{bin} \le V_\text{true}(P_0) \le V_\text{mix} \le V_\text{mix}^\text{upper}$$

## TopoSort variants and destination pass

Pass `toposort_variants` (integers 1 to 14 or variant dicts) to add
[TopoSort variants](openpit-dbs.md#toposort-variants) to the candidate pool. Solving the
routing LP on each variant's periods acts as the Optimised-Destinations pass of Rudge, Hill,
Place, and Poblete (Strategic Mine Planning 2026, pp. 487-489). With `"extraction"` capacities
or `rearrange=True`, the variant packs total rock limits and leaves destination limits,
stockpile flows, and blending limits to the routing LP. You can pass `alpha_points=()` to
evaluate only your chosen variants.

## Restricted MILPs

Rounding periods before choosing destinations can fail under two-sided constraints such as a
minimum mill head-grade floor with a minimum mill feed tonnage. Pass `restricted_milp` to add a
branch-and-bound candidate that optimizes binary extraction and routing together on an
LP-pruned subproblem:

| `restricted_milp` | Period freedom | Destination freedom |
| --- | --- | --- |
| `"time_window"` | Between first and last period with nonzero LP share; unmined LP blocks stay free or excluded | Free across all destinations and stockpiles |
| `"one_dest"` | Free across horizon | Fixed to each block's LP sink split |
| `"waste_dest"` | Free across horizon | As `"one_dest"`, plus optional diversion to waste |
| `"stockpile_dest"` | Free across horizon | As `"one_dest"`, plus optional diversion to eligible stockpiles |

Use `"time_window"` when the LP satisfies a tight head-grade blend by splitting blocks, and use
`"waste_dest"` or `"stockpile_dest"` when the LP's timing is infeasible for integer blocks.
Inspect `milp_status` (`"optimal"`, `"node_limit"`, or `"infeasible"`). The MILP node cap uses a
deterministic work budget, never a wall clock.

## Model limits

- Each `DestinationRule` pays for one `metal_attribute`; extra attributes enter blending and
  metal capacity rows.
- Closing stockpile inventory at the end of the horizon carries zero salvage value.
- Stockpiled material pays the mining cost of the first reclaim destination.
- `restricted_milp` cannot be combined with a fixed `period` array.

## Try it

Compute exact DP and Lane cut-offs on a 3-stage reserve:

```python
import minescheduling as ms
import numpy as np

rng = np.random.default_rng(1059)
stage_grades = rng.lognormal(mean=-0.3, sigma=0.7, size=(3, 10))
stage_tonnes = np.full((3, 10), 100.0)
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
lane = ms.optimize_lane_cutoffs(stage_tonnes, stage_grades, config, num_reserve_steps=30)
print(lane)
print("DP cut-off, first 3 steps:", np.round(lane.cutoff_dp[:3], 3))
print("Lane cut-off, first 3 steps:", np.round(lane.cutoff_lane[:3], 3))
print(f"mine life {lane.mine_life_years_dp:.2f} years")
```

```text
LaneCutoffSchedule(30 steps, npv_dp=2257.33, npv_lane_fixed_point=2257.33, npv_breakeven=2231.72)
DP cut-off, first 3 steps: [1.524 1.524 1.524]
Lane cut-off, first 3 steps: [0.859 0.853 0.848]
mine life 5.59 years
```

Compare DP and quantile bin edges, then route a seeded section through a 3-bin stockpile under a
200 ppm mill arsenic cap:

```python
rng = np.random.default_rng(3)
grades = np.round(rng.lognormal(-0.5, 0.6, size=50), 3)
tonnes = rng.uniform(100.0, 400.0, size=50)
edges, proxy = ms.stockpile_bin_edges(grades, tonnes, 3)
_, quantile_proxy = ms.stockpile_bin_edges(grades, tonnes, 3, method="quantile")
print("DP edges", np.round(edges, 3), f"proxy {proxy:,.0f} vs quantile {quantile_proxy:,.0f}")

T = 4
model = ms.datasets.synthetic_section(10, 4, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])
arsenic = np.random.default_rng(7).uniform(40.0, 320.0, size=40)
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=40.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
stockpile = ms.StockpileSpec("low_grade", "cu", num_bins=3, reclaim_cost_per_t=0.6)
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[8000.0] * T),
]
blending = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)]
res = ms.schedule_openpit_stockpiles_blending(
    arcs,
    ms.Horizon([1.0] * T, discount_rate=0.10),
    destinations,
    [stockpile],
    capacities,
    blending,
    block_model=model,
    attributes={"arsenic_ppm": arsenic},
    seed=1040,
)
print(res)
print(f"V_bin {res.v_bin:,.0f} <= V_true {res.v_true_of_binned_plan:,.0f} <= V_bin + dV {res.v_bin + res.delta_v_bound:,.0f}")
table = res.table()
print(np.round(table["mill_arsenic_ppm_grade"], 1), "ppm arsenic at the mill")
print(np.round(table["low_grade_closing_tonnes"]), "t closing stockpile")
```

```text
DP edges [0.111 0.588 1.41  4.454] proxy 8,756 vs quantile 17,864
StockpileScheduleResult(40 blocks over 4 periods, v_bin=289536, v_true_of_binned_plan=289536, method='lp_toposort')
V_bin 289,536 <= V_true 289,536 <= V_bin + dV 294,598
[157.8 128.7 163.4 200. ] ppm arsenic at the mill
[  0.   0. 741.   0.] t closing stockpile
```

See [Example 03: Cut-off, stockpiles and blending](../examples/03-stockpiles-blending/README.md)
for a full 3D Cordillera porphyry run with Lane curves and stockpile figures.

# Stockpiles and blending

`schedule_openpit_stockpiles_blending` routes mined blocks to destinations and to grade-binned
stockpiles under head-grade limits, and bounds the error that binning adds.
`stockpile_bin_edges` picks the bin edges on its own. The cut-off policy has its own
[page](cutoff-policy.md).

## Stockpile bins

A `StockpileSpec` accepts blocks whose binning grade lies between `min_grade`
and `max_grade`. Without `min_grade` the floor is the grade at which reclaiming
pays, `(processing + reclaim cost) / (recovery * net_price)`. The bins split
the eligible grades. `edge_method="dp"` picks the edges with the least proxy
`sum_j h_j m_j` (grade range times tonnes) over every split of the sorted
distinct grades, and `"quantile"` cuts at equal tonnage. `stockpile_bin_edges`
exposes the same calculation.

## Routing, reclaim, and blending

`schedule_openpit_stockpiles_blending` splits each mined block across the
destinations and the stockpile bins that accept it. Each bin keeps a closing
inventory `s[t] = s[t-1] + inflow[t] - reclaim[t] >= 0`. A reclaimed tonne
enters the value and the grade rows at a bin edge: the lowest grade of the
bin's blocks where a higher grade helps (payable metal, lower head-grade and
metal limits), and the highest where it hurts (upper limits). Perfect mixing,
FIFO, or LIFO all keep a bin's true grade between those edges, so the binned
plan meets every hard limit at true grades and

$$V_\text{bin} \le V_\text{true}(P_0) \le V_\text{bin} + \Delta V(P_0).$$

`delta_v_bound` sums the discounted payable price (and soft penalties) times
the bin grade range times the tonnes reclaimed.

Without `period`, the in-house simplex solves the joint LP over cumulative
extraction fractions and routing. Its value is `lp_upper_bound`. TopoSort
rounds its fractions at each `alpha_points` threshold, delays successor cones
until `total_tonnes` limits hold, and keeps the rounding whose routing LP is
best (`method == "lp_toposort"`). If no rounding meets the mining limits, the
periods come from the block scheduler of `schedule_openpit_dbs`
(`method == "dbs_fallback"`). Pass `period` to route a schedule you already
have. With the edges swapped, the routing LP relaxes every mixed plan of the
final periods and gives `v_mix_upper_bound`.

`run_mixing_pass=True` holds the periods and runs a successive-LP pass. Each
LP linearizes the reclaimed attribute mass `(A / P) r` of perfect mixing around
the current plan inside a trust region. An exact forward simulation keeps a
step only when the true value rises and no hard limit breaks at true grades;
otherwise the radius halves. So

$$V_\text{bin} \le V_\text{true}(P_0) \le V_\text{mix} \le V_\text{mix}^\text{upper}.$$


## Limits

- Each destination pays for one metal attribute; other attributes only enter
  blending and metal rows.
- Inventory left at the end of the horizon has no value.
- Stockpiled tonnes pay the mining cost of the first reclaim destination.
- Performance: not measured.

## Try it

```python
import minescheduling as ms
import numpy as np

rng = np.random.default_rng(3)
grades = np.round(rng.lognormal(-0.5, 0.6, size=50), 3)
tonnes = rng.uniform(100.0, 400.0, size=50)
edges, proxy = ms.stockpile_bin_edges(grades, tonnes, 3)
_, quantile_proxy = ms.stockpile_bin_edges(grades, tonnes, 3, method="quantile")
print("DP edges", np.round(edges, 3), f"proxy {proxy:,.0f} vs quantile {quantile_proxy:,.0f}")
```

```text
DP edges [0.111 0.588 1.41  4.454] proxy 8,756 vs quantile 17,864
```

The DP edges cut the grade range where the tonnes sit, so the proxy error is about half that of
equal-tonnage bins.

Route a seeded section through a three-bin stockpile with an arsenic limit of 200 ppm at the
mill:

```python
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
StockpileScheduleResult(40 blocks over 4 periods, v_bin=289536, v_true_of_binned_plan=289536, method='lp_toposort')
V_bin 289,536 <= V_true 289,536 <= V_bin + dV 294,598
[157.8 128.7 163.4 200. ] ppm arsenic at the mill
[  0.   0. 741.   0.] t closing stockpile
```

The stockpile fills in the third period and empties in the fourth. The binned value `V_bin` and the
true value of the binned plan agree here, and both stay inside the bound `V_bin + dV`.

The full script, with every invariant asserted, is the [03-stockpiles-blending example](../examples/03-stockpiles-blending/README.md).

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
extraction fractions and routing with conservative bin edges to supply
extraction fractions for rounding and restricted MILPs. When stockpiles are
present, `lp_upper_bound` solves the mass-conserving bin relaxation (exact
per-bin attribute mass balance with `[bin_lower, bin_upper]` grade bounds,
identical without stockpiles), so it globally bounds `v_bin`,
`v_true_of_binned_plan`, and `v_mix`.
TopoSort rounds the conservative fractions at each `alpha_points` threshold,
delays successor cones until `total_tonnes` limits hold, and keeps the
rounding whose routing LP is best (`method == "lp_toposort"`). If no rounding
meets the mining limits, the periods come from the block scheduler of
`schedule_openpit_dbs` (`method == "dbs_fallback"`). Pass `period` to route a
schedule you already have. With the edges swapped, the routing LP relaxes
every mixed plan of the final periods and gives `v_mix_upper_bound`.

`toposort_variants` adds the periods of
[TopoSort variants](openpit-dbs.md#toposort-variants) to those roundings. A variant sees
each block at its best destination. The routing LP of its periods is the destination pass,
the Optimised-Destinations step of Rudge, Hill, Place and Poblete (Strategic Mine Planning
2026, pp. 487-489): it sends blocks to other destinations and to the stockpiles where that
pays or where a limit asks for it. Two settings do more here than in the block schedule:

- A variant with an `"extraction"` capacity fills the `total_tonnes` limits and leaves
  every other limit to the routing LP.
- With `rearrange=True`, a block that only a destination or metal limit keeps out of a
  period goes there anyway, and the LP finds it another sink. Such a block counts against
  the `total_tonnes` limits alone, so the periods are those of the same variant with the
  extraction form of its capacity: row 3 of the source's table gives the periods of row 6.

When a variant's periods win, `method == "toposort_variant"` and `toposort_variant` is the
variant's place in the list you passed. The candidates with variants hold the candidates
without them, so `v_bin` does not fall. You may pass `alpha_points=()` to drop the
thresholds and keep the variants. The variants do not see stockpile limits, lower limits or
blending bounds. The routing LP holds those, and periods it cannot route drop out. Each
variant costs one more routing LP; the time: not measured. Example
[12-toposort-variants](../examples/12-toposort-variants/README.md) compares the thresholds
with the 14 variants of the source.

`run_mixing_pass=True` holds the periods and runs a successive-LP pass. Each
LP linearizes the reclaimed attribute mass `(A / P) r` of perfect mixing around
the current plan inside a trust region. An exact forward simulation keeps a
step only when the true value rises and no hard limit breaks at true grades;
otherwise the radius halves. So

$$V_\text{bin} \le V_\text{true}(P_0) \le V_\text{mix} \le V_\text{mix}^\text{upper}.$$

## Restricted MILPs

A rounding sets the periods before the routing LP picks a destination. That order fails
under limits whose coefficients have both signs. Take a head-grade floor at a mill with a
minimum feed: the LP meets it with fractions of a rich block and of the blocks above it, and
the rounding can leave the first period without a block that makes the grade. No routing
exists for those periods, and the schedule ends with `InfeasibleSchedule` or with a poor
candidate.

`restricted_milp` adds the periods of one restricted MILP, after Rudge, Hill, Place and
Poblete (Strategic Mine Planning 2026, pp. 489-491). The model is the joint LP with the
extraction columns binary, so it picks periods and destinations together. The LP solution
cuts it down until the in-house branch and bound can take it:

| `restricted_milp` | Periods | Destinations |
| --- | --- | --- |
| `"time_window"` | From the first period with an LP share to the period that completes the share. A block the LP leaves in the ground has no window. | Free |
| `"one_dest"` | Free | The split of the block's LP shares across the sinks, summed over the periods. A block the LP leaves goes whole to its best destination. |
| `"waste_dest"` | Free | As `"one_dest"`, and any part of the block may go to a waste destination instead. |
| `"stockpile_dest"` | Free | As `"one_dest"`, and any part of the block may go to a stockpile that takes it instead. |

The routing LP of the MILP's periods joins the roundings as one more candidate and wins a
tie. When it wins, `method` is `"milp_time_window"`, `"milp_one_dest"`,
`"milp_waste_dest"` or `"milp_stockpile_dest"`. The candidates with a MILP hold the
candidates without it, so `v_bin` does not fall. `lp_upper_bound` is the joint LP as before.

`milp_status` tells how the search ended. `"optimal"` means the best schedule of the
restricted model, which can be worse than the best schedule of the full one. `"node_limit"`
means the search stopped at `milp_node_limit` nodes with the best schedule it had, or with
none. `"infeasible"` means the restricted model has no schedule; the full problem may still
have one, and the other candidates then stand alone. The default node limit comes from the
work budget of the exact MIP of `schedule_openpit_dbs`, never from a clock, so the same seed
gives the same plan on any machine.

Pick the model by what the LP got wrong. Time windowing keeps the destinations free and
suits a blend the LP reaches with split blocks. The 1-Dest models keep the periods free and
suit an LP whose timing an integer schedule cannot follow. A model that fixes destinations
can fail where time windowing finds a plan: example
[13-restricted-milp](../examples/13-restricted-milp/README.md) shows five clusters on which
the roundings and the three 1-Dest models find no schedule and time windowing finds the
best one.

## Limits

- Each destination pays for one metal attribute; other attributes only enter
  blending and metal rows.
- Inventory left at the end of the horizon has no value.
- Stockpiled tonnes pay the mining cost of the first reclaim destination.
- A restricted MILP holds one binary per block and period and runs on the units you pass. A
  bench or panel enters as one row of the arrays at its mean grade. The source's clusters
  hold bins with destinations of their own, which this model does not have.
- `restricted_milp` does not combine with `period`.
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

The stockpile fills in the second and third periods and empties in the fourth. The true value of the
binned plan lies between the binned value `V_bin` and the bound `V_bin + dV`.

The full script, with every invariant asserted, is the [03-stockpiles-blending example](../examples/03-stockpiles-blending/README.md).

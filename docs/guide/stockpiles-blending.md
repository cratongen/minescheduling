# Cut-off policy, stockpiles, and blending

## Lane's cut-off policy

`optimize_lane_cutoffs` takes the reserve as stages mined in order. Row `s` of
`increment_tonnes` and `increment_grades` is the grade-tonnage curve of stage
`s`. The function cuts the reserve into `num_reserve_steps` steps of equal rock
tonnes. If you mill every parcel of grade `v` or more in a step of `R` rock
tonnes, with `O` ore tonnes and `A` metal units, the step runs at

$$Q = \min\left(M,\ \frac{H R}{O},\ \frac{K R}{y A}\right)$$

rock tonnes per year, takes `tau = R / Q` years, and earns
`s y A - c O - m R - F tau` at its end, with `s = price - selling_cost`. The
backward dynamic program

$$V(k) = \max\left(0,\ \max_v \left(\text{cash}(k, v) + V(k + 1)\right)(1 + d)^{-\tau(k, v)}\right)$$

tries every distinct parcel grade of the step plus "mill nothing". That makes
it exact over all cut-off policies on the steps. A value of 0 closes the mine.

You also get Lane's limiting cut-offs under the DP value, `gm = c / (y s)`,
`gh = (c + T / H) / (y s)`, and `gk = c / (y (s - T / K))` with
`T = F + d V`, and the three balancing cut-offs. Lane's cut-off is the median
of the three balancing cut-offs, each clamped between its two limits. Lane's
fixed point starts from the breakeven policy (`gm` in every step) and
alternates cut-offs and policy values until the milled sets repeat. The result
reports `npv_breakeven`, `npv_lane_one_pass`, `npv_lane_fixed_point`, and
`npv_dp`; the DP value is never below the other three.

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

## Example

```python
--8<-- "examples/03-stockpiles-blending/stockpiles_blending.py"
```

## Limits

- Each destination pays for one metal attribute; other attributes only enter
  blending and metal rows.
- Inventory left at the end of the horizon has no value.
- Stockpiled tonnes pay the mining cost of the first reclaim destination.
- Performance: not measured.

# Cut-off policy

`optimize_lane_cutoffs` finds the cut-off grade of each step of an ordered reserve under
mining, milling and refining capacities. It solves an exact backward dynamic program and
reports Lane's limiting and balancing cut-offs next to it.

## The policy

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
`T = F + d V`, and the three balancing cut-offs `gmh`, `ghk`, and `gmk` (clamped
to `0.0` when even milling all rock cannot saturate the tighter stage, and `+inf`
when even the richest parcel overflows it). Following Hustrulid, Kuchta and Martin
(3rd ed., Vol. 1, Eq. 6.26a-c), Lane's pairwise cut-offs are
`G_mh = median(gm, gh, gmh)`, `G_mk = median(gm, gk, gmk)`, and
`G_hk = gk` if `ghk <= gk`, `gh` if `ghk >= gh`, and `ghk` otherwise (because
refinery-to-mill duration rises with cut-off grade rather than falling), and
Lane's optimum is `median(G_mh, G_hk, G_mk)`. Note that Lane's limiting formulas
use the discrete opportunity-cost term `T = F + d V`, whereas the exact backward
DP discounts step duration continuously by `(1 + d)^(-tau)`, which can leave a
small gap between Lane's fixed point and the DP at high discount rates. Lane's
fixed point starts from the breakeven policy (`gm` in every step) and
alternates cut-offs and policy values until the milled sets repeat. The result
reports `npv_breakeven`, `npv_lane_one_pass`, `npv_lane_fixed_point`, and
`npv_dp`; the DP value is never below the other three.

## Try it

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

The DP holds a higher cut-off than Lane's rule in the first steps, and its NPV is never below
Lane's fixed point or the breakeven policy. Here the two values agree to two decimals.

The full script, with every invariant asserted, is the
[03-stockpiles-blending example](../examples/03-stockpiles-blending/README.md).

## Performance

Not measured.

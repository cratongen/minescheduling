# 3. Cut-offs, stockpiles and blending

!!! learn "What you will learn"
    - Why an optimal cut-off grade starts above breakeven and declines as the deposit depletes.
    - How grade-binned stockpiles linearize grade mixing and bound the approximation error (`V_bin <= V_true <= V_bin + dV`).
    - How blending constraints and `restricted_milp` keep mill feed inside head-grade and contaminant limits.

## Lane's three-capacity cut-off theory

A naive breakeven cut-off sends every block whose marginal revenue covers processing cost to
the mill. Kenneth Lane showed that this leaves money on the table whenever the mine, the mill,
or the refinery hits capacity: processing a marginal tonne today delays higher-grade ore and
incurs an **opportunity cost** proportional to the remaining reserve's NPV.

`optimize_lane_cutoffs` solves the multi-stage cut-off problem by exact dynamic programming
over the depleting reserve (discounting each step continuously by $(1 + d)^{-\tau}$) and
compares it directly with Lane's fixed-point algorithm (using Hustrulid Eq. 6.26a-c pairwise
clamping and Lane's discrete $F + d V$ opportunity cost) and static breakeven.

## Grade-binned stockpiles and blending

When mining outpaces milling, sending marginal ore to a **grade-binned stockpile** lets the
plant take the highest-grade rock first and reclaim lower-grade ore later when pit feed drops
or a contaminant needs diluting.

In reality, a stockpile mixes incoming tonnes, making the reclaimed grade a bilinear ratio of
cumulative metal to cumulative tonnes. `schedule_openpit_stockpiles_blending` partitions each
stockpile into discrete grade bins (chosen via `stockpile_bin_edges` DP to minimize grade
dispersion), solves a linear program over the binned flows, and checks the exact sandwich
inequality:

<figure class="bt-figure">
--8<-- "svg/l03-cutoff-stockpile.svg"
<figcaption><b>Figure 1.</b> Mined material splits across direct mill feed, grade-binned stockpile storage, and waste. Reclaimed material rejoins direct feed at the mill gate, where capacity and blending limits apply.</figcaption>
</figure>

??? math "The binned stockpile value bound and blending constraint"
    For stockpile bin $b$ with grade interval $[g_b^{\min}, g_b^{\max}]$ and contaminant
    interval $[a_b^{\min}, a_b^{\max}]$, replacing each bin's reclaim grade by its conservative
    endpoint ($g_b^{\min}$ where higher grade helps, such as payable metal and grade floors;
    $a_b^{\max}$ where higher grade hurts, such as contaminant caps) yields a linear program
    with value $V_{\text{bin}}$ that stays feasible under perfect mixing. Re-evaluating the
    resulting flows at the true mixed stockpile grades gives $V_{\text{true}}$, and the grade
    width across bins certifies an exact upper bound $\Delta V$:

    $$V_{\text{bin}} \;\le\; V_{\text{true}} \;\le\; V_{\text{bin}} + \Delta V.$$

    Running `run_mixing_pass=True` then performs successive LP updates at the mixed grades to
    recover additional value $V_{\text{mix}}$, bounded by both the fixed-period upper-edge
    relaxation $V_{\text{mix}}^{\text{upper}}$ and the global mass-conserving
    `lp_upper_bound` ($V_{\text{bin}} \le V_{\text{true}} \le V_{\text{mix}} \le \text{lp\_upper\_bound}$).
    At the mill gate, a conservative contaminant cap $\bar{a}_t \le a_{\max}$ linearizes using
    the bin upper endpoint $a_b^{\max}$ as

    $$\sum_i a_i\, f_{i,\text{mill},t} + \sum_b a_b^{\max}\, r_{b,\text{mill},t}
    \;\le\; a_{\max}\!\left(\sum_i f_{i,\text{mill},t} + \sum_b r_{b,\text{mill},t}\right).$$

## Cut-offs, stockpiles, and an arsenic cap in practice

The figure below pairs the declining cut-off curve from `optimize_lane_cutoffs` (`NPV 4377.35`
vs `4166.88` at breakeven) with a 5-year pit schedule routed through a 4-bin low-grade
stockpile under a `200 ppm` arsenic cap at the mill (`V_bin = 630,246`, `V_mix = 640,322`):

```python
import minescheduling as ms
import numpy as np

T = 5
model = ms.datasets.synthetic_section(14, 5, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])
arsenic = np.random.default_rng(7).uniform(40.0, 320.0, size=70)
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88,
        net_price=40.0, processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
pile = ms.StockpileSpec("low_grade", "cu", num_bins=4, holding_cost_per_t=0.1, reclaim_cost_per_t=0.6)
res = ms.schedule_openpit_stockpiles_blending(
    arcs, ms.Horizon([1.0] * T, discount_rate=0.10), destinations, [pile],
    [
        ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[12000.0] * T),
    ],
    [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)],
    block_model=model, attributes={"arsenic_ppm": arsenic}, run_mixing_pass=True, seed=1040,
)
assert res.verify_balance() <= 1e-9
```

![Lane cut-off trajectory and stockpile-blended mill schedule under an arsenic cap](images/l03_cutoff_and_stockpile.png)

!!! key "Key idea"
    Use `stockpile_bin_edges` (DP) instead of equal-tonnage quantiles to shrink $\Delta V$,
    and always verify `V_bin <= V_true <= V_bin + dV` alongside `verify_balance()`.

!!! pitfall "Pitfall"
    Under a tight head-grade **floor** (minimum sulphur or copper at the mill), standard LP
    rounding can fail to find a feasible blend because the LP fractionally mixes a deep
    high-grade block with top blocks. Switch to `restricted_milp="time_window"` so branch and
    bound chooses extraction and destinations jointly ([Example 13](../examples/13-restricted-milp/README.md)).
    Also keep two modelling conventions in mind: closing stockpile inventory at the end of the
    horizon carries zero salvage value (which can distort late-period stockpiling if the horizon
    stops early), and stockpiled tonnes pay the mining cost of the stockpile's first reclaim
    destination when mined.

!!! check "Check before you move on"
    1. Why does an optimal cut-off grade usually start high and fall toward breakeven near closure?
    2. What does `delta_v_bound` measure on a `StockpileScheduleResult`?
    3. When is `restricted_milp="time_window"` needed instead of `"one_dest"`?

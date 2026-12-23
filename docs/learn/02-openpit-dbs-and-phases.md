# 2. Open-pit DBS and phases

!!! learn "What you will learn"
    - How Bienstock-Zuckerberg decomposition solves the LP relaxation of large block models.
    - How TopoSort rounding, local search, and pushback phase clustering turn LP fractions into mineable schedules.
    - When to use mining direction (`bin_sequence`), SMU reblocking (`reblock_smus`), and waste dump placement (`schedule_waste_dumps`).

## Bienstock-Zuckerberg and TopoSort rounding

Direct block scheduling (DBS) puts every block-period variable into one model. Solving the
resulting LP directly with simplex is slow when a deposit has tens of thousands of blocks and
hundreds of thousands of slope arcs.

**Bienstock-Zuckerberg (BZ)** exploits the structure of the precedence DAG:

1. Maintain a partition of `(block, period)` variables into merged groups of equal value.
2. Solve a small **master LP** over the groups to obtain resource dual prices.
3. Price all blocks in a time-expanded **maximum-weight closure** (solved by pseudoflow) to get
   a valid upper bound and split any group that violates optimality.
4. Stop once the master lower bound and pricing upper bound meet within `bz_rel_tol`.

From the fractional LP solution, **TopoSort** and list schedules assign whole blocks to periods
without breaking slope arcs, followed by cone-based local search and either exact branch and
bound (below `exact_threshold_block_periods`) or sliding two-period window MIPs. When a default
threshold pass leaves a wide gap, passing `toposort_variants=range(1, 15)` tests all 14
literature variants and keeps the best feasible plan.

<figure class="bt-figure">
--8<-- "svg/l02-bz-phases.svg"
<figcaption><b>Figure 1.</b> The open-pit pipeline: Bienstock-Zuckerberg computes the LP relaxation and expected extraction times <code>t_bar</code>, TopoSort and local search round to an integer schedule, and phase clustering converts <code>t_bar</code> into practical nested pushbacks.</figcaption>
</figure>

??? math "Expected extraction time and phase clustering"
    From the fractional LP solution $y_{it} \in [0, 1]$, each block's expected extraction time is

    $$\bar{t}_i = 1 + \sum_{t=0}^{T-1} (1 - y_{it}) = \sum_{t=0}^{T-1} (t + 1)(y_{it} - y_{i,t-1}) + (T + 1)(1 - y_{i,T-1}).$$

    Because $y_{it} \le y_{jt}$ along every precedence arc $(i, j)$, we automatically have
    $\bar{t}_i \ge \bar{t}_j$: expected extraction time never decreases down a slope arc.
    Clustering blocks on $\bar{t}_i$ and enforcing `min_mining_width_m` and `min_pushback_width_m`
    (optionally via `exact_width_mip=True`) produces nested, precedence-closed pushback phases.

## From direct block schedule to pushbacks

On the seeded 14 by 5 copper section, `schedule_openpit_dbs` finds a schedule with NPV
`765,825` against an LP upper bound of `805,036` (`4.9%` gap), and `generate_schedule_phases`
cuts `expected_extraction_time` into 3 precedence-closed pushback phases respecting a 20 m
minimum mining and pushback width:

```python
import minescheduling as ms

T = 5
model = ms.datasets.synthetic_section(14, 5, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88,
        net_price=40.0, processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
caps = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[18000.0] * T),
]
res = ms.schedule_openpit_dbs(
    arcs, ms.Horizon([1.0] * T, discount_rate=0.10), destinations, caps,
    block_model=model, exact_threshold_block_periods=0, seed=1040,
)
design = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0,
)
assert res.verify_balance() <= 1e-9
```

![Expected extraction time t_bar from the BZ LP and designed pushback phases](images/l02_dbs_and_phases.png)

## Practical open-pit extensions

Once you understand DBS and phases, four companion tools cover the remaining open-pit realities:

- **Bench mining direction (`bin_sequence`):** `schedule_phase_benches` can split oversized
  panels into ordered parallel strips or radial rings so benches advance practically across two
  consecutive periods ([Example 11](../examples/11-mining-direction/README.md)).
- **SMU-preserving reblocking (`reblock_smus`):** when geology is modelled at 2 m SMUs,
  reblocking into 10 m scheduling units routes each SMU individually before summing, keeping
  selectivity without blowing up solver size ([Example 10](../examples/10-reblocked-units/README.md)).
- **LP tightening (`capacity_probing`, `diamond_cuts`):** tightens the phase-bench relaxation
  by ruling out periods that upstream cones cannot reach under capacity limits
  ([Example 13](../examples/13-restricted-milp/README.md)).
- **Waste dump placement (`schedule_waste_dumps`):** sequences stripped rock and growth medium
  into multi-lift landforms under undiscounted haulage-work or truck-balance objectives;
  callers pre-multiply bank-to-loose swell factors into `volume`
  ([Example 09](../examples/09-waste-dumps/README.md)).

!!! key "Key idea"
    Direct block scheduling gives the economic benchmark and `t_bar` ordering; phase design,
    mining direction, and dump placement translate that benchmark into a mineable geometry while
    quantifying the exact NPV cost of every geometric constraint.

!!! pitfall "Pitfall"
    Reblocking by averaging SMU grades before destination routing dilutes ore with internal
    waste and understates pit value. Always route SMUs first via `reblock_smus`.

!!! check "Check before you move on"
    1. Why is $\bar{t}_i \ge \bar{t}_j$ guaranteed on every precedence arc?
    2. When should you enable `toposort_variants=range(1, 15)`?
    3. What is the difference between `width_loss_tonnes` in phase design and unmined flanks in DBS?

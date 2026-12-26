# Open-pit DBS and phases

`schedule_openpit_dbs` assigns each block of an open pit to an extraction period and sends each
mined block to its highest-value destination. `generate_schedule_phases` groups those periods
into nested pushback phases, and `schedule_phase_benches` schedules the resulting bench panels.
This guide covers the open-pit model, solver pipeline, LP tightening, mining direction, waste
dump placement, and SMU reblocking.

## Problem formulation

Each block `i` has an undiscounted value `v_i` at its best destination and consumes `q_ri` units
of capacity row `r`. Let binary variable `y_it` equal 1 when block `i` is mined by the end of
period `t`. The scheduler maximizes discounted NPV:

$$\sum_i \sum_t c_{it} y_{it}, \qquad c_{it} = (\delta_t - \delta_{t+1}) v_i \text{ for } t < T-1, \quad c_{i,T-1} = \delta_{T-1} v_i$$

subject to slope precedence `y_it <= y_jt` on every arc `(i, j)`, monotonicity
`y_i,t-1 <= y_it`, and capacity bounds `sum_i q_ri (y_it - y_i,t-1)` inside the limits of row
`r` in period `t`.

## Solver pipeline

`schedule_openpit_dbs` runs six deterministic stages:

1. **Cycle check.** Tarjan's algorithm rejects cyclic precedence arcs before any solver runs.
2. **LP relaxation.** Bienstock-Zuckerberg decomposition alternates a master LP over merged
   equal-`y` cells with a maximum-weight closure pricing pass solved by pseudoflow. The loop
   stops when primal and dual bounds meet within `bz_rel_tol`, giving `lp_upper_bound`. Hard
   lower limits enter with a big-M shortfall penalty so the LP stays feasible.
3. **Rounding portfolio.** The solver evaluates TopoSort at every threshold in `alpha_points`,
   list schedules ordered by expected extraction time and cone value per unit capacity, and any
   optional `toposort_variants`. It keeps the highest-NPV feasible rounding.
4. **Local search.** Cone moves and seeded period re-packs improve NPV. When a schedule still
   breaks a limit, seeded restarts seek feasibility first.
5. **Exact MIP or window MIPs.** When `N * T <= exact_threshold_block_periods`, branch and bound
   solves the full binary problem (`method == "exact"` or `"exact_node_limit"`). Above that
   threshold, sliding two-period window MIPs refine the schedule (`method == "heuristic"`). Both
   use a deterministic work budget proportional to `N * T`, never a wall clock, so identical
   inputs and `seed` produce identical schedules across machines and thread counts.
6. **Final verification.** The solver verifies precedence, raises `InfeasibleSchedule` on any
   violated hard row, and checks mass and metal balance across periods and destinations.

Pass `sinking_rate_benches_per_period=k` to keep bench `b` (0 at the top) out of periods before
`b // k`. Before allocating memory, the solver checks its estimate against `max_memory_bytes`
(default 70% of available RAM) and raises `InvalidInput` if the estimate exceeds the cap.

## TopoSort variants

Pass `toposort_variants` to add list-scheduling variants from Rudge, Hill, Place, and Poblete
(Strategic Mine Planning 2026, pp. 485-488) to step 3. Each entry is either an integer from 1 to
14 (a row of Table 3 in that paper) or a mapping with four keys:

- `weighting`: period weight from LP fractions (`"regular"`, `"first"`, `"max"`, `"middle"`, or
  `"zero"`).
- `capacity`: period room rule (`"regular"`, `"lp_guided"`, `"extraction"`, or
  `"lp_guided_extraction"`), with optional `guide=True`.
- `ore_first`: tie-break equal-weight blocks by peeling low-value blocks from the bottom so
  waste delays as late as precedence allows.
- `allow_waste`: close a period once a non-extraction limit refuses a block.

Because `schedule_openpit_dbs` fixes each block to its best destination before the LP, the
`rearrange` flag has no effect here. Use
[`schedule_openpit_stockpiles_blending`](stockpiles-blending.md#toposort-variants-and-destination-pass)
when you want a destination re-optimization pass after variant rounding. Passing
`toposort_variants=range(1, 15)` runs all 14 rows and keeps the best rounding candidate.

## Capacity probing and Diamond cuts

Set `capacity_probing=True` and `diamond_cuts=True` on `schedule_openpit_dbs` or
`schedule_phase_benches` to tighten the LP relaxation without removing any feasible integer
schedule:

- **Capacity probing.** When cumulative upper limits from period 0 through `t` cannot fit the
  precedence cone of block `b`, probing closes period `t` to `b`. Under a sinking rate, the
  check also tests sub-cones on benches opening at period `tau` against periods `tau` to `t`.
- **Diamond cuts.** For a block `b` that requires an overlying block `a`, the diamond contains
  `a`, `b`, and every block between them. When periods `s` to `t` cannot fit the diamond,
  mining `b` by `t` requires mining `a` before `s`: $y_{b,t} \le y_{a,s-1}$. Each cut adds one
  arc to the time-expanded graph, keeping pricing a maximum-closure problem.

Cut generation scales with blocks times squared cone size, so probing and Diamond cuts suit
phase-bench panels best. [Case study 1](../case-studies/01-openpit-life-of-mine-plan.md) shows
probing and Diamond cuts reducing a phase-bench LP gap from 13.91% to 0.35%.

## Pushback phases and bench panels

`generate_schedule_phases` reads the LP expected extraction time `t_bar_i = 1 + sum_t (1 - y_it)`,
which never decreases down a precedence arc. It quantizes `t_bar` to 0.01 periods, drops unmined
blocks above `T + 0.5`, and partitions sorted values with an exact `O(K n log n)` dynamic
program that minimizes tonnage-weighted within-phase variance inside `phase_tonnes_bounds`.

Each phase then passes a bench-by-bench width filter: a disc of diameter `min_pushback_width_m`
must fit inside each new cutback ring, and a disc of diameter `min_mining_width_m` must fit
inside the cumulative pit. Blocks removed by the width rule defer to the next phase, and blocks
pushed past the last phase report as `width_loss_tonnes` and `width_loss_value`. Set
`exact_width_mip=True` to solve an exact per-bench width MIP in place of morphological opening,
and `split_components=True` to split disconnected phase increments into separate sub-phases.

You can pass a list of equally probable DBS results or a `StochasticScheduleResult` (with
`tonnes` and a grid) to cluster mean `t_bar` across realizations. The result reports
`v_sd_undesigned` (phase-bench NPV before the width filter) and `v_sd_undesigned_k_pm1` for one
phase fewer and one phase more.

`schedule_phase_benches` aggregates each `(phase, bench)` panel into one scheduling unit. Panel
`(k, b)` inherits all block arcs and waits for bench `b + bench_lag` of phase `k - 1`. Use
`benchmark_designed_phases` to compare engineered schedule-driven phases against nested pit
shells (with optional partial block wall fractions in `[0, 1]`).

## Mining direction inside bench panels

By default, `schedule_phase_benches` mines an entire bench panel in one period. A panel larger
than a single period's mining limit stays unmined. Pass `bin_sequence` (one integer bin index
per block within its panel) to split panels into ordered bins that follow a mining direction:

- **Parallel advance:** project block centroids onto the advance axis and floor by strip width.
- **Radial advance:** floor Euclidean distance from the pit centre by ring width.

Inside a panel, each bin waits for the prior bin, and a started panel must finish in the same
period or the next period (`y_first,t <= y_last,t+1`). Bienstock-Zuckerberg solves the LP over a
two-node-per-panel pricing graph (*started* and *finished*) with the exact same `lp_upper_bound`
as the full bin graph. Lower capacity limits are unsupported with `bin_sequence`, and every
intra-panel arc must agree with bin order.

## Waste dump placement

Once the pit schedule fixes annual waste volumes, `schedule_waste_dumps` assigns each source
volume to multi-lift dump blocks and growth-medium stockpiles (landform progression MIP of Li,
Topal, and Ramazan, AASMP ch. 39). You supply:

- `volume`: loose volume per source and period (pre-multiply bank tonnes by swell factor divided
  by density).
- `capacity`: capacity of each dump or stockpile block.
- `distance`: haulage distance or truck hours per unit volume per `(source, block, period)`. Set
  entries to `NaN` to close restricted or unpermitted pairs in specific periods.
- `lifts`: `(lower, upper)` pairs requiring `lower` to be full at the end of the prior period
  before `upper` opens.
- `full_by`: construction deadlines (such as a tailings dam buttress).
- `stockpile` and `rehandle_distance`: growth-medium piles that end the horizon empty after
  rehandling to reclamation caps.

Select one of four objectives via `objective`:

- `"work"`: minimize total haulage work $\sum_t W_t$.
- `"balance"`: minimize period-to-period haulage swings $\sum_t |W_t - W_{t-1}|$.
- `"weighted"`: minimize $\sum_t W_t + \lambda \sum_t |W_t - W_{t-1}|$ with `balance_weight`.
- `"productivity"`: maximize $\sum x / D$.

Call `result.verify()` to check source volume balance, dump capacities, lift precedence,
deadlines, and stockpile closure. See [Case study 1](../case-studies/01-openpit-life-of-mine-plan.md)
for a complete multi-lift landform comparison.

## Reblocked units over SMU detail

Direct block scheduling on 2 m SMUs produces millions of blocks, whereas averaging SMUs into
10 m parent blocks destroys selectivity. `reblock_smus` keeps both: it routes every SMU inside
the pit shell (`in_pit`) to its best destination (or uses your custom `(N, D)` `values` array),
then sums per-destination tonnes, metal mass, and value into coarser `factor`-sized lattice
units.

Pass the returned `ReblockedUnits` and unit-lattice slope arcs (built from `units.unit_model()`)
to `schedule_reblocked_units`. The solver moves each unit whole in one period while each
capacity row counts only the SMUs routed to that destination. The returned
`OpenPitScheduleResult` maps directly back to one row per SMU, and `units.verify_balance()`
checks every unit sum against its constituent SMUs to `1e-9` relative tolerance.

## Try it

Schedule a 10 by 4 synthetic section over three years and cut it into width-enforced pushback
phases:

```python
import minescheduling as ms

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=40.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)]
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
res = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=7)
print(res)
print(res.period.reshape(4, 10)[::-1])
print(f"gap {100 * res.gap_rel:.2f}%, balance error {res.verify_balance():.0e}")
```

```text
OpenPitScheduleResult(31/40 blocks mined over 3 periods, npv=164886, lp_upper_bound=166708, method='exact')
[[ 2  2  0  0  0  0  0  0  1  1]
 [-1  2  2  0  0  0  0  1  1  1]
 [-1 -1  2  2  1  0  1  1  1 -1]
 [-1 -1 -1  2  2  2  1  1 -1 -1]]
gap 1.09%, balance error 2e-16
```

Group the schedule into pushback phases with 20 m minimum mining and pushback widths:

```python
design = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0
)
print(design)
print(design.phase_id.reshape(4, 10)[::-1])
```

```text
PhaseDesignResult(3 phases, width loss 0 t)
[[ 2  2  0  0  0  0  0  0  1  1]
 [-1  2  2  0  0  0  0  1  1  1]
 [-1 -1  2  2  0  0  1  1  1 -1]
 [-1 -1 -1  2  2  1  1  1 -1 -1]]
```

See [Example 01: Open-pit DBS and phases](../examples/01-openpit-dbs/README.md) for a 3D
Cordillera porphyry run with phase-bench scheduling and nested-shell benchmarking.

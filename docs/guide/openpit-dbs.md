# Open-pit direct block scheduling and phases

`schedule_openpit_dbs` picks the period in which each block of an open pit is mined, and sends
each mined block to its best destination. `generate_schedule_phases` turns the schedule into
nested pushback phases, and `schedule_phase_benches` schedules the benches of a phase design.

## The problem

Each block `i` has a value `v_i` at its best destination and uses `q_ri`
of each capacity row `r`. The variable `y_it` is 1 when block `i` is mined
by the end of period `t`. The scheduler maximizes

$$\sum_i \sum_t c_{it} y_{it}, \qquad c_{it} = (\delta_t - \delta_{t+1}) v_i \text{ for } t < T-1, \quad c_{i,T-1} = \delta_{T-1} v_i$$

with `y_it <= y_jt` on every arc `(i, j)`, `y_i,t-1 <= y_it`, and
`sum_i q_ri (y_it - y_i,t-1)` inside the limits of row `r` in period `t`.

## How it is solved

1. Mineplanning's Tarjan check rejects cyclic arcs before any solver runs.
2. Bienstock-Zuckerberg decomposition solves the LP relaxation. A master LP
   over cells of equal `y` gives a lower bound and duals. The duals price a
   maximum-weight closure on the time-expanded graph, which pseudoflow solves
   and which gives an upper bound. The closure splits the cells, and the loop
   stops when the bounds meet within `bz_rel_tol`. You get the upper bound as
   `lp_upper_bound`. A hard lower limit enters with a big-M shortfall penalty,
   so the LP stays feasible.
3. Rounding keeps the best of two families. TopoSort mines block `i` in the
   first period where its LP fraction reaches a threshold, tries every value
   of `alpha_points`, and pushes successor cones later until the upper limits
   hold. List schedules take the blocks the LP mines in one order and dig
   each in the first period with room: by expected extraction time, and by
   the cones that pay most per unit of capacity. They matter because the LP
   often mines one large group of blocks in equal shares, and its fractions
   then say nothing about the order inside the group. `toposort_variants`
   adds a third family, [described below](#toposort-variants).
4. A local search moves blocks with the cones they need and digs short runs
   of periods again in seeded orders. It keeps what raises the NPV. When the
   schedule still misses a limit, seeded restarts look for one that meets
   them all before the search goes on.
5. When `N * T <= exact_threshold_block_periods`, branch and bound solves the
   full binary problem from that schedule (`method == "exact"`). Otherwise
   sliding two-period window MIPs improve it (`method == "heuristic"`). Both
   spend a work budget proportional to `N * T`, never a clock, so the same
   seed gives the same schedule on any machine. When the budget cannot pay for
   a useful search, the scheduler skips that MIP.
6. A final check confirms precedence, raises `InfeasibleSchedule` for the
   worst violated row, and verifies mass and metal balance across periods and
   destinations.

`sinking_rate_benches_per_period=k` keeps the bench `b` (0 at the top) out
of periods before `b // k`. The scheduler estimates its memory before it
allocates and raises `InvalidInput` when the need exceeds
`max_memory_bytes`, which defaults to 70% of the available RAM.

## TopoSort variants

`toposort_variants` adds list schedules to the rounding of step 3. They follow Rudge, Hill,
Place and Poblete (Strategic Mine Planning 2026, pp. 485-488), who run 14 variants of
TopoSort and keep the best. The list is empty by default, and the rounding is then the one
of step 3.

A variant takes the blocks the LP mines. A block waits until its predecessors have a period.
The waiting block of least *weight* goes next, into the first period with room, counted from
the period of its weight. Four settings make a variant:

- **`weighting`** is the period the LP expects the block in. `"regular"` is the mean period
  of its LP shares, with the unmined share counted at the horizon (`t_bar - 1`). `"first"`
  is the first period with a share and `"max"` the period with the largest share.
  `"middle"` lies half way from the first period to the one that completes the LP share.
  `"zero"` orders the blocks as `"regular"` does and lets each start in period 0.
- **`capacity`** is the room of a period. `"regular"` is the upper limits. `"lp_guided"` is
  what the LP uses of each limit in that period. `"extraction"` counts the `total_tonnes`
  limits and no others, and `"lp_guided_extraction"` counts what the LP uses of those. With
  `guide=True` the LP usage closes a limit to further blocks, and the block that crosses it
  has to fit under the upper limit.
- **`ore_first`** orders the blocks of equal weight. Without it the block of higher value
  goes first. With it the scheduler peels the pit from the bottom: it takes off, again and
  again, the block of least value that no remaining block needs, and mines in the reverse
  order. Waste then goes as late as precedence lets it.
- **`allow_waste`** closes a period once a limit other than `total_tonnes` has refused a
  block. Waste that would open ore for a full mill waits for the next period.

An entry of `toposort_variants` is a mapping with those keys, or an integer from 1 to 14: a
row of Table 3 of the source (p. 488), which `TABLE3` in `crates/core/src/toposort.rs`
holds. `range(1, 15)` runs the 14.

`schedule_openpit_dbs` fixes the destination of each block before the LP, and
`lp_upper_bound` bounds the schedules with those destinations. A block sent elsewhere could
earn more than that bound allows, so the variants keep the destinations:

- The fifth setting of the source, `rearrange`, sends a block to another destination when a
  limit keeps it out of a period. It does nothing here, so row 3 repeats row 2.
- After a variant that counts the `total_tonnes` limits alone (rows 6, 7, 13 and 14), the
  blocks over another limit move to later periods with the blocks that need them.

[`schedule_openpit_stockpiles_blending`](stockpiles-blending.md) runs both with a destination
pass.

Three more rules hold for every variant. Its schedule leaves out the blocks that earn
nothing and that no mined block needs, unless a capacity has a lower limit. It does not see
lower limits, and a schedule that breaks one loses to any schedule that holds them. It only
adds a candidate: the rounding keeps the best of thresholds, list schedules and variants, so
its NPV with variants is at least its NPV without them. The local search and the MIPs then
start from another schedule, and the final NPV can move either way. The time the variants
add: not measured. Example
[12-toposort-variants](../examples/12-toposort-variants/README.md) runs the 14 rows one by
one and together.

## Capacity probing and Diamond cuts

`capacity_probing` and `diamond_cuts` tighten the LP relaxation of step 2. Both add
conditions that every schedule within the upper limits meets, so `lp_upper_bound` falls or
stays and is still a bound. Both are off by default, and `schedule_openpit_dbs` and
`schedule_phase_benches` take them.

**Probing.** A block mined by period `t` has its cone mined by `t`: the block and every
block it needs. When the upper limits of periods 0 to `t` cannot take the cone, the block
cannot go in `t`, and probing closes that period to it. With a sinking rate the test is
sharper: the part of the cone on benches that open in period `tau` or later has to fit in
the periods from `tau` to `t`.

**Diamond cuts.** Take a block `b` and a block `a` that it needs. The diamond of the pair
holds `a`, `b`, and the blocks between them: those that need `a` and that `b` needs. If `a`
goes in period `s` or later and `b` by period `t`, the diamond goes in the periods from `s`
to `t`. When their limits cannot take it, `b` mined by `t` needs `a` mined before `s`:

$$y_{b,t} \le y_{a,s-1}.$$

The LP relaxation breaks that condition when it mines `a` late and a share of `b` soon
after. Each cut is one more arc of the time-expanded graph, so the pricing of step 2 stays
a maximum closure. A diamond that fits in no run of periods ending at `t` closes `t` to `b`.

Rudge, Hill, Place and Poblete (Strategic Mine Planning 2026, p. 491) add capacity probing
and Diamond cuts to bench-based models, for the extraction capacity and the sinking rate.
They do not state the form of either, so the two forms above are this library's reading.

The rows that count are the capacities with an upper limit. Lower limits play no part. The
rounding, the local search and the MIPs then start from another LP solution, and the
schedule can change either way; a run that ends `"exact"` proves the same optimum with or
without the options. The work of the cuts grows with the blocks times the square of the
cone size, and a table of blocks by blocks bits goes against `max_memory_bytes`. They suit
panels more than a block model. `bin_sequence` does not take either option. Time: not
measured. Example [13-restricted-milp](../examples/13-restricted-milp/README.md) takes the
bound of 60 panels from 13.9% above the optimum to 2.7%.

## Phases from the schedule

`generate_schedule_phases` reads the expected extraction time
`t_bar_i = 1 + sum_t (1 - y_it)` of the LP schedule. It never decreases down a
precedence arc. The function quantizes it to 0.01 periods, drops blocks above
`T + 0.5`, and splits the sorted values into contiguous groups by an exact
`O(K n log n)` Monge divide-and-conquer dynamic program that minimizes the
tonnage-weighted within-group variance, each group between `phase_tonnes_bounds`
times the mean phase tonnage. Without `num_phases` it takes the most phases, up
to `T`, that the bounds allow.

Each phase then goes through a width rule bench by bench. A disc of diameter
`min_pushback_width_m` must fit in the new ring, and a disc of diameter
`min_mining_width_m` must fit in the pit so far. The phase shrinks to its
largest precedence-closed subset, and the blocks it loses move to the next
phase. Blocks that fall out of the last phase count as `width_loss_tonnes`,
and their undiscounted best-destination value as `width_loss_value`. A phase
the width rule empties gets dropped: `empty_phases` lists it, the later phases
move up one id, and `parent_phase` maps each phase back to its clustered phase.
The phases come out nested and closed.

With `exact_width_mip=True` a branch-and-bound MIP on each bench replaces the
two openings. It chooses which blocks of the ring stay so that the kept ring is
a union of pushback-width discs and the pit is covered by mining-width discs.
Keeping block `b` in phase `k` costs `m_b |t_b - mu_k|` and deferring it
costs `m_b |t_b - mu_(k+1)|`, with `mu_k` the tonnage-weighted mean
quantized `t_bar` of clustered phase `k` and `T + 1` past the last phase.
The MIP can defer a block the opening would keep, when the block sits nearer
the next phase mean, and it ignores `phase_tonnes_bounds`, so it can empty a
phase the opening keeps. Closure, nesting, deferral without expansion, and both
widths hold in either mode. `width_mip_optimal` says whether every bench MIP
closed its gap within the node limit.

You can also pass a list of DBS schedules, one per equally probable
realization of the same blocks. The function then clusters the mean `t_bar`,
which keeps the arc inequality, and reports `v_lp`, `v_dbs`, the width-loss
value, and the undesigned phase-bench NPVs as means over the runs. A
`StochasticScheduleResult` works too: its first-stage LP fractions give
`t_bar`. It holds no tonnes or centroids, so you pass `tonnes` and a grid,
and its phase-bench NPVs come back NaN.

The result also lists the connected components of each phase increment, taking
arcs as undirected edges, in `component_tonnes`. With
`split_components=True` each component becomes its own sub-phase, ordered by
tonnage-weighted mean `t_bar`, and `parent_phase` maps each sub-phase back
to its clustered phase. No arc joins two components of one increment, so every
cumulative sub-phase stays precedence-closed.

`v_sd_undesigned` is the NPV that `schedule_phase_benches` gives for the
clustered phases before the width rule, under the horizon, destinations,
capacities, sinking rate, memory budget, and seed of the DBS schedule, with the
`bench_lag` of `generate_schedule_phases` (default 2).
`v_sd_undesigned_k_pm1` gives the same NPV for one phase fewer and one phase
more. Each of these is a feasible block schedule, so it never exceeds `v_lp`.
A value is NaN when its phase count is out of range, when the tonnage bounds
admit no split, or when the panel problem has no feasible schedule.

`schedule_phase_benches` schedules each (phase, bench) panel as one unit.
A panel needs the panels its blocks' arcs reach, and panel `(k, b)` also
needs bench `b + bench_lag` of phase `k - 1` (or its deepest bench above
that). A panel goes into one period, so a capacity smaller than the largest
panel leaves that panel unmined.

## Mining direction inside a panel

`schedule_phase_benches` mines a panel in one period, so a panel larger than the capacity of
a period stays in the ground. Pass `bin_sequence` and each panel becomes a cluster of bins
that the schedule mines one after another. This is the Sequenced Bins model of Rudge, Hill,
Place and Poblete (Strategic Mine Planning 2026, pp. 482-485).

You give one integer per block: the place of its bin in the mining order of its panel. The
blocks of a panel with the same integer form one bin, and the bins go in ascending order.

- **Parallel advance.** Project the centroids on the advance direction and floor the
  distance over the strip width.
- **Radial advance.** Floor the distance from the centre over the ring width.

Four rules tie the bins:

- Inside a panel, a bin needs the bin before it.
- A panel starts in the period that finishes every panel it needs, or later.
- A panel started by period `t` is finished by `t + 1`. It takes one period, or its first
  bins in one period and the rest in the next.
- Nothing follows the last period, so a panel started there may stop after any bin.

With `y_bt` the cumulative variable of bin `b`, a panel `c` that needs `c'` has
`y_first(c),t <= y_last(c'),t`, and the two-period rule reads `y_first,t <= y_last,t+1`.
Each block keeps the destination of best value, as in the block schedule.

Bienstock-Zuckerberg decomposition solves this LP too, with a smaller pricing problem. In a
closure of the time-expanded graph a panel is not started, started, or finished in each
period. A started panel was not started the period before and is finished the period after,
so the bins between its first and its last are free in that period, and the closure takes
the prefix of them with the most weight. The scheduler finds that split for every panel and
period from the duals, then prices on a graph with two nodes per panel and period, *started*
and *finished*, in place of one node per bin and period. Both graphs have the same maximum
closure, so `lp_upper_bound` and the LP fractions are those of the LP over the bins. The
time this saves: not measured.

The integer schedule comes from list schedules. They take the panels in the orders the LP
gives: by expected extraction time of the first bin, and by the first period in which its LP
fraction reaches each threshold from 0.1 to 0.9. A panel goes in the first period with
room, whole, or with as many bins as fit and the rest in the next period. When
`bins * T <= exact_threshold_block_periods`, branch and bound solves the binary problem from
the best list schedule. Above the threshold you get the list schedule
(`method == "heuristic"`); the local search and the window MIPs of the block schedule do not
run on sequenced panels.

Three limits apply. A capacity with a lower limit raises `InvalidInput`. A panel that needs
more than two periods of some capacity stays unmined with every panel that needs it, so size
the phases or the limits for two periods a panel. An arc between two blocks of one panel
must agree with the sequence. Example
[11-mining-direction](../examples/11-mining-direction/README.md) runs a parallel and a radial
advance on two nested phases.

## Designed phases against nested shells

A pit design changes the phases: it adds and removes blocks, and a block on the
design wall counts in part. `benchmark_designed_phases` takes the designed
schedule-driven phases and the nested-shell phases (from `mineplanning`), each
with optional block fractions in [0, 1]. On each path it keeps the blocks in a
phase with a positive fraction, scales their tonnes by the fraction, and keeps
the arcs between kept blocks. It runs the block schedule on that designed set
for its LP bound and schedules the phases with `schedule_phase_benches`, both
under the DBS schedule's horizon, destinations, capacities, sinking rate,
memory budget, and seed. The panel schedule meets every row of that LP, so
`v_sd <= v_lp_design` and `v_ns <= v_lp_design_ns`. The design effect
`v_lp_design - v_lp` takes either sign, because a design can drop a
predecessor outside its wall.

## Waste dump placement

The pit schedule fixes what leaves the pit in each period. `schedule_waste_dumps` decides
where that material goes: the dump block that takes each source's volume in each period, the
order in which the lifts fill, and the haulage work it costs. It solves the landform
progression MIP of Li, Topal and Ramazan (AASMP ch. 39).

You give the volume of each source (a material and location aggregate) per period, the
capacity of each dump block, and a distance or truck hours per unit volume for every source,
block and period. A NaN distance closes a pair in that period, which covers restriction zones
and pit exits that open later. A lift arc `(lower, upper)` keeps the upper lift closed until
the lower lift is full at the end of the period before; the MIP carries one binary per upper
lift and period for that rule. `full_by` sets construction deadlines such as a tailings wall.
Stockpile blocks hold growth medium for rehandling to dump blocks and end the horizon empty.

The haulage work of period $t$ is $W_t = \sum D\,x$ over its flows (undiscounted across
periods; callers who want loose cubic metres pre-multiply the bank-to-loose swell factor into
`volume`, and callers who want discounted haulage can scale period distances by the discount
factor). The `objective` keyword picks one of four goals:

- `"work"` minimizes $\sum_t W_t$.
- `"balance"` minimizes $\sum_t \lvert W_t - W_{t-1} \rvert$, the change of truck demand
  between periods.
- `"weighted"` minimizes $\sum_t W_t + \lambda \sum_t \lvert W_t - W_{t-1} \rvert$ with
  $\lambda$ = `balance_weight`.
- `"productivity"` maximizes $\sum x / D$, the OP model of the source. Its optimum can carry
  more haulage work than the `"work"` optimum, because a ratio of volume to distance ranks
  pairs differently from their product.

`DumpScheduleResult.verify` rechecks the volume balance per source and period, the
capacities, the lift order, the deadlines, and the stockpile inventories. On the toy of
mining-kb `scheduling-extensions/py/test_landform_dump_mip.py` the three objectives of the
source reach the optima of that check. The solve time at the size of the source case (about
643,000 continuous variables and 1,719 binaries): not measured. Example
[09-waste-dumps](../examples/09-waste-dumps/README.md) places the waste of two pits in a
tailings wall, two dumps, and a growth-medium stockpile.

## Reblocked units over SMU detail

A pit solved on 2 m SMUs holds millions of blocks, too many to schedule one by one. A 10 m
block model of the same pit is small enough, but a 10 m block goes whole to the mill or to
the dump on its mean grade, and the selectivity of the SMUs is gone. `reblock_smus` keeps
both. It sends each SMU to its own best destination, then adds its tonnes, attribute mass,
and value to the cell of a coarser lattice that holds it, `factor` SMUs along each axis.
`schedule_reblocked_units` moves a unit as one piece, and each capacity row counts the SMU
sums: the mill takes the ore SMUs of the unit and the dump takes the rest in the same period.

- **Clipped units.** Pass the pit as `in_pit`. Only the SMUs of the pit that hold tonnes enter
  a unit, so a unit cut by the pit shell or by the topography keeps part of the tonnes of a
  full one.
- **Your own values.** When the recovery depends on the grade, compute the value of each SMU
  at each destination yourself and pass `values`, shape (N, D). The SMU goes to the column
  of highest value. The destination rules then give the names, the kinds, and the metal
  attributes.
- **Precedence.** You give arcs between cells of the unit lattice, numbered
  `ix + nx * (iy + ny * iz)` with `(nx, ny, nz) = units.unit_count`.
  `units.unit_model()` returns that lattice as a block model mapping with zero density where
  no unit exists; add the geotechnical domain column and build the arcs from the same slope
  table as the pit, for example with `mineplanning.build_slope_precedence`. An arc through an
  empty cell carries on to the units that cell needs, so a reduced arc list loses no
  constraint.
- **Result.** An `OpenPitScheduleResult` with one row per SMU, in the order of
  `units.smu_cell`: each SMU takes the period of its unit and keeps its own destination, and
  the period table, the NPV, and `verify_balance` sum the SMUs. `units.to_smus` maps any
  per-unit array to the SMUs.
- **Unit size one.** With `factor=(1, 1, 1)` every SMU is a unit and the result equals the
  block schedule of `schedule_openpit_dbs`.

`units.verify_balance()` recomputes every unit sum from the SMUs. The sinking rate counts
benches of the unit lattice. A unit is mined whole in one period, so a hard limit below the
sum of one unit keeps that unit in the ground: size the limits for the unit, or use a
smaller `factor`. Example
[10-reblocked-units](../examples/10-reblocked-units/README.md) runs the chain on a small pit,
and the Performance section of the README records a run from 26 million SMU cells.
[Two-stage stochastic scheduling](stochastic.md) covers the same units against realizations.

## Try it

```python
import minescheduling as ms

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 blocks above it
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
print(res.period.reshape(4, 10)[::-1])  # top bench first; -1 stays in place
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

The schedule mines 31 of the 40 blocks and leaves the deep flanks in place (-1). The NPV sits
1.09% below the LP upper bound.

Cut the same schedule into phases with a 20 m mining width and a 20 m pushback width:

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

Phase 0 is the centre of the pit, mined first. Every phase is precedence-closed together with
the phases before it.

The full script, with every invariant asserted, is the [01-openpit-dbs example](../examples/01-openpit-dbs/README.md).

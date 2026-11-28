# Open-pit direct block scheduling and phases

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
3. TopoSort rounding mines block `i` in the first period where its LP
   fraction reaches a threshold, tries every value of `alpha_points`, and
   pushes successor cones later until the upper limits hold.
4. When `N * T <= exact_threshold_block_periods`, branch and bound solves the
   full binary problem from the rounded start (`method == "exact"`).
   Otherwise single-block moves and sliding two-period window MIPs improve
   the schedule (`method == "heuristic"`). Both use node limits, never a
   clock, so the same seed gives the same schedule on any machine.
5. A final check confirms precedence, raises `InfeasibleSchedule` for the
   worst violated row, and verifies mass and metal balance across periods and
   destinations.

`sinking_rate_benches_per_period=k` keeps the bench `b` (0 at the top) out
of periods before `b // k`. The scheduler estimates its memory before it
allocates and raises `InvalidInput` when the need exceeds
`max_memory_bytes`, which defaults to 70% of the available RAM.

## Phases from the schedule

`generate_schedule_phases` reads the expected extraction time
`t_bar_i = 1 + sum_t (1 - y_it)` of the LP schedule. It never decreases down a
precedence arc. The function quantizes it to 0.01 periods, drops blocks above
`T + 0.5`, and splits the sorted values into contiguous groups by an exact
`O(K n^2)` dynamic program that minimizes the tonnage-weighted within-group
variance, each group between `phase_tonnes_bounds` times the mean phase
tonnage. Without `num_phases` it takes the most phases, up to `T`, that the
bounds allow.

Each phase then goes through a width rule bench by bench. A disc of diameter
`min_pushback_width_m` must fit in the new ring, and a disc of diameter
`min_mining_width_m` must fit in the pit so far. The phase shrinks to its
largest precedence-closed subset, and the blocks it loses move to the next
phase. Blocks that fall out of the last phase count as `width_loss_tonnes`.
The phases come out nested and closed.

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

## Example

```python
--8<-- "examples/01-openpit-dbs/openpit_dbs.py"
```

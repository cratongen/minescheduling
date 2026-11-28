# Underground activity scheduling

## The activity network

`schedule_underground_activities` schedules three kinds of activity: development
segments (decline, level access, ore drive), stope production, and stope backfill.
Each activity has a quantity (metres, tonnes, or cubic metres) and a value. A
segment's value is `-length_m * cost_per_m`, a stope's is `net_value`, and a fill's
is `-backfill_cost`.

Arcs are finish-to-start. An arc from predecessor `i` to successor `j` with lag `L`
means `j` starts no earlier than the period after `i` finishes, plus `L` periods:
`start_j >= finish_i + 1 + L`. The function builds six arc families:

| Rule | Successor | Predecessor | Lag |
|------|-----------|-------------|-----|
| P1, P2 | a segment | a segment in `dev_precedence_arcs` | 0 |
| P3 | a stope | a segment in `dev_to_stope_arcs` | 0 |
| P4 | a stope's backfill | its production | 0 |
| P5 | a secondary stope | the backfill of each touching primary | the primary's cure lag |
| P6 | the upper stope (overhand) or the lower one (underhand) | the other stope's backfill | that stope's cure lag |

Stopes that share a face alternate between primary and secondary. Without
`primary_flags`, the function two-colours the face graph by breadth-first search
and makes the least stope id of each connected group primary.
`colour_primary_secondary_stopes` runs the same colouring alone. An odd cycle of
shared faces has no alternating colouring, so both functions raise `InvalidInput`
and list the stopes on the cycle. A cycle in the arcs raises `InvalidInput` that
names some of its activities.

## Rates

A `RateEntry` pairs a filter with a rate per year or per period. The filter
compares the fields `kind`, `level`, `id`, and `quantity`, joined with `and`,
`or`, `not`, and parentheses, for example
`kind == 'drive' and level <= -300`. The first entry that matches an activity sets
its rate `R_t` in period `t`, and the activity can advance at most
`rho_t = min(1, R_t / q)` of its quantity `q` in that period. An activity that no
entry matches raises `MissingColumn`.

## The model

Let `W_at` be the fraction of activity `a` done by the end of period `t`,
`c_at` a binary that is 1 once `a` is complete, and `u_at` a binary that is 1 when
stope `a` produces in period `t`. With discount factors `delta_t` and values `v_a`,
the scheduler maximizes

$$\sum_a \sum_t v_a \delta_t (W_{a,t} - W_{a,t-1})$$

subject to

- the rate, `0 <= W_at - W_a,t-1 <= rho_at`, and `W_at - W_a,t-1 <= rho_at u_at` for
  stopes when `max_active_stopes_per_level` is set;
- completion, `c_at <= W_at` and `c_a,t-1 <= c_at`;
- all or nothing, `W_a,T-1 <= c_a,T-1`, so an activity that starts also finishes
  inside the horizon;
- finish-to-start, `W_jt <= c_i,t-1-L` on every arc;
- filling, `c_p,T-1 <= c_b,T-1`, so a mined stope also gets its backfill;
- capacity, the period sums of development metres, hoisted tonnes, and backfill
  volume inside the `UndergroundCapacity` limits;
- active stopes, `sum u_at <= max_active_stopes_per_level` over the stopes of each
  level.

A critical-path pass fixes `W_at = 0` before the earliest start of `a` and
`c_at = 0` before its earliest finish. An activity that cannot finish inside the
horizon gets no variables.

## How it is solved

1. The simplex solver from the `mineplanning` workspace solves the LP relaxation
   of the full model. You get its value as `lp_upper_bound`.
2. A constructive pass places activities in precedence order at the first period
   their predecessors and capacities allow, once in critical-path order and once
   for every LP threshold in `alpha_points`. Moves that shift costly activities to
   their latest finish and add skipped stopes follow, and the best schedule wins.
3. When the full model has at most `max_window_free_vars` binaries, branch and
   bound solves it from that schedule (`method == "exact"`, or `"exact_node_limit"`
   when it stops at `node_limit`). Otherwise sliding windows of two periods free a
   bounded set of binaries each (`method == "heuristic"`).
4. The function places every activity again with exact arithmetic, computes late
   starts and total float, and checks every rule: rates, precedence and lags,
   filling, capacities, the active-stope limit, and the NPV. A failed check raises
   `SolverError`.

Branch and bound stops on node counts, never on a clock, and the seed breaks its
ties, so the same inputs and seed give the same schedule on any machine and
thread count. The function estimates the model's memory before it builds it and
raises `InvalidInput` when the need exceeds `max_memory_bytes`, which defaults to
70% of the available RAM.

## Inputs

Pass segments and stopes as arrays, or as objects with a `__minetypes__()` method
(protocol version 1). `dev_table` takes kind `table`, or kind `polylines` with one
feature per segment, in which case a missing `length_m` column comes from the
polyline length. `stope_table` takes kind `table`, and `stope_attributes` takes a
mapping of grade arrays or a `table`. Explicit arrays override table columns.
Arcs are integer arrays of shape `(E, 2)`: `[succ, pred]` for segments,
`[stope, segment]` for access, unordered pairs for shared faces and vertical
neighbours. A larger `level` sits higher in the mine. Cure lags come as whole
periods or as days; days convert with the shortest period and round up.

## Outputs

`UndergroundActivityScheduleResult` is protocol kind `table` with one row per
activity: ids, kind, level, quantity, value, start and finish periods (-1 when not
scheduled), early and late starts, and total float. It exports to Arrow, polars,
pandas, and pyarrow. `progress_fractions` holds the fraction done in each period,
and `period_table()` sums development metres, hoisted tonnes, metal for each
attribute, backfill, the most stopes producing on one level, and cash flow by
period. The result supports
`to_json`/`from_json` and pickling.

## Performance

Not measured.

## Example

```python
--8<-- "examples/02-underground-activity/underground_activity.py"
```

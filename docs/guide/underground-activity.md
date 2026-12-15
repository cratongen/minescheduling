# Underground activity scheduling

`schedule_underground_activities` places development segments, stope production and backfill
in periods. It honours finish-to-start lags, advance rates, period capacities and the primary and
secondary order of touching stopes.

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
| P1, P2 | a segment | a segment in `dev_precedence_arcs` (or a segment row of `precedence_arcs`) | 0 |
| P3 | a stope | a segment in `dev_to_stope_arcs` (or a stope row of `precedence_arcs`) | 0 |
| P4 | a stope's backfill | its production | 0 |
| P5 | a secondary stope | the backfill of each touching primary | the primary's cure lag |
| P6 | the upper stope (overhand) or the lower one (underhand) | the other stope's backfill | that stope's cure lag |

`level_progression` sets the direction of P6. A string applies to the whole mine. A sequence
gives one direction per row of `vertical_stope_arcs`, so a mine can run an overhand block and
an underhand block in one schedule: tag each vertical pair with the direction of the block it
belongs to. If two rows put the same pair both ways, each stope waits for the other's fill,
and the cycle check raises `InvalidInput` naming the activities on the cycle.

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
   their latest finish and add skipped stopes follow. A seeded search then tries
   other orders of the stopes, and the best schedule wins.
3. When the full model has at most `max_window_free_vars` binaries, branch and
   bound solves it from that schedule (`method == "exact"`, or `"exact_node_limit"`
   when it stops at `node_limit`). Otherwise sliding windows of two periods free a
   bounded set of binaries each (`method == "heuristic"`). The function skips windows
   too large for its work budget.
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
neighbours. `precedence_arcs` takes the development arcs in one array instead, as
`mineplanning`'s `DevelopmentLayout.precedence_arcs` hands them over: `[succ, pred]` rows over
nodes `0..D-1` for the segments and `D + k` for stope `k`. Its predecessors must be
segments, and you pass it in place of `dev_precedence_arcs` and `dev_to_stope_arcs`. A larger `level` sits higher in the mine. Cure lags come as whole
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

## Try it

```python
import minescheduling as ms

T = 8
horizon = ms.Horizon([1.0 / 12.0] * T, discount_rate=0.10)  # monthly periods
rates = [
    ms.RateEntry("kind == 'decline' or kind == 'access'", rate_per_period=100.0),
    ms.RateEntry("kind == 'stope'", rate_per_period=25000.0),
    ms.RateEntry("kind == 'backfill'", rate_per_period=10000.0),
]
caps = ms.UndergroundCapacity(
    development_metres=[200.0] * T, hoisting_tonnes=[40000.0] * T, backfill_m3=[20000.0] * T
)
res = ms.schedule_underground_activities(
    horizon,
    rates,
    caps,
    # a decline segment (kind 0), then a level access (kind 1) that starts from it
    dev_kind=[0, 1],
    dev_level=[0, -100],
    dev_length_m=[100.0, 50.0],
    dev_cost_per_m=[5000.0, 5000.0],
    dev_precedence_arcs=[[1, 0]],
    # two stopes on the access that share a face
    stope_level=[-100, -100],
    stope_tonnes=[20000.0, 20000.0],
    stope_net_value=[2.0e6, 2.5e6],
    stope_backfill_m3=[8000.0, 8000.0],
    stope_backfill_cost=[1.0e5, 1.0e5],
    stope_cure_lag_days=[45.0, 45.0],
    dev_to_stope_arcs=[[0, 1], [1, 1]],
    shared_stope_faces=[[0, 1]],
    seed=0,
)
print(res)
kinds = ["decline", "access", "drive", "stope", "backfill"]
for a in range(res.num_activities):
    print(f"{kinds[res.activity_kind[a]]:>8} {res.external_id[a]}: periods {res.start_period[a]}..{res.finish_period[a]}")
```

```text
UndergroundActivityScheduleResult(6/6 activities over 8 periods, npv=3.38489e+06, lp_upper_bound=3.38489e+06, method='exact')
 decline 0: periods 0..0
  access 1: periods 1..1
   stope 0: periods 2..2
   stope 1: periods 6..6
backfill 0: periods 3..3
backfill 1: periods 7..7
```

Stope 1 shares a face with stope 0, so it waits for stope 0's backfill and the 45 days of
curing, rounded up to two monthly periods.

The full script, with every invariant asserted, is the [02-underground-activity example](../examples/02-underground-activity/README.md).

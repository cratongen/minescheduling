# Underground strategic scheduling

`schedule_underground_strategic` decides, period by period, which stopes to mine and backfill
and which levels to open, and routes the mined tonnes through destinations and stockpiles.

## What it decides

`schedule_underground_strategic` picks three things over a horizon of strategic
periods: the period each stope is mined, the period it is backfilled, and the period
each level opens. A stope is mined whole in one period or left in place. Its fill
comes in a later period inside the horizon. The mined tonnes go through the routing
model of `schedule_openpit_stockpiles_blending`, so destinations, grade-binned
stockpiles, head-grade blending, and destination limits all apply to them.

Use it for life-of-mine questions: which levels pay for their capital, in what order
to open them, and which stopes to leave. For a month-by-month plan of development
advance and stope progress, use `schedule_underground_activities` instead.

## Levels

A `LevelOpeningSpec` lists the level ids with the capital spent and the access metres
developed in the period a level opens. Rows `(succ, pred)` of `predecessor_levels`
make level `succ` open no earlier than level `pred`, and
`max_levels_opened_per_period` caps how many levels open in one period. A stope names
its level by id, and a larger id sits higher in the mine. A stope can be mined only in
or after the period its level opens. Opening a level is a choice like any other: a deep
level whose stopes earn less than its capital stays closed (`level_open_period == -1`).

## Stope sequencing

Two rules from the activity scheduler carry over, with arcs between stopes:

| Rule | Successor | Predecessor | Gap |
|------|-----------|-------------|-----|
| P5 | a secondary stope | each touching primary | mined at least `1 + cure` periods after the primary's fill |
| P6 | the upper stope (overhand) or the lower one (underhand) | the other stope of a vertical pair | the same, with that stope's cure |

`level_progression` takes one direction for the whole mine, or a sequence with one direction
per row of `vertical_stope_arcs` when overhand and underhand blocks share the schedule. A
sequence that sends one pair both ways makes a cycle, and the function raises `InvalidInput`.

Without `primary_flags`, the function two-colours the shared faces and makes the least
stope id of each group primary. Cure lags come in whole periods or in days; when given in
days, each arc checks cumulative elapsed time across `Horizon.period_years` rather than
collapsing globally to the shortest period.

Because every mined stope must be backfilled in a strictly later period inside the horizon
(`F[m,t] <= y[m,t-1]` and `F[m,T-1] = y[m,T-1]`), period `T - 1` can only backfill stopes
mined in earlier periods and produces no new ore. Add a final closure/backfill period to
the horizon when you need production in the last operating year.

## The model

With `y[m,t]` = 1 once stope `m` is mined, `F[m,t]` = 1 once it is filled, `Y[l,t]` = 1
once level `l` is open, and `dz[t] = z[t] - z[t-1]`, the scheduler maximizes the
routing value of the mined tonnes minus

$$\sum_t \delta_t \Big(\sum_m K_m\, dy_{m,t} + \sum_m B_m\, dF_{m,t} + \sum_l C_l\, dY_{l,t}\Big)$$

where `K_m` is the stope's mining cost (`tonnes * mining_cost_per_t`, on top of the
destination's mining cost) plus its ore drive cost (`drive_metres * drive_cost_per_m`),
`B_m` its backfill cost, and `C_l` the level capital. The routing value is the
stockpile LP of `schedule_openpit_stockpiles_blending` with `sum_s w[m,s,t] = dy[m,t]`. The constraints are

- level access and order, `y[m,t] <= Y[l(m),t]` and `Y[l,t] <= Y[l',t]`;
- fill after mining, `F[m,t] <= y[m,t-1]`, and inside the horizon, `F[m,T-1] = y[m,T-1]`;
- stope arcs, `y[n,t] <= F[m,t-1-L]` for successor `n` of `m` with lag `L`;
- development, `sum_l A_l dY[l,t] + sum_m D_m dy[m,t] <= U_dev[t]` (access metres and
  ore drive metres);
- hoisting, `sum_m M_m dy[m,t] <= U_hoist[t]`, and backfill,
  `sum_m V_m dF[m,t] <= U_fill[t]`;
- levels opened per period, stopes producing on one level
  (`max_active_stopes_per_level`), and levels producing at once
  (`max_active_levels_per_period`, with one binary per level and period).

## How it is solved

1. The in-house simplex solver from the `mineplanning` workspace solves the LP
   relaxation. Above 2,000 stope-periods a Bienstock-Zuckerberg decomposition solves it
   instead. You get the bound as `lp_upper_bound`.
2. A constructive pass builds one schedule per LP threshold in `alpha_points`, plus one
   that tries every stope. It places stopes in arc order, each at the period its LP
   fractions suggest, fills it in the first period with backfill room, and opens its
   level (and the levels before it) as late as the limits allow. A seeded search over
   the order of the stopes adds one more schedule. A routing LP with the
   binaries fixed values each schedule, and the best one wins. Moves that drop a level
   with the levels and stopes that depend on it follow while they pay.
3. When `M * T <= exact_threshold_stope_periods`, branch and bound solves the whole
   model from that schedule (`method == "exact"`, or `"exact_node_limit"` when it stops
   at `node_limit`). Otherwise, and after a node-limit stop, branch and bound runs over
   sliding windows of `window_periods` periods. A window frees the binaries of the
   stopes and levels whose event falls in or after it, nearest first, up to
   `max_window_free_vars` binaries (`method == "heuristic"`). The function skips windows
   too large for its work budget.
4. The stockpile scheduler routes the mined stopes with their periods fixed. Its binned
   value plus the underground terms is `npv`. The function then checks every rule, the
   routing balances, the NPV, and `npv <= lp_upper_bound`, and raises `SolverError`
   when a check fails.

Branch and bound stops on node counts, never on a clock, and the seed breaks its ties,
so the same inputs and seed give the same schedule on any machine and thread count.
The function estimates the model's memory before it builds it and raises
`InvalidInput` when the need exceeds `max_memory_bytes`, which defaults to 70% of the
available RAM.

## Inputs

Pass stopes as arrays or as `stope_table`, an object with a `__minetypes__()` method
(protocol version 1) of kind `table`. The table needs `level` and `tonnes` (or
`diluted_tonnes`). It can add `stope_id`, `x`, `y`, `z`, `mining_cost_per_t`,
`backfill_m3`, `backfill_cost_per_m3`, `drive_metres`, `cure_lag_periods` or
`cure_lag_days`, and `is_primary`. Its other numeric columns become stope attributes
unless you pass `stope_attributes`. Explicit arrays override table columns. Shared
faces and vertical pairs are integer arrays of shape `(E, 2)` over stope indices.

## Outputs

`UndergroundStrategicScheduleResult` is protocol kind `table` with one row per stope:
id, level, tonnes, primary flag, mining and fill periods (-1 when not mined), mining
and backfill cost, and one `<sink>_fraction` column per destination and stockpile. It
exports to Arrow, polars, pandas, and pyarrow. `level_table()` has one row per level,
and `period_table()` one row per period with levels opened, active levels and stopes,
development metres, hoisted tonnes, backfill, the underground costs, the routing
columns, and the total cash flow. `routing` is the `StockpileScheduleResult` of the
mined stopes. The result supports `to_json`/`from_json` and pickling.

## Performance

Not measured.

## Try it

```python
import minescheduling as ms
import numpy as np

T = 4
horizon = ms.Horizon([1.0] * T, discount_rate=0.08)
levels = ms.LevelOpeningSpec(
    level_id=[-300, -250],
    capital_cost=[1.5e6, 3.0e6],
    access_metres=[400.0, 350.0],
    predecessor_levels=[(-250, -300)],
)
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="au", recovery=0.92, net_price=45.0, processing_cost_per_t=22.0
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
caps = ms.UndergroundCapacity(
    development_metres=[700.0] * T, hoisting_tonnes=[120000.0] * T, backfill_m3=[50000.0] * T
)
res = ms.schedule_underground_strategic(
    horizon,
    levels,
    destinations,
    caps,
    stope_level=[-300, -300, -250, -250],
    stope_tonnes=[60000.0] * 4,
    stope_attributes={"au": np.array([4.5, 3.8, 1.2, 0.9])},
    stope_mining_cost_per_t=[25.0] * 4,
    stope_backfill_m3=[22000.0] * 4,
    stope_backfill_cost_per_m3=[12.0] * 4,
    shared_stope_faces=[[0, 1], [2, 3]],
    seed=42,
)
print(res)
print("level opening periods", res.level_open_period.tolist())
print("stope periods", res.stope_period.tolist(), "fill periods", res.fill_period.tolist())
```

```text
UndergroundStrategicScheduleResult(2/4 stopes and 1/2 levels over 4 periods, npv=1.11841e+07, lp_upper_bound=1.11841e+07, method='exact')
level opening periods [0, -1]
stope periods [0, 2, -1, -1] fill periods [1, 3, -1, -1]
```

The two upper stopes lose money after mining, processing and backfill costs, so the upper level
stays closed (-1) and both stopes stay in place. Stope 1 is secondary to stope 0, so it is mined
only after stope 0 is filled.

The full script, with every invariant asserted, is the [04-underground-strategic example](../examples/04-underground-strategic/README.md).

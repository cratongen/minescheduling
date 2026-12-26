# Underground scheduling

`minescheduling` provides two underground schedulers. Use `schedule_underground_activities` for
tactical month-by-month development, stoping, and backfill schedules with advance rates and
critical-path floats. Use `schedule_underground_strategic` for multi-year life-of-mine plans
that choose which levels pay for their opening capital, when stopes mine and backfill, and how
hoisted ore routes through destinations and stockpiles.

## Stope sequencing and backfill cure lags

Both underground schedulers share the same geotechnical stope rules:

- **Primary-secondary alternation (P5).** Adjacent stopes sharing a wall (`shared_stope_faces`)
  alternate between primary and secondary. When you omit `primary_flags`, breadth-first search
  two-colours the face graph and assigns the lowest stope id in each component as primary.
  `colour_primary_secondary_stopes` exposes this check standalone. An odd cycle of shared faces
  has no valid two-colouring and raises `InvalidInput` naming the cycle stopes.
- **Vertical progression (P6).** `level_progression` sets vertical stope order across
  `vertical_stope_arcs` (`"overhand"` mines bottom-up, `"underhand"` mines top-down). Pass a
  sequence of strings (one per vertical arc) to combine overhand and underhand blocks in one
  schedule. Larger `level` values sit higher in the mine.
- **Backfill cure lags.** Every mined stope must be backfilled inside the horizon. A secondary
  or vertically dependent stope cannot start until the predecessor's backfill finishes plus its
  cure lag (`stope_cure_lag_periods` or `stope_cure_lag_days`).

## Activity scheduling (`schedule_underground_activities`)

`schedule_underground_activities` schedules three activity kinds across periods: development
segments (decline, level access, ore drive), stope production, and stope backfill. Each segment
contributes `-length_m * cost_per_m`, each stope contributes `net_value`, and each backfill
contributes `-backfill_cost`.

All precedence arcs are finish-to-start (`start_j >= finish_i + 1 + L`):

| Rule | Successor | Predecessor | Lag |
| --- | --- | --- | --- |
| P1, P2 | Development segment | Upstream segment (`dev_precedence_arcs` or `precedence_arcs`) | 0 |
| P3 | Stope production | Access segment (`dev_to_stope_arcs` or `precedence_arcs`) | 0 |
| P4 | Stope backfill | Same stope production | 0 |
| P5 | Secondary stope | Backfill of each touching primary | Primary cure lag |
| P6 | Upper (overhand) or lower (underhand) stope | Backfill of vertical neighbour | Neighbour cure lag |

Pass `precedence_arcs` in place of separate `dev_precedence_arcs` and `dev_to_stope_arcs` when
handing over a `mineplanning` `DevelopmentLayout.precedence_arcs` array (nodes `0..D-1` for
segments, `D + k` for stope `k`). Cure lags in days convert conservatively using
`ceil(days / (365.25 * min(horizon.period_years)))`.

### Advance rates and solver pipeline

Each `RateEntry` pairs a boolean filter over `kind`, `level`, `id`, and `quantity` (for example
`kind == 'drive' and level <= -300`) with a per-period or per-year advance rate. The first
matching entry caps period progress at `rho_t = min(1, R_t / q)`. Unmatched activities raise
`MissingColumn`.

With cumulative progress $W_{a,t}$, completion binary $c_{a,t}$, and active-stope binary
$u_{a,t}$, the solver maximizes $\sum_{a,t} v_a \delta_t (W_{a,t} - W_{a,t-1})$ subject to
rates, all-or-nothing completion inside the horizon, finish-to-start lags, required backfill,
`UndergroundCapacity` bounds, and `max_active_stopes_per_level`.

The solver runs critical-path pruning, simplex LP relaxation (`lp_upper_bound`), constructive
and seeded search heuristics, exact branch and bound when binaries fit `max_window_free_vars`
(else sliding two-period window MIPs), and exact post-solve verification (`verify()`).

Pass segments as arrays or `dev_table` (protocol kind `table` or `polylines`, computing missing
`length_m` from polyline coordinates) and stopes as arrays or `stope_table`. The result
`UndergroundActivityScheduleResult` exports activity start, finish, early start, late start, and
total float, plus `period_table()`.

## Strategic scheduling (`schedule_underground_strategic`)

`schedule_underground_strategic` picks three sets of integer decisions over multi-year periods:
which period each level opens ($Y_{l,t}$), which period each stope mines whole ($y_{m,t}$), and
which period each stope backfills ($F_{m,t}$). Mined ore routes through the stockpile and
blending LP of [`schedule_openpit_stockpiles_blending`](stockpiles-blending.md).

`LevelOpeningSpec` defines each level's `capital_cost`, `access_metres`, and
`predecessor_levels`. A stope can be mined only in or after its level's opening period. Levels
whose stopes fail to cover their opening capital stay closed (`level_open_period == -1`).

Because every mined stope must backfill in a strictly later period inside the horizon
(`F[m,t] <= y[m,t-1]` and `F[m,T-1] = y[m,T-1]`), the final period `T - 1` can only backfill
earlier stopes and produces no new ore. Add a final closure period when you need production in
the last operating year. When you pass `stope_cure_lag_days`, strategic arcs check cumulative
elapsed time across `horizon.period_years` directly.

### Strategic solver pipeline

1. Simplex solves the LP relaxation (switching to Bienstock-Zuckerberg above 2 000
   stope-periods), returning `lp_upper_bound`.
2. Constructive heuristics over `alpha_points` and seeded stope orders build feasible schedules,
   evaluated by routing LPs, followed by level-dropping moves.
3. Below `exact_threshold_stope_periods`, branch and bound solves the full model (`"exact"` or
   `"exact_node_limit"`). Above that threshold, sliding `window_periods` MIPs refine the
   schedule (`"heuristic"`).
4. The stockpile scheduler routes mined stopes and `verify()` checks level precedence, backfill
   lags, capacities, active levels and stopes, balances, and `npv <= lp_upper_bound`.

`UndergroundStrategicScheduleResult` exposes `stope_period`, `fill_period`,
`level_open_period`, `level_table()`, `period_table()`, and `routing`.

## Try it

Schedule a decline, level access, and two adjacent stopes over eight monthly periods with a
45-day backfill cure lag:

```python
import minescheduling as ms

T = 8
horizon = ms.Horizon([1.0 / 12.0] * T, discount_rate=0.10)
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
    dev_kind=[0, 1],
    dev_level=[0, -100],
    dev_length_m=[100.0, 50.0],
    dev_cost_per_m=[5000.0, 5000.0],
    dev_precedence_arcs=[[1, 0]],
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

Run strategic level opening over two sublevels where only the deeper high-grade level covers its
opening capital:

```python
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
strat = ms.schedule_underground_strategic(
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
print(strat)
print("level opening periods", strat.level_open_period.tolist())
print("stope periods", strat.stope_period.tolist(), "fill periods", strat.fill_period.tolist())
```

```text
UndergroundStrategicScheduleResult(2/4 stopes and 1/2 levels over 4 periods, npv=1.11841e+07, lp_upper_bound=1.11841e+07, method='exact')
level opening periods [0, -1]
stope periods [0, 2, -1, -1] fill periods [1, 3, -1, -1]
```

See [Example 02: Underground activities](../examples/02-underground-activity/README.md),
[Example 04: Underground strategic](../examples/04-underground-strategic/README.md), and
[Case study 2](../case-studies/02-underground-mine-to-mill-schedule.md) for 40-stope and
24-month mine-to-mill runs.

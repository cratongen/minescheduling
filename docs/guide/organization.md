# How minescheduling is organized

`minescheduling` has a small set of building blocks that repeat across open-pit, underground,
stochastic, and short-term problems. Once you know the five object kinds and the calling rules,
you can read or assemble any scheduling workflow without memorising dozens of signatures.

## The map

<figure class="bt-figure">
--8<-- "svg/g-api-map.svg"
<figcaption><b>Figure 1.</b> Geometry and grades enter from <code>ms.datasets</code> or <code>__minetypes__</code> dicts, pair with immutable rule objects, pass into pure-Rust schedulers, and return self-checking result objects with LP upper bounds, <code>PeriodReport</code> tables, and Matplotlib plots.</figcaption>
</figure>

One short run touches every layer:

```python
import minescheduling as ms

T = 4
model = ms.datasets.synthetic_section(10, 4, seed=11)
arcs = ms.datasets.cone_arcs(model["count"])
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88,
        net_price=40.0, processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)]
res = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=11)
report = ms.summarize_period_schedule(res)
print(res)
print(f"balance error: {res.verify_balance():.1e}")
print(report.to_pandas()[["period", "mined_tonnes", "mill_tonnes", "cumulative_npv"]].round(1).to_string())
```

```text
OpenPitScheduleResult(38/40 blocks mined over 4 periods, npv=271722, lp_upper_bound=285337, method='exact')
balance error: 1.7e-16
  period  mined_tonnes  mill_tonnes  cumulative_npv
0     P1       29700.0      10800.0         12314.3
1     P2       29700.0      16200.0        126429.4
2     P3       29700.0      18900.0        262214.1
3     P4       13500.0       5400.0        271721.6
```

## Five kinds of object

**1. Rule and config value objects.** `Horizon`, `DestinationRule`, `CapacityLimit`,
`StockpileSpec`, `BlendingConstraint`, `LaneConfig`, `RateEntry`, `UndergroundCapacity`,
`LevelOpeningSpec`, `TargetDeviationRow`, `PeriodCvarConfig`, `AvailabilityCalendar`,
`EquipmentRateLimit`, and `ParentPeriodTarget` describe the economics, time horizon, and limits.
They hold parameters, never mutate after creation, validate inputs at construction, and
serialize to JSON (`to_json` / `from_json`, plus Python `pickle`).

**2. Scheduling and analysis functions.** Stateless functions (`schedule_openpit_dbs`,
`generate_schedule_phases`, `schedule_phase_benches`, `schedule_waste_dumps`, `reblock_smus`,
`optimize_lane_cutoffs`, `schedule_openpit_stockpiles_blending`, `schedule_underground_activities`,
`schedule_underground_strategic`, `schedule_stochastic`, `evaluate_fixed_schedule`,
`optimize_transition_depth`, `schedule_shortterm`) take geometry, grades, arcs, and rule objects,
run the pure-Rust solver, verify invariants before returning, and hold no hidden global state.

**3. Schedule result objects.** `OpenPitScheduleResult`, `StockpileScheduleResult`,
`UndergroundActivityScheduleResult`, `UndergroundStrategicScheduleResult`,
`StochasticScheduleResult`, `ShortTermScheduleResult`, `DumpScheduleResult`,
`PhaseDesignResult`, `PhaseBenchmarkResult`, `TransitionStudyResult`, `ReblockedUnits`, and
`UnitRealizations` expose NumPy arrays for periods, routing, and cash flows, report
`lp_upper_bound`, `gap_abs`, `gap_rel`, and `method`, and carry `verify()` or `verify_balance()`.

**4. Interchange tables and protocol dicts.** `Table` and `PeriodReport` implement the
cratongen protocol `kind == "table"` and Arrow C Data Interface (`__arrow_c_stream__`), with
`.to_pandas()`, `.to_polars()`, and `.to_pyarrow()`. Block-model results export back to a
`block_model` dict via `.to_block_model(model)`.

**5. Auxiliary modules (`ms.datasets` and `minescheduling.plot`).** `ms.datasets` creates
deterministic synthetic block models and cone precedence graphs for tests and tutorials.
`from minescheduling import plot` draws Matplotlib figures from any `PeriodReport` or schedule,
returning `(fig, ax)` and accepting `ax=` to compose multi-panel layouts.

<div class="bt-compare" markdown>

| Kind | Examples | Key methods | Mutates input? |
| --- | --- | --- | --- |
| Rule / config | `Horizon`, `DestinationRule`, `CapacityLimit` | `to_json`, `from_json` | No |
| Scheduler function | `schedule_openpit_dbs`, `schedule_stochastic` | Single call with `seed=` | No |
| Schedule result | `OpenPitScheduleResult`, `StochasticScheduleResult` | `verify()`, `verify_balance()`, `period_table()` | No |
| Table / report | `Table`, `PeriodReport` | `to_pandas()`, `to_polars()`, `to_pyarrow()` | No |
| Datasets & plots | `ms.datasets`, `minescheduling.plot` | `synthetic_section()`, `plot_cumulative_npv()` | No |

</div>

!!! key "Key idea"
    Every scheduler checks its own solution before returning and hands back an LP upper bound alongside the feasible schedule. You never have to trust an unverified objective or guess how far a heuristic sits from global optimality.

## Calling conventions

- **Arc orientation is `(successor, predecessor)`.** Every precedence array `(E, 2)` lists
  `[i, j]` meaning unit `i` needs unit `j` mined first (same or earlier period in open pit;
  strictly earlier plus cure lag in finish-to-start underground and lagged stochastic runs).
- **Zero-based periods; `-1` means unmined.** Period indices run `0 .. T - 1`. Any block,
  stope, or level left in place carries `-1`.
- **Protocol dicts or raw arrays.** Most schedulers accept either `block_model=model` (a
  `__minetypes__` dict or object) or explicit `coords`, `tonnes`, and `attributes` arrays.
- **Deterministic seeds and work budgets.** Every randomized step takes `seed=`. Solver
  limits count work units (nodes, iterations), never wall-clock seconds, so a run produces the
  same schedule across machines and thread counts.
- **Memory safety.** Before allocating large LP or MIP matrices, the Rust core checks the
  estimated footprint against `max_memory_bytes` (default 70% of available RAM) and raises
  `InvalidInput` rather than crashing the process.

## Errors

Every exception raised by `minescheduling` subclasses `ms.MineschedulingError` and the matching
Python builtin, so you can catch either the specific error or standard `ValueError` /
`RuntimeError`.

<div class="bt-compare" markdown>

| Error | Also a | Raised when |
| --- | --- | --- |
| `InvalidInput` | `ValueError` | Out-of-range parameter, cyclic precedence DAG, bad protocol dict, or memory budget exceeded |
| `MissingColumn` | `InvalidInput`, `ValueError` | A destination, stockpile, or blending rule names an attribute absent from the inputs |
| `InfeasibleSchedule` | `RuntimeError` | Hard capacity or reconciliation limits cannot be met; carries `.period`, `.row`, `.violation` |
| `SolverError` | `RuntimeError` | Solver stopped without a usable answer, or an internal mass/metal balance check failed |

</div>

```python
try:
    ms.Horizon([], discount_rate=0.10)
except ValueError as err:
    print(type(err).__name__, err)
```

```text
InvalidInput invalid input: a horizon needs at least one period
```

!!! pitfall "Pitfall"
    Passing arcs in `(predecessor, successor)` order instead of `(successor, predecessor)` inverts the cone or development network and can either mine bottom benches first or trigger `InfeasibleSchedule`. Check that `arcs[0]` is a deeper block or downstream activity and `arcs[1]` is what it waits for.

## Pure-Rust solver core

All numerical optimization runs in Rust (`crates/core` plus `mineplanning-core` and
`mineplanning-solver` in the workspace): Tarjan cycle detection, Bienstock-Zuckerberg
decomposition with pseudoflow maximum-weight closure, revised simplex LP, branch-and-bound
MILP, dynamic programming for Lane cut-offs and stockpile binning, and tabu/move heuristics.
There is no C or C++ solver dependency (no Gurobi, CPLEX, CBC, or HiGHS binary to install).

## API map

<div class="grid cards bt-api-map" markdown>

-   **[Core](../api/core.md)**

    ---

    `Horizon`, `DestinationRule`, `CapacityLimit`, `Table`, `MineschedulingError`, `InfeasibleSchedule`

-   **[Open pit](../api/openpit.md)**

    ---

    `schedule_openpit_dbs`, `generate_schedule_phases`, `schedule_phase_benches`, `benchmark_designed_phases`, `schedule_waste_dumps`, `reblock_smus`, `schedule_reblocked_units`

-   **[Cut-off, stockpiles and blending](../api/stockpiles.md)**

    ---

    `LaneConfig`, `optimize_lane_cutoffs`, `StockpileSpec`, `BlendingConstraint`, `stockpile_bin_edges`, `schedule_openpit_stockpiles_blending`

-   **[Underground](../api/underground.md)**

    ---

    `schedule_underground_activities`, `colour_primary_secondary_stopes`, `RateEntry`, `UndergroundCapacity`, `LevelOpeningSpec`, `schedule_underground_strategic`

-   **[Stochastic and transition](../api/stochastic.md)**

    ---

    `schedule_stochastic`, `evaluate_fixed_schedule`, `optimize_transition_depth`, `TargetDeviationRow`, `PeriodCvarConfig`, `aggregate_smu_realizations`, `schedule_reblocked_stochastic`

-   **[Short-term](../api/shortterm.md)**

    ---

    `AvailabilityCalendar`, `EquipmentRateLimit`, `ParentPeriodTarget`, `schedule_shortterm`

-   **[Period tables and plots](../api/period-tables.md)**

    ---

    `summarize_period_schedule`, `PeriodReport`, `activity_gantt_table`, `minescheduling.plot`

-   **[Datasets](../api/datasets.md)**

    ---

    `ms.datasets.synthetic_section`, `ms.datasets.cone_arcs`

</div>

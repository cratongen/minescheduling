---
name: minescheduling
description: How to write correct code with minescheduling (`import minescheduling as ms`), the pure-Rust Python library for open-pit and underground mine production scheduling - direct block scheduling, pushback phases, Lane cut-offs, grade-binned stockpiles and blending, underground activity and strategic scheduling, two-stage stochastic scheduling with CVaR, short-term calendar scheduling, period reports, and mass/metal balance checks. Use whenever code imports minescheduling, or the user wants production scheduling in Python and minescheduling is installed or wanted.
---

# minescheduling

`minescheduling` is imported as `ms`. It needs Python 3.11 or newer, and NumPy is its sole runtime dependency. Install it with `pip install minescheduling` where a wheel is available, or build from a checkout with `mise run py:build`.

```python
import minescheduling as ms
```

## Look it up before you write it

Read the installed package reference before writing a call:

```sh
python -c "import minescheduling, pathlib; print(minescheduling.__version__, pathlib.Path(minescheduling.__file__).with_name('_minescheduling.pyi'))"
```

- Search `_minescheduling.pyi` for any Rust-backed class or method signature.
- Run `python -c "import minescheduling as ms; help(ms.schedule_openpit_dbs)"` for NumPy-style docstrings of top-level functions and result wrappers.
- Check `ms.__all__` for the public API.
- Read the site docs at https://cratongen.github.io/minescheduling/ (guides under `/guide/`, protocol at `/guide/invariants-and-protocol/`, API under `/api/`).

If a name is not in `ms.__all__`, it does not exist. Say so and offer the closest exported name.

## Kinds of object

Pick the scheduling problem you hold, then call the matching top-level function.

| Kind | Exports in `ms.__all__` | Main methods | Saves as |
| --- | --- | --- | --- |
| Horizon and rules | `Horizon`, `DestinationRule`, `CapacityLimit`, `LaneConfig`, `StockpileSpec`, `BlendingConstraint`, `RateEntry`, `UndergroundCapacity`, `LevelOpeningSpec`, `TargetDeviationRow`, `PeriodCvarConfig`, `RealizationChunk`, `AvailabilityCalendar`, `EquipmentRateLimit`, `ParentPeriodTarget` | properties, `to_json`, `from_json` | JSON, pickle |
| Open-pit DBS and phases | `schedule_openpit_dbs`, `generate_schedule_phases`, `schedule_phase_benches`, `benchmark_designed_phases`, `OpenPitScheduleResult`, `PhaseDesignResult`, `PhaseBenchmarkResult` | `period_table`, `to_block_model`, `verify_balance`, `to_json`, `from_json` | JSON, pickle, `block_model`, Arrow `table` |
| Waste dump placement | `schedule_waste_dumps`, `DumpScheduleResult` | `table`, `verify`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Reblocked units over SMUs | `reblock_smus`, `schedule_reblocked_units`, `aggregate_smu_realizations`, `schedule_reblocked_stochastic`, `ReblockedUnits`, `UnitRealizations` | `unit_model`, `unit_arcs`, `to_smus`, `verify_balance`, `to_json`, `from_json` | JSON, pickle |
| Cut-off, stockpiles, blending | `optimize_lane_cutoffs`, `stockpile_bin_edges`, `schedule_openpit_stockpiles_blending`, `LaneCutoffSchedule`, `StockpileScheduleResult` | `table`, `verify_balance`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Underground activity | `colour_primary_secondary_stopes`, `schedule_underground_activities`, `UndergroundActivityScheduleResult` | `period_table`, `verify`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Underground strategic | `schedule_underground_strategic`, `UndergroundStrategicScheduleResult` | `level_table`, `period_table`, `routing`, `verify`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Two-stage stochastic | `schedule_stochastic`, `evaluate_fixed_schedule`, `StochasticScheduleResult` | `surplus`, `shortfall`, `verify`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Short-term scheduling | `schedule_shortterm`, `ShortTermScheduleResult` | `verify`, `to_json`, `from_json` | JSON, pickle, Arrow `table` |
| Reports and tables | `summarize_period_schedule`, `activity_gantt_table`, `PeriodReport`, `Table` | `to_pandas`, `to_polars`, `to_pyarrow`, `__arrow_c_stream__`, `__minetypes__` | Arrow `table`, JSON on `PeriodReport` |
| Seeded data | `datasets` (`datasets.synthetic_section`, `datasets.cone_arcs`) | one call | `block_model` dict, ndarray |

One run through open-pit DBS, phase design, stockpiles, reports, and balance checks:

```python
import minescheduling as ms
import numpy as np

T = 3
model = ms.datasets.synthetic_section(8, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)]

dbs = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=7)
phases = ms.generate_schedule_phases(
    dbs, arcs, block_model=model, num_phases=2, min_mining_width_m=20.0, min_pushback_width_m=20.0
)
panels = ms.schedule_phase_benches(
    phases.phase_id, arcs, horizon, destinations, capacities, block_model=model, seed=7
)
stockpile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=0.5)
blend = [ms.BlendingConstraint("mill", "cu", min_grade=0.3)]
routed = ms.schedule_openpit_stockpiles_blending(
    arcs, horizon, destinations, [stockpile], capacities, blend, block_model=model, seed=7
)
report = ms.summarize_period_schedule(dbs)
out_model = dbs.to_block_model(model)

assert dbs.verify_balance() <= 1e-9
assert routed.verify_balance() <= 1e-9
assert dbs.npv <= dbs.lp_upper_bound + 1e-6
assert report.balance_error <= 1e-9
assert np.array_equal(out_model["columns"]["period"].ravel(), dbs.period)
print(dbs.method, phases.num_phases, panels.num_blocks, round(routed.v_bin, 1), len(report))
```

## Rules that hold everywhere

- **Operations are module-level functions.** Construct immutable config objects (`Horizon`, `DestinationRule`, `CapacityLimit`, and so on) and pass them to a `schedule_*` or `optimize_*` function. Optional parameters are keyword-only.
- **Arcs point from successor to predecessor: `[succ, pred]`.** Row `(i, j)` means unit `i` cannot be mined before unit `j`. Zero-based indices in `[0, N)`. Cycles raise `InvalidInput` and list the cycle nodes.
- **Grid rule matches the cratongen family.** `origin` is the minimum corner of cell `(0, 0, 0)`, `count = (nx, ny, nz)`, linear index is `p = ix + nx * (iy + ny * iz)`, and 3D views have shape `(nz, ny, nx)`. Open-pit schedulers take layout `"regular"` or `"masked"` at parent-block or SMU level. Unaggregated `"subblocked"` models and rotated grids raise `InvalidInput`.
- **Hard lower bounds fail loud.** A hard `CapacityLimit` lower bound or hard `BlendingConstraint` (`soft_penalty_per_unit=None`) that rounding and repair cannot satisfy raises `InfeasibleSchedule` naming the period, row, and violation. Pass `soft_penalty_per_unit` on `BlendingConstraint` or use `TargetDeviationRow` in `schedule_stochastic` when soft deviations are wanted.
- **Curing lags in days round up conservatively.** `stope_cure_lag_days` (or `cure_lag_days` on `stope_table`) converts to whole periods via `ceil(days / (365.25 * min(horizon.period_years)))`. In `schedule_shortterm`, pass integer `arc_lag_buckets` directly.
- **Seeded and thread-count independent.** Pass an integer `seed`. Branch and bound stops on `node_limit`, never on wall-clock time, so identical inputs and seed produce identical schedules across thread counts and machines.
- **Read the LP bound next to the NPV.** Every strategic and stochastic result exposes `lp_upper_bound`, `gap_abs`, `gap_rel`, and `method` (`"exact"`, `"exact_node_limit"`, or `"heuristic"`).

## Missing values

Air blocks on regular grids have `density == 0.0` or `NaN` and weigh zero tonnes. Unmined blocks, stopes, and unopened levels carry period `-1` (and destination `-1`). Critical-path times (`early_start`, `late_start`, `total_float`) are `NaN` when unavailable. Continuous attribute arrays in `schedule_stochastic` reject `NaN` or negative grades with `InvalidInput`, naming the unit and scenario. In stochastic `domains`, `-1` and codes absent from `domain_destinations` may route to any destination.

## Errors

All exceptions inherit from `ms.MineschedulingError`:

- `ms.InvalidInput` (also `ValueError`): bad shapes, non-finite inputs, precedence cycles, odd cycles in `colour_primary_secondary_stopes`, unsupported `__minetypes__` protocol version, CRS or length-unit clash, unaggregated sub-blocks, or estimated memory above `max_memory_bytes`.
- `ms.MissingColumn` (subclass of `InvalidInput`): an attribute named by a destination, capacity, or blending rule is missing, or a `RateEntry` filter matches no activity.
- `ms.InfeasibleSchedule` (also `RuntimeError`): hard capacity, blending, or parent-period target violated. Inspect `.period`, `.row`, `.violation`, and (for short-term pre-solve shortfalls) `.required` and `.available`.
- `ms.SolverError` (also `RuntimeError`): numerical breakdown in simplex or a failed post-solve balance check.

Read the exception message and attributes before changing constraints or solver settings.

## Saving

Every config and result class supports `to_json()` / `from_json()` and standard `pickle`. Every schedule result, `PeriodReport`, and `Table` implements `__minetypes__()` (kind `"table"`) and `__arrow_c_stream__()`, plus `to_pandas()`, `to_polars()`, and `to_pyarrow()` when those optional packages are installed. `OpenPitScheduleResult.to_block_model(base)` returns a new kind `"block_model"` dict with `period`, `destination`, and `expected_extraction_time` added, leaving `base` untouched.

## Data

`ms.datasets.synthetic_section(nx, nz, ...)` builds a seeded regular copper block model dict (`density` in `t/m3`, `cu` in `%`), and `ms.datasets.cone_arcs(count)` builds 1-block-step 45-degree slope precedence arcs. Use these for offline tests and reproducers instead of hand-typing arrays.

## Write it fast

Correct `minescheduling` code runs slowly when you feed a large model into a monolithic branch-and-bound solve or duplicate realization arrays in Python.

### Keep exact thresholds and window caps bounded

Branch and bound runs over the full problem whenever `N * T <= exact_threshold_block_periods` (or `exact_threshold_stope_periods` / `exact_threshold_unit_periods`). Raise that threshold only on small verification instances. On large models, leave the threshold and `max_window_free_vars` bounded so Bienstock-Zuckerberg, the rounding portfolio, and the local search handle the scale; window MIPs run only where they fit a work budget proportional to `N * T`.

### Filter open-pit models to the pit envelope

Trim air and deep waste blocks outside the ultimate pit before calling `schedule_openpit_dbs` or `schedule_openpit_stockpiles_blending`. The time-expanded closure graph scales with `N * T` nodes and `E * T` arcs, so masking blocks outside the pit cuts both memory and pricing work.

### Stream large stochastic realizations in chunks

Pass `chunk_supplier` yielding `ms.RealizationChunk` objects with `chunk_blocks` sized to fit memory instead of building one dense `(N, S)` matrix per attribute in Python. Reductions sum in fixed unit order, so chunk size never changes the schedule.

### Pass contiguous arrays or `__minetypes__` views

Pass a `__minetypes__` object directly or C-contiguous `float64`/`int32`/`uint32` NumPy arrays. Non-contiguous slices copy at the boundary or fail validation.

### Respect the memory budget

`max_memory_bytes` defaults to 70% of available physical RAM and fails fast before allocation. Override it only with a deliberate machine budget.

### Do not promise a speed

Report a runtime only after running and timing the code on the same machine and session. Otherwise state "not measured".

## Hand it to a sibling

`minescheduling` is one of a family of standalone libraries for mining and geoscience at https://github.com/cratongen. None imports another. They exchange objects through `__minetypes__` (version 1), tables through Arrow, and arrays through NumPy.

| Library | Import | What it does |
| --- | --- | --- |
| boitata | `import boitata as bt` | Geostatistics: drill holes, compositing, block models, variograms, kriging, simulation |
| segyrs | `import segyrs` | Read, write and slice SEG-Y files, including files larger than memory |
| transiograms | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms and categorical simulation |
| wireframes | `import wireframes as wf` | Solids, surfaces and strings: read, write, measure and combine |
| geophysics | `import geophysics as gp` | Forward geophysical simulation: gravity, magnetics, seismic, electrical and EM |
| mineplanning | `import mineplanning as mp` | Block value, pits, pushbacks, stopes and pit design |
| minescheduling | `import minescheduling as ms` | Open-pit and underground production scheduling |
| orebodies | `import orebodies as ob` | Seeded synthetic deposits with a known truth, drilling, blastholes and reconciliation |

What crosses the protocol boundary:

| Direction | `kind` | Where |
| --- | --- | --- |
| Read | `block_model`, `grid` | `block_model=` on open-pit, stockpile, stochastic, and short-term schedulers |
| Read | `table` | `attributes=`, `polygons_table=`, `stope_table=`, `dev_table=`, `stope_attributes=` |
| Read | `polylines` | `dev_table=` on `schedule_underground_activities` |
| Write | `table` | Every schedule result, `PeriodReport`, `activity_gantt_table`, `Table` (also `__arrow_c_stream__`) |
| Write | `block_model` | `OpenPitScheduleResult.to_block_model(base)` |

### orebodies

Pass an `orebodies` truth grid (or an estimated grid on the same layout) as a plain dict or `__minetypes__` object directly to `schedule_openpit_dbs`:

```python
import minescheduling as ms
import numpy as np
import orebodies as ob

origin, size, count = (0.0, 0.0, 160.0), (40.0, 40.0, 20.0), (8, 8, 4)
grid = ob.OrogenicGold(20261112).blocks(origin, size, count)
model = {
    "origin": origin,
    "size": size,
    "count": count,
    "columns": {name: np.asarray(grid.column(name)) for name in grid.columns},
    "units": {name: unit for name, unit in zip(grid.columns, grid.units) if unit},
}
horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="au",
        recovery=0.9,
        net_price=60.0,
        processing_cost_per_t=25.0,
        mining_cost_per_t=3.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[1.0e6] * 3)]
arcs = ms.datasets.cone_arcs(count)
schedule = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=0)
assert schedule.verify_balance() <= 1e-9
assert schedule.npv <= schedule.lp_upper_bound + 1e-6
```

### mineplanning

`mineplanning` builds slope precedence graphs, ultimate pits, pushbacks, stope selections, and development layouts. Pass `graph.arcs` and the same `block_model` (or stope/development `Table` objects) straight into `minescheduling`:

```python
import mineplanning as mp
import minescheduling as ms
import numpy as np

model = ms.datasets.synthetic_section(8, 4, ny=4, seed=7)
n = int(np.prod(model["count"]))
slopes = mp.SlopeSectorTable([mp.SlopeSectorRow(0, 0.0, 45.0, 10.0, 0.0, 0.0)])
graph = mp.build_slope_precedence(
    model, slopes, domain=np.zeros(n, dtype=np.int32), max_bench_span=1, use_ramp_allowance=False
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.0),
        mp.Destination(
            "mill", grade_attr="cu", price=40.0, recovery=0.88, mining_cost_per_t=2.0, processing_cost_per_t=12.0
        ),
    ]
)
pit = mp.solve_ultimate_pit(model, graph, econ)
horizon = ms.Horizon([1.0] * 3, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[1.0e5] * 3)]
sched = ms.schedule_openpit_dbs(graph.arcs, horizon, destinations, capacities, block_model=model, seed=7)
assert sched.verify_balance() <= 1e-9
assert sched.npv <= sched.lp_upper_bound + 1e-6
print(int(pit.mask.sum()), int((sched.period >= 0).sum()))
```

### boitata and transiograms

Pass a `boitata` regular or masked block model directly as `block_model=` via `__minetypes__()`. For `schedule_stochastic`, pass simulated grade realizations as `<attr>_0` .. `<attr>_<S-1>` columns or `(N, S)` float64 arrays, and pass categorical domain realizations from `transiograms` as `(N, S)` int32 arrays alongside `domain_destinations`.

### wireframes, segyrs, and geophysics

`minescheduling` does not read meshes, seismic volumes, or potential fields directly. Clip solids into block fractions or stope reserve tables in `mineplanning` / `wireframes` first, then pass the resulting `block_model` or `table`.

## Before you report a result

Run the code and assert the schedule invariants before quoting any NPV, tonnage, or grade:

```python
import minescheduling as ms
import numpy as np

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
res = ms.schedule_openpit_dbs(
    arcs,
    ms.Horizon([1.0] * T, discount_rate=0.10),
    destinations,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)],
    block_model=model,
    seed=7,
)
assert res.verify_balance() <= 1e-9
assert res.npv <= res.lp_upper_bound + 1e-6
table = res.period_table()
assert np.allclose(table["mill_tonnes"] + table["waste_tonnes"], table["mined_tonnes"])
```

- **Mass and metal balance:** call `res.verify_balance()` (open-pit DBS, stockpiles) or `res.verify()` (underground activity, underground strategic, stochastic, short-term) and check `report.balance_error <= 1e-9` from `ms.summarize_period_schedule`.
- **Optimality bound:** report `method`, `lp_upper_bound`, and `gap_rel` alongside `npv` (or `objective`).
- **Provenance:** report the `seed`, horizon period lengths, discount rate, capacity limits, and units.

---
name: minescheduling
description: Production scheduling for open-pit and underground mines in Python with `minescheduling` (`import minescheduling as ms`). Use when writing or reviewing code for direct block scheduling (DBS), SMU reblocking, schedule-driven pushback phases, Lane cut-off grade optimization, grade-binned stockpiles and head-grade blending, waste dump haulage scheduling, open-pit to underground transition depth optimization, underground activity Gantt or strategic stope/level scheduling, two-stage stochastic scheduling with period CVaR, short-term calendar scheduling, period reporting, or schedule plots, even if the user never names `minescheduling`. Use `mineplanning` for pit, stope, or dump geometry design and `boitata` for geostatistics.
---

# minescheduling

Import `minescheduling` as `ms`. It requires Python 3.11 or newer, with NumPy as its only runtime dependency. Plotting lives in `minescheduling.plot` (`pip install 'minescheduling[plot]'`).

```python
import minescheduling as ms
```

## Scope and sibling boundaries

`minescheduling` owns time-indexed production scheduling, routing, cut-off optimization, transition depth studies, and period balance reporting. It belongs to the eight-library `cratongen` family; no library imports another, and they exchange data via `__minetypes__` version 1, Arrow, and NumPy.

| Library | Import | Owns |
| --- | --- | --- |
| `boitata` | `import boitata as bt` | Geostatistics: drill holes, compositing, block models, variograms, kriging, simulation |
| `geophysics` | `import geophysics as gp` | Forward geophysical modeling: gravity, magnetics, seismic, electrical, EM |
| `mineplanning` | `import mineplanning as mp` | Block value, slope precedence, ultimate pits, pushbacks, stope and dump geometry |
| `minescheduling` | `import minescheduling as ms` | Open-pit, underground, stockpile, transition, stochastic, and short-term scheduling |
| `orebodies` | `import orebodies as ob` | Seeded synthetic deposits with known truth, drilling, blastholes, and reconciliation |
| `segyrs` | `import segyrs` | Reading, writing, and slicing SEG-Y seismic files, including out-of-core volumes |
| `transiograms` | `import transiograms as tg` | Markov chains, hidden Markov models, transiograms, and categorical simulation |
| `wireframes` | `import wireframes as wf` | Solids, surfaces, and strings: reading, writing, measuring, and boolean operations |

## Task-to-API routing

Pick the scheduling task, then call the matching function and inspect its result class.

| Task | Functions | Configs | Result |
| --- | --- | --- | --- |
| Direct block scheduling (parent blocks) | `ms.schedule_openpit_dbs` | `Horizon`, `DestinationRule`, `CapacityLimit` | `OpenPitScheduleResult` |
| Large SMU pit (keep SMU selectivity) | `ms.reblock_smus`, `ms.schedule_reblocked_units` | `Horizon`, `DestinationRule`, `CapacityLimit` | `ReblockedUnits`, `OpenPitScheduleResult` |
| Pushback phases and design benchmark | `ms.generate_schedule_phases`, `ms.schedule_phase_benches`, `ms.benchmark_designed_phases` | `Horizon`, `DestinationRule`, `CapacityLimit` | `PhaseDesignResult`, `OpenPitScheduleResult`, `PhaseBenchmarkResult` |
| Cut-off grade policy (Lane and exact DP) | `ms.optimize_lane_cutoffs` | `LaneConfig` | `LaneCutoffSchedule` |
| Stockpiles, routing, and blending | `ms.stockpile_bin_edges`, `ms.schedule_openpit_stockpiles_blending` | `StockpileSpec`, `BlendingConstraint` | `StockpileScheduleResult` |
| Waste dump lift progression and haulage | `ms.schedule_waste_dumps` | `lifts`, `full_by`, `stockpile` arrays | `DumpScheduleResult` |
| Open-pit to underground transition depth | `ms.optimize_transition_depth` | `Horizon`, `DestinationRule`, `TargetDeviationRow` | `TransitionStudyResult` |
| Underground activity Gantt scheduling | `ms.colour_primary_secondary_stopes`, `ms.schedule_underground_activities` | `RateEntry`, `UndergroundCapacity` | `UndergroundActivityScheduleResult` |
| Underground strategic stopes and levels | `ms.schedule_underground_strategic` | `LevelOpeningSpec`, `UndergroundCapacity`, `StockpileSpec` | `UndergroundStrategicScheduleResult` |
| Two-stage stochastic and period CVaR | `ms.schedule_stochastic`, `ms.evaluate_fixed_schedule`, `ms.aggregate_smu_realizations`, `ms.schedule_reblocked_stochastic` | `TargetDeviationRow`, `PeriodCvarConfig`, `RealizationChunk` | `StochasticScheduleResult`, `UnitRealizations` |
| Short-term bucket and equipment schedule | `ms.schedule_shortterm` | `AvailabilityCalendar`, `EquipmentRateLimit`, `ParentPeriodTarget` | `ShortTermScheduleResult` |
| Period reports, Gantt tables, and plots | `ms.summarize_period_schedule`, `ms.activity_gantt_table`, `minescheduling.plot` (`plot_period_tonnage_grade`, `plot_stockpile_inventory`, `plot_cumulative_npv`, `plot_underground_gantt`) | `PeriodReport`, `Table` | `PeriodReport`, `Table`, `(Figure, Axes)` |
| Built-in fixtures and MineLib loader | `ms.datasets` (`porphyry_cu_au`, `orogenic_au_vein_schedule`, `deep_porphyry_transition`, `synthetic_section`, `cone_arcs`, `load_minelib`) | `seed`, `scale` | dict, `ndarray` |

Read [references/api-catalog.md](references/api-catalog.md) when you need the full symbol inventory, error classes, dataset keys, plotting arguments, or serialization and Arrow/DataFrame export details.

## Conventions and silent-failure traps

### `DestinationRule.net_price` unit scaling (the 100x NPV trap)

`DestinationRule` has no `grade_scale` parameter. A `"mill"` or `"leach"` rule values a block of `t` tonnes and grade `g` as `t * (g * recovery * net_price - processing_cost_per_t - mining_cost_per_t)`. Scale `net_price` to one unit of `metal_attribute` times one tonne.

| Grade column unit | Example net metal price | `net_price` to pass | Mistake if unscaled |
| --- | --- | --- | --- |
| `%` (1% * 1 t = 0.01 t metal) | `$8,550/t Cu` (`$9,200 - $650` TC/RC) | `85.50` | `8550.0` inflates revenue 100x |
| `g/t` or `ppm` (1 g/t * 1 t = 1 g metal) | `$90/g Au` (~`$2,800/oz`) | `90.0` | `2800.0` inflates 31.1x; `$90e6/t` inflates 1e6x |
| Mass fraction (0.008 = 0.8% Cu) | `$8,550/t Cu` | `8550.0` | `85.50` shrinks revenue 100x |

When converting `mineplanning.Destination(price, selling_cost, grade_scale)` to `ms.DestinationRule`, compute `net_price = (price - selling_cost) * grade_scale`. Apply the same `(grade_unit * tonne)` basis to `LaneConfig` (`price`, `selling_cost`, `refining_capacity_py`, so `95,000 t/yr Cu` with `%` grades is `95000.0 * 100.0`) and to `"metal:<attr>"` limits in `CapacityLimit` and `TargetDeviationRow`.

### Geometry, precedence, missing values, and solver rules

- **Precedence arcs are `[succ, pred]`.** Row `(i, j)` means unit `i` waits for unit `j` (zero-based `[0, N)`). Cycles raise `ms.InvalidInput` and list the cycle nodes.
- **Grid order matches `cratongen`.** `origin` is the minimum corner of `(0, 0, 0)`, `count = (nx, ny, nz)`, linear index is `ix + nx * (iy + ny * iz)`, and 3D views have shape `(nz, ny, nx)`. Pass `"regular"` or `"masked"` models; `"subblocked"` and rotated models raise `ms.InvalidInput`. Density must be in `t/m3` (`0.0` or `NaN` marks air).
- **Unmined entries carry `-1`.** Unmined blocks, stopes, and unopened levels use `-1` for period and destination. Unavailable CPM times (`early_start`, `late_start`, `total_float`) are `NaN`. Continuous realizations in `schedule_stochastic` reject `NaN` or negative grades with `ms.InvalidInput`.
- **Hard bounds fail loud.** An unsatisfied hard `CapacityLimit` lower bound or hard `BlendingConstraint` (`soft_penalty_per_unit=None`) raises `ms.InfeasibleSchedule` naming `.period`, `.row`, and `.violation`. Pass `soft_penalty_per_unit` or use `TargetDeviationRow` for soft penalties.
- **Cure lags in days round up.** `stope_cure_lag_days` converts via `ceil(days / (365.25 * min(horizon.period_years)))`. In `schedule_shortterm`, pass integer `arc_lag_buckets`.
- **Import `minescheduling.plot` explicitly.** `import minescheduling as ms` does not load matplotlib; use `import minescheduling.plot as ms_plot`.
- **Determinism holds across threads.** Pass an integer `seed`. Branch and bound stops on `node_limit`, never wall-clock time.

## Verified end-to-end recipes

### 1. Open-pit DBS, SMU reblocking, phases, stockpiles, and plots

```python
import pathlib, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import minescheduling.plot as ms_plot

T = 3
model = ms.datasets.synthetic_section(8, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.88, net_price=85.50, processing_cost_per_t=30.0, mining_cost_per_t=2.85),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.85),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[25000.0] * T)]

dbs = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=7)
units = ms.reblock_smus(model, destinations, factor=(2, 1, 2))
reblocked = ms.schedule_reblocked_units(units, ms.datasets.cone_arcs(units.unit_count), horizon, capacities, seed=7)
phases = ms.generate_schedule_phases(dbs, arcs, block_model=model, num_phases=2, min_mining_width_m=20.0, min_pushback_width_m=20.0)
panels = ms.schedule_phase_benches(phases.phase_id, arcs, horizon, destinations, capacities, block_model=model, seed=7)
pile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=0.5)
routed = ms.schedule_openpit_stockpiles_blending(
    arcs, horizon, destinations, [pile], capacities, [ms.BlendingConstraint("mill", "cu", min_grade=0.3)], block_model=model, seed=7
)
report = ms.summarize_period_schedule(routed)

assert dbs.verify_balance() <= 1e-9 and reblocked.verify_balance() <= 1e-9 and routed.verify_balance() <= 1e-9
assert routed.v_bin <= routed.v_true_of_binned_plan <= routed.v_bin + routed.delta_v_bound + 1e-6
assert report.balance_error <= 1e-9 and dbs.npv <= dbs.lp_upper_bound + 1e-6 and panels.npv <= dbs.lp_upper_bound + 1e-6

with tempfile.TemporaryDirectory() as tmp:
    for fn, name in ((ms_plot.plot_period_tonnage_grade, "tonnage.png"), (ms_plot.plot_stockpile_inventory, "sp.png"), (ms_plot.plot_cumulative_npv, "npv.png")):
        fig, _ = fn(report)
        fig.savefig(pathlib.Path(tmp) / name)
        plt.close(fig)
```

### 2. Open-pit to underground transition depth study

```python
import minescheduling as ms

tr = ms.datasets.deep_porphyry_transition(seed=7, n_realisations=4)
T = tr["horizon"].num_periods
op_rows = [ms.TargetDeviationRow("op_mine", "total_tonnes", upper=[tr["op_cap_tpy"]] * T, surplus_penalty=10.0)]
ug_rows = [ms.TargetDeviationRow("ug_mine", "total_tonnes", upper=[tr["ug_cap_tpy"]] * T, surplus_penalty=30.0)]

study = ms.optimize_transition_depth(
    tr["tonnes"], tr["realizations"], tr["arcs"], tr["shell"], tr["pillars"],
    tr["transition_capital"], tr["transition_periods"], tr["stope_of_block"],
    tr["horizon"], tr["destinations"], op_rows, ug_rows,
    block_cost=tr["block_cost"], stope_cost=tr["stope_cost"],
    stope_precedence_arcs=tr["stope_precedence_arcs"], stope_arc_lag_periods=tr["stope_arc_lag_periods"],
    seed=7,
)
assert study.verify() <= 1e-9
assert study.expected_npv[study.best_candidate] == study.expected_npv.max()
assert len(study.table()) == study.num_candidates
```

### 3. Underground strategic and activity scheduling with Gantt plot

```python
import pathlib, tempfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import minescheduling.plot as ms_plot

ug = ms.datasets.orogenic_au_vein_schedule(seed=7, n_levels=3)
st, act = ug["strategic"], ug["activity"]
strat = ms.schedule_underground_strategic(
    st["horizon"], st["levels"], st["destinations"], st["capacities"],
    stope_level=st["stope_level"], stope_tonnes=st["stope_tonnes"], stope_attributes=st["stope_attributes"],
    stope_mining_cost_per_t=st["stope_mining_cost_per_t"], stope_backfill_m3=st["stope_backfill_m3"],
    stope_backfill_cost_per_m3=st["stope_backfill_cost_per_m3"], stope_drive_metres=st["stope_drive_metres"],
    stope_cure_lag_days=st["stope_cure_lag_days"], shared_stope_faces=st["shared_stope_faces"],
    vertical_stope_arcs=st["vertical_stope_arcs"], destination_limits=[st["mill_limit"]],
    drive_cost_per_m=st["drive_cost_per_m"], seed=7,
)
activity = ms.schedule_underground_activities(act["horizon"], act["rates"], act["capacities"], **act["dev"], **act["stopes"], seed=7)
gantt = ms.activity_gantt_table(activity)
assert strat.verify() <= 1e-9 and activity.verify() <= 1e-9 and strat.npv <= strat.lp_upper_bound + 1e-6 and len(gantt) > 0

with tempfile.TemporaryDirectory() as tmp:
    fig, _ = ms_plot.plot_underground_gantt(gantt)
    fig.savefig(pathlib.Path(tmp) / "gantt.png")
    plt.close(fig)
```

### 4. Two-stage stochastic CVaR and short-term calendar reconciliation

```python
import minescheduling as ms
import numpy as np

bundle = ms.datasets.porphyry_cu_au(seed=7, scale="stochastic", n_periods=3, n_realisations=4)
T = bundle["horizon"].num_periods
rows = [
    ms.TargetDeviationRow("mining", "total_tonnes", upper=[bundle["meta"]["mine_cap_tpy"]] * T, surplus_penalty=8.0),
    ms.TargetDeviationRow("mill", "ore_tonnes:mill", upper=[bundle["meta"]["mill_cap_tpy"]] * T, surplus_penalty=15.0),
]
stoch = ms.schedule_stochastic(
    bundle["meta"]["n_blocks"], 4, bundle["arcs"], bundle["horizon"], bundle["destinations"], rows,
    tonnes=bundle["realisations"]["tonnes"], realizations={"cu": bundle["realisations"]["cu"]},
    period_cvar=ms.PeriodCvarConfig(alpha=0.25, weight=0.2), seed=7,
)
s_rep = ms.summarize_period_schedule(stoch, destinations=bundle["destinations"])
assert stoch.verify() <= 1e-9 and stoch.objective <= stoch.lp_upper_bound + 1e-6 and s_rep.balance_error <= 1e-9

cal = ms.AvailabilityCalendar(["M1", "M2"], [720.0, 720.0], [0, 0], resource_availability={"shovel": [0.9, 0.85]})
short = ms.schedule_shortterm(
    np.array([[1, 0], [2, 1]]), cal, [bundle["destinations"][0], bundle["destinations"][-1]],
    [ms.EquipmentRateLimit("shovel", "total_tonnes", 200.0)],
    tonnes=[40000.0, 40000.0, 30000.0], attributes={"cu": [0.2, 0.7, 0.5]},
    parent_targets=[ms.ParentPeriodTarget(0, np.ones(3, dtype=bool))], seed=7,
)
assert short.verify() <= 1e-9
```

## Before you report a result

Assert the schedule invariants before quoting any NPV, tonnage, head grade, or transition depth.

```python
import minescheduling as ms
import numpy as np

model = ms.datasets.synthetic_section(8, 4, seed=7)
dests = [
    ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.88, net_price=85.5, processing_cost_per_t=30.0, mining_cost_per_t=2.85),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.85),
]
res = ms.schedule_openpit_dbs(
    ms.datasets.cone_arcs(model["count"]), ms.Horizon([1.0] * 3, discount_rate=0.10), dests,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[25000.0] * 3)], block_model=model, seed=7,
)
rep = ms.summarize_period_schedule(res)
tbl = res.period_table()
assert res.verify_balance() <= 1e-9 and res.npv <= res.lp_upper_bound + 1e-6 and rep.balance_error <= 1e-9
assert np.allclose(tbl["mill_tonnes"] + tbl["waste_tonnes"], tbl["mined_tonnes"])
```

Report four items with every schedule:
1. **Balance residual:** `verify_balance() <= 1e-9` (open-pit DBS, reblocking, stockpiles) or `verify() <= 1e-9` (transition, underground, stochastic, short-term, dumps) plus `report.balance_error <= 1e-9`.
2. **Optimality gap:** `method`, `lp_upper_bound`, and `gap_rel` next to `npv` or `objective`.
3. **Provenance:** `seed`, period lengths, discount rate, capacity limits, and `net_price` unit basis.
4. **Runtime:** state `"not measured"` unless you timed the run in this session.

## Performance and memory guardrails

- **Keep exact MIP thresholds bounded.** Leave `exact_threshold_block_periods`, `exact_threshold_stope_periods`, `exact_threshold_unit_periods`, and `max_window_free_vars` at defaults on large pits so Bienstock-Zuckerberg, TopoSort rounding, and local search handle scale.
- **Trim air and out-of-pit blocks.** Pass `in_pit=pit.mask` to `reblock_smus` or mask blocks outside the ultimate pit before DBS or stockpile scheduling; graph size scales with `N * T` nodes and `E * T` arcs.
- **Stream large realization sets.** Pass `chunk_supplier` yielding `ms.RealizationChunk` objects (or `aggregate_smu_realizations` over chunks) instead of dense `(N, S)` matrices in Python. Chunk size does not change the schedule.
- **Pass contiguous arrays or `__minetypes__` views.** Avoid Python loops over blocks; respect `max_memory_bytes` (default 70% RAM).

## Cross-library `__minetypes__` handoffs

| Direction | `kind` | Accepted or returned by |
| --- | --- | --- |
| Read | `block_model`, `grid` | `block_model=` on open-pit, reblocking, stockpile, stochastic, and short-term schedulers |
| Read | `table` | `attributes=`, `polygons_table=`, `stope_table=`, `dev_table=`, `stope_attributes=` |
| Read | `polylines` | `dev_table=` on `schedule_underground_activities` |
| Write | `table` | Every schedule result, `PeriodReport`, `activity_gantt_table`, `Table` (plus `__arrow_c_stream__`) |
| Write | `block_model` | `OpenPitScheduleResult.to_block_model(base)` |

### `orebodies` to `minescheduling` (direct `__minetypes__`)

`orebodies.TruthGrid` carries `__minetypes__()` (`kind="grid"`, `density` in `t/m3`, `au` in `g/t`). Pass `grid` directly to `block_model=`:

```python
# sibling: orebodies
import minescheduling as ms
import orebodies as ob

origin, size, count = (0.0, 0.0, 160.0), (40.0, 40.0, 20.0), (8, 8, 4)
grid = ob.OrogenicGold(20261112).blocks(origin, size, count)
dests = [
    ms.DestinationRule("mill", "mill", metal_attribute="au", recovery=0.90, net_price=90.0, processing_cost_per_t=25.0, mining_cost_per_t=3.0),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
]
sched = ms.schedule_openpit_dbs(
    ms.datasets.cone_arcs(count), ms.Horizon([1.0] * 3, discount_rate=0.10), dests,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[1.0e6] * 3)], block_model=grid, seed=0,
)
assert sched.verify_balance() <= 1e-9 and sched.npv <= sched.lp_upper_bound + 1e-6
```

### `mineplanning` to `minescheduling` (slope graph and unit-matched economics)

```python
# sibling: mineplanning
import mineplanning as mp
import minescheduling as ms
import numpy as np

model = ms.datasets.synthetic_section(8, 4, ny=4, seed=7)
n = int(np.prod(model["count"]))
graph = mp.build_slope_precedence(
    model, mp.SlopeSectorTable([mp.SlopeSectorRow(0, 0.0, 45.0, 10.0, 0.0, 0.0)]),
    domain=np.zeros(n, dtype=np.int32), max_bench_span=1, use_ramp_allowance=False,
)
mp_mill = mp.Destination("mill", grade_attr="cu", price=9200.0, selling_cost=650.0, grade_scale=0.01, recovery=0.88, mining_cost_per_t=2.85, processing_cost_per_t=15.5)
pit = mp.solve_ultimate_pit(model, graph, mp.EconomicModel([mp.Destination("waste", kind="waste", mining_cost_per_t=2.85), mp_mill]))
ms_dests = [
    ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=mp_mill.recovery, net_price=(mp_mill.price - mp_mill.selling_cost) * mp_mill.grade_scale, processing_cost_per_t=mp_mill.processing_cost_per_t, mining_cost_per_t=mp_mill.mining_cost_per_t),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.85),
]
sched = ms.schedule_openpit_dbs(
    graph.arcs, ms.Horizon([1.0] * 3, discount_rate=0.10), ms_dests,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[1.0e5] * 3)], block_model=model, seed=7,
)
assert sched.verify_balance() <= 1e-9 and int((sched.period >= 0).sum()) <= int(pit.mask.sum())
```

For `boitata` and `transiograms`, pass a `boitata` regular or masked block model straight to `block_model=`, simulated grades as `<attr>_0` .. `<attr>_<S-1>` columns or `(N, S)` float64 arrays, and `transiograms` domain realizations as `(N, S)` int32 arrays with `domain_destinations`. For `wireframes`, `segyrs`, and `geophysics`, convert solids or geophysical models into block columns or stope tables in `mineplanning` or `wireframes` first.

## Anti-patterns and live introspection

| Never do this | Do this instead |
| --- | --- |
| Pass `net_price=8550.0` when `cu` is in `%` | Scale to `(grade_unit * t)`: `net_price = (price - selling_cost) * grade_scale` (`85.50`) |
| Write precedence arcs as `[pred, succ]` | Always order arcs `[succ, pred]` (zero-based) |
| Access `minescheduling.plot` without importing it | Run `import minescheduling.plot as ms_plot` first |
| Unpack `orebodies` or `boitata` grids into manual dicts | Pass the `__minetypes__` object straight to `block_model=` |
| Report NPV without checking balance or LP gap | Assert `verify()` / `verify_balance() <= 1e-9` and print `method`, `lp_upper_bound`, `gap_rel` |
| Raise `exact_threshold_block_periods` on large pits | Keep defaults and use `reblock_smus` or `in_pit` trimming |

Inspect live signatures, exports, and the `.pyi` stub before calling an unfamiliar API:

```sh
python -c "import inspect, pathlib, minescheduling; print(minescheduling.__version__, pathlib.Path(minescheduling.__file__).with_name('_minescheduling.pyi')); print(inspect.signature(minescheduling.schedule_openpit_dbs))"
```

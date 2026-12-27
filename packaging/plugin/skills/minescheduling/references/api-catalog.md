# minescheduling API catalog

Lookup reference for every public export in `minescheduling`, `minescheduling.datasets`, and `minescheduling.plot`. Inspect exact keyword arguments live with `inspect.signature(ms.<fn>)` or `_minescheduling.pyi`.

## Version and error hierarchy

- `ms.__version__`: Installed package version string.
- `ms.MineschedulingError`: Base exception class for all library errors.
- `ms.InvalidInput` (subclass of `MineschedulingError`, `ValueError`): Invalid shapes, non-finite inputs, precedence cycles, odd cycles in `colour_primary_secondary_stopes`, unsupported `__minetypes__` protocol version, CRS or length-unit mismatch, unaggregated `"subblocked"` or rotated models, or estimated memory above `max_memory_bytes`.
- `ms.MissingColumn` (subclass of `InvalidInput`): Required attribute missing from a block model, table, or realization mapping, or an activity matching no `RateEntry`.
- `ms.InfeasibleSchedule` (subclass of `MineschedulingError`, `RuntimeError`): Hard capacity, blending, or parent-period target violated. Inspect `.period`, `.row`, `.violation`, and on short-term pre-solve shortfalls `.required` and `.available`.
- `ms.SolverError` (subclass of `MineschedulingError`, `RuntimeError`): Numerical simplex failure or failed post-solve balance check.

## Configuration objects

All configuration classes are immutable and support `to_json()`, `from_json()`, and `pickle`.

| Class | Purpose | Key arguments |
| --- | --- | --- |
| `ms.Horizon` | Period lengths and discounting | `period_years`, `discount_rate`, `geological_risk_rate=None`, `labels=None` |
| `ms.DestinationRule` | Processing or waste rule | `name`, `kind` (`"mill"`, `"leach"`, `"waste"`), `metal_attribute`, `recovery`, `net_price` (per grade unit * t), `processing_cost_per_t`, `mining_cost_per_t` |
| `ms.CapacityLimit` | Per-period hard upper/lower limits | `name`, `target` (`"total_tonnes"`, `"destination_tonnes:<name>"`, `"metal:<attr>"`), `upper`, `lower=None` |
| `ms.LaneConfig` | Lane cut-off economics and capacities | `price`, `selling_cost`, `milling_cost_per_t`, `mining_cost_per_t`, `fixed_cost_per_year`, `recovery`, `mining_capacity_tpy`, `milling_capacity_tpy`, `refining_capacity_py`, `discount_rate` |
| `ms.StockpileSpec` | Grade-binned stockpile definition | `name`, `binning_attribute`, `num_bins=4`, `bin_edges=None`, `edge_method="dp"`, `min_grade=None`, `max_grade=None`, `max_capacity_tonnes=None`, `holding_cost_per_t=0.0`, `reclaim_destinations=("mill",)`, `reclaim_cost_per_t=0.5` |
| `ms.BlendingConstraint` | Destination head-grade bounds | `destination`, `attribute`, `min_grade=None`, `max_grade=None`, `soft_penalty_per_unit=None` |
| `ms.RateEntry` | Underground activity rate rule | `filter_expr` (over `kind`, `level`, `id`, `quantity`), `rate_per_year` or `rate_per_period` |
| `ms.UndergroundCapacity` | Underground period limits | `development_metres`, `hoisting_tonnes`, `backfill_m3`, `max_active_stopes_per_level` |
| `ms.LevelOpeningSpec` | Underground level capital and order | `level_id`, `capital_cost`, `access_metres`, `predecessor_levels`, `max_levels_opened_per_period=None` |
| `ms.TargetDeviationRow` | Soft stochastic target or smoothing row | `name`, `kind` (`"total_tonnes"`, `"ore_tonnes:<dest>"`, `"metal:<attr>"`, `"grade:<dest>:<attr>"`, `"attribute:<attr>[:<dest>]"`), `lower`, `upper`, `shortfall_penalty`, `surplus_penalty`, `smooth=False` |
| `ms.PeriodCvarConfig` | Lower-tail CVaR on period cash flow | `alpha=0.1`, `weight=0.0`, `floor_per_period=None` |
| `ms.RealizationChunk` | Streamed chunk of consecutive units | `first_unit`, `tonnes`, `attributes`, `domains=None` |
| `ms.AvailabilityCalendar` | Short-term buckets and availability | `bucket_labels`, `bucket_hours`, `parent_period_index`, `resource_availability=None`, `discount_rate_annual=0.0` |
| `ms.EquipmentRateLimit` | Short-term hourly equipment limit | `resource_name`, `target` (`"total_tonnes"`, `"destination_tonnes:<name>"`, `"attribute:<name>"`, `"dev_metres"`, `"backfill_m3"`), `nominal_rate_per_hour`, `max_units_active=1` |
| `ms.ParentPeriodTarget` | Long-term to short-term reconciliation | `parent_period`, `unit_mask`, plus optional destination tonnes and metal targets |

## Schedulers, optimizers, and results

### Open-pit, phases, reblocking, and waste dumps

- `ms.schedule_openpit_dbs` -> `ms.OpenPitScheduleResult`: Direct block scheduling via Bienstock-Zuckerberg LP, TopoSort rounding (optional `toposort_variants`, `capacity_probing`, `diamond_cuts`), local search, and bounded MIP. Result methods: `period_table()`, `table()`, `to_block_model(base)`, `verify_balance()`.
- `ms.reblock_smus` -> `ms.ReblockedUnits`: Aggregates SMU blocks into coarser scheduling units while keeping SMU destination splits. Methods: `unit_model()`, `unit_arcs(arcs)`, `to_smus(arr)`, `verify_balance()`.
- `ms.schedule_reblocked_units` -> `ms.OpenPitScheduleResult`: Schedules `ReblockedUnits` on unit-lattice precedence arcs and maps periods back to SMUs.
- `ms.generate_schedule_phases` -> `ms.PhaseDesignResult`: Clusters expected extraction times into nested pushback phases with `min_mining_width_m` and `min_pushback_width_m` (morphological opening or `exact_width_mip=True`).
- `ms.schedule_phase_benches` -> `ms.OpenPitScheduleResult`: Schedules `(phase, bench)` panels with `bench_lag` and optional `bin_sequence`.
- `ms.benchmark_designed_phases` -> `ms.PhaseBenchmarkResult`: Benchmarks designed schedule-driven phases (`v_sd`, `v_lp_design`) against designed nested-shell phases (`v_ns`, `v_lp_design_ns`) and reports `design_effect`.
- `ms.schedule_waste_dumps` -> `ms.DumpScheduleResult`: Places fixed pit waste volumes into dump blocks with `lifts`, `full_by` deadlines, rehandle stockpiles, and objectives `"work"`, `"balance"`, `"weighted"`, or `"productivity"`. Call `verify()` and `table()`.

### Cut-off grades, stockpiles, and blending

- `ms.optimize_lane_cutoffs` -> `ms.LaneCutoffSchedule`: Exact backward DP and Lane fixed-point cut-off policies over ordered reserve stages. Exposes `npv_dp`, `npv_lane_fixed_point`, `npv_lane_one_pass`, `npv_breakeven`, `limiting_cutoffs`, and `table()`.
- `ms.stockpile_bin_edges`: Returns `(edges, proxy)` minimizing `sum_j h_j m_j` via `"dp"` or `"quantile"`.
- `ms.schedule_openpit_stockpiles_blending` -> `ms.StockpileScheduleResult`: Joint routing across destinations, grade-binned stockpiles, and head-grade blending, with optional `toposort_variants`, `restricted_milp`, and `run_mixing_pass=True`. Check `v_bin <= v_true_of_binned_plan <= v_bin + delta_v_bound`, `verify_balance()`, and `table()`.

### Open-pit to underground transition

- `ms.optimize_transition_depth` -> `ms.TransitionStudyResult`: Evaluates nested candidate pit shells `0..W-1` with `crown_pillars`, `transition_capital`, `transition_periods`, and `stope_of_block` under grade realizations. Exposes `best_candidate`, `expected_npv`, `npv_by_scenario`, `stope_status`, `balance`, `op_units(z)`, `ug_units(z)`, `op_schedule(z)`, `ug_schedule(z)`, `table()`, and `verify()`.

### Underground scheduling

- `ms.colour_primary_secondary_stopes`: Two-colours `shared_faces` into primary/secondary boolean flags; raises `InvalidInput` listing cycle stopes on odd cycles.
- `ms.schedule_underground_activities` -> `ms.UndergroundActivityScheduleResult`: Schedules development segments, stope production, and backfill under rules P1 to P6 with `level_progression` (`"overhand"`, `"underhand"`, or per-pair sequence). Accepts `dev_table` (`table` or `polylines`), `stope_table`, and `precedence_arcs`. Exposes `start_period`, `finish_period`, `early_start`, `late_start`, `total_float`, `period_table()`, `table()`, and `verify()`.
- `ms.schedule_underground_strategic` -> `ms.UndergroundStrategicScheduleResult`: Multi-period stope mining, backfill, level opening, and coupled stockpile/blending routing. Exposes `stope_period`, `fill_period`, `level_open_period`, `routing`, `level_table()`, `period_table()`, `table()`, and `verify()`.

### Two-stage stochastic and short-term scheduling

- `ms.schedule_stochastic` -> `ms.StochasticScheduleResult`: First-stage extraction periods with second-stage destination recourse (`"recourse"`, `"first_stage"`, or `"both"`), soft `TargetDeviationRow` penalties, optional stockpiles, and `PeriodCvarConfig`. Exposes `objective`, `expected_npv`, `period_cvar`, `period_var`, `surplus(name)`, `shortfall(name)`, `row_quantity(name)`, `provenance`, `table()`, and `verify()`.
- `ms.evaluate_fixed_schedule` -> `ms.StochasticScheduleResult`: Evaluates a fixed period array across realizations (`method == "fixed"`).
- `ms.aggregate_smu_realizations` -> `ms.UnitRealizations`: Streams SMU realization chunks into `ReblockedUnits` sums per scenario. Call `verify_balance()`.
- `ms.schedule_reblocked_stochastic` -> `ms.StochasticScheduleResult`: Schedules `ReblockedUnits` against `UnitRealizations`; map back with `units.to_smus(res.period)`.
- `ms.schedule_shortterm` -> `ms.ShortTermScheduleResult`: Schedules blocks or `polygons_table` over `AvailabilityCalendar` buckets under `EquipmentRateLimit`, `BlendingConstraint`, and `ParentPeriodTarget` (`allow_partial_polygons=True` runs LP, `False` runs MIP). Exposes `extraction_fractions`, `routing_fractions`, `period_table()`, `table()`, and `verify()`.

## Reports, tables, and plotting

- `ms.summarize_period_schedule(schedule, *, destinations=None)` -> `ms.PeriodReport`: Builds a balanced period-by-period summary for open-pit, stockpile, underground strategic, short-term, or stochastic schedules (pass `destinations=` for `StochasticScheduleResult`). Check `report.balance_error <= 1e-9`.
- `ms.activity_gantt_table(schedule)` -> `ms.Table`: Builds Gantt bars (`activity`, `kind`, `level`, `start`, `finish`) from `UndergroundActivityScheduleResult`, `UndergroundStrategicScheduleResult`, or `ShortTermScheduleResult`.
- `ms.Table`: Immutable column table implementing `__minetypes__()` (`kind="table"`), `__arrow_c_stream__()`, `to_pandas()`, `to_polars()`, and `to_pyarrow()`. Every schedule result and `PeriodReport` supports the same exports plus `to_json()` / `from_json()` and `pickle`.

Import plotting explicitly with `import minescheduling.plot as ms_plot`:

| Function | Input | Draws |
| --- | --- | --- |
| `ms_plot.plot_period_tonnage_grade(report, *, grade_attribute=None, ax=None)` | `PeriodReport` or schedule | Stacked destination/stockpile tonnes with head-grade line |
| `ms_plot.plot_stockpile_inventory(report, *, stockpile_name=None, by_bin=True, ax=None)` | `PeriodReport` or stockpile schedule | Closing stockpile tonnes by period |
| `ms_plot.plot_cumulative_npv(report, *, show_lp_bound=True, ax=None)` | `PeriodReport` or schedule | Cumulative NPV, P10 to P90 band if present, and LP bound line |
| `ms_plot.plot_underground_gantt(ug_schedule, *, level_filter=None, ax=None)` | Underground/short-term schedule or Gantt `Table` | Horizontal activity bars grouped by level and kind |

## Datasets (`ms.datasets`)

- `ms.datasets.synthetic_section(nx, nz, *, ny=1, seed=0, ...)`: Compact regular copper block model dict (`density` in `t/m3`, `cu` in `%`).
- `ms.datasets.cone_arcs(count)`: 1-block-step 45-degree slope precedence arcs (`int64`, shape `(E, 2)`).
- `ms.datasets.porphyry_cu_au(seed=2026, *, scale="reblocked", n_periods=10, n_realisations=0)`: 3D Cu-Au porphyry LOM bundle (`scale` in `"reblocked"`, `"compact"`, `"stochastic"`) returning `model`, `arcs`, `horizon`, `destinations`, `capacities`, `attributes`, `lane_stages`, `meta`, and optional `realisations`.
- `ms.datasets.orogenic_au_vein_schedule(seed=2026, *, n_levels=5)`: Underground gold bundle with `strategic` (multi-year stope/level inputs), `activity` (24-month development/stope/fill inputs), and `meta`.
- `ms.datasets.deep_porphyry_transition(seed=2026, *, n_realisations=12)`: Ready-to-pass inputs for `ms.optimize_transition_depth` over 4 candidate pit bottoms (`90 m` to `270 m`).
- `ms.datasets.load_minelib(blocks_path, prec_path, *, upit_path=None)`: Parses user-supplied local MineLib `.blocks`, `.prec`, and optional `.upit` files (plain or `.gz`) into `block_ids`, `ijk`, `arcs`, `extra_columns`, `values`, and `meta`.

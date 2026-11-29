# minescheduling

`minescheduling` (`import minescheduling as ms`) schedules open-pit and
underground mines period by period. A Rust core does the work and Python calls
it. NumPy is the only required dependency, and the LP and MIP solvers are the
pure-Rust crates of the `mineplanning` workspace, with no C or C++ solver.

Release 0.1 covers strategic open-pit scheduling, cut-off policy, stockpiles
and blending, underground activity and strategic scheduling, two-stage
stochastic scheduling, short-term scheduling, period reports, and plots:

- `ms.Horizon` holds period lengths and end-of-period discount factors
  `(1 + d) ** -tau_t`.
- `ms.DestinationRule` values each block at a mill, leach, or waste
  destination, and every block takes its best destination.
- `ms.CapacityLimit` bounds mined tonnes, destination tonnes, or processed
  metal in each period, with optional hard lower limits.
- `ms.schedule_openpit_dbs` schedules every block. It reports the certified LP
  upper bound next to the schedule NPV, so you can read the optimality gap.
- `ms.generate_schedule_phases` turns the LP schedule into nested pushback
  phases that honour minimum mining and pushback widths.
- `ms.schedule_phase_benches` schedules the (phase, bench) panels of a phase
  design with a bench lag between pushbacks.
- `ms.optimize_lane_cutoffs` finds the cut-off policy of an ordered reserve
  under mining, milling, and refining capacities by an exact backward dynamic
  program, next to Lane's limiting and balancing cut-offs.
- `ms.schedule_openpit_stockpiles_blending` routes mined blocks to
  destinations and grade-binned stockpiles (`ms.StockpileSpec`) under
  head-grade limits (`ms.BlendingConstraint`). It reports the binned value,
  the true mixed value with its error bound, and LP upper bounds.
- `ms.schedule_underground_activities` schedules development segments, stope
  production, and backfill with finish-to-start lags, rate tables, period
  capacities, and primary/secondary stope sequencing. It also reports an LP
  upper bound next to the schedule NPV.
- `ms.schedule_underground_strategic` picks the period each stope is mined and
  backfilled and each level (`ms.LevelOpeningSpec`) opens, and routes the mined
  tonnes through destinations, stockpiles, and blending limits. Small models get a
  proven optimum; the LP upper bound sits next to the NPV.
- `ms.schedule_stochastic` fixes one extraction period per block or stope across
  grade realizations, routes each realization on its own, and maximizes expected
  discounted cash flow net of target deviation penalties, blended with the
  lower-tail CVaR of period cash flow (`ms.TargetDeviationRow`,
  `ms.PeriodCvarConfig`).
- `ms.schedule_shortterm` spreads the units of each long-term period over
  calendar buckets (`ms.AvailabilityCalendar`) under equipment rate limits
  (`ms.EquipmentRateLimit`), lagged precedence, and blending, and reconciles
  the buckets with their parent period (`ms.ParentPeriodTarget`).
- `ms.summarize_period_schedule` builds the period report of any schedule
  (`ms.PeriodReport`), and `ms.activity_gantt_table` its Gantt rows;
  `minescheduling.plot` draws them with matplotlib.
- `ms.colour_primary_secondary_stopes` alternates touching stopes between
  primary and secondary and names the stopes of any odd cycle.

## Inputs

A block model arrives as an object with `__minetypes__()` (protocol version 1,
kind `block_model` or `grid`), as a mapping with the same keys, or as raw
`coords`, `tonnes`, and attribute arrays. The origin is the minimum corner of
cell `(0, 0, 0)`, the linear cell index runs x fastest and z slowest, and 3D
columns are shaped `(nz, ny, nx)`. Lengths are metres and density is t/m3;
NaN or zero density marks air. Regular and masked layouts work. A sub-blocked
or rotated model raises `InvalidInput`. Attributes can also come from any
object of kind `table`.

Precedence is an integer array of shape `(E, 2)`: row `(i, j)` means block
`i` needs block `j` mined first or in the same period. A cycle raises
`InvalidInput` and names its blocks.

## Outputs

`OpenPitScheduleResult` is protocol kind `table` with one row per block and
exports to Arrow, polars, pandas, and pyarrow. `period_table()` gives tonnes
and metal by destination, cash flow, and discounted cash flow per period.
`to_block_model(base)` returns a new block model dict with the schedule
columns and leaves `base` alone. Every Rust-backed type supports
`to_json`/`from_json` and pickling. `StockpileScheduleResult` and
`LaneCutoffSchedule` are protocol kind `table` with one row per period and
per reserve step.

## Performance

Not measured. No benchmark has run yet.

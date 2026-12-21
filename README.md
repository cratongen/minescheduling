# minescheduling

`minescheduling` is a Rust-core, Python-exposed library for mine production scheduling.
It covers open-pit and underground scheduling with equal commitment from the
first milestone, and it has zero dependency on `boitata`.

## Documentation

The documentation site is <https://cratongen.github.io/minescheduling/>. It goes live once the
repository is public. For a local preview, run `mise run docs` and open
<http://127.0.0.1:8000>; `mise run docs-build` builds the site into `site/` with
`mkdocs build --strict` and then checks the theme.

## Agent plugin

Without help, a coding agent guesses at `minescheduling` calls. The plugin gives it the library's rules (precedence arc orientation, grid convention, hard bounds, cure lags, balance checks) and tells it to read signatures from the installed package, so the code it writes matches your version. One plugin serves Claude, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/minescheduling
/plugin install minescheduling@minescheduling
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/minescheduling
codex plugin add minescheduling@minescheduling
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/minescheduling/tree/main/packaging/plugin
```

## Development

```sh
mise install          # toolchains from mise.toml and rust-toolchain.toml
mise run build        # cargo build --workspace
mise run test         # cargo tests, maturin develop, pytest
mise run py:mineplanning  # build ../mineplanning into .venv so the open-pit chain test runs
mise run lint         # rustfmt --check, clippy -D warnings, ruff check and format --check
mise run verify       # lint, then test
mise run examples     # rerun examples/NN-*/*.py
mise run docs         # mkdocs serve
mise run docs-build   # mkdocs build --strict, then the theme check
mise run wheel        # release abi3 wheel in dist/
mise run sdist        # source distribution in dist/ (bundles mineplanning-core and mineplanning-solver)
mise run dist         # wheel and sdist in dist/
mise run test-wheel   # install dist/ wheel in a fresh Python 3.11 venv and run pytest outside the checkout
mise run dist:check   # twine check --strict and wheel/sdist content checks
```

Layout: `crates/core` (horizon, destinations, capacities, the Bienstock-Zuckerberg LP,
TopoSort rounding, local search, and balance checks), `crates/openpit` (direct block
and panel scheduling, phase generation, Lane cut-offs, grade-binned stockpiles, blending,
and SLP mixing), `crates/underground` (development and stope activity scheduling,
primary/secondary colouring, cure lags, and strategic stope/level scheduling),
`crates/stochastic` (two-stage stochastic scheduling with chunked realizations, recourse
routing, and period CVaR), `crates/shortterm` (calendar-bucket scheduling with
availability calendars and parent-period reconciliation), `crates/report` (period
summaries and activity Gantt tables), `crates/py` (`pyo3` bindings), `packaging/plugin`
(agent plugin), `python/minescheduling` (package, `.pyi` stub, `datasets`, `errors`,
`plot`), `python/tests`, `examples`, and `docs`.

## Ecosystem and data flow

`numpy` is the only required Python runtime dependency. `minescheduling` does
not import `boitata`, `transiograms`, or the `mineplanning` Python package.
Spatial and tabular objects cross the `cratongen` family through the
`__minetypes__` protocol (version 1) or as raw NumPy arrays. Accepted kinds are
`block_model`, `grid`, `table`, `mesh`, and `polylines`. Tables also expose
Arrow (`__arrow_c_stream__`). Scheduling operations are module-level functions.
At the Rust level, `minescheduling` depends on the pure-Rust solver crates
published from the `mineplanning` workspace (`mineplanning-core` and
`mineplanning-solver`: precedence graph and Tarjan cycle check, Hochbaum
pseudoflow maximum closure, simplex, and branch-and-bound), with no C or C++
solver dependency. The `pyo3` boundary reads protocol arrays with
`PyReadonlyArray` and builds its own views.

- **Block models**: a `block_model` protocol object (layout `regular`, `masked`,
  or `subblocked`) or raw NumPy arrays from `boitata` or `orebodies`. The grid
  rule is `origin = (x0, y0, z0)` at the minimum corner of cell `(0, 0, 0)`,
  linear cell index running $x$ fastest then $y$ then $z$ slowest
  ($p = i_x + n_x(i_y + n_y i_z)$), and 3D array views shaped `(nz, ny, nx)`.
- **Pits, phases, stopes, and development**: ultimate pits, pushback phase
  assignments, bench-phase panels, underground stope reserves and solids, and
  development centrelines or segment tables enter as protocol kinds
  `block_model`, `table`, `mesh`, and `polylines`, or as NumPy arrays from the
  sibling planning library (`../mineplanning`).
- **Equally probable realizations**: simulated grade realizations from `boitata`
  or `orebodies` and categorical lithology or facies realizations from
  `transiograms` (`../transiograms`) enter as `block_model` protocol columns
  (one 1D column per scenario) or as block-major arrays, including chunked
  stores, for stochastic production scheduling.

## Stack

- **Rust workspace**: `crates/core`, `crates/openpit`, `crates/underground`,
  `crates/stochastic`, `crates/shortterm`, `crates/report`, and `crates/py`,
  depending at the Rust crate level on `mineplanning-core` and
  `mineplanning-solver` (precedence graph, pseudoflow maximum closure, simplex,
  branch-and-bound) and using `rayon` for thread-count-independent parallelism.
- **Python bindings**: `pyo3` (`abi3-py311`) built with `maturin`. The boundary
  reads protocol arrays with `PyReadonlyArray` and builds its own views.
- **Runtime dependencies**: `numpy` is the only required runtime dependency.
  `matplotlib` is an optional extra (`pip install "minescheduling[plot]"`).
- **Tooling and testing**: `mise` for task execution and toolchain pinning, `uv`
  for Python environments, `pytest` and Rust unit tests for invariants, and
  `mkdocs` for documentation (a `criterion` benchmark harness is not built yet).

## Python API style

The Python package follows the family conventions:

- Flat top-level function exports under `import minescheduling as ms`, with
  keyword-only optional arguments and `.pyi` type stubs. Operations are
  functions in `minescheduling`.
- Functions accept a `__minetypes__` object of kind `block_model`, `grid`,
  `table`, or `polylines`, and they accept raw NumPy arrays. The `pyo3`
  boundary reads the arrays as read-only views. Period summaries and activity
  tables produce kind `table` (`__minetypes__` plus `__arrow_c_stream__`,
  `.to_polars()`, `.to_pandas()`, and `.to_pyarrow()`). `to_block_model`
  returns a kind `block_model` protocol dict and leaves the caller's object
  unchanged.
- All Rust-backed config and result types support `to_json()` / `from_json()`
  and `copyreg` pickle serialization.
- Errors inherit from a single base exception with `InvalidInput` and
  `MissingColumn` subclasses. A CRS or unit-label clash raises `InvalidInput`
  and names the key.
- Plotting functions in `minescheduling.plot` accept `ax=None`, create a figure
  when `ax` is omitted, and return `(fig, ax)`.

## Committed scope

### Open pit

1. **Life-of-mine strategic scheduling by period**:
   - Direct block scheduling (DBS) and phase-bench panel scheduling over multi-period
     horizons with mining and processing capacities, geometric slope precedence,
     vertical sinking-rate limits, and discounted cash flow (NPV) maximization.
   - Bienstock-Zuckerberg (BZ) LP relaxation decomposition with maximum-closure
     pricing on the time-expanded precedence graph, TopoSort threshold rounding,
     and multi-period window local-search repair, always reporting the LP upper
     bound and optimality gap.
   - TopoSort variant portfolio (`toposort_variants` on `schedule_openpit_dbs` and
     `schedule_openpit_stockpiles_blending`, off by default): the weightings, capacity
     modes, Ore First order and Allow Waste rule of Rudge et al. (2026) as extra rounding
     candidates, and the routing LP as the destination pass of the multi-destination
     schedule.
   - Restricted MILPs for schedules with blending (`restricted_milp` on
     `schedule_openpit_stockpiles_blending`, off by default): LP time windowing and the
     1-Dest, Waste-dest and Stockpile-dest models of Rudge et al. (2026) on the joint LP,
     solved by the in-house branch and bound as one more candidate of periods.
   - Capacity probing and Diamond cuts (`capacity_probing` and `diamond_cuts` on
     `schedule_openpit_dbs` and `schedule_phase_benches`, off by default): earliest periods
     raised where the limits cannot take a block's cone, and arcs of the time-expanded graph
     that tighten the LP bound without cutting off a schedule.
   - Mining direction inside a bench panel (`schedule_phase_benches` with `bin_sequence`):
     the bins of a panel go in sequence over one period or two consecutive ones, and the
     BZ relaxation prices on two nodes per panel and period.
   - Scheduling units reblocked from the SMUs of a pit (`reblock_smus`,
     `schedule_reblocked_units`): each SMU keeps its own destination inside the unit, on
     the deterministic grades and on realizations that cover part of the SMUs
     (`aggregate_smu_realizations`, `schedule_reblocked_stochastic`).
2. **Cut-off grade policy**:
   - Dynamic life-of-mine cut-off grade optimization balancing mining, milling,
     and refining capacities via backward dynamic programming over remaining
     reserves and limiting/balancing cut-off rules.
3. **Stockpiles, blending, and multiple destinations**:
   - Routing extracted material across multiple processing plants, leach pads,
     stockpiles, and waste dumps.
   - Grade-binned stockpiles with cumulative inflow and reclaim mass balance,
     holding costs, conservative bin-edge coefficients for linear LP/MIP
     compatibility, bounded and reported binning error, and an optional
     successive-LP mixing pass.
   - Linearized upper and lower head-grade blending constraints for payable and
     deleterious attributes at each plant destination.
4. **Stochastic scheduling over realizations**:
   - Two-stage stochastic integer programming over equally probable realizations
     (continuous grades from `boitata`, categories from `transiograms`) streamed in
     block-major chunks without holding an $N \times S$ matrix in memory.
   - First-stage extraction sequence shared across scenarios, with second-stage
     recourse destination routing, stockpile reclaim, and expected discounted
     value minus deviation penalties on ore, grade, and metal targets with
     geological-risk discounting, plus an optional lower-tail CVaR term or
     constraint on period cash flow.
5. **Short-term scheduling**:
   - Operational scheduling across discrete calendar buckets (months, weeks,
     shifts) with an availability calendar, by grade-control polygon, bench
     block, or underground activity, nested so short-term totals reconcile
     exactly with the parent long-term period while respecting precedence,
     dig-line accessibility, equipment rate capacities, and plant feed blend
     targets.

### Underground

1. **Activity scheduling of development and stopes**:
   - Precedence networks linking declines, level accesses, ore drives, stope
     production, and backfill activities with finish-to-start lags and
     AND-join completion rules.
   - Resource and advance rate limits (metres per period per heading, tonnes per
     period per stope, cubic metres per period per backfill plant, and maximum
     active stopes per level).
2. **Stope sequencing**:
   - Primary and secondary stope extraction patterns across shared faces,
     enforcing completion of primary production, backfill placement, and
     per-stope backfill curing delay lags before secondary stope extraction
     begins, alongside overhand and underhand level progression rules.
3. **Strategic period scheduling of stopes**:
   - Multi-period NPV optimization of stope extraction and level development
     coupled through the shared BZ relaxation, TopoSort rounding, and local-search
     engine, reporting the LP relaxation bound and gap.

### Reports and plots

- Period-by-period summary tables of mined rock tonnes, ore tonnes by
  destination, head grades, contained and recovered metal, stockpile inflows,
  reclaims, and closing balances, discounted cash flows, cumulative NPV, and LP
  optimality gaps.
- Static `matplotlib` charts in `minescheduling.plot`: period tonnage and grade bars,
  stockpile inventory profiles, cumulative NPV curves, and Gantt charts for
  underground development and stope schedules.

## Non-goals

- **Pit and stope shape optimization**: ultimate pit shells, nested shells,
  pushback geometry, parametric pit design, and mineable stope shape generation
  live in the sibling planning library (`../mineplanning`).
- **Fleet dispatch and equipment simulation**: shift-level haulage simulation,
  truck-shovel queuing, and real-time dispatch are out of scope.
- **Financial modelling beyond discounted cash flow**: corporate tax structures,
  depreciation schedules, working-capital accounting, and debt financing are out
  of scope.

## Roadmap

Open-pit and underground milestones are interleaved from the start. Every
milestone ships Rust code, `pyo3` bindings, `.pyi` stubs, NumPy docstrings, a
worked example, and the runnable acceptance check below.

### M1: Core scheduling DAG, mass-balance engine, and strategic open-pit DBS

- **Scope**: initialize the Rust workspace, `pyo3` skeleton, `mise.toml` tasks,
  period discounting, and mass/metal balance checks; wire the shared pure-Rust
  solver crates from `mineplanning` (precedence graph with Tarjan strongly
  connected components cycle check, Hochbaum pseudoflow maximum closure,
  in-house simplex, and in-house branch-and-bound); implement strategic open-pit
  direct block and phase-bench scheduling with mining and processing capacities
  using the Bienstock-Zuckerberg LP relaxation, TopoSort rounding, and 2-period
  window local search solved via the in-house MIP solver, plus schedule-driven
  phase generation (expected extraction time $\bar t_b$, 1D dynamic-programming
  clustering, and morphological width deferral).
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m1_openpit_dbs.py
  ```
  Every returned schedule satisfies all precedence arcs and period mining and
  processing capacities; total tonnes and metal mined over all periods equal the
  extracted subset of pit reserves; the reported LP relaxation bound is never
  below the schedule NPV; and on a small block model below the exact threshold,
  the schedule NPV matches the exact integer optimum from the in-house
  branch-and-bound solver.
- **Status**: done: the workspace (`crates/core`, `crates/openpit`,
  `crates/py`), `ms.schedule_openpit_dbs`, `ms.generate_schedule_phases`
  (with `split_components` and the `v_sd_undesigned` and
  `v_sd_undesigned_k_pm1` diagnostics, defined in design section 9), and
  `ms.schedule_phase_benches` ship with stubs, docs, an example, and the
  acceptance test, which checks the exact branch against an independent brute
  force. Departures recorded in design section 9: period summaries live in
  `crates/core` (the `report` crate comes with M6), the 30 balance models are
  seeded pytest cases with a NumPy oracle rather than `proptest` cases, and
  no `criterion` harness or `mise run bench` task exists yet (benchmarks not
  measured).

### M2: Underground development and stope activity scheduling with sequencing

- **Scope**: implement the underground activity network (decline segments, level
  accesses, ore drives, stope production, and stope backfill), finish-to-start
  completion binaries and cure lags, rate tables, period resource capacities
  (development metres, hoisting/mill tonnes, backfill volume, active stopes per
  level), and primary/secondary stope sequencing with alternating two-colouring
  and cycle diagnostics.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m2_underground_activity.py
  ```
  Every activity schedule respects decline-to-access-to-drive-to-stope
  precedence, rate limits, and period capacities; no secondary stope starts
  before its adjacent primary stope finishes production, backfill, and curing
  lag; and total scheduled stope tonnes and metal equal the input stope reserves.
- **Status**: done: `crates/underground`, `ms.schedule_underground_activities`,
  `ms.colour_primary_secondary_stopes`, `ms.RateEntry`, and
  `ms.UndergroundCapacity` ship with stubs, docs, an example, and the
  acceptance test, which checks the schedule against an independent brute force
  over start periods, a hand-checked critical path, and per-period balances
  recomputed in NumPy. Departures recorded in design section 9: the LP
  relaxation is solved directly with the simplex solver rather than by
  decomposition, started activities must finish inside the horizon and mined
  stopes must be filled inside it, `backfill_cost` is a total per stope, and
  the function adds `node_limit`, `alpha_points`, and `max_memory_bytes`.
  Performance: the `underground_activities` row of the Performance section.

### M3: Open-pit dynamic cut-off policy, grade-binned stockpiles, and blending

- **Scope**: add multi-destination routing, backward dynamic programming cut-off
  grade policy (mining, milling, and refining limiting and balancing cut-offs),
  grade-binned stockpiles with DP bin-edge selection, conservative bin-edge
  linear blending bounds ($G_{\min}$, $G_{\max}$), and the optional successive-LP
  mixing pass (solved with the in-house simplex solver) with reported $\Delta V$
  approximation error bounds.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m3_stockpiles_blending.py
  ```
  In every period, cumulative stockpile reclaim never exceeds cumulative inflow
  per bin, mined mass and metal equal mill feed plus waste plus closing
  stockpile inventory within `1e-9` relative tolerance, mill feed meets all
  head-grade bounds under true mixed grades, and $V_{\text{bin}} \le V_{\text{true}}(P) \le V_{\text{bin}} + \Delta V(P)$ holds.
- **Status**: done: `ms.optimize_lane_cutoffs`, `ms.stockpile_bin_edges`,
  `ms.schedule_openpit_stockpiles_blending`, `ms.LaneConfig`,
  `ms.StockpileSpec`, and `ms.BlendingConstraint` ship with stubs, docs, an
  example, and the acceptance test, which checks the cut-off DP against brute
  force over every threshold policy, the bin edges against exhaustive
  enumeration, a closed-form stockpile instance, the joint LP bound against
  brute force over extraction schedules, and per-period mass and metal balances
  recomputed in NumPy. Departures recorded in design section 9: the joint LP is
  solved directly with the simplex solver rather than by decomposition, the
  cut-off outputs are per reserve step, `cutoff_grid` is dropped because the
  candidate cut-offs are exact, `routing_fractions` has shape (N, S), and the
  function adds `period`, `alpha_points`, `max_memory_bytes`, and
  `v_mix_upper_bound`. Performance: the `stockpile_blending` row of the Performance
  section.

### M4: Underground strategic period scheduling of stopes and levels

- **Scope**: couple underground stope extraction, level development opening, and
  backfill capacities into the multi-period strategic NPV optimizer (BZ
  relaxation with completion constraints, TopoSort rounding, and window repair
  using the in-house simplex and branch-and-bound crates) with destination
  routing and head-grade blending.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m4_underground_strategic.py
  ```
  Every period satisfies development, hoisting, backfill, and active-level
  limits as well as primary/secondary stope precedence; the reported LP upper
  bound is at least the schedule NPV; and on a small multi-level stope instance,
  the strategic schedule matches the exact in-house branch-and-bound MIP optimum.
- **Status**: done: `ms.schedule_underground_strategic`, `ms.LevelOpeningSpec`, and
  `ms.UndergroundStrategicScheduleResult` ship with stubs, docs, an example, and the
  acceptance test, which checks the exact path against brute force over every stope
  mining and fill period and every level opening (with the mill routing in closed
  form), an unprofitable deep level left closed on both paths, the window heuristic
  against the exact optimum and the LP bound with every rule rechecked in NumPy, and
  per-period mass and metal balances with a stockpile. Departures recorded in design
  section 9: the simplex solver solves the LP relaxation up to 2,000 stope-periods and a
  decomposition above that, each stope is mined in one period, `rate_table` is dropped,
  `stope_period` and `fill_period` replace the start and finish periods, routing
  fractions have shape (M, S), the brute-force instance has 6 stopes over 4 periods,
  and the function adds `destination_limits`, `alpha_points`, `node_limit`, and
  `max_memory_bytes`. Performance: the `underground_strategic` row of the Performance
  section.

### M5: Two-stage stochastic production scheduling (open pit and underground)

- **Scope**: implement block-major chunked streaming of attribute realizations
  (grades from `boitata`, categories from `transiograms`), per-scenario economic and
  recourse destination evaluation, two-stage stochastic scheduling maximizing
  expected discounted value minus deviation penalties on ore, grade, and metal
  targets with geological-risk discounting, plus an optional lower-tail CVaR
  objective term or constraint on period cash flow, and seeded thread-independent
  parallel evaluation across scenarios.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m5_stochastic.py
  ```
  Running $S$ identical realizations with $p_s = 1/S$ produces the same LP bound
  and schedule objective as a deterministic $S = 1$ run; recourse destination
  evaluation is never below first-stage destination evaluation; the optional
  period cash-flow CVaR term matches the Rockafellar-Uryasev lower-tail mean at
  $\alpha \in (0, 1]$; and the same integer `seed` produces bit-identical
  stochastic schedules across Rayon thread counts of 1, 2, and 8.
- **Status**: done: `ms.schedule_stochastic`, `ms.TargetDeviationRow`, `ms.PeriodCvarConfig`,
  `ms.RealizationChunk`, and `ms.StochasticScheduleResult` ship in the new
  `minescheduling-stochastic` crate with stubs, docs, an example, and the acceptance test.
  The test checks the exact path against NumPy brute force over every period assignment
  (with recourse routing, deviations, CVaR, and a CVaR floor in closed form), the LP bound
  against brute force without target rows, the `S` identical realizations reduction on
  both paths, a 1e8 surplus penalty at `S = 1` against `schedule_openpit_dbs` with a hard
  capacity, recourse against first-stage values and the mean-grade reduction, the
  period CVaR against the Rockafellar-Uryasev maximum, the CVaR weight trade-off,
  per-period and per-scenario mass and metal balances, and bit-identical results across
  1, 2, and 8 threads, chunk sizes, and a chunk supplier. Departures recorded in design
  section 9: explicit second-stage columns in the master, elastic CVaR floors in the
  master, move search from seeded starts instead of window MIPs, no `hard` rows, no
  stockpiles or lagged underground precedence, and the added `domain_destinations`,
  `node_limit`, `perturbations`, and `bz_max_iters`. Performance: the `stochastic` row of
  the Performance section.

### M6: Short-term scheduling, period reports, and matplotlib plots

- **Scope**: implement short-term polygon, bench, and underground activity
  scheduling across discrete calendar buckets (months, weeks, shifts) with an
  availability calendar, equipment rate limits, and blend targets, nested so
  short-term bucket totals reconcile exactly with the parent long-term period;
  build the unified period reporting tables as protocol kind `table` (Arrow
  exports to `polars`, `pandas`, and `pyarrow`) and `minescheduling.plot`
  functions (period tonnage/grade charts, stockpile profiles, cash-flow curves,
  and underground Gantt charts); add end-to-end examples that pass protocol
  objects and NumPy arrays from `orebodies`, `boitata`, `transiograms`, and
  `mineplanning`.
- **Acceptance check**:
  ```sh
  mise run verify && mise exec -- uv run --no-sync pytest python/tests/test_m6_shortterm_reports.py
  ```
  Short-term schedules satisfy polygon and activity precedence, equipment
  capacities scaled by the availability calendar, and exact mass, metal, and
  period-total reconciliation against the input polygons and parent long-term
  period; report columns on the `table` protocol object sum to total scheduled
  tonnes, metal, and discounted cash flow; and all plotting functions return
  `(fig, ax)` without error.
- **Status**: done: `ms.schedule_shortterm`, `ms.AvailabilityCalendar`,
  `ms.EquipmentRateLimit`, `ms.ParentPeriodTarget`, `ms.ShortTermScheduleResult`,
  `ms.summarize_period_schedule`, `ms.PeriodReport`, `ms.activity_gantt_table`, and
  `minescheduling.plot` ship in the new `minescheduling-shortterm` and
  `minescheduling-report` crates with stubs, docs, an example, and the acceptance test.
  The test checks the MIP against a NumPy brute force over every bucket assignment, the
  LP against a closed form, a two-year DBS split into months (precedence, capacity with a
  crusher shutdown, and exact reconciliation), the pre-solve shortfall error, report
  columns recomputed in NumPy for every schedule kind, the table exports, the plots, and
  bit-identical results across thread counts. Departures recorded in design section 9:
  one exact LP or MIP instead of BZ with window repair, no short-term stockpiles or
  bench pacing, added `arc_lag_buckets`, `node_limit`, and `max_memory_bytes`, and
  examples built on hand-made protocol objects. Performance: the `shortterm` row of the
  Performance section.

## Decisions

The owner settled the following architectural and algorithmic decisions on
2026-11-19:

1. **In-house pure-Rust LP/MIP solver**: the LP and MIP solver is in-house only
   (pure Rust, with no HiGHS or other C/C++ solver dependency).
2. **Shared solver crates in `mineplanning`**: the shared solver building blocks
   (precedence graph, Hochbaum pseudoflow maximum closure, simplex, and
   branch-and-bound) live in the `mineplanning` workspace (`mineplanning-core`
   and `mineplanning-solver`) and are published as Rust crates. `minescheduling`
   depends on them as Rust crates only, without depending on the `mineplanning`
   Python package.
3. **Protocol handoff (2026-11-22)**: `numpy` is the only required runtime
   dependency. Block models, grids, tables, meshes, and polylines cross
   libraries as `__minetypes__` protocol objects (kinds `block_model`, `grid`,
   `table`, `mesh`, `polylines`) or as plain NumPy arrays. Tables also expose
   Arrow (`__arrow_c_stream__`). Scheduling operations are functions in
   `minescheduling`. Realization grades and domain codes arrive as `block_model`
   protocol columns or as block-major arrays. The grid rule stays:
   `origin = (x0, y0, z0)` at the minimum corner of cell `(0, 0, 0)`, linear
   cell index running $x$ fastest then $y$ then $z$ slowest
   ($p = i_x + n_x(i_y + n_y i_z)$), and 3D array views shaped `(nz, ny, nx)`.
   This replaces the 2026-11-19 shared-container import. At the Rust crate
   level, `minescheduling` depends on `mineplanning-core` and
   `mineplanning-solver`.
4. **Stockpile grade modelling**: each stockpile is modelled as fixed grade bins
   with conservative bin-edge coefficients so the schedule model stays linear,
   followed by an optional successive-LP mixing pass under perfect mixing,
   reported as an approximation alongside the $\Delta V$ error bound.
5. **Risk treatment in stochastic scheduling**: stochastic schedules maximize
   expected discounted value minus deviation penalties on ore, grade, and metal
   targets with geological-risk discounting, plus an optional lower-tail CVaR
   term or constraint on period cash flow.
6. **Short-term time model**: the short-term scheduler operates on discrete
   calendar buckets (months, weeks, shifts) with an availability calendar,
   nested within long-term periods so short-term totals reconcile exactly with
   the long-term period.

**Design approval (2026-11-19).** The owner approved the design documents in
`docs/design/` after the critical review in `docs/design/REVIEW.md`. The open
points of that review are settled with its recommended answers: a hard bound
that rounding cannot meet raises `InfeasibleSchedule` unless soft penalties are
requested; curing lags in days round up to whole periods in strategic schedules;
open-pit scheduling works at parent-block or SMU level and rejects unaggregated
sub-blocks. Implementation may start from M1 once the solver crates exist in
`mineplanning`. The 2026-11-22 protocol decision is recorded in
`docs/design/REVIEW.md` section 6 and in decision 3 above.

## Performance

`mise run bench` runs the `criterion` benches in `crates/bench` on seeded synthetic models,
one per row below. Each workload is built and checked once (precedence, capacities, mass
and metal balance, the LP bound), then timed in flat sampling mode, 10 samples per round.
Rounds interleave the workloads, and `MS_BENCH_ROUNDS` sets their count (default 3). An
argument keeps the workloads whose name contains it: `mise run bench stochastic`. The
harness prints the machine and the CPU load before each round and after the last. The
`minescheduling` column gives the median of the round medians and, in brackets, the lowest
and highest round median.

Test machine and run (2026-12-15): Intel Core Ultra 9 275HX (24 cores), 128 GB RAM,
Windows 11 Business 10.0.26200, Rust 1.97.1 (`x86_64-pc-windows-gnullvm`), `cargo bench`
release profile, 3 rounds, `RAYON_NUM_THREADS` unset, CPU load 3 to 48 % at the round
boundaries. No external baseline was run.

| Workload | Benchmarked dataset | `minescheduling` | Baseline |
|---|---|---|---|
| Strategic open-pit DBS LP relaxation (BZ), `openpit_bz_lp` | $30 \times 30 \times 15$ blocks (13,500), 108,416 cone arcs, 15 periods, 3 capacities; 6 BZ iterations | 1.01 s [0.97 s to 1.15 s] | not measured |
| DBS end to end, `openpit_dbs_window_repair` | $6 \times 6 \times 5$ blocks (180), 1,024 arcs, 10 periods, 3 capacities; gap 7.2 % | 79.0 ms [78.7 ms to 81.5 ms] | not measured |
| Underground activity & stope schedule, `underground_activities` | 5 levels, 50 stopes, 240 activities, 324 arcs, 12 monthly periods | 30.0 ms [27.9 ms to 36.9 ms] | not measured |
| Underground strategic stope schedule, `underground_strategic` | 2 levels, 20 stopes, 24 monthly periods (exact MIP) | 60.3 ms [57.3 ms to 61.5 ms] | not measured |
| Grade-binned stockpile & blending LP, `stockpile_blending` | $20 \times 20 \times 10$ blocks (4,000) on a fixed bench-by-bench sequence, 10 periods, 4 bins, soft mill head-grade floor | 44.4 ms [42.9 ms to 60.6 ms] | not measured |
| Two-stage stochastic schedule, `stochastic` | $40 \times 40 \times 10$ blocks (16,000), 125,316 arcs, 50 realizations, 10 periods | 1.85 s [1.79 s to 1.89 s] | not measured |
| Short-term polygon schedule, `shortterm` | 2,000 polygons on 4 benches, 12 weekly buckets in 4 months, LP | 78.6 ms [75.4 ms to 95.0 ms] | not measured |

The scale table comes from the probe, `cargo run --release -p minescheduling-bench --bin
probe -- <workload> <size>`, which runs one workload once from a cold process and checks the
result like the benches do. "Before" is the code of 2026-12-14. Both binaries ran in one
session on the machine above, in alternating order, 5 runs each unless noted: median, and the
range in brackets. CPU load before a run had a median of 3 % and a maximum of 100 %. The gap is
the distance to the certified LP bound; every repeat gave the same schedule. All models are
the seeded synthetic ones of the benches, so a real deposit can need more time or leave a
larger gap.

| Workload | Size | Before | Now | Result now | Peak memory |
|---|---|---|---|---|---|
| Open-pit DBS, end to end | 600 blocks, 10 periods | 95.0 s [91.0 to 97.8], gap 15.8 % | 0.64 s [0.60 to 0.68] | gap 7.9 % | 20 MB |
|  | 1,800 blocks, 10 periods | not finished in 20 min | 1.62 s [1.62 to 1.62] | gap 6.6 %, one run | 44 MB |
|  | 13,500 blocks, 15 periods | not measured | 1.87 s [1.62 to 1.99] | gap 9.8 % | 63 MB |
|  | 54,000 blocks, 15 periods | not measured | 8.74 s [8.67 to 8.98] | gap 1.8 % | 170 MB |
|  | 200,000 blocks, 15 periods | not measured | 58.3 s [57.0 to 59.4] | gap 1.1 % | 565 MB |
|  | 1,000,000 blocks, 15 periods | not measured | 331 s [327 to 332] | gap 0.11 %, 3 runs | 2487 MB |
| Open-pit LP relaxation (BZ) | 200,000 blocks, 15 periods | 697 s (one run) | 49.4 s [48.7 to 49.6] | same bound to 6 digits, 3 runs | 555 MB |
| Stochastic schedule | 100,000 blocks, 50 realizations, 10 periods | 171 s (one run), gap 2.1 % | 27.3 s [27.0 to 27.9] | gap 0.15 % | 445 MB |
| Stockpile and blending LP | 25,000 blocks, 10 periods | not finished in 20 min | 1.63 s [1.39 to 1.70] | optimal | 56 MB |
|  | 100,000 blocks, 10 periods | not measured | 26.2 s [22.2 to 28.7] | optimal | 205 MB |
| Underground activities | 240 activities, 24 periods | 644 s (one run), gap 20.2 % | 0.43 s [0.39 to 0.46] | gap 2.6 % | 20 MB |
|  | 2,500 activities, 500 stopes, 24 periods | not measured | 4.12 s [3.77 to 4.73] | gap 8.2 % | 73 MB |
| Underground strategic | 30 stopes, 24 periods | 33.5 s [30.9 to 40.1], gap 0.87 % | 0.37 s [0.34 to 0.42] | gap 0.08 % | 21 MB |
|  | 500 stopes, 24 periods | not measured | 22.2 s [18.1 to 25.0] | gap 1.1 % | 45 MB |
| Short-term LP | 2,000 polygons, 12 buckets | 10.4 s [9.37 to 12.3] | 0.16 s [0.16 to 0.16] | optimal | 16 MB |

The pseudoflow pricing of the BZ relaxation limits the large runs. In one run each it took
49 s of 59 s for the open pit at 200,000 blocks, 277 s of 331 s at 1,000,000, and 14 s of
27 s for the stochastic schedule. MineLib instances are not measured.

`mise run bench:reblock` runs the reblock chain once from a cold process on a seeded
synthetic model of 2 m SMUs: a thin dipping copper lens, seven slope domains at 57 and 35
degrees, and air above an uneven surface. `mineplanning-pit` builds the slope precedence and
solves the ultimate pit on the SMUs. The SMUs of the pit become units of 5 x 5 x 5 SMUs with
precedence from the same slope table on the unit lattice, and the units are scheduled over 10
periods on the deterministic grades and on 20 seeded realizations that cover the SMUs within
2.5 cells of the lens. The binary checks the balance between SMUs and units (per realization
in the stochastic step), the unit precedence, the limits, and the LP bound. One run on
2026-12-17 on the machine above, CPU load 9 % before the run. Another build may have run
beside it, and the run was not repeated, so the spread is not measured.

| Step | Result | Time |
|---|---|---|
| Slope precedence and ultimate pit on the SMUs | $800 \times 500 \times 65$ cells (26,000,000), 337,056,837 arcs, 5,467,248 SMUs in the pit | 124.4 s |
| Reblock | 51,672 units, 15,357 of them cut by the pit shell or the surface; balance residual 7.1e-15 | 0.9 s |
| Unit slope precedence | 709,140 arcs | 0.1 s |
| Deterministic schedule | 48,717 units mined, mining and mill limits, gap 0.49 % | 28.5 s |
| Realizations into units | 451,278 SMUs, 20 realizations, chunks of 65,536 SMUs; balance residual 2.1e-15 | 1.5 s |
| Stochastic schedule | 48,782 units mined, mining and mill target rows, gap 0.21 % | 32.2 s |
| Whole chain | | 189.3 s |

The peak working set of the process was 15.25 GB, reached in the pit step. The working set
read at the end of the later steps was 1.09 GB after the deterministic schedule and 0.39 GB
after the stochastic schedule; the peak inside those steps was not measured on its own.

## License

MIT

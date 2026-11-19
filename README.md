# <name> (working name: `mine-scheduling`)

> **Working name notice:** `mine-scheduling` is a temporary working name only.
> This charter does not fix a Python package name, Rust crate name, or import
> alias; `<name>` marks every place where the final identifier will go once it
> is chosen together with the sibling libraries.

`<name>` is a Rust-core, Python-exposed library for mine production scheduling.
It covers open-pit and underground scheduling with equal commitment from the
first milestone, and it has zero dependency on `boitata`.

## Ecosystem and data flow

`<name>` is standalone and exchanges data with its sibling libraries through
NumPy arrays:

- **Block models**: block coordinates, tonnages, densities, and grades enter as
  NumPy arrays from `boitata` or `curupira`.
- **Pits, phases, stopes, and development**: ultimate pits, pushback phase
  assignments, bench-phase panels, underground stope shapes, and development
  centrelines or segments enter as arrays from the sibling planning library
  (`/home/user/Projects/mine-planning`).
- **Equally probable realizations**: simulated grade realizations from `boitata`
  and categorical lithology or facies realizations from `varvite`
  (`/home/user/Projects/varvite`) enter as block-major arrays or chunked stores
  for stochastic production scheduling.

## Stack

- **Rust workspace**: `crates/core`, `crates/openpit`, `crates/underground`,
  `crates/stochastic`, `crates/shortterm`, `crates/report`, and `crates/py`,
  using `rayon` for thread-count-independent parallelism.
- **Python bindings**: `pyo3` (`abi3-py311`) built with `maturin`.
- **Runtime dependencies**: `numpy` is the only required runtime dependency.
  `matplotlib` is an optional extra (`pip install "<name>[plot]"`).
- **Tooling and testing**: `mise` for task execution and toolchain pinning, `uv`
  for Python environments, `proptest` for property-based invariants, `criterion`
  for benchmarks, and `mkdocs` for documentation.

## Python API style

The Python package follows `boitata`'s conventions:

- Flat top-level exports under `import <name>`, with keyword-only optional
  arguments and `.pyi` type stubs.
- Spatial and tabular result containers expose `.coords` as a `(n, 3)` `float64`
  NumPy array where applicable, `.x`, `.y`, and `.z` 1D views, `.column_names`,
  `to_table()`, and conversions via `.to_polars()`, `.to_pandas()`, and
  `.to_pyarrow()`.
- All Rust-backed types support `to_json()` / `from_json()` and `copyreg` pickle
  serialization.
- Errors inherit from a single base exception with `InvalidInput` and
  `MissingColumn` subclasses.
- Plotting functions in `<name>.plot` accept `ax=None`, create a figure when
  `ax` is omitted, and return `(fig, ax)`.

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
     (continuous grades from `boitata`, categories from `varvite`) streamed in
     block-major chunks without holding an $N \times S$ matrix in memory.
   - First-stage extraction sequence shared across scenarios, with second-stage
     recourse destination routing, stockpile reclaim, and discounted surplus or
     shortfall penalties.
5. **Short-term scheduling**:
   - Operational scheduling from monthly down to weekly periods by grade-control
     polygon or bench block, respecting precedence, dig-line accessibility,
     equipment rate capacities, and plant feed blend targets.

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
- Static `matplotlib` charts in `<name>.plot`: period tonnage and grade bars,
  stockpile inventory profiles, cumulative NPV curves, and Gantt charts for
  underground development and stope schedules.

## Non-goals

- **Pit and stope shape optimization**: ultimate pit shells, nested shells,
  pushback geometry, parametric pit design, and mineable stope shape generation
  live in the sibling planning library (`/home/user/Projects/mine-planning`).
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
  precedence DAG validator (Tarjan strongly connected components cycle check),
  period discounting, and strategic open-pit direct block and phase-bench
  scheduling with mining and processing capacities using the Bienstock-Zuckerberg
  LP relaxation, TopoSort rounding, and 2-period window local search.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m1_openpit_dbs.py
  ```
  Every returned schedule satisfies all precedence arcs and period mining and
  processing capacities; total tonnes and metal mined over all periods equal the
  extracted subset of pit reserves; the reported LP relaxation bound is never
  below the schedule NPV; and on a small block model below the exact threshold,
  the schedule NPV matches the exact integer optimum.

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

### M3: Open-pit dynamic cut-off policy, grade-binned stockpiles, and blending

- **Scope**: add multi-destination routing, backward dynamic programming cut-off
  grade policy (mining, milling, and refining limiting and balancing cut-offs),
  grade-binned stockpiles with DP bin-edge selection, conservative bin-edge
  linear blending bounds ($G_{\min}$, $G_{\max}$), and the optional successive-LP
  mixing pass with reported $\Delta V$ error bounds.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m3_stockpiles_blending.py
  ```
  In every period, cumulative stockpile reclaim never exceeds cumulative inflow
  per bin, mined mass and metal equal mill feed plus waste plus closing
  stockpile inventory within `1e-9` relative tolerance, mill feed meets all
  head-grade bounds under true mixed grades, and $V_{\text{bin}} \le V_{\text{true}}(P) \le V_{\text{bin}} + \Delta V(P)$ holds.

### M4: Underground strategic period scheduling of stopes and levels

- **Scope**: couple underground stope extraction, level development opening, and
  backfill capacities into the multi-period strategic NPV optimizer (BZ
  relaxation with completion constraints, TopoSort rounding, and window repair)
  with destination routing and head-grade blending.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m4_underground_strategic.py
  ```
  Every period satisfies development, hoisting, backfill, and active-level
  limits as well as primary/secondary stope precedence; the reported LP upper
  bound is at least the schedule NPV; and on a small multi-level stope instance,
  the strategic schedule matches the exact branch-and-bound MIP optimum.

### M5: Two-stage stochastic production scheduling (open pit and underground)

- **Scope**: implement block-major chunked streaming of attribute realizations
  (grades from `boitata`, categories from `varvite`), per-scenario economic and
  recourse destination evaluation, two-stage stochastic scheduling with
  geological-risk discounting on target deviations, and seeded thread-independent
  parallel evaluation across scenarios.
- **Acceptance check**:
  ```sh
  mise exec -- uv run --no-sync pytest python/tests/test_m5_stochastic.py
  ```
  Running $S$ identical realizations with $p_s = 1/S$ produces the same LP bound
  and schedule objective as a deterministic $S = 1$ run; recourse destination
  evaluation is never below first-stage destination evaluation; and the same
  integer `seed` produces bit-identical stochastic schedules across Rayon thread
  counts of 1, 2, and 8.

### M6: Short-term scheduling, period reports, and matplotlib plots

- **Scope**: implement short-term polygon and bench scheduling (monthly to
  weekly) with equipment rate limits and blend targets; build the unified period
  reporting tables (`to_polars`, `to_pandas`, `to_pyarrow`) and `<name>.plot`
  functions (period tonnage/grade charts, stockpile profiles, cash-flow curves,
  and underground Gantt charts); add end-to-end integration examples with
  `boitata`, `varvite`, and the sibling planning library.
- **Acceptance check**:
  ```sh
  mise run verify && mise exec -- uv run --no-sync pytest python/tests/test_m6_shortterm_reports.py
  ```
  Short-term schedules satisfy polygon precedence, equipment capacities, and
  mass/metal conservation against the input polygons; report tables sum to total
  scheduled tonnes, metal, and discounted cash flow; and all plotting functions
  return `(fig, ax)` without error.

## Open decisions

Each of the following open decisions will be settled by an interview with the
author before its milestone starts:

1. **Final name (before M1)**: choose the final Python package name, Rust crate
   prefix, and two-letter import alias to replace `<name>` and `mine-scheduling`,
   coordinated with `mine-planning` and the existing libraries.
2. **LP/MIP solver backend (before M1)**: decide whether to embed HiGHS as a
   dependency, build an in-house simplex and branch-and-bound solver for master
   and window subproblems, or support both behind a common solver trait.
3. **How stockpile grade is modelled (before M3)**: confirm whether grade-binned
   stockpiles with conservative edges and an optional successive-LP mixing pass
   are the sole stockpile representation, or whether explicit parcel tracking or
   alternative mixing modes are exposed.
4. **Risk measure for stochastic schedules (before M5)**: choose between
   expected discounted deviation penalties with geological-risk discounting, an
   explicit lower-tail CVaR constraint or objective term on period cash flows or
   feed targets, or both.
5. **Time granularity of the short-term module (before M6)**: settle whether the
   short-term scheduler operates on discrete calendar buckets (months, weeks,
   shifts) or continuous event-driven timestamps with calendar availability.

## Performance

No performance numbers are stated before the code exists. Every number reported
for `<name>` will come from a benchmark we run on the same machine and in the
same session using `criterion` (Rust) and interleaved rounds reporting medians
and machine load (Python).

| Workload | Dataset | `<name>` | Baseline |
|---|---|---|---|
| Strategic open-pit DBS LP relaxation (BZ) | 200k blocks, 15 periods, 3 capacities | not measured | not measured |
| TopoSort rounding + 2-period window repair | 200k blocks, 15 periods | not measured | not measured |
| Underground activity & stope schedule | 2,500 activities, 500 stopes, 24 periods | not measured | not measured |
| Grade-binned stockpile & blending LP | 100k blocks, 4 bins, 10 periods | not measured | not measured |
| Two-stage stochastic schedule | 100k blocks, 50 realizations, 10 periods | not measured | not measured |
| Short-term polygon schedule | 2,000 polygons, 12 weekly periods | not measured | not measured |

## License

MIT

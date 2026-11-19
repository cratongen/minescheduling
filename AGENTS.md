# minescheduling

## Purpose

`minescheduling` is a
Rust-core, Python-exposed library for open-pit and underground mine production
scheduling, committed equally from the start. The Python package requires
`minetypes` (`import minetypes as mt`) and `numpy`, with zero dependency on
`boitata`, `transiograms`, or the `mineplanning` Python package. At the Rust
level, it depends on the `minetypes` layout crate and the shared pure-Rust
solver crates from the `mineplanning` workspace (`mineplanning-core` and
`mineplanning-solver`: precedence graph with Tarjan cycle check, Hochbaum
pseudoflow maximum closure, in-house simplex, and in-house branch-and-bound),
with no HiGHS or other C/C++ solver dependency. It accepts block models as
`mt.BlockModel` or `mt.Grid` (following the canonical `minetypes` grid
convention: `origin` at the minimum corner of cell `(0, 0, 0)`, $x$ fastest, 3D
arrays shaped `(nz, ny, nx)`) or raw NumPy arrays (from `boitata` or
`orebodies`), pits, phases, stopes, and development networks as `mt.BlockModel`,
`mt.Table`, `mt.Mesh`, `mt.Polylines`, or arrays from the sibling planning
library (`/home/user/Projects/mineplanning`), and equally probable realizations
(continuous grades from `boitata` or `orebodies`, categorical domains from
`transiograms` at `/home/user/Projects/transiograms`) for stochastic production
schedules. Operations are exposed as functions in `minescheduling` rather than
methods on `minetypes` types, and period or activity summary reports return
`mt.Table`. The primary user is the author for mine planning and resource work,
and the package is published as open source under the MIT license.

## Commands

Planned `mise` tasks, to be pinned in `mise.toml` (Python, uv) and
`rust-toolchain.toml` (Rust) in Milestone 1:

```sh
mise install        # (planned) one-time toolchain setup
mise run build      # (planned) cargo build --workspace
mise run test       # (planned) rust tests, maturin develop, pytest
mise run lint       # (planned) rustfmt --check, clippy -D warnings, ruff check + format --check
mise run verify     # (planned) lint + test; must pass before finishing any task
mise run bench      # (planned) criterion benchmarks; pass a filter to run a subset
mise run examples   # (planned) rerun examples/NN-*/*.py
mise run docs       # (planned) mkdocs serve
mise run docs-build # (planned) mkdocs build --strict
mise run compat     # (planned) install check across pip, uv, pixi, and conda
```

## Layout

Planned repository layout (arrives in Milestone 1):

- `crates/` - Rust workspace, directory `crates/<short>`, crate `minescheduling-<short>`,
  depending on the shared pure-Rust solver crates from the `mineplanning`
  workspace (precedence DAG and Tarjan cycle check, pseudoflow maximum closure,
  simplex, branch-and-bound):
  - `core`: time horizons, periods, discount factors, re-exports and time-expanded
    adapters over `mineplanning`'s precedence DAGs and solvers, destinations,
    economic evaluation functions, seeded RNG streams, memory budgets, and
    mass/metal balance checks.
  - `openpit`: strategic direct block scheduling (Bienstock-Zuckerberg
    decomposition with max-closure pricing, TopoSort rounding, local-search
    window repair), schedule-driven phase generation, phase-bench scheduling,
    dynamic cut-off grade optimization (backward dynamic programming and
    balancing cut-offs), grade-binned stockpiles with an optional successive-LP
    mixing pass, linear blending constraints, and multi-destination routing.
  - `underground`: activity scheduling of development segments and stopes with
    finish-to-start precedence and lags, resource and advance rate limits,
    primary/secondary stope sequencing, backfill cure delays, and strategic
    period scheduling of stopes.
  - `stochastic`: two-stage stochastic production scheduling over attribute
    realizations with first-stage extraction, recourse destination/deviation
    penalties with geological-risk discounting, and an optional lower-tail CVaR
    term or constraint on period cash flow, streamed in block-major chunks.
  - `shortterm`: short-term operational scheduling across discrete calendar
    buckets (months, weeks, shifts) with an availability calendar, nested so
    short-term totals reconcile with the parent long-term period, by polygon,
    bench, or underground activity with precedence, equipment rate limits, and
    target blends.
  - `report`: period summaries (tonnes, grade, contained and recovered metal,
    discounted cash flow, stockpile inventories, LP gap).
  - `py`: `pyo3` (`abi3-py311`) bindings built with `maturin`.
- `python/minescheduling/` - Python package imported as `import minescheduling` (`__init__.py`,
  `_minescheduling.pyi` stub, `plot.py`, `datasets.py`, `checks.py`, `errors.py`,
  `_containers.py`).
- `python/tests/` - pytest suite and property tests.
- `examples/` - numbered script examples rendered into documentation.
- `docs/` - `mkdocs` documentation site.

## Conventions

- Follow Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
  `perf:`, `chore:`), one logical change per PR, and seeded synthetic or public
  datasets only.
- Every feature ships together: Rust implementation, `pyo3` binding, `.pyi`
  stub, NumPy-style docstring, runnable example, and a rerunnable invariant
  check (for example: precedence and capacity feasibility in every period,
  closed mass and metal balance across mined blocks, destinations, and
  stockpiles, and LP upper bound greater than or equal to the reported schedule
  NPV).
- Match `boitata` and `minetypes` Python API style: flat top-level function
  exports (operations are functions in `minescheduling`, never methods on
  `minetypes` types), keyword-only optional arguments, `mt.BlockModel` /
  `mt.Grid` / `mt.Table` / `mt.Polylines` accepted directly at zero copy
  alongside raw NumPy arrays, `.x`/`.y`/`.z` coordinate views and `.column_names`
  on spatial containers, `mt.Table` (`to_polars`/`to_pandas`/`to_pyarrow`) for
  period and activity report tables, `to_json`/`from_json` and `copyreg` pickle
  support on Rust types, `minescheduling.plot` functions accepting `ax=None` and
  returning `(fig, ax)`, `minetypes` and `numpy` as the sole required runtime
  dependencies, and `matplotlib` gated behind `minescheduling[plot]`.
- Seeded, reproducible randomness everywhere: every stochastic or randomized
  heuristic takes an explicit integer `seed` and produces bit-identical output
  across runs.
- Results must not depend on Rayon thread count. Partition per-node or
  per-scenario work by index rather than thread arrival order, and use
  deterministic reduction ordering.
- Impose no fixed RAM caps in solvers, time-expanded graphs, or realization
  buffers; size working memory from available system RAM with an optional user
  override, and raise `InvalidInput` before allocating when a request exceeds
  the budget.
- Write comments only for non-obvious invariants, numerical guards, or
  formulation equations.

## Domain glossary

- **PCPSP**: Precedence-Constrained Production Scheduling Problem, choosing the
  fraction or period in which each block, panel, or activity is extracted to
  maximize discounted NPV under precedence and side constraints.
- **Bienstock-Zuckerberg (BZ) decomposition**: iterative LP relaxation algorithm
  that dualizes periodic side constraints into a compact master problem and
  solves the pricing subproblem as a maximum-weight closure on the time-expanded
  precedence graph.
- **TopoSort rounding**: converting a fractional LP schedule $y_{i,t}$ (fraction
  mined by period $t$) into an integer schedule by assigning each unit to the
  first period where $y_{i,t} \ge \beta$ for a threshold $\beta \in (0, 1)$.
- **Grade-binned stockpile**: a stockpile partitioned into fixed grade intervals
  whose cumulative reclaim is bounded by cumulative inflow and valued at
  conservative bin edges so blending and mass-balance constraints stay linear.
- **Primary / secondary stope sequence**: extraction ordering across adjacent
  underground stopes where primary stopes are mined and backfilled first, and
  touching secondary stopes wait for the backfill curing lag before production.
- **Two-stage stochastic schedule**: a schedule where the extraction sequence is
  fixed across all realizations (first stage) while destination routing,
  stockpile reclaim, and target deviations adapt per realization (second-stage
  recourse).

## Never do

- Never add AI attribution or co-author trailers (`Co-Authored-By`, "Generated
  with Claude Code") to commits or PR descriptions.
- Never add `boitata`, `transiograms`, or the sibling `mineplanning` Python
  package as a Python build or runtime dependency; exchange Python data through
  `minetypes` containers (`mt.BlockModel`, `mt.Grid`, `mt.Table`, `mt.Mesh`,
  `mt.Polylines`) or NumPy arrays (`minescheduling` depends on `minetypes` and
  `mineplanning`'s pure-Rust solver crates `mineplanning-core` and
  `mineplanning-solver` at the Rust workspace level, with no C or C++ solver
  dependency).
- Never commit client data, proprietary mine schedules, or files over 1 MB.
- Never introduce thread-count-dependent outputs, unseeded randomness, or
  hardcoded RAM ceilings.
- Never guess or extrapolate performance numbers; write `"not measured"` until a
  benchmark is run.
- Never push or force-push without asking first, or call a code task done
  without running `mise run verify`.

## Definition of done

- `mise run verify` passes (once Milestone 1 lands the build skeleton).
- New or changed Rust functionality includes its `pyo3` binding, `.pyi` stub,
  NumPy-style docstring, invariant test, and example.
- `mise run docs-build` succeeds when documentation or examples change.

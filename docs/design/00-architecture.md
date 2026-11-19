# Architecture and Data Model

## 1. Purpose and Architectural Boundaries

`minescheduling` solves time-phased production scheduling problems for open-pit and underground mines. You feed it spatial extraction units, precedence networks, economic rules, and capacity constraints; it returns period-by-period extraction schedules, destination routing, stockpile inventories, and optimality bounds.

The library obeys two boundary rules set on 2026-11-19:

1. **In-house pure-Rust solver stack shared from `mineplanning`**: `minescheduling` links zero C or C++ solver libraries (no HiGHS, no COIN-OR, no GLPK). The low-level optimization engines (directed acyclic precedence graph with Tarjan cycle detection, Hochbaum pseudoflow maximum-weight closure, revised dual/primal simplex, and LP-based branch-and-bound) live in the `mineplanning` Rust workspace and are published as pure-Rust crates. `minescheduling` depends on those crates at the Cargo level.
2. **Standalone Python package exchanging NumPy arrays**: The compiled Python wheel (`minescheduling._minescheduling`, built with `pyo3` using `abi3-py311` and `maturin`) bundles the compiled Rust code into a single binary extension. At the Python level, `minescheduling` requires only `numpy` (with `matplotlib` as an optional `minescheduling[plot]` extra). It never imports `boitata`, `orebodies`, `transiograms`, `wireframes`, or `mineplanning`. All data crosses package boundaries as contiguous 1D or 2D NumPy arrays.

## 2. Crate Graph and Responsibilities

The Cargo workspace under `crates/` contains seven crates, each named `minescheduling-<short>`, and imports the solver crates from `mineplanning`:

```
  mineplanning-core (DAG, Tarjan SCC, memory budget, solver traits)
  mineplanning-solver ( or mineplanning-pit / mineplanning-core modules:
                        Hochbaum pseudoflow, pure-Rust simplex, branch-and-bound )
         │
         ▼
  minescheduling-core
    ├── time horizons, long-term periods, short-term calendar buckets
    ├── economic and geological-risk discount factors
    ├── time-expanded closure graph adapter for Bienstock-Zuckerberg (BZ)
    ├── BZ master problem builder, TopoSort rounding, k-period window MIP harness
    ├── multi-destination economic evaluation traits
    ├── seeded deterministic RNG streams (ChaCha8 / SplitMix64 per index)
    └── mass and metal balance verifier
         │
         ├──────────────────────────┬──────────────────────────┐
         ▼                          ▼                          ▼
  minescheduling-openpit     minescheduling-underground   minescheduling-report
    ├── direct block (DBS)     ├── activity network         ├── period summary tables
    ├── schedule-driven        ├── finish-to-start + lags   ├── stockpile balance tables
    │   phase generation       ├── primary/secondary        ├── activity Gantt tables
    ├── phase-bench panels     │   2-colouring & cure lags  └── Arrow/JSON exporters
    ├── Lane backward-DP       └── strategic stope/level
    │   cut-off policy             BZ + B&B scheduler
    └── grade-binned stockpiles
        + SLP mixing pass
         │                          │
         └────────────┬─────────────┘
                      ▼
            minescheduling-stochastic
              ├── block-major chunked realization streamer
              ├── second-stage recourse destination evaluator
              ├── target deviation penalties + geological risk discount
              └── Rockafellar-Uryasev period cash-flow CVaR rows
                      │
                      ▼
            minescheduling-shortterm
              ├── discrete calendar buckets (months, weeks, shifts)
              ├── equipment availability calendar & rate scalers
              └── nested long-term to short-term reconciliation rows
                      │
                      ▼
            minescheduling-py (cdylib: minescheduling._minescheduling)
```

### Shared Solver Crates from `mineplanning`

`minescheduling` consumes four algorithmic primitives from `mineplanning`:

- **Precedence DAG and Tarjan SCC validator**: Compressed Sparse Row (CSR) directed graph storage with $O(V + E)$ cycle detection (Tarjan 1972) and bench-by-bench or topological level ordering. When a cycle exists, the validator extracts and returns the exact cycle node sequence before any solver allocates working buffers.
- **Hochbaum Pseudoflow Maximum-Weight Closure**: Pure-Rust implementation of Hochbaum's pseudoflow algorithm (Hochbaum 2008) with highest-label and lowest-label FIFO buckets and strict minimal-closure tie-breaking at threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$. Used in `minescheduling` to solve the time-expanded pricing subproblem of the Bienstock-Zuckerberg relaxation.
- **Pure-Rust Simplex Solver**: Primal and dual revised simplex solver with LU basis factorization (Markowitz pivot ordering and Forrest-Tomlin or Bartels-Golub updates), steepest-edge pricing, Harris two-pass ratio test, and bound-flipping steps. Used in `minescheduling` for the compact Bienstock-Zuckerberg restricted master LP, the successive-LP (SLP) stockpile mixing pass, and LP relaxations inside branch-and-bound.
- **Pure-Rust Branch-and-Bound MIP Solver**: Deterministic tree search over the in-house dual simplex solver with pseudocost/strong branching, clique and knapsack cover inequalities, and primal rounding heuristics. Used in `minescheduling` for $k$-period window local-search repair subproblems, exact solves below the exact-solve threshold (2,000 block-periods), underground level-opening binaries, and short-term polygon/activity MIPs.

## 3. Core Data Model

All core Rust types are immutable value structs or validated builders that serialize to and from JSON (`serde`) and support Python `copyreg` pickling.

### 3.1 Time Horizon and Calendar Nesting

- `Horizon`: An ordered sequence of $T$ strategic periods $t \in \{0, \dots, T-1\}$. Each period carries an index $t$, a label (such as `"Y1"`), a duration $\Delta_t > 0$ in years, and a cumulative end time $\tau_t = \sum_{u=0}^t \Delta_u$.
- `DiscountSchedule`: Stores the economic discount rate $d \ge 0$ and the geological-risk discount rate $r_g \ge 0$ (default $r_g = d$). Exposes end-of-period economic discount factors $\delta_t = (1 + d)^{-\tau_t}$ and risk discount factors $\gamma_t = (1 + r_g)^{-\tau_t}$.
- `CalendarBucket`: A short-term discrete period $b \in \{0, \dots, B-1\}$ (month, week, or shift) with duration $\Delta_b$ in hours or days, a parent strategic period index `parent_period: u16`, and an availability factor $\alpha_{b,e} \in [0, 1]$ per equipment or plant resource $e$. By invariant, the bucket durations inside strategic period $t$ sum to $\Delta_t$.

### 3.2 Extraction Units and Precedence

- `ExtractionUnitTable`: Structure-of-arrays table of $N$ spatial units (SMU blocks, bench-phase panels, grade-control polygons, or underground stopes). Holds coordinates `(x, y, z)`, rock tonnage `tonnes: Vec<f64>`, optional volume `volume: Vec<f64>`, optional phase index `phase_id: Vec<u16>`, and bench/level index `level_id: Vec<i32>`. Following blueprint decision #1050, extraction units store physical attributes (grades, densities, rock-type codes), never pre-baked Economic Block Values (EBVs).
- `PrecedenceGraph`: CSR graph over $\{0, \dots, N-1\}$. For each unit $i$, `offsets[i]..offsets[i+1]` slices `predecessors: Vec<u32>`, where each entry $j$ means unit $i$ cannot be extracted before unit $j$. For activity networks (`ActivityPrecedenceGraph`), each arc also stores `lag_periods: u16` (or `lag_days: f64` mapped to period fractions) and a rule tag (`"P1"` through `"P6"`).

### 3.3 Destinations, Stockpiles, and Economic Functions

- `Destination`: Named material sink $d \in \mathcal{D}$ with kind `ProcessPlant`, `LeachPad`, `Stockpile { stockpile_id: u16 }`, or `WasteDump`.
- `EconomicModel`: Evaluates the net undiscounted value $f_d(a_i, t)$ of sending one unit $i$ with attribute vector $a_i$ to destination $d$ in period $t$, together with its contribution $q_{r,i,d}$ to each capacity or blending row $r$ (total rock tonnes, plant ore tonnes, payable metal, deleterious attribute mass).
- `StockpileSpec`: Defines stockpile $k$ with maximum total inventory capacity $\text{Cap}_k^{\max}$, annual holding cost $C_k^{\text{hold}}$ per tonne, primary binning attribute name, bin edges $a_{k,0} < a_{k,1} < \dots < a_{k,J_k}$, and conservative attribute lower and upper bounds $\ell^q_{kj}, u^q_{kj}$ for each attribute $q$ and bin $j \in \{0, \dots, J_k - 1\}$.

### 3.4 Schedule Solutions and Provenance

- `BlockSchedule`: Stores extraction fractions $x_{i,t} \in [0, 1]$ and destination routing fractions $w_{i,d,t} \in [0, 1]$ in sparse or dense row-major format, integer rounded periods `period: Vec<Option<u16>>` (`None` for unmined), stockpile bin reclaims $r_{k,j,d,t} \ge 0$, derived closing bin inventories $s_{k,j,t} \ge 0$, objective value (NPV), Bienstock-Zuckerberg LP upper bound $V_{\text{LP}}$, absolute and relative optimality gap, and a `Provenance` record echoing all solver parameters and seeds.

## 4. Array Conventions and Sibling Interoperability

All Python entry points accept and return C-contiguous NumPy `ndarray` buffers (`PyReadonlyArray1`, `PyReadonlyArray2`, `PyReadonlyArray3`). Non-contiguous slices are rejected with `InvalidInput` or copied explicitly at the boundary if `allow_copy=True` is passed.

### 4.1 Inputs from `boitata` and `orebodies`

- **Block coordinates**: `coords: NDArray[np.float64]` of shape `(N, 3)` with columns `[x, y, z]` representing block centroids in metres.
- **Tonnages and densities**: `tonnes: NDArray[np.float64]` of shape `(N,)` in metric tonnes ($t_i > 0$), or `density: NDArray[np.float64]` of shape `(N,)` in $\text{t/m}^3$ paired with `block_volume: float | NDArray[np.float64]`.
- **Deterministic attributes**: `attributes: dict[str, NDArray[np.float64]]`, mapping each attribute name (for example `"cu_pct"`, `"au_gpt"`, `"as_ppm"`) to a 1D `float64` array of shape `(N,)`.
- **Simulated grade realizations**: Streamed or passed in block-major layout as `realizations: NDArray[np.float64]` of shape `(N, S, A)` or `(n_chunk, S, A)` (or a `dict[str, NDArray[np.float64]]` of `(N, S)` arrays), where $N$ is block count, $S$ is realization count, and $A$ is attribute count.

### 4.2 Inputs from `transiograms`

- **Categorical domain realizations**: `domain_realizations: NDArray[np.int32]` of shape `(N, S)` or chunked `(n_chunk, S)` containing integer lithology, facies, or alteration codes simulated by Markov chains, T-PROGS, or Markov chain random fields. Used by the economic function to select domain-dependent recoveries, processing costs, or destination eligibility per scenario.

### 4.3 Inputs from `mineplanning`

- **Precedence arcs**: `arcs: NDArray[np.uint32]` of shape `(E, 2)` where row `[i, j]` states that block or stope `i` depends on predecessor `j` ($x_{i,t} \le x_{j,t}$ in cumulative extraction). Zero-based indexing in `[0, N)`.
- **Ultimate pit and phase assignments**: `pit_mask: NDArray[np.bool_]` of shape `(N,)` and `phase_id: NDArray[np.int32]` of shape `(N,)` where `-1` indicates blocks outside all phases and `0..K-1` indicates pushback phase index.
- **Design inclusion fractions**: `design_fraction: NDArray[np.float64]` of shape `(N,)` with values $f_i \in [0, 1]$ from `mineplanning` shell-versus-design reconciliation (computed via `wireframes` solid-block clipping), scaling each block's tonnage and metal to the designed pit or stope solid.
- **Underground stope tables**: Parallel 1D arrays of length $M$ (number of selected stopes): `stope_id: NDArray[np.uint32]`, `level_id: NDArray[np.int32]`, `tonnes: NDArray[np.float64]`, `grades: dict[str, NDArray[np.float64]]`, `backfill_volume_m3: NDArray[np.float64]`, `cure_lag_days: NDArray[np.float64]`, `is_primary: Optional[NDArray[np.bool_]]`, and `shared_faces: NDArray[np.uint32]` of shape `(F, 2)` listing touching stope pairs $(m, n)$ with $d_{mn} = 0$ in `fill` mode.
- **Underground development segments**: Parallel 1D arrays of length $D$ (decline, level access, and footwall ore drive segments from `mineplanning`'s 3D Dubins layout): `segment_id: NDArray[np.uint32]`, `kind: NDArray[np.uint8]` (`0 = Decline`, `1 = LevelAccess`, `2 = OreDrive`), `level_id: NDArray[np.int32]`, `length_m: NDArray[np.float64]`, `segment_arcs: NDArray[np.uint32]` of shape `(E_dev, 2)`, and `stope_access_arcs: NDArray[np.uint32]` of shape `(E_acc, 2)` linking development segments to stope production indices.

## 5. Error Hierarchy

All Rust crates return `Result<T, SchedulingError>`, which maps in `crates/py` to a single Python exception hierarchy rooted at `minescheduling.MineschedulingError(Exception)`:

| Python Exception | Rust Variant | Trigger Condition |
|---|---|---|
| `MineschedulingError` | (base class) | Catch-all base class for the package. |
| `InvalidInput` | `SchedulingError::InvalidInput(String)` | Array shape mismatch, non-finite values (`NaN`, `Inf`), negative tonnages or capacities, precedence arc index out of `[0, N)`, cycle detected by Tarjan SCC (message lists the cycle nodes), $\sum_s p_s \ne 1$, $W_{pb} < W_m$, or memory estimate exceeding the RAM budget. |
| `MissingColumn` | `SchedulingError::MissingColumn(String)` | Required attribute column absent from the input dictionary or table, or rate filter matching no entry in the underground rate table. |
| `InfeasibleSchedule` | `SchedulingError::InfeasibleSchedule { period: u16, row: String, violation: f64 }` | Hard capacity, head-grade blending, or finish-to-start precedence constraint remains violated after TopoSort rounding and local-search repair, or phase clustering bounds $[L, U]$ admit no $K$-partition. |
| `SolverError` | `SchedulingError::SolverError(String)` | Numerical breakdown in the in-house simplex basis factorization after reinversion, or branch-and-bound termination with no feasible integer solution when hard rows are present. |

Validation runs eagerly at the Rust entry boundary before allocating time-expanded graphs or starting iterative solvers. No input is silently clamped, dropped, or filled with a fallback constant.

## 6. Determinism and Thread-Count Independence

Every algorithm in `minescheduling` must produce bit-identical output for a given input and integer `seed: u64`, regardless of the Rayon thread pool size (`RAYON_NUM_THREADS=1`, `2`, `8`, or `64`):

1. **Per-index seeded RNG streams**: Any randomized tie-breaker or perturbation derives a local generator from `(global_seed, iteration, unit_index)` using `ChaCha8Rng` or `SplitMix64`. No shared atomic counter or thread-local RNG state is ever mutated across parallel tasks.
2. **Deterministic parallel reductions**: Floating-point reductions across blocks or scenarios (such as expected values $\bar v_i = \sum_{s=0}^{S-1} p_s v_{i,s}$, dual-weighted pricing sums, and master partition coefficients) accumulate in fixed index order $0..S$ or over fixed block-chunk boundaries using pairwise summation trees of fixed fan-in. They never depend on Rayon work-stealing completion order.
3. **Deterministic tie-breaking in solvers**:
   - In Hochbaum's pseudoflow pricing solver, when the dual-thread highest-label and lowest-label race runs, both variants are guaranteed by strict minimal-closure threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$ to return the identical minimal maximum-weight closure set. Only `variant_used` in diagnostics reflects which thread finished first; the closure bitmask is invariant.
   - In the in-house simplex solver, entering and leaving variable ties break by lowest lexicographic column/row index (Bland's tie-break fallback on degenerate stalls).
   - In branch-and-bound and $k$-period window repair, parallel subproblem evaluation processes independent connected components or fixed window snapshots and merges incumbent updates at deterministic synchronisation barriers ordered by subproblem index.

## 7. Memory Sizing and Budget Enforcement

Following the ecosystem rule on memory budgets, `minescheduling` imposes no hardcoded byte caps (no fixed 1 GiB or 8 GiB ceilings). Working memory scales to the machine's available RAM:

1. **System RAM discovery**: `minescheduling_core::memory::available_budget_bytes(override_bytes: Option<usize>)` reads available physical memory from `/proc/meminfo` (`MemAvailable`) on Linux (and platform equivalents via `sysinfo` or OS syscalls on macOS/Windows) and sets the default budget to 70% of available RAM unless the user supplies `max_memory_bytes`.
2. **Pre-allocation estimation**: Before constructing a time-expanded closure graph or master matrix, each solver estimates its peak working set:
   - Time-expanded pseudoflow graph for $N$ blocks, $E$ spatial arcs, and $T$ periods:
     $$\text{Bytes}_{\text{TEG}} = (N \cdot T) \times \text{sizeof}(\text{PfNode}) + (E \cdot T + N \cdot (T - 1)) \times \text{sizeof}(\text{PfArc})$$
     With compact 32-byte nodes and 24-byte residual arcs, memory footprint is not measured until M1 lands.
   - Block-major stochastic realization streaming: sizes `n_chunk` so that one chunk buffer $n_{\text{chunk}} \times S \times A \times 8$ bytes plus per-block accumulators fits comfortably within L3 cache and the RAM budget, never allocating an $N \times S \times A$ array in memory.
3. **Fail-fast check**: If the estimated peak memory exceeds the active budget, the function raises `InvalidInput` immediately with the required byte count, the available budget, and the parameter (`max_memory_bytes` or period/block coarsening) that controls it.

## 8. Mass and Metal Balance Invariant

Every schedule produced by `minescheduling` executes `minescheduling_core::balance::verify_mass_and_metal_balance` before returning to the caller. For every period $t \in \{0, \dots, T-1\}$ and every tracked attribute $q$:

1. **Extraction-to-routing mass conservation**:
   $$\left| \sum_{i=0}^{N-1} M_i x_{i,t} - \sum_{i=0}^{N-1} \sum_{d \in \mathcal{D}} M_i w_{i,d,t} \right| \le 10^{-9} \max\left(1,\ \sum_{i=0}^{N-1} M_i x_{i,t}\right)$$
2. **Stockpile bin mass conservation**: For each stockpile $k$ and bin $j$:
   $$s_{k,j,t} = s_{k,j,t-1} + \sum_{i \in \text{bin}(k,j)} M_i w_{i,\text{stock}_k,t} - \sum_{d \in \mathcal{D}_{\text{proc}}} r_{k,j,d,t} \ge -10^{-9}$$
3. **Cumulative reserve conservation**: Across the horizon $t = 0..T-1$, total rock tonnes and total metal extracted equal the sum of rock tonnes and metal delivered to plants, leach pads, waste dumps, plus final stockpile closing inventory at period $T-1$, within relative tolerance $10^{-9}$.

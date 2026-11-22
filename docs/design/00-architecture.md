# Architecture and Data Model

## 1. Purpose and Architectural Boundaries

`minescheduling` solves time-phased production scheduling problems for open-pit and underground mines. You feed it spatial extraction units, precedence networks, economic rules, and capacity constraints; it returns period-by-period extraction schedules, destination routing, stockpile inventories, and optimality bounds.

The library obeys three boundary rules set on 2026-11-19:

1. **In-house pure-Rust solver stack shared from `mineplanning`**: `minescheduling` links zero C or C++ solver libraries (no HiGHS, no COIN-OR, no GLPK). The low-level optimization engines (directed acyclic precedence graph with Tarjan cycle detection, Hochbaum pseudoflow maximum-weight closure, revised dual/primal simplex, and LP-based branch-and-bound) live in the `mineplanning` Rust workspace (`mineplanning-core` and `mineplanning-solver`) and are published as pure-Rust crates. `minescheduling` depends on those crates at the Cargo level.
2. **Protocol handoff and function API**: `numpy` is the only required Python runtime dependency. `matplotlib` is the optional extra `minescheduling[plot]`. Callers pass an object that implements `__minetypes__` (protocol version 1) or raw C-contiguous NumPy arrays. Accepted kinds are `block_model`, `grid`, `table`, `mesh`, and `polylines`. The `pyo3` boundary reads those arrays with `PyReadonlyArray::as_slice()` and builds its own views. Scheduling and reporting operations are top-level functions in `minescheduling`. Results produce kind `table` through `__minetypes__` and `__arrow_c_stream__`.
3. **No cross-sibling Python runtime coupling**: The compiled Python wheel (`minescheduling._minescheduling`, built with `pyo3` using `abi3-py311` and `maturin`) bundles the compiled Rust code into a single binary extension. Its required runtime package is `numpy`. It does not import `boitata`, `orebodies`, `transiograms`, `wireframes`, or the `mineplanning` Python package. (`orebodies` is a development extra for seeded examples and tests.)

## 2. Crate Graph and Responsibilities

The Cargo workspace under `crates/` contains seven crates, each named `minescheduling-<short>`. It depends on the solver crates from `mineplanning`:

```
  mineplanning-core (EconomicModel, Destination, CutoffPolicy, MemoryBudget, RNG)
  mineplanning-solver (PrecedenceGraph, Tarjan SCC, Hochbaum pseudoflow,
                       SimplexSolver, BranchAndBoundSolver)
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

### Shared Solver Crates from `mineplanning` and Realistic Scale Limits

`minescheduling` consumes four algorithmic primitives from `mineplanning-solver` and `mineplanning-core`:

- **Precedence DAG and Tarjan SCC validator (`mineplanning_solver::PrecedenceGraph`)**: Compressed Sparse Row (CSR) directed graph storage with $O(V + E)$ cycle detection (Tarjan 1972) and bench-by-bench or topological level ordering. When a cycle exists, the validator extracts and returns the exact cycle node sequence before any solver allocates working buffers.
- **Hochbaum Pseudoflow Maximum-Weight Closure (`mineplanning_solver::pseudoflow`)**: Pure-Rust implementation of Hochbaum's pseudoflow algorithm (Hochbaum 2008) with highest-label and lowest-label FIFO buckets and strict minimal-closure tie-breaking at threshold $\varepsilon = 10^{-9}\max(1, \max_i |w_i|)$. Used in `minescheduling` to solve the time-expanded pricing subproblem of the Bienstock-Zuckerberg relaxation whenever every closure variable has non-negative arc capacities and unit upper bounds ($y_{i,t} \in [0, 1]$).
- **Pure-Rust Simplex Solver (`mineplanning_solver::simplex::SimplexSolver`)**: Primal and dual revised simplex solver with LU basis factorization (Markowitz pivot ordering and Forrest-Tomlin (1972) or Bartels-Golub (1969) updates), steepest-edge pricing, Harris two-pass ratio test, and bound-flipping steps. Used in `minescheduling` for the compact Bienstock-Zuckerberg restricted master LP, the successive-LP (SLP) stockpile mixing pass, and LP relaxations inside branch-and-bound.
- **Pure-Rust Branch-and-Bound MIP Solver (`mineplanning_solver::bnb::BranchAndBoundSolver`)**: Deterministic tree search over the in-house dual simplex solver with pseudocost/strong branching, clique and knapsack cover inequalities, and primal rounding heuristics. Used in `minescheduling` for $k$-period window local-search repair subproblems, exact solves below the exact-solve threshold ($2{,}000$ unit-periods), underground level-opening binaries, and short-term polygon/activity MIPs.

#### Realistic Problem-Size Boundaries for the In-House Solver Stack

Because `minescheduling` uses no external C or C++ solver (no HiGHS, CLP/CBC, CPLEX, or Gurobi), its tractability across the workloads in the README relies on keeping the simplex and branch-and-bound matrices small and pushing all block-scale work into Hochbaum pseudoflow pricing:

1. **Where the in-house stack is realistic**:
   - **Open-pit DBS LP relaxation (up to $200\text{k}$ blocks $\times 15$ periods)**: The time-expanded closure graph ($3 \times 10^6$ nodes, $\sim 3 \times 10^7$ arcs) is solved entirely by Hochbaum pseudoflow pricing, while the restricted master LP solved by the in-house simplex solver has only $R \cdot T$ rows (for example $3 \times 15 = 45$ rows) and $m \le 3{,}000$ partition columns. For MineLib `McLaughlin` ($2.14 \times 10^6$ blocks $\times 20$ periods, $4.28 \times 10^7$ time-expanded nodes and $\sim 1.5 \times 10^9$ time-expanded arcs), the full time-expanded graph exceeds a 30 GB RAM budget ($\sim 37\text{ GB}$ at 24 B/arc), so `McLaughlin` requires ultimate-pit preprocessing (reducing active blocks to the $\sim 1.1 \times 10^6$ blocks in the ultimate pit or positive-cone envelope) or benchmark evaluation on the 1-period `UPIT` / pit-restricted `CPIT` subproblem.
   - **Small exact MIP instances ($\le 2{,}000$ active binary unit-periods)**: Toy verification sections, phase-bench panel schedules, and 18-stope multi-level validation cases solve directly in the in-house branch-and-bound solver.
2. **Where a naive monolithic MIP or unreduced master LP is not realistic and requires explicit decomposition**:
   - **2-period window repair on $200\text{k}$ blocks (M1)**: Even a 2-period window contains $\sim 25\text{k}$ to $50\text{k}$ blocks if every block in those two periods is left as a free binary variable, which is far beyond an in-house branch-and-bound solver without commercial presolve and cut generation. Therefore, window repair on large block models fixes the interior of each period's assignment and restricts binary variables to the **active boundary buffer** (blocks within 1 bench or topological rank of the period boundary, or blocks split fractionally in the LP relaxation), capping each window MIP at `max_window_free_vars = 2000` (or aggregating to bench-phase micro-clusters above that cap).
   - **Underground activity and strategic scheduling with $2{,}500$ activities / $500$ stopes over $24$ periods (M2/M4)**: At $24$ periods, $500$ stopes generate $24{,}000$ binary completion and concurrency variables ($c^{\text{prod}}_{m,t}, c^{\text{fill}}_{m,t}, u_{m,t}$), which cannot be solved as a monolithic MIP by the in-house branch-and-bound solver. It is realistic only because Step 3 (CPM earliest-start/latest-finish window tightening) eliminates $\sim 70\%$ of out-of-window period variables, BZ + finish-to-start TopoSort constructs the full-horizon integer schedule, and the in-house branch-and-bound solver runs only on 2-period sliding windows of active boundary stopes ($\le 100$ active stopes $\times 2$ periods $\le 600$ binary variables per window). Furthermore, per-period rate caps ($W_{a,t} - W_{a,t-1} \le \rho_{a,t}$) and active-stope concurrency rows ($x_{m,t} \le \rho_{m,t} u_{m,t}$) are not project-selection closure constraints ($y_i - y_j \le 0$) and must be dualized (or enforced on partition cells in the BZ master LP) so the pricing subproblem remains a valid maximum-weight closure instance.
   - **Grade-binned stockpiles and blending on $100\text{k}$ blocks, $4$ bins, $10$ periods (M3)**: A block $i$ with deterministic grade $g^0_i$ belongs to at most **one** fixed bin $j(i)$ per stockpile $k$, and waste blocks below marginal cut-off cannot enter ore stockpiles. The BZ pricing subproblem evaluates the reduced cost of each eligible destination $d \in \mathcal{D}(i)$ per block-period $(i, t)$ using the current dual multipliers $\mu^*$ and selects the best destination $d^*_{i,t}(\mu^*) = \arg\max_{d \in \mathcal{D}(i)} \tilde v_{i,d,t}(\mu^*)$, so the pricing graph over cumulative extraction $y_{i,t}$ retains $N \cdot T$ nodes. Continuous stockpile reclaim variables $r_{k,j,d,t}$ ($K \cdot J \cdot |\mathcal{D}_{\text{proc}}| \cdot T \approx 40$ to $160$ variables) live directly in the BZ restricted master LP rather than creating $N \cdot D \cdot T$ free simplex columns. Likewise, the SLP mixing pass holds the block extraction sequence $x_{i,t}$ fixed and optimizes only over aggregate period-bin inflows and reclaim variables $r_{k,j,d,t}$ (a compact LP of $< 1{,}000$ variables and rows).
   - **Two-stage stochastic scheduling on $100\text{k}$ blocks, $50$ realizations, $10$ periods (M5)**: Instantiating $R \cdot T \cdot S + T \cdot S$ explicit scenario rows ($50 \times 10 \times 5 = 2{,}500$ rows plus $5{,}000$ deviation and CVaR shortfall columns) inside the restricted master LP at every BZ iteration would bottleneck a pure-Rust revised simplex solver. Instead, because second-stage deviation variables $d^\pm_{r,t,s} \ge 0$ and CVaR shortfall variables $u_{t,s} \ge 0$ appear in disjoint single-scenario rows when stockpiles are absent (and couple across periods only through the $K \cdot J \cdot T \cdot S$ stockpile reclaim variables when stockpiles are present), their subgradients / dual multipliers $\mu^\pm_{r,t,s}$ and $\nu_{t,s}$ are evaluated analytically in closed form for any candidate master vector $\alpha$ (or updated via Benders/L-shaped optimality cuts in the master LP of size $O(m + T)$), keeping the master simplex basis at $O(R \cdot T + m)$ rows rather than $O(R \cdot T \cdot S)$ rows.
   - **Short-term scheduling on $2{,}000$ polygons over $12$ weekly buckets (M6)**: $2{,}000 \times 12 = 24{,}000$ polygon-buckets exceeds the $2{,}000$ exact-MIP threshold unless restricted. With parent-period window clamping, dig-line CPM earliest/latest bucket pruning, and continuous interior extraction (`allow_partial_polygons=True`), only polygon-bucket pairs on active dig-line boundaries enter the 2-bucket window branch-and-bound repair ($\le 400$ binary variables per window).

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

## 4. Protocol Handoff, Grid Convention, and Sibling Interoperability

Every Python entry point accepts, in order, a `minescheduling` result, then any object whose `__minetypes__()` dict has an accepted kind, then raw C-contiguous NumPy arrays (`PyReadonlyArray1`, `PyReadonlyArray2`, `PyReadonlyArray3`). The call checks dtype, shape, and contiguity, and it does not mutate the caller's arrays. A non-contiguous slice raises `InvalidInput`, or is copied at the boundary when `allow_copy=True`. Operations are top-level functions. Tabular reports produce protocol kind `table` and `__arrow_c_stream__`.

`__minetypes__` returns a plain dict. Every dict carries `protocol` (int, `1`; a higher major version raises `InvalidInput`), `kind`, `columns` (1D arrays, one row per element), `units`, `categories`, `crs`, and `length_unit`. Kind-specific keys are the stored fields of that kind: a `grid` carries `origin`, `size`, `count`, and `rotation`; a `block_model` adds `layout` of `regular`, `masked` (`index`), or `subblocked` (`parent`, `offset`, `scale`); a `mesh` carries `coords` `(V, 3)` float64 and `triangles` `(F, 3)` uint32; a `polylines` object carries `coords`, `part_offsets`, `feature_offsets`, and `closed`. A producer returns its stored arrays as read-only views and does not build coordinates that the grid already implies.

### 4.1 Canonical Grid and Block-Model Convention

Every grid and block model in `minescheduling` follows the family protocol rule:
- **`origin = (x0, y0, z0)` is the minimum corner of cell `(0, 0, 0)`** in world coordinates (the pivot point about which `rotation = (azimuth, dip, rake)` is applied). The centroid of parent cell $(i_x, i_y, i_z)$ sits at fractional offset $(0.5, 0.5, 0.5)$:
  $$\mathbf{c}(i_x, i_y, i_z) = \mathbf{o} + \mathbf{F}^{\mathsf{T}} \begin{bmatrix} (i_x + 0.5)\Delta x \\ (i_y + 0.5)\Delta y \\ (i_z + 0.5)\Delta z \end{bmatrix}$$
- **Cell count tuple is `count = (nx, ny, nz)`** and **cell size tuple is `size = (dx, dy, dz)`**.
- **1D linear cell index runs $x$ fastest, then $y$, then $z$ slowest**:
  $$p(i_x, i_y, i_z) = i_x + n_x (i_y + n_y i_z) = (i_z n_y + i_y) n_x + i_x, \qquad 0 \le p < N = n_x n_y n_z$$
- **3D C-contiguous NumPy array views have shape `(nz, ny, nx)`**, so 1D `(N,)` attribute arrays in $x$-fastest order reshape to `(nz, ny, nx)` and back with the same memory.
- **Missing values**: `NaN` for `float64`/`float32` continuous attributes, `-1` for `int32`/`int64` category or index codes, with zero separate validity mask arrays. Air or unmined blocks in regular grids carry `density == 0.0` (or `NaN`) or are omitted via layout `"masked"` (`index` of dtype uint64, length $N$).
- **CRS and unit checks**: When a `block_model`, `grid`, or `table` carries `crs`, `length_unit`, or column `units`, `minescheduling` compares the labels and copies them onto output `table` reports. A clash raises `InvalidInput` and names the key (`crs` or `length_unit`). The library does not convert CRS or units.

### 4.2 Inputs from `boitata` and `orebodies`

- **Block model**: `block_model` is any object whose `__minetypes__()` kind is `block_model` or `grid` (layout `regular`, `masked`, or `subblocked`). The scheduler reads geometry from `origin`, `size`, `count`, and `rotation`, and it reads `density` and grade columns from `columns`, as read-only views. Raw arrays remain accepted:
  - `coords: NDArray[np.float64]` of shape `(N, 3)` with columns `[x, y, z]` representing block centroids in metres.
  - `tonnes: NDArray[np.float64]` of shape `(N,)` in metric tonnes ($t_i \ge 0$), or `density: NDArray[np.float64]` of shape `(N,)` in $\text{t/m}^3$ paired with `block_volume: float | NDArray[np.float64]`.
  - `attributes: Mapping[str, NDArray[np.float64]]` or a protocol object of kind `table`, mapping each attribute name (for example `"cu_pct"`, `"au_gpt"`, `"as_ppm"`) to a 1D `float64` array of shape `(N,)` (or a 3D `(nz, ny, nx)` view on a regular grid).
- **Open-pit direct block scheduling** accepts layout `regular` or `masked`, and a `subblocked` model only after the caller has aggregated it to parent blocks or SMUs. An unaggregated `subblocked` model raises `InvalidInput` and names `layout`.
- **Simulated grade realizations**: one 1D column per scenario on the `block_model` protocol object, or a block-major `realizations: Mapping[str, NDArray[np.float64]]` of shape `(N, S)` (chunked `(n_chunk, S)` via `RealizationChunk`). $N$ is the block count and $S$ is the realization count. The solver streams those arrays and does not allocate an $N \times S$ matrix for the whole attribute set at once when the caller supplies chunks.

### 4.3 Inputs from `transiograms`

- **Categorical domain realizations**: one `int32` column per scenario on the `block_model` protocol object (`categories` names the codes; `-1` is missing or air), or `domain_realizations: NDArray[np.int32]` of shape `(N, S)` or chunked `(n_chunk, S)`. The economic function uses the codes to select domain-dependent recoveries, processing costs, or destination eligibility per scenario.

### 4.4 Handoff from `mineplanning`

`mineplanning` and `minescheduling` exchange `__minetypes__` objects (kinds `block_model`, `table`, `mesh`, `polylines`) and C-contiguous NumPy arrays with matching column names and the grid rule above. Python does not import the other package. Rust depends on `mineplanning-core` and `mineplanning-solver`.

- **Precedence arcs**: `precedence_arcs: NDArray[np.uint32]` of shape `(E, 2)` from `mineplanning.PrecedenceGraph.arcs`, where row `[i, j]` (`[from_block, to_predecessor]`) states that unit `i` depends on predecessor `j` ($y_{i,t} \le y_{j,t}$ in cumulative extraction). Zero-based indexing in `[0, N)`.
- **Ultimate pit, nested shells, and pushback phases**: `PitResult.mask` (`bool_` of shape `(N,)`), `NestedShellsResult.shell_of_block` (`int32` of shape `(N,)`), and `PushbackResult.phase_of_block` (`int32` of shape `(N,)` where `-1` indicates blocks outside all phases and `0..K-1` indicates pushback phase index), plus `PushbackResult.by_panel` (kind `table`, bench-phase panels) or the same columns stored on a `block_model`.
- **Design inclusion fractions**: `DesignedPit.block_fractions` (`float64` of shape `(N,)` with values $f_i \in [0, 1]$ from `mineplanning` M7 shell-versus-design reconciliation computed via `wireframes` solid-block clipping), scaling each block's tonnage and metal to the designed pit solid.
- **Underground stope selection and reserves (`mineplanning` M4 `StopeSelectionResult`)**:
  - `stope_table` of kind `table` (from `StopeSelectionResult.by_stope`, or passed as parallel 1D arrays of length $M$): `stope_id` (`int64`/`uint32`), `level` (`int32`), `tonnes` (`float64`), grade columns, `value` (`float64`), `backfill_m3` (`float64`), `cure_lag_days` (`float64`) or `cure_lag_periods` (`uint16`), and optional `primary` (`bool_`).
  - `shared_stope_faces: NDArray[np.uint32]` of shape `(F, 2)` listing touching stope pairs $(m, n)$ with $d_{mn} = 0$ in `fill` mode (extracted from `mineplanning` M4 `ConflictGraph` / touching boundary check).
  - `stope_solids`: a sequence of kind `mesh`, or omitted (closed stope meshes from `StopeSelectionResult.to_solids()`).
- **Underground development layout (`mineplanning` M6 `DevelopmentLayout`)**:
  - `dev_segments` of kind `table` (from `DevelopmentLayout.segments`, or passed as parallel 1D arrays of length $D$): `segment_id` (`int64`/`uint32`), `kind` (`int32` category code or `uint8`: `0 = Decline`, `1 = LevelAccess`, `2 = OreDrive`), `level` (`int32`), `from_node` (`int64`), `to_node` (`int64`), `length_m` (`float64`), `target_stope_id` (`int64`, `-1` for non-stope segments).
  - `precedence_arcs: NDArray[np.uint32]` of shape `(E_ug, 2)` from `DevelopmentLayout.precedence_arcs` (or split into `dev_precedence_arcs` and `dev_to_stope_arcs`), plus `level_opening_costs: dict[int, float]` from `DevelopmentLayout.level_opening_costs` and centrelines as kind `polylines` from `DevelopmentLayout.to_polylines()`.

## 5. Error Hierarchy

All Rust crates return `Result<T, SchedulingError>`, which maps in `crates/py` to a single Python exception hierarchy rooted at `minescheduling.MineschedulingError(Exception)`:

| Python Exception | Rust Variant | Trigger Condition |
|---|---|---|
| `MineschedulingError` | (base class) | Catch-all base class for the package. |
| `InvalidInput` | `SchedulingError::InvalidInput(String)` | Array shape mismatch, non-finite values (`NaN`, `Inf`), negative tonnages or capacities, precedence arc index out of `[0, N)`, cycle detected by Tarjan SCC (message lists the cycle nodes), $\sum_s p_s \ne 1$, $W_{pb} < W_m$, a CRS or length-unit label clash (the message names `crs` or `length_unit`), an unsupported `__minetypes__` major version, or memory estimate exceeding the RAM budget. |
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

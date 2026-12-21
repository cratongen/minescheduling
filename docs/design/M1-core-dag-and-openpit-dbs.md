# M1: Core Scheduling DAG, Mass-Balance Engine, and Strategic Open-Pit DBS

## 1. Purpose and User-Facing Workflow

Milestone 1 builds the foundation of `minescheduling`: the Rust workspace, `pyo3` bindings, `mise` tasks, time horizon and discounting engine, mass and metal balance verifier, and the strategic open-pit scheduler. Spatial and tabular inputs arrive through the `__minetypes__` protocol or as raw NumPy arrays. The milestone links the pure-Rust solver crates published by `mineplanning` (`mineplanning-core` and `mineplanning-solver`: precedence DAG with Tarjan cycle detection, Hochbaum pseudoflow maximum-weight closure, revised simplex, and branch-and-bound) with zero C or C++ solver dependencies.

In a strategic open-pit workflow, you take a `block_model` or `grid` protocol object (or raw coordinate, tonnage, and grade NumPy arrays from `boitata` or `orebodies`; `origin` at the minimum corner of cell `(0, 0, 0)`, $x$ fastest, 3D arrays shaped `(nz, ny, nx)`) and a transitively reduced slope-precedence arc array (from `mineplanning`), define the multi-period horizon, discount rate, economic destination function, and period mining and processing capacities, and call the module-level function `ms.schedule_openpit_dbs(...)`. The engine solves the full-horizon Linear Programming (LP) relaxation by Bienstock-Zuckerberg (BZ) decomposition, rounds the fractional cumulative schedule via TopoSort threshold rounding, and refines integer period assignments with 2-period window local search solved by the in-house branch-and-bound solver. From the fractional LP solution, you can also generate schedule-driven pushback phases (via expected extraction time $\bar t_b$, 1D dynamic-programming clustering, and morphological minimum-width deferral) and schedule phase-bench panels.

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...

class Horizon:
    def __init__(
        self,
        period_years: Sequence[float],
        *,
        discount_rate: float,
        geological_risk_rate: float | None = None,
        labels: Sequence[str] | None = None,
    ) -> None: ...
    @property
    def num_periods(self) -> int: ...
    @property
    def discount_factors(self) -> NDArray[np.float64]: ...

class DestinationRule:
    def __init__(
        self,
        name: str,
        kind: str,  # "mill" | "leach" | "waste"
        *,
        metal_attribute: str | None = None,
        recovery: float = 1.0,
        net_price: float = 0.0,
        processing_cost_per_t: float = 0.0,
        mining_cost_per_t: float = 0.0,
    ) -> None: ...

class CapacityLimit:
    def __init__(
        self,
        name: str,
        target: str,  # "total_tonnes" | "destination_tonnes:<name>" | "metal:<attr>"
        *,
        upper: Sequence[float | None],
        lower: Sequence[float | None] | None = None,
    ) -> None: ...

class OpenPitScheduleResult:
    @property
    def coords(self) -> NDArray[np.float64]: ...
    @property
    def x(self) -> NDArray[np.float64]: ...
    @property
    def y(self) -> NDArray[np.float64]: ...
    @property
    def z(self) -> NDArray[np.float64]: ...
    @property
    def period(self) -> NDArray[np.int32]: ...  # -1 for unmined, 0..T-1 for mined period
    @property
    def destination(self) -> NDArray[np.int32]: ...
    @property
    def lp_fractions(self) -> NDArray[np.float64]: ...  # shape (N, T)
    @property
    def expected_extraction_time(self) -> NDArray[np.float64]: ...  # t_bar_b, shape (N,)
    @property
    def npv(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def column_names(self) -> tuple[str, ...]: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_block_model(self, base: ProtocolObject) -> dict: ...  # kind "block_model"; leaves base unchanged
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> "OpenPitScheduleResult": ...

class PhaseDesignResult:
    @property
    def phase_id(self) -> NDArray[np.int32]: ...  # -1 outside phases, 0..K-1 inside
    @property
    def thresholds(self) -> NDArray[np.float64]: ...
    @property
    def width_loss_tonnes(self) -> float: ...
    @property
    def v_lp(self) -> float: ...
    @property
    def v_dbs(self) -> float: ...
    @property
    def v_sd_undesigned(self) -> float: ...
    @property
    def v_sd_undesigned_k_pm1(self) -> tuple[float, float]: ...

def schedule_openpit_dbs(
    precedence_arcs: NDArray[np.uint32],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    capacities: Sequence[CapacityLimit],
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"
    density_column: str = "density",
    coords: NDArray[np.float64] | None = None,
    tonnes: NDArray[np.float64] | None = None,
    attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    sinking_rate_benches_per_period: int | None = None,
    bz_rel_tol: float = 1e-6,
    bz_max_iters: int = 200,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    window_periods: int = 2,
    max_window_free_vars: int = 2000,
    exact_threshold_block_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
    toposort_variants: Sequence[int | Mapping[str, Any]] = (),  # L20: extra rounding candidates
    capacity_probing: bool = False,  # L22: earliest periods from the limits
    diamond_cuts: bool = False,  # L22: cuts on the time-expanded graph
) -> OpenPitScheduleResult: ...

def generate_schedule_phases(
    dbs_result: OpenPitScheduleResult,
    precedence_arcs: NDArray[np.uint32],
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"
    tonnes: NDArray[np.float64] | None = None,
    grid_dims: tuple[int, int, int] | None = None,
    block_size: tuple[float, float, float] | None = None,
    min_mining_width_m: float,
    min_pushback_width_m: float,
    num_phases: int | None = None,
    phase_tonnes_bounds: tuple[float, float] = (0.5, 2.0),
    split_components: bool = False,
) -> PhaseDesignResult: ...

def schedule_phase_benches(
    phase_id: NDArray[np.int32],
    precedence_arcs: NDArray[np.uint32],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    capacities: Sequence[CapacityLimit],
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"
    density_column: str = "density",
    coords: NDArray[np.float64] | None = None,
    tonnes: NDArray[np.float64] | None = None,
    attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    bench_lag: int = 2,
    bin_sequence: NDArray[np.integer] | None = None,  # L19: mining order of the bins of a panel
    sinking_rate_benches_per_period: int | None = None,
    seed: int = 42,
    capacity_probing: bool = False,  # L22
    diamond_cuts: bool = False,  # L22
) -> OpenPitScheduleResult: ...
```

### 2.2 Usage Sketch

```python
import numpy as np
import minescheduling as ms

horizon = ms.Horizon([1.0] * 10, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu_pct",
        recovery=0.88,
        net_price=85.0,  # $ per %*t
        processing_cost_per_t=14.0,
        mining_cost_per_t=2.5,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.5),
]
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[30e6] * 10),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[10e6] * 10),
]

res = ms.schedule_openpit_dbs(
    coords=block_coords,
    tonnes=block_tonnes,
    attributes={"cu_pct": cu_pct},
    precedence_arcs=slope_arcs,
    horizon=horizon,
    destinations=destinations,
    capacities=capacities,
    seed=20261119,
)
assert res.npv <= res.lp_upper_bound + 1e-6
```

## 3. Mathematical Formulation and Algorithms

### 3.1 PCPSP Formulation in Cumulative ("By-Period") Variables

Let $i \in \{0, \dots, N-1\}$ index blocks, $t \in \{0, \dots, T-1\}$ index scheduling periods with end-of-period economic discount factors $\delta_t = (1 + d)^{-\tau_t}$, $(i, j) \in \mathcal{E}$ index slope precedence arcs (block $i$ requires predecessor $j$ above it), and $r \in \{0, \dots, R-1\}$ index periodic resource capacity constraints with upper limit $U_{r,t} \ge 0$.

For each block $i$, the economic function evaluates the best undiscounted destination value $v_i = \max_{d \in \mathcal{D}} f_d(a_i)$ (breaking ties to waste first) and resource consumption $q_{r,i} \ge 0$ (rock tonnes, mill ore tonnes, metal).

Define cumulative extraction variables $y_{i,t} \in \{0, 1\}$, equal to $1$ if block $i$ is extracted by the end of period $t$, with $y_{i,-1} \equiv 0$. The fraction extracted in period $t$ is $x_{i,t} = y_{i,t} - y_{i,t-1}$. Rewriting the objective in terms of $y_{i,t}$ by summation by parts yields:

$$\max_{y} \sum_{i=0}^{N-1} \sum_{t=0}^{T-1} c_{i,t}\, y_{i,t}, \qquad c_{i,t} = \begin{cases} (\delta_t - \delta_{t+1})\, v_i & \text{if } t < T - 1 \\ \delta_{T-1}\, v_i & \text{if } t = T - 1 \end{cases}$$

subject to:

1. **Spatial slope precedence**:
   $$y_{i,t} - y_{j,t} \le 0 \quad \forall (i, j) \in \mathcal{E},\ \forall t \in \{0, \dots, T-1\}$$
2. **Temporal monotonicity**:
   $$y_{i,t-1} - y_{i,t} \le 0 \quad \forall i \in \{0, \dots, N-1\},\ \forall t \in \{1, \dots, T-1\}$$
3. **Side constraints (periodic capacities)**:
   $$\sum_{i=0}^{N-1} q_{r,i} (y_{i,t} - y_{i,t-1}) \le U_{r,t} \quad \forall r \in \{0, \dots, R-1\},\ \forall t \in \{0, \dots, T-1\}$$
4. **Domain**:
   $$y_{i,t} \in \{0, 1\} \quad (\text{relaxed to } 0 \le y_{i,t} \le 1 \text{ in the LP})$$

Lower capacity bounds $L_{r,t}$, if declared, use the non-negative shortfall substitution $z_{r,t} \in [0, L_{r,t}]$ (where $z_{r,t} = L_{r,t} - s^-_{r,t}$ represents the required threshold met up to $L_{r,t}$, with shortfall slack $s^-_{r,t} = L_{r,t} - z_{r,t} \ge 0$):
$$z_{r,t} - \sum_{i=0}^{N-1} q_{r,i}(y_{i,t} - y_{i,t-1}) \le 0, \qquad 0 \le z_{r,t} \le L_{r,t}$$
Crucially, to enforce $z_{r,t} = L_{r,t}$ (so that $\sum_i q_{r,i}(y_{i,t} - y_{i,t-1}) \ge L_{r,t}$ holds at optimum rather than collapsing to the trivial $z_{r,t} = 0$), the objective receives the linear term $+M_{r,t}(z_{r,t} - L_{r,t}) = -M_{r,t} s^-_{r,t}$, where $M_{r,t} > 0$ is either a user-declared shortfall penalty or a certified Phase-I big-$M$ weight $M_{r,t} = 10^3 \max\left(1, \max_{i:\,q_{r,i}>0} |v_i| / q_{r,i}\right)$ for hard lower bounds. This keeps every side constraint in the Bienstock-Zuckerberg $\le$ form with a non-negative right-hand side so $(y \equiv 0, z \equiv 0)$ is always LP-feasible, while any optimal solution with $z^*_{r,t} < L_{r,t}$ under a hard lower bound immediately certificates LP/MIP infeasibility (`InfeasibleSchedule`).

### 3.2 Step-by-Step Algorithm

#### Step 1: Pre-Solve DAG Validation (Tarjan SCC)
Run Tarjan's strongly connected components algorithm (Tarjan 1972) from `mineplanning-core` on $\mathcal{E}$ in $O(N + |\mathcal{E}|)$ time. If any component has size $> 1$ or a self-loop, abort immediately with `InvalidInput` listing the block indices on the cycle.

#### Step 2: Bienstock-Zuckerberg (BZ) LP Relaxation
Following Bienstock and Zuckerberg (2010) and Muñoz et al. (2018):

1. **Initial Partition**: Partition the $N \cdot T$ variables $(i, t)$ into a coarse collection of disjoint non-empty subsets (cells) $\mathcal{P}^{(0)} = \{P_1, \dots, P_m\}$, initially grouping blocks by period and sign of $v_i$. When every side row has upper limits only and the discount factors are non-negative and do not rise, the blocks outside the ultimate pit (the maximum closure of $v$) first get an earliest period of $T$ and no nodes: zeroing any solution outside the pit keeps it feasible and does not lower its value, so the LP and integer optima stay the same. Lower limits switch this off.
2. **Restricted Master Problem (RMP)**: Associated with each cell $P_k \in \mathcal{P}^{(iter)}$ is a single scalar variable $\alpha_k \in [0, 1]$ constraining $y_{i,t} = \alpha_k$ for all $(i, t) \in P_k$. Keep only the cross-cell precedence arcs $(P_k, P_\ell)$ and project the $R \cdot T$ side constraints onto $\alpha_k$. Solve the compact RMP using the in-house revised dual simplex solver from `mineplanning` to obtain primal cell values $\alpha^*$ and non-negative dual multipliers $\mu^*_{r,t} \ge 0$ on the side constraints. This gives a valid lower bound $Z_{\text{RMP}}^{(iter)}$ on the LP relaxation.
3. **Lagrangian Pricing Subproblem (Maximum-Weight Closure)**: Dualize the side constraints with $\mu^*_{r,t}$. The Lagrangian relaxation over the time-expanded closure polytope is:
   $$L(\mu^*) = \sum_{r=0}^{R-1} \sum_{t=0}^{T-1} \mu^*_{r,t} U_{r,t} + \max_{y \in \mathcal{C}} \sum_{i=0}^{N-1} \sum_{t=0}^{T-1} w_{i,t}(\mu^*)\, y_{i,t}$$
   where $\mathcal{C}$ is the time-expanded closure polytope defined by constraints (1) and (2), and the pricing node weights are:
   $$w_{i,t}(\mu^*) = c_{i,t} - \sum_{r=0}^{R-1} \left( \mu^*_{r,t} - \mu^*_{r,t+1}\,\mathbf{1}_{\{t < T-1\}} \right) q_{r,i}$$
   Solve this maximum-weight closure problem on the time-expanded graph $G_T = (V_T, E_T)$ ($|V_T| = N \cdot T$, $|E_T| = T|\mathcal{E}| + N(T-1)$) using `mineplanning`'s Hochbaum pseudoflow solver with strict minimal-closure threshold $\varepsilon = 10^{-12}\max(1, \max_{i,t}|w_{i,t}|)$, starting from the flow of the previous iteration. The closure value in $L(\mu^*)$ is bounded from the flow $f \ge 0$ itself, by $\sum_v \max(0, w_v + f^{\text{in}}_v - f^{\text{out}}_v)$, which holds for any flow. Update the best known upper bound $Z_{\text{UB}} = \min(Z_{\text{UB}}, L(\mu^*))$.
4. **Partition Refinement**: If the partition has more than 200 cells and $Z_{\text{RMP}}$ rose since the last merge, first merge the cells that the master basis ties together (step 6 of Bienstock and Zuckerberg 2015): within a period, the non-basic cells at 0, those at 1, and the cells joined by a precedence row with a non-basic logical. The master solution is constant on the merged cells, so $Z_{\text{RMP}}$ cannot fall; requiring a rise before each merge rules out cycling. Then let $S^* \subset V_T$ be the binary closure returned by pseudoflow ($y^*_{i,t} \in \{0, 1\}$). For every cell $P_k \in \mathcal{P}^{(iter)}$ that is split by $S^*$ ($P_k \cap S^* \ne \emptyset$ and $P_k \setminus S^* \ne \emptyset$), replace $P_k$ with the two sub-cells $P_k \cap S^*$ and $P_k \setminus S^*$.
5. **Stopping Criterion**: Terminate when $(Z_{\text{UB}} - Z_{\text{RMP}}) / \max(1, |Z_{\text{UB}}|) \le \text{bz\_rel\_tol}$ (default $10^{-6}$) or `iter == bz_max_iters`. Record $V_{\text{LP}} = Z_{\text{UB}}$ as the certified LP upper bound.

#### Step 3: TopoSort Threshold Rounding
Given the fractional cumulative LP solution $y^{\text{LP}}_{i,t} \in [0, 1]$ (Chicoisne et al. 2012):

1. Compute expected extraction time $\bar t_i = 1 + \sum_{t=0}^{T-1} (1 - y^{\text{LP}}_{i,t})$. By $y^{\text{LP}}_{i,t} \le y^{\text{LP}}_{j,t}$ for $(i, j) \in \mathcal{E}$, $\bar t_i \ge \bar t_j$ holds on every arc.
2. Sort blocks in topological order of non-decreasing $\bar t_i$ (tie-breaking by topological rank and block ID).
3. For each candidate threshold $\beta \in \text{alpha\_points}$ (default $\{0.1, 0.2, \dots, 0.9\}$):
   - Assign each block $i$ to its earliest period $t_{\beta}(i) = \min \{ t \in \{0, \dots, T-1\} \mid y^{\text{LP}}_{i,t} \ge \beta \}$, or unmined ($\infty$) if $y^{\text{LP}}_{i,T-1} < \beta$. Because $y^{\text{LP}}_{i,t} \le y^{\text{LP}}_{j,t}$, $t_{\beta}(j) \le t_{\beta}(i)$ holds for every $(i, j) \in \mathcal{E}$, so $t_{\beta}$ is 100% precedence-feasible.
   - If a period exceeds a hard capacity $U_{r,t}$, traverse blocks assigned to period $t$ in reverse topological order (highest $\bar t_i$ first) and push block $i$ together with its dependent successor cone in period $t$ to period $t+1$ (or unmined at $T-1$).
4. Retain the threshold schedule with the highest feasible NPV.

#### Step 4: Multi-Period Window Local Search and Exact Small-Instance Solve
1. **Exact threshold check**: If $N \cdot T \le \text{exact\_threshold\_block\_periods}$ (default $2{,}000$), pass the full binary PCPSP to `mineplanning`'s pure-Rust branch-and-bound solver warm-started with the TopoSort schedule, closing the optimality gap to zero.
2. **Single-block moves**: Sweep blocks in topological order and test shifting block $i$ to an adjacent period $t \pm 1$ when all predecessors are mined by $t_{\text{new}}$ and all successors are mined at or after $t_{\text{new}}$, accepting moves that first reduce any residual capacity violation and then strictly increase NPV.
3. **2-period window MIP repair**: Slide a window $[t_0, t_0 + k - 1]$ ($k = 2$ by default) across $t_0 = 0, \dots, T - k$. Fix all blocks extracted before $t_0$ or after $t_0 + k - 1$ (except at $t_0 + k - 1 = T - 1$, where unmined blocks whose predecessors are inside the window may also enter). To keep each window MIP tractable for the in-house branch-and-bound solver on $200\text{k}$-block models (where a full 2-period window can contain $25\text{k}$ to $50\text{k}$ blocks), when the number of blocks assigned to $[t_0, t_0 + k - 1]$ exceeds `max_window_free_vars` (default $2{,}000$), fix the interior of each period's assignment and select at most `max_window_free_vars / k` free boundary blocks ranked by proximity to the period threshold $|\bar t_i - \tau_{t_0}|$ and fractional LP split $y^{\text{LP}}_{i,t_0}(1 - y^{\text{LP}}_{i,t_0})$. Formulate the restricted $k$-period binary MIP over the free boundary blocks and solve it with the in-house branch-and-bound solver. Alternate window sweeps and single-block moves until neither improves.

#### Step 5: Schedule-Driven Phase Generation
From the LP cumulative extraction $y^{\text{LP}}_{i,t}$:

1. Compute $\bar t_i = 1 + \sum_{t=0}^{T-1}(1 - y^{\text{LP}}_{i,t}) \in [1, T+1]$, quantized to $0.01$ periods. Exclude blocks with $\bar t_i > \theta_{\text{out}} = T + 0.5$.
2. Sort distinct quantized values $v_1 < \dots < v_n$ with block tonnages $m(v)$ and run the exact $O(K n^2)$ 1D dynamic program over prefix sums to partition $[v_1, v_n]$ into $K$ phases minimizing within-phase variance $\sum_{k=1}^K \sum_{v \in \text{seg}_k} m(v)(v - \mu_k)^2$ subject to tonnage bounds $L \le \sum_{v \in \text{seg}_k} m(v) \le U$.
3. Apply bench-by-bench morphological opening with structuring disc diameter $W_{pb} \ge W_m$ and shrink to the largest precedence-closed subset, deferring removed blocks to phase $k+1$ (never expanding upward).

### 3.3 Complexity and Numerical Robustness Notes

- **Complexity**: Tarjan SCC runs in $O(N + |\mathcal{E}|)$. Each BZ pricing call runs Hochbaum pseudoflow on $N \cdot T$ nodes and $T|\mathcal{E}| + N(T-1)$ arcs in $O(|V_T||E_T|\log |V_T|)$ worst-case time. Master simplex solve scales with the number of partition cells $m \ll N \cdot T$ and $R \cdot T$ rows. TopoSort rounding is $O(N \log N + N \cdot T + |\mathcal{E}|)$. The 1D phase-clustering DP is $O(K n^2)$ with $n \le 100(T + 1)$.
- **Numerical Guards**:
  - Scaling tie threshold $\varepsilon = 10^{-12}\max(1, \max_{i,t}|w_{i,t}|)$ prevents floating-point noise from pulling zero-value waste blocks into the pricing cut.
  - Unmined fraction in $\bar t_i$ is weighted at $T+1$ so partially mined surface blocks never sort ahead of their predecessors.
  - All BZ side constraints are normalized to $\le$ with non-negative right-hand sides so $y = 0$ is always primal-feasible in the master LP.

## 4. Data Structures

```rust
// crates/core/src/horizon.rs
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Horizon {
    pub period_years: Vec<f64>,
    pub cumulative_years: Vec<f64>,
    pub discount_rate: f64,
    pub geological_risk_rate: f64,
    pub economic_df: Vec<f64>,
    pub risk_df: Vec<f64>,
    pub labels: Vec<String>,
}

// crates/core/src/bz.rs
pub struct TimeExpandedGraph {
    pub num_blocks: usize,
    pub num_periods: usize,
    pub spatial_arcs: mineplanning_core::CsrDag,
}

pub struct BzPartition {
    pub cell_of_node: Vec<u32>,       // length N * T
    pub nodes_of_cell: Vec<Vec<u32>>, // partition classes P_k
}

pub struct BzResult {
    pub y_lp: Vec<f64>,               // row-major [N * T]
    pub lp_upper_bound: f64,
    pub master_lower_bound: f64,
    pub dual_multipliers: Vec<f64>,   // [R * T]
    pub iterations: usize,
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── core/
│   ├── Cargo.toml            # depends on mineplanning-core, mineplanning-solver (or pit)
│   └── src/
│       ├── lib.rs
│       ├── error.rs          # SchedulingError
│       ├── memory.rs         # available_budget_bytes, pre-allocation checks
│       ├── horizon.rs        # Horizon, discount schedules
│       ├── economics.rs      # DestinationRule, EconomicModel, on-the-fly block evaluation
│       ├── balance.rs        # verify_mass_and_metal_balance
│       ├── bz.rs             # Bienstock-Zuckerberg master + pseudoflow pricing loop
│       ├── toposort.rs       # Expected extraction time t_bar, TopoSort alpha rounding
│       └── window_search.rs  # Single-block moves and k-period window branch-and-bound repair
├── openpit/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs
│       ├── dbs.rs            # Direct block scheduler driver
│       ├── phases.rs         # 1D weighted DP clustering, morphological opening & deferral
│       └── panels.rs         # Bench-phase panel aggregation and bench-lag scheduling
└── py/
    ├── Cargo.toml
    └── src/
        ├── lib.rs
        └── openpit.rs        # pyo3 bindings for Horizon, schedule_openpit_dbs, phases
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m1_openpit_dbs.py`.

1. **Cycle Rejection (`test_tarjan_cycle_rejection`)**: Construct a 6-block graph with a 3-cycle $1 \to 3 \to 4 \to 1$. Verify `schedule_openpit_dbs` raises `InvalidInput` naming blocks `[1, 3, 4]` before running any solver.
2. **Exact Small-Model Optimality (`test_dbs_matches_exact_mip_on_toy_section`, `seed=20261119`)**: On a seeded 2D cross-section of $6 \times 4 = 24$ blocks ($45^\circ$ slope precedence, $T = 4$ periods, mining capacity $6{,}000\text{ t/period}$, milling capacity $2{,}500\text{ t/period}$, discount rate $10\%$), verify:
   - $V_{\text{DBS}} \le V_{\text{LP}} + 10^{-7}$.
   - Run both `exact_threshold_block_periods=2000` (exact MIP branch) and `exact_threshold_block_periods=0` (forcing the BZ + TopoSort + 2-period window heuristic branch) and verify against an independent exhaustive enumeration of feasible integer schedules that the exact branch matches the brute-force optimum to $10^{-7}$ and the heuristic branch achieves $V_{\text{heuristic}} \le V_{\text{exact}} \le V_{\text{LP}} + 10^{-7}$.
   - Every precedence arc $(i, j) \in \mathcal{E}$ satisfies $\text{period}[j] \le \text{period}[i]$ whenever $\text{period}[i] \ne -1$ (and $\text{period}[j] \ne -1$ whenever $\text{period}[i] \ne -1$).
3. **Expected Extraction Time Monotonicity and Phase Closure (`test_tbar_monotonicity_and_phase_closure`, `seed=1040`)**: On a $5 \times 14$ 2D section ($70$ blocks, $T = 5$), verify $\bar t_i \ge \bar t_j - 10^{-12}$ for all $(i, j) \in \mathcal{E}$, verify that the 1D DP phase clustering matches brute-force cut enumeration to $10^{-9}$, and verify that after width opening ($W_m = W_{pb} = 2$ block widths) and shrinking deferral, every phase $S'_1 \subseteq \dots \subseteq S'_K$ is precedence-closed.
4. **Per-Period Mass and Metal Balance Assertion (`test_m1_mass_and_metal_balance`)**: In every test above and across 30 `proptest`-generated block models, assert for every period $t \in \{0, \dots, T-1\}$:
   $$\sum_{i:\,\text{period}[i] = t} M_i = M_{\text{mill}, t} + M_{\text{leach}, t} + M_{\text{waste}, t} \le U_{\text{mine}, t} + 10^{-9}$$
   $$\sum_{i:\,\text{period}[i] = t} M_i g_{i,q} = Q_{\text{mill}, t, q} + Q_{\text{leach}, t, q} + Q_{\text{waste}, t, q}$$
   and sum of mined tonnes and metal over $t = 0..T-1$ equals the exact reserve sum over $\{i \mid \text{period}[i] \ge 0\}$ within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation benchmarks to run once the M1 code lands (timings and gaps are not measured yet):

- **MineLib CPIT and PCPSP instances**: `Newman1` ($1{,}060$ blocks, $T = 6$), `Zuck_small` ($9{,}400$ blocks, $T = 20$), `KD` ($14{,}153$ blocks, $T = 12$), and `Marvin` ($53{,}271$ blocks, $T = 20$), comparing the BZ LP upper bound $V_{\text{LP}}$ and TopoSort + 2-period window integer schedule NPV against the published MineLib LP bounds and best known integer solutions.

### References

- Bienstock, D., and Zuckerberg, M. (2010). Solving LP relaxations of large-scale precedence constrained problems. In *Integer Programming and Combinatorial Optimization (IPCO 2010)*, Lecture Notes in Computer Science, vol. 6080, pp. 1-14. Springer.
- Bienstock, D., and Zuckerberg, M. (2015). A new LP algorithm for precedence constrained production scheduling. Manuscript, May 2015. https://www.columbia.edu/~dano/papers/newSuperblockPaper.pdf
- Chicoisne, R., Espinoza, D., Goycoolea, M., Moreno, E., and Rubio, E. (2012). A new algorithm for the open-pit mine production scheduling problem. *Operations Research*, 60(3), 517-528.
- Espinoza, D., Goycoolea, M., Moreno, E., and Newman, A. (2013). MineLib: a library of open pit mining problems. *Annals of Operations Research*, 206(1), 93-114.
- Hochbaum, D. S. (2008). The pseudoflow algorithm: A new algorithm for the maximum-flow problem. *Operations Research*, 56(4), 992-1009.
- Lambert, W. B., Brickey, A., Newman, A. M., and Eurek, K. (2014). Open-pit block-sequencing formulations: A tutorial. *Interfaces*, 44(2), 127-142.
- Lerchs, H., and Grossmann, I. F. (1965). Optimum design of open-pit mines. *CIM Bulletin*, 58(633), 47-54.
- Muñoz, G., Espinoza, D., Goycoolea, M., Moreno, E., Queyranne, M., and Rivera Letelier, O. (2018). A study of the Bienstock-Zuckerberg algorithm: applications in mining and resource constrained project scheduling. *Computational Optimization and Applications*, 69(2), 501-534.
- Picard, J.-C. (1976). Maximal closure of a graph and applications to combinatorial problems. *Management Science*, 22(11), 1268-1272.
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146-160.

## 8. Risks and What is Deliberately Left Out

### Risks
- **Degeneracy in the BZ Master Simplex**: As partition cells refine, the restricted master LP can exhibit primal or dual degeneracy. Mitigation: use steepest-edge dual simplex pricing with Harris ratio testing and lexicographic perturbation in `mineplanning`'s simplex crate, and merge the partition along the master basis when it passes 200 cells (section 3.2, step 2.4).
- **Hard Lower-Bound Feasibility After Rounding**: TopoSort rounding guarantees precedence feasibility, and pushing blocks later repairs upper capacity violations, but hard lower-bound targets can become infeasible. Mitigation: 2-period window branch-and-bound repair prioritizes hard-constraint slack removal lexicographically before NPV improvement.

### Deliberately Left Out of M1
- External C or C++ solvers (HiGHS, COIN-OR CBC/CLP, GLPK) are permanently excluded by the 2026-11-19 decision.
- Receding-horizon / rolling-window LP decomposition is excluded because myopic look-ahead windows cannot value material stockpiled for late-life reclaim.
- Fuzzy c-means spatial-temporal clustering and greedy DFS cone repair for phase generation are excluded in favour of exact 1D DP clustering on monotone $\bar t_b$ and shrinking morphological deferral.
- Grade-binned stockpiles, dynamic Lane cut-off optimization, and head-grade blending wait for Milestone 3.

## 9. Implementation Status

Status: done. What shipped, and where it departs from the sections above:

- Crates are `core`, `openpit`, and `py`. The local search lives in
  `crates/core/src/search.rs` and the period summaries in
  `crates/core/src/balance.rs`; no `report` crate exists yet.
- `OpenPitScheduleResult` and `PhaseDesignResult` carry every property of
  section 2.1, and `generate_schedule_phases` takes `split_components`.
- Sections 2.1 to 3 name `v_sd_undesigned` and `v_sd_undesigned_k_pm1` but do
  not define them. The owner has not decided a definition; the code uses this
  one. `v_sd_undesigned` is the NPV of `schedule_phase_benches` on the
  clustered phases of step 5.2 before the width rule of step 5.3, at the chosen
  `K`. `v_sd_undesigned_k_pm1` is the same NPV with `K - 1` and `K + 1`
  clustered phases, each split by the same tonnage bounds relative to its own
  mean phase tonnage. The panel schedules use the DBS schedule's horizon,
  destinations, capacities, sinking rate, memory budget, and seed, so the
  schedule result now stores its capacities, sinking rate, and memory budget.
  `generate_schedule_phases` takes an extra `bench_lag` keyword (default 2)
  for those panel schedules. Each one is feasible for the block problem, which
  gives the invariant `v_sd_undesigned <= v_lp`. A value is NaN when its phase
  count is 0 or above the number of distinct `t_bar` levels, when no split
  meets the tonnage bounds, or when the panel problem is infeasible. Before
  scheduling, the clustered phase ids are raised along arcs so every cumulative
  phase is closed; only floating-point noise in `t_bar` can make that step
  change anything.
- `split_components` follows the `mineplanning` M5 pushback design: the
  connected components of each increment `S'_k \ S'_{k-1}`, taking arcs as
  undirected edges, are always reported in `component_tonnes`. With the flag set,
  each component becomes its own sub-phase, ordered by tonnage-weighted mean
  `t_bar` and then by first block, and `parent_phase` maps sub-phases back to
  clustered phases. `thresholds` keeps one entry per clustered phase.
- `generate_schedule_phases` without `num_phases` takes the largest
  `K <= min(T, n)` whose tonnage bounds admit a split, and bounds that admit
  none raise `InvalidInput`.
- `schedule_phase_benches` schedules each (phase, bench) panel as one
  indivisible unit and also takes `exact_threshold_block_periods` and
  `max_memory_bytes`. Its `bin_sequence` keyword (L19, below) turns a panel into a
  cluster of bins mined in sequence.
- The branch and bound runs on node limits rather than a clock, so results
  repeat bit for bit. The window MIPs run in two phases: first the capacity
  slack, then NPV.
- Integer phase (replaces steps 3 and 4 of section 5):
  - The LP optimum often mines one large cell in equal shares per period. All
    its units then tie in `t_bar`, and a tie-break by depth strips the pit
    bench by bench. The portfolio adds list schedules: units in `t_bar` order
    (Chicoisne et al. 2012, Algorithm 3), and in cone orders, which dig next the
    undug predecessor cone with the best value per period of capacity. Waste
    that nothing needs yet is then delayed. `toposort_threshold` is 0 when a
    list schedule wins.
  - Local search replaces the single-block moves: a unit moves with the cone it
    needs anywhere in its feasible interval, and disjoint runs of 2, 3, 4, or 6
    periods are sequenced again in seeded cone orders. A run changes only when
    violation, then NPV, improves, so no stage reopens a limit that holds.
  - Lower limits: a list schedule fills each period to the lower limit plus 1,
    0.5, 0.25, or 0 of the distance to the upper one, and the pass that delays
    waste leaves a period what its lower limit needs. When the best schedule
    still breaks a limit, seeded restarts over the whole horizon run the same
    list schedules, then cone moves, then pairs of cone moves scored together:
    a period a few tonnes short needs one unit exchanged for another. The
    restarts stop at the first schedule within the limits or at a work budget.
    On 200 sections of up to 50 units the only failures are models that
    enumeration of the nested pits proves infeasible
    (`heuristic_meets_lower_limits_wherever_a_schedule_exists`).
  - MIP budgets count work, never time. A window node costs the non-zeros of its
    model, and all windows share a floor plus a rate per `N * T`. A node of the
    exact MIP costs the square of the row count, with a rate per `N * T` alone.
    A window is solved again only after one of its periods changed. A window above
    `max_window_free_vars` is truncated only when it holds a violated limit, and
    skipped otherwise. The exact MIP is skipped when its budget buys fewer than
    200 nodes; the schedule is then `"heuristic"`.
- The 30 balance models of section 6.4 are seeded pytest cases, not
  `proptest` cases. An independent NumPy balance check is the oracle. This
  departs from the written design and waits for the owner to accept it.
- Issue L07 (later phase):
  - `generate_schedule_phases` also takes a sequence of DBS schedules (one
    per equally probable realization, same blocks and horizon) and clusters
    the mean `t_bar`; `v_lp`, `v_dbs`, the block values, the default
    tonnes, and the undesigned phase-bench NPVs are means over the runs. A
    `StochasticScheduleResult` gives `t_bar = 1 + sum_t (1 - y_t)` from its
    first-stage LP fractions; it needs `tonnes` and a grid, its phase-bench
    NPVs are NaN, `v_lp` is its LP bound and `v_dbs` its objective. An
    evaluated stochastic schedule has no LP and raises `InvalidInput`.
  - `width_loss_value` sums the undiscounted best-destination block value of
    the blocks pushed out of the last phase.
  - A clustered phase the width rule empties is dropped and listed in
    `empty_phases`; later phases move up one id and `parent_phase` maps back
    in both modes. Widths that empty every phase raise `InvalidInput`.
  - `exact_width_mip` (default off) replaces the openings by one
    branch-and-bound MIP per bench and phase pass: binary keep variables on the
    candidate ring, binary placements of the pushback disc inside the kept ring
    and of the mining disc inside the kept ring plus the previous pit, and a
    cover row per kept block. Keeping block `b` in phase `k` costs
    `m_b |t_b - mu_k|`, deferring it `m_b |t_b - mu_(k+1)|`, `mu_(K+1) = T + 1`,
    and a tie bias of `1e-6` times the mean ring tonnes keeps tied blocks.
    Only deferral is allowed, so nesting, closure, and `S'_k` within
    `S_k` plus `S'_(k-1)` hold as in the opening mode. The owner has not
    decided between this assignment cost and a pure deferral cost; with
    only positive deferral costs the MIP returns the opening, because width-
    feasible rings are closed under union. The MIP ignores the tonnage bounds
    and can empty a phase. Each bench MIP has a node limit of 1 000 000 and
    starts from keeping nothing; `width_mip_optimal` reports whether every
    one closed its gap.
  - `benchmark_designed_phases` returns `PhaseBenchmarkResult`. Each path
    (designed schedule-driven, designed nested shells) keeps the blocks with a
    phase id and a positive fraction, scales their tonnes by the fraction, and
    keeps the arcs with both ends kept. `v_lp_design` is the LP bound of
    `schedule_openpit_dbs` on that set (its exact MIP is skipped), and
    `v_sd` or `v_ns` the NPV of `schedule_phase_benches` on it, both under
    the source schedule's horizon, destinations, capacities, sinking rate,
    memory budget, and seed. The result also carries the nested-shell bound
    `v_lp_design_ns`, `design_effect = v_lp_design - v_lp`, the designed
    block ids and tonnes, and both panel schedules. NaN marks an infeasible
    schedule.
- **Waste dump placement (L12)**: `schedule_waste_dumps`
  (`crates/openpit/src/dumps.rs`) places a fixed pit schedule, aggregated to sources by
  period, in dump blocks with the landform MIP of AASMP ch. 39. Continuous flows source to
  block and stockpile to block, one binary per upper lift and period (the source's `z[j, t]`;
  the issue text says one per block, which cannot express the opening period), capacity rows,
  `full_by` deadlines, stockpile inventory rows that end at zero, and deviation pairs on the
  period haulage work. An upper lift takes material in period `t` only when every lower lift
  is full at the end of `t - 1`. Objectives: `work`, `balance`, `weighted`, and
  `productivity` (the source's OP model; the issue lists only the first three, and the KB
  toy needs it). The KB toy's growth-medium cap on lift A2 is a separate block of capacity 5
  above A1, because the toy does not count the cap against A2's capacity. Restriction zones
  and timed exits are NaN distances. Solve time at the source's size: not measured. Test:
  `python/tests/test_l12_waste_dumps.py`, matched against mining-kb
  `scheduling-extensions/py/test_landform_dump_mip.py` to 1e-12.
- **Reblocked units over SMU detail (L17)**: `reblock_smus` and `schedule_reblocked_units`
  (`crates/openpit/src/reblock.rs`). SMUs on a regular lattice, given by their cell, are routed
  one by one (the destination rules, or the argmax of caller values with ties to waste first)
  and summed into the cells of a lattice `factor` times coarser. Units are numbered by
  ascending lattice cell, so `factor = (1, 1, 1)` on SMUs in lattice order builds the same
  `Problem` as `schedule_openpit_dbs` and the schedules are equal. The capacity rows are the
  SMU-level rows summed per unit. The result is an `OpenPitSchedule` over the SMUs (period of
  the unit, destination of the SMU), which keeps the period tables, the balance check, and the
  JSON form. Precedence arrives as arcs between cells of the unit lattice; the slope builder
  lives in `mineplanning-pit`, which the library crates do not depend on, so the caller builds
  the arcs (`ReblockedUnits.unit_model()` gives the lattice with air where no unit exists) and
  `unit_arcs` renumbers them and follows chains through empty cells. The stochastic side is in
  M5. Tests: `crates/openpit/src/reblock.rs`, `python/tests/test_l17_reblocked_units.py`, and
  the chain with `mineplanning` in `python/tests/test_chain_mineplanning.py`. Scale run:
  `mise run bench:reblock`, recorded in the README.
- **Sequenced bins along a mining direction (L19)**: `schedule_phase_benches(...,
  bin_sequence=...)`, in Rust `schedule_sequenced_phase_benches`
  (`crates/openpit/src/panels.rs`) over `SequencedBins`, `SplitContraction`, and
  `schedule_sequenced_bins` (`crates/core/src/sequenced.rs`). Source: Rudge, Hill, Place and
  Poblete, Strategic Mine Planning 2026, pp. 482-485.
  - Input. One integer per block, the place of its bin in the mining order of its panel.
    Blocks of a panel with the same integer are one bin. The library takes the sequence and
    does not build it: a parallel advance is the floored projection of the centroid on the
    advance direction, a radial one the floored distance from a centre (example 11).
  - Formulation. The units of the `Problem` are the bins, numbered panel by panel in mining
    order, with $y_{k+1,t} \le y_{k,t}$ inside a panel and
    $y_{\mathrm{first}(c),t} \le y_{\mathrm{last}(c'),t}$ for a panel $c$ that needs $c'$ (the
    panel arcs of the Same Rate path, bench lag included). The two-period rule is
    $y_{\mathrm{first}(c),t} \le y_{\mathrm{last}(c),t+1}$ for $t < T - 1$
    (`TimeExpandedGraph::build_spanned`). The Same Rate arc from the first bin to the last
    in the same period is absent. The issue leaves the last period open: no arc leaves it, so
    a panel started in period $T - 1$ may stop after any bin and the rest stays unmined.
  - Destinations. Each block keeps the best destination fixed before the LP, as in the rest
    of the DBS and panel paths (audit L18, item 6), so the pricing graph has no destination
    layer and the destination grouping of the source (its Fig 4) is the identity here. The
    uncontracted graph has $|B| \cdot |T|$ nodes, the contracted one at most $2 |C| |T|$.
  - Path contraction. A closure of the time-expanded graph leaves a panel not started,
    started, or finished in each period. A started panel was not started in $t - 1$ and is
    finished in $t + 1$, so with node weights $w_{k,t}$ of its bins $0..m-1$ the closure gains
    $w_{0,t} + M_t$, $M_t = \max_{1 \le j \le m-1} \sum_{k=1}^{j-1} w_{k,t}$. The contracted
    graph has the nodes $S_{c,t}$ of weight $w_{0,t} + M_t$ and $F_{c,t}$ of weight
    $\sum_k w_{k,t} - w_{0,t} - M_t$, and the arcs $F_t \to S_t$, $F_t \to F_{t+1}$,
    $S_t \to F_{t+1}$, and $S_{c,t} \to F_{c',t}$. A panel of one bin keeps one node.
    `solve_bz_contracted` runs pseudoflow on that graph, lifts the closure to the bins with
    the split index $j$ of each panel and period, and leaves the master, the partition, and
    both bounds as in `solve_bz`. Pricing time against the uncontracted graph: not measured.
  - Integer schedule. List schedules take the panels in the orders of the LP (expected
    extraction time of the first bin, and its alpha points) and put each in the first period
    with room: whole, or the bins that fit and the rest in the next period. From the last
    panel back, a panel nothing mined needs is cut to its most valuable prefix (last period)
    or dropped when it loses value. When bins times periods is within the exact threshold,
    `exact_schedule_spanned` solves the binary problem with the two-period rows from the
    best list schedule. The cone moves, the re-sequencing, and the window MIPs of
    `schedule_units` assume plain precedence and do not run here, so above the threshold the
    list schedule is the result.
  - Departures. `restrict_to_ultimate_pit` does not run: the maximum closure of the bins can
    hold part of a panel, which the two-period rule forbids before the last period. Rows
    with a lower limit raise `InvalidInput`, because the list schedules cannot meet them. An
    arc between two blocks of one panel must agree with the sequence. The result has no
    field for the sequence; the scheduler checks it before it returns (`SequencedBins::feasible`).
  - Tests. `crates/core/tests/sequenced.rs`: the contracted closure against pseudoflow on
    the uncontracted graph, the contracted bound against the uncontracted run and the full LP
    by simplex, the exact schedule against enumeration.
    `crates/openpit/src/panels.rs`: two phases, three benches, four bins a panel, eight
    periods (192 bin-periods), the bound against the uncontracted LP by `SimplexSolver` to
    1e-6 relative and the schedule against the binary MIP by `BranchAndBoundSolver`, with the
    prefix rule and the balance. `python/tests/test_l19_sequenced_bins.py`: the same through
    Python against an enumeration in NumPy.
- **TopoSort variant portfolio (L20)**: `schedule_openpit_dbs(..., toposort_variants=...)`,
  in Rust `TopoSortVariant`, `TABLE3`, `variant_schedules`, and `toposort_portfolio`
  (`crates/core/src/toposort.rs`) behind `UnitSettings::toposort_variants`. Source: Rudge,
  Hill, Place and Poblete, Strategic Mine Planning 2026, pp. 485-489. The routed schedule of
  M3 takes the same keyword.
  - Default. The list is empty, and the rounding portfolio and every schedule are the ones
    from before the keyword.
  - Variant. One pass over the units the LP mines (final fraction above 1e-6). A unit enters
    a heap when its predecessors have a period. The unit of least weight leaves it and takes
    the first period with room from `max(earliest, floor(weight))` on, or from `earliest`
    with the Zero weighting, and no earlier than its predecessors. A unit goes whole: the
    source splits a cluster between periods, and a block has no parts here.
  - Weights (source Table 1), in periods from 0, with $x_{i,t} = y_{i,t} - y_{i,t-1}$.
    Regular: $\sum_t (1 - y_{i,t}) = \bar t_i - 1$. First: the first $t$ with
    $y_{i,t} > 10^{-6}$. Max: the first $t$ whose share $x_{i,t}$ no later share beats by
    more than $10^{-6}$. Middle: the mean of First and the first $t$ with
    $y_{i,t} \ge y_{i,T-1} - 10^{-6}$. Zero: the Regular weight. Units of equal weight go by
    descending value, or by `ore_first_rank`: among the units no remaining unit needs, the
    one of least value leaves, again and again, and the mining order is the reverse.
  - Capacities (source Table 2 and p. 487). Regular: the upper limit of each row. LP Guided:
    the smaller of the upper limit and the LP usage $\sum_i q_{r,i} x_{i,t}$. Extraction and
    LP Guided Extraction: the same on the extraction rows, with no limit on the others.
    `Problem::extraction` marks the rows; the block schedule marks the `total_tonnes`
    capacities, and a problem without marks treats every row as an extraction row.
  - Readings the source leaves open, chosen here. The start period is the floor of the
    weight. A guide capacity keeps a row open while its usage is below the LP usage, and the
    unit that crosses it has to fit under the upper limit. Table 3 has no guide column, so
    its rows use the LP usage as a hard limit and `guide` is a setting of mapping variants.
    Allow Waste closes a period when a row that is not an extraction row refuses a unit the
    extraction rows admit. The owner has not reviewed these four readings.
  - Fixed destinations. The LP of the block schedule holds each block at its best
    destination, and its bound covers those schedules alone. By hand: block A (1 at the mill,
    -1 at the dump) lies over block B (100 at the mill), the mill takes one block a period,
    and the discount factors are 1 and 0.9. The LP optimum mines half of each block in the
    first period and is worth 95.95. Sending A to the dump and B to the mill in the first
    period is worth 99. So the block schedule does not reroute. `rearrange` does nothing and
    row 3 repeats row 2; after rows 6, 7, 13, and 14, which fill the extraction rows alone,
    `repair_upper` pushes the units over another row to later periods. This is the subset
    the issue allows for single-destination DBS: 13 distinct settings from the 14 rows, four
    of them with a repair in place of the destination pass.
  - Departure. After each variant, `drop_idle_units` takes out the units that earn nothing
    and that no mined unit needs, unless a row has a lower limit. The source has no such
    step. Without it a variant keeps waste stripped for ore the horizon never reaches.
  - Lower limits. The variants do not see them. The portfolio ranks by violation first, so a
    variant that breaks one loses to a candidate that holds it.
  - Selection. The variant schedules come after the thresholds and the list schedules, and a
    tie keeps the earlier candidate. The rounding with variants is at least as good as
    without. The local search, the exact MIP, and the window MIPs then run from the winner,
    and the final NPV can move either way.
  - Memory. `variant_bytes` adds the variant schedules and their scratch to the estimate
    checked against `max_memory_bytes`.
  - Tests. `crates/core/tests/toposort_variants.rs`: a seeded 40 x 10 section with three
    waste benches over the ore and eight periods, three seeds. Each of the 14 variants is
    precedence- and capacity-feasible and under the BZ bound, variant 1 stays more than 2%
    below the bound, the portfolio is at least as good as every variant and as the portfolio
    without variants, and the variant schedules and `schedule_units` are bit-identical on
    1, 2, and 8 threads. Hand cases fix the five weightings, the peel, the four capacity
    modes, the guide, Allow Waste, and the rearrangement.
    `python/tests/test_l20_toposort_variants.py` runs the same checks through Python.
  - Time and memory of the variants: not measured.
- **Capacity probing and Diamond cuts (L22)**: `capacity_probing` and `diamond_cuts` on
  `schedule_openpit_dbs` and `schedule_phase_benches`, in Rust `cuts::tighten` and `TimeCut`
  (`crates/core/src/cuts.rs`) behind `UnitSettings::capacity_probing` and
  `UnitSettings::diamond_cuts`. Source: Rudge, Hill, Place and Poblete, Strategic Mine
  Planning 2026, p. 491, who add both to bench-based models for the extraction capacity and
  the sinking rate and do not state their form. The forms below are this library's, and the
  owner has not reviewed them.
  - Default. Both are off, and the problem, the LP and every schedule are the ones from
    before the keywords.
  - Rows. The rows with a finite upper limit and no negative coefficient. The room of a
    period is its limit with twice the slack of the capacity check, so no schedule that
    check accepts is cut off.
  - Probing. Unit $b$ mined by $t$ has its cone $C(b)$ mined by $t$, and no unit $u$ goes
    before $e_u$. For every $\tau \le t$ and row $r$,
    $\sum_{u \in C(b),\, e_u \ge \tau} q_{r,u} \le \sum_{t'=\tau}^{t} U_{r,t'}$.
    `Problem::earliest` of $b$ rises to the first $t$ where that holds. The units go in
    topological order, so a unit inherits the earliest period of the units it needs, and a
    sinking rate (an earliest period per bench) sharpens the sums.
  - Diamond cuts. $D(a, b)$ holds $a$, $b$, and the units that need $a$ and that $b$ needs.
    With $a$ in period $s$ or later and $b$ by $t$, the units of $D(a, b)$ go in $s..t$,
    each from its own earliest period. For each $(a, b, t)$ the code finds the latest $s$
    from which the limits take the diamond. For $s < t$ it stores
    $y_{b,t} \le y_{a,s}$ as `TimeCut { unit: b, period: t, needs: a, by: s }`. When no $s$
    works, $t$ is closed to $b$. A diamond that fits in the least room of a single period
    is skipped before the scan.
  - LP. `TimeExpandedGraph::build_spanned` adds one arc $(b, t) \to (a, s)$ per cut, and
    `time_expanded_size` counts them. The pricing stays a maximum closure and the master
    gains no row, because its rows come from the arcs between cells. Every integer schedule
    within the limits is a closure of the larger graph, so the Bienstock-Zuckerberg value
    is an upper bound on its NPV as before.
  - Not in the MIPs. `Problem::cuts` feeds the LP relaxation alone. The exact MIP and the
    window MIPs see the raised `earliest` and no cut rows.
  - Not for sequenced bins. `schedule_sequenced_bins` raises `InvalidInput` when either
    flag is set: its units have two nodes per period, and the cuts are not written for
    them.
  - Not in the routed schedule of M3. Its joint LP takes neither option.
  - Memory. The cuts hold a table of units by units bits (the units each unit needs), which
    `ensure_budget` checks against `max_memory_bytes` before the allocation. The work
    grows with the units times the square of the cone size.
  - Tests. `crates/core/tests/cuts.rs`: seeded 4 x 3 sections over four periods, six seeds,
    with and without a sinking rate. Every schedule within the limits, by enumeration,
    opens no unit before its probed earliest period and breaks no cut. The bound with
    probing and with cuts stays at or above the best schedule and at or below the plain
    bound, and the exact schedule with both options is the enumerated optimum.
    `python/tests/test_l22_restricted_milp.py`: 60 panels with both options, and nine
    panels over three periods against an enumeration in NumPy.
  - Measured on the 60 panels of example 13 (six periods): bound 2,448 k$ plain, 2,195 k$
    with probing, 2,168 k$ with the cuts, against the optimum of 2,109 k$. Time and
    memory: not measured.
- There is no `criterion` harness and no `mise run bench` task yet.
- Benchmarks of section 7 are not measured.

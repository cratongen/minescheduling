# M5: Two-Stage Stochastic Production Scheduling (Open Pit and Underground)

## 1. Purpose and User-Facing Workflow

Milestone 5 implements two-stage stochastic production scheduling over equally probable geological realizations (continuous grade realizations from `boitata` or `orebodies`, and categorical lithology or facies realizations from `transiograms`) for both open-pit and underground mines. Grade and domain realizations enter as columns on a `block_model` protocol object (one 1D column per scenario) or as block-major NumPy arrays of shape `(N, S)`.

Per the 2026-11-19 decision, the stochastic objective maximizes expected discounted cash flow minus deviation penalties on ore, grade, and metal targets discounted at the geological-risk discount rate $r_g$ (default $r_g = d$), plus an optional lower-tail Conditional Value-at-Risk ($\text{CVaR}_\alpha$) objective term or floor constraint on period cash flow using the Rockafellar-Uryasev linear formulation.

The first-stage extraction sequence $x_{i,t} = y_{i,t} - y_{i,t-1}$ is shared across all scenarios $s \in \{0, \dots, S-1\}$. The second-stage decisions (grade-control destination routing $d^*_{i,s}$, grade-binned stockpile reclaim $r^{(s)}_{k,j,d,t}$, target surplus/shortfall deviations $d^\pm_{r,t,s}$, and period cash-flow CVaR shortfalls $u_{t,s}$) adapt per scenario. To avoid allocating an $N \times S \times A$ array in RAM, the solver streams attribute realizations in block-major chunks in a single sequential pass per Bienstock-Zuckerberg iteration. Furthermore, the deterministic scheduler is simply this engine with $S = 1$.

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Callable, Iterable, Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...
from minescheduling import DestinationRule, Horizon, StockpileSpec

class TargetDeviationRow:
    def __init__(
        self,
        name: str,
        kind: str,  # "total_tonnes" | "ore_tonnes:<dest>" | "metal:<attr>" | "grade:<dest>:<attr>" | "attribute:<attr>[:<dest>]"
        *,
        lower: Sequence[float | None] | None = None,
        upper: Sequence[float | None] | None = None,
        shortfall_penalty: float | None = None,  # None => auto-scaled if not hard
        surplus_penalty: float | None = None,
        auto_penalty_weight: float | None = None,
        hard: bool = False,
        smooth: bool = False,  # penalize q_t - q_{t-1} instead of the band; no bounds
    ) -> None: ...

class PeriodCvarConfig:
    def __init__(
        self,
        alpha: float = 0.10,
        *,
        weight: float = 0.0,  # weight in [0, 1) blending EV and CVaR in objective
        floor_per_period: Sequence[float | None] | None = None,  # optional hard/soft CVaR floor
    ) -> None: ...

class RealizationChunk:
    def __init__(
        self,
        first_unit: int,
        tonnes: NDArray[np.float64],  # shape (n_chunk,) or (n_chunk, S)
        attributes: Mapping[str, NDArray[np.float64]],  # each shape (n_chunk, S)
        domains: NDArray[np.int32] | None = None,  # shape (n_chunk, S) from transiograms
    ) -> None: ...

class StochasticScheduleResult:
    @property
    def period(self) -> NDArray[np.int32]: ...  # shape (N,), -1 for unmined
    @property
    def objective(self) -> float: ...
    @property
    def expected_npv(self) -> float: ...
    @property
    def expected_deviation_penalty(self) -> float: ...
    @property
    def period_cash_flow_by_scenario(self) -> NDArray[np.float64]: ...  # shape (T, S)
    @property
    def period_cvar(self) -> NDArray[np.float64]: ...  # shape (T,)
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def value_of_recourse_information(self) -> float | None: ...
    @property
    def resolved_penalties(self) -> dict[str, tuple[float, float]]: ...
    @property
    def warnings(self) -> list[tuple[int, str, str]]: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> "StochasticScheduleResult": ...

def schedule_stochastic(
    num_units: int,
    num_scenarios: int,
    precedence_arcs: NDArray[np.uint32],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    target_rows: Sequence[TargetDeviationRow],
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"; one 1D column per scenario
    density_column: str = "density",
    realizations: Mapping[str, NDArray[np.float64]] | None = None,  # block-major (N, S) when columns are not on block_model
    tonnes: NDArray[np.float64] | None = None,
    domains: NDArray[np.int32] | None = None,  # block-major (N, S) int32; -1 is missing. Or a column on block_model.
    chunk_supplier: Callable[[], Iterable[RealizationChunk]] | None = None,
    scenario_probabilities: NDArray[np.float64] | None = None,
    stockpiles: Sequence[StockpileSpec] = (),
    period_cvar: PeriodCvarConfig | None = None,
    destination_stage: str = "recourse",  # "recourse" | "first_stage" | "both"
    chunk_blocks: int = 8192,
    bz_rel_tol: float = 1e-6,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    window_periods: int = 2,
    max_window_free_vars: int = 2000,
    exact_threshold_unit_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> StochasticScheduleResult: ...
```

### 2.2 Usage Sketch

```python
import numpy as np
import minescheduling as ms

horizon = ms.Horizon([1.0] * 10, discount_rate=0.10, geological_risk_rate=0.15)
rows = [
    ms.TargetDeviationRow(
        "mining",
        "total_tonnes",
        upper=[30e6] * 10,
        surplus_penalty=15.0,
    ),
    ms.TargetDeviationRow(
        "mill_ore",
        "ore_tonnes:mill",
        lower=[9.5e6] * 10,
        upper=[10.0e6] * 10,
        shortfall_penalty=25.0,
        surplus_penalty=25.0,
    ),
    ms.TargetDeviationRow(
        "cu_head_grade",
        "grade:mill:cu_pct",
        lower=[0.55] * 10,
        upper=[1.10] * 10,
        shortfall_penalty=30.0,
        surplus_penalty=20.0,
    ),
    ms.TargetDeviationRow(
        "cu_metal",
        "metal:cu_pct",
        lower=[60_000.0] * 10,
        shortfall_penalty=500.0,
    ),
]
cvar_cfg = ms.PeriodCvarConfig(alpha=0.10, weight=0.20)

stoch_res = ms.schedule_stochastic(
    num_units=len(block_tonnes),
    num_scenarios=50,
    precedence_arcs=slope_arcs,
    horizon=horizon,
    destinations=destinations,
    target_rows=rows,
    tonnes=block_tonnes,
    realizations={"cu_pct": cu_realizations},  # shape (N, 50) from boitata
    domains=facies_realizations,               # shape (N, 50) from transiograms
    period_cvar=cvar_cfg,
    destination_stage="both",
    seed=20261119,
)
assert stoch_res.objective <= stoch_res.lp_upper_bound + 1e-6
assert stoch_res.value_of_recourse_information >= -1e-9
```

## 3. Mathematical Formulation and Algorithms

### 3.1 Second-Stage Recourse Destination vs First-Stage Destination

For unit $i \in \{0, \dots, N-1\}$ and scenario $s \in \{0, \dots, S-1\}$ with probability $p_s > 0$ ($\sum_{s=0}^{S-1} p_s = 1$), let $a_{i,s}$ be the simulated attribute vector (grades, density, categorical domain).

- **Recourse mode (default)**: Grade control observes true attributes $a_{i,s}$ upon extraction and selects the optimal destination:
  $$v_{i,s} = \max_{d \in \mathcal{D}} f_d(a_{i,s}), \qquad d^*_{i,s} = \arg\max_{d \in \mathcal{D}} f_d(a_{i,s}) \quad (\text{ties broken to first-listed/waste})$$
  Expected block value is $\bar v_i = \sum_{s=0}^{S-1} p_s v_{i,s}$.
- **First-stage mode**: A single destination $d^{\text{FS}}_i$ is chosen across all scenarios:
  $$\bar v^{\text{FS}}_i = \max_{d \in \mathcal{D}} \sum_{s=0}^{S-1} p_s f_d(a_{i,s})$$
- **Jensen's Inequality and Value of Perfect Grade-Control Information**: Because $\max_d$ over affine functions $f_d$ is convex, $\bar v_i \ge \bar v^{\text{FS}}_i \ge \max_d f_d(\mathbb{E}_s[a_{i,s}])$ holds for every block $i$. When `destination_stage == "both"`, the solver reports $\sum_{t,i} \delta_t (\bar v_i - \bar v^{\text{FS}}_i) x_{i,t} \ge 0$ as the value of recourse information.

For target row $r$ (total rock tonnes, destination ore tonnes, recovered or contained metal, or linearized head-grade numerator $M_{i,s}(g_{i,s} - G_{r,t})\mathbf{1}_{\{d^*_{i,s} = d\}}$), the per-scenario coefficient is $q_{r,i,s}$.

### 3.2 Two-Stage SIP with Geological-Risk Discounting and Period Cash-Flow CVaR

Let $y_{i,t} \in \{0, 1\}$ be the first-stage cumulative extraction binary ($x_{i,t} = y_{i,t} - y_{i,t-1}$), $d^+_{r,t,s} \ge 0$ and $d^-_{r,t,s} \ge 0$ be second-stage surplus and shortfall deviation variables for target row $r$ in period $t$ and scenario $s$, $\delta_t = (1 + d)^{-\tau_t}$ be the economic discount factor, and $\gamma_t = (1 + r_g)^{-\tau_t}$ be the geological-risk discount factor on deviations (Dimitrakopoulos and Ramazan 2004; Ramazan and Dimitrakopoulos 2013).

For period $t$ and scenario $s$, define the discounted net cash flow:
$$\text{CF}_{t,s}(x, d^\pm) = \delta_t \sum_{i=0}^{N-1} v_{i,s} x_{i,t} - \gamma_t \sum_{r=0}^{R-1} \left(c^+_r d^+_{r,t,s} + c^-_r d^-_{r,t,s}\right)$$
When grade-binned stockpiles are active, fixed global bin edges $a_{k,0} < \dots < a_{k,J_k}$ classify block $i$ in scenario $s$ by its realized grade $g^{(s)}_i$, and scenario reclaim $r^{(s)}_{k,j,d,t} \ge 0$ contributes to $\text{CF}_{t,s}$ and target rows $r$.

Using Rockafellar and Uryasev (2000), the lower-tail $\text{CVaR}_\alpha(\text{CF}_t)$ at tail probability $\alpha \in (0, 1]$ is represented linearly with free variable $\eta_t \in \mathbb{R}$ (period Value-at-Risk) and auxiliary shortfall variables $u_{t,s} \ge 0$:

$$\text{CVaR}_\alpha(\text{CF}_t) = \eta_t - \frac{1}{\alpha} \sum_{s=0}^{S-1} p_s u_{t,s}, \qquad \text{subject to } \eta_t - \text{CF}_{t,s}(x, d^\pm) - u_{t,s} \le 0 \quad \forall t, s$$

With CVaR trade-off weight $\lambda_{\text{cvar}} \in [0, 1)$ (`period_cvar.weight`, default $0$):

$$\max_{y, d^\pm, \eta, u} \quad (1 - \lambda_{\text{cvar}}) \sum_{t=0}^{T-1} \sum_{s=0}^{S-1} p_s\, \text{CF}_{t,s}(x, d^\pm) + \lambda_{\text{cvar}} \sum_{t=0}^{T-1} \left( \eta_t - \frac{1}{\alpha} \sum_{s=0}^{S-1} p_s u_{t,s} \right)$$

subject to:

1. **First-stage closure precedence**:
   $$y_{i,t} - y_{j,t} \le 0 \quad \forall (i, j) \in \mathcal{E},\ \forall t; \qquad y_{i,t-1} - y_{i,t} \le 0 \quad \forall i, t; \qquad y_{i,T-1} \le 1$$
2. **Second-stage surplus rows**:
   $$\sum_{i=0}^{N-1} q_{r,i,s} x_{i,t} - d^+_{r,t,s} \le U_{r,t} \quad \forall r, t, s$$
3. **Second-stage shortfall rows (in non-negative BZ $\le$ form via $z_{r,t,s} = L_{r,t} - d^-_{r,t,s} \in [0, L_{r,t}]$)**:
   $$z_{r,t,s} - \sum_{i=0}^{N-1} q_{r,i,s} x_{i,t} \le 0, \qquad 0 \le z_{r,t,s} \le L_{r,t} \quad \forall r, t, s$$
   where substituting $d^-_{r,t,s} = L_{r,t} - z_{r,t,s}$ into $\text{CF}_{t,s}$ contributes $+\gamma_t c^-_r (z_{r,t,s} - L_{r,t})$, so maximizing cash flow rewards increasing $z_{r,t,s}$ toward $L_{r,t}$ while keeping $(y \equiv 0, z \equiv 0)$ trivially LP-feasible.
4. **Period cash-flow CVaR rows and optional floor $\varepsilon^{\text{cvar}}_t$**:
   $$\eta_t - \text{CF}_{t,s}(x, d^\pm) - u_{t,s} \le 0 \quad \forall t, s, \qquad \eta_t - \frac{1}{\alpha} \sum_{s=0}^{S-1} p_s u_{t,s} \ge \varepsilon^{\text{cvar}}_t$$
5. **Smooth rows** (`smooth=True`, issue L11): with $Q_{r,t,s} = \sum_i q_{r,i,s} x_{i,t}$, the rows of periods $t \ge 1$ bound the change from the period before with $U = L = 0$:
   $$Q_{r,t,s} - Q_{r,t-1,s} - d^+_{r,t,s} \le 0, \qquad -(Q_{r,t,s} - Q_{r,t-1,s}) - d^-_{r,t,s} \le 0$$
   In the cumulative variables a column $y_{i,t}$ enters the smooth rows of periods $t$, $t+1$, $t+2$ with $q$, $-2q$, $q$. The per-period aggregate of a smooth row holds the change, so a move of one unit re-prices its old and new periods and the period after each. Smooth rows of grade kind are rejected (a change of a ratio is not linear in $x$), and so are smooth rows with stockpiles (the per-scenario stockpile LP prices each period on its own). An `attribute:<attr>[:<dest>]` row has $q_{r,i,s} = \text{tonnes}_{i,s}\, a_{i,s}$, over every mined unit or only those routed to `<dest>`; with stockpiles a row over every mined unit keeps diverted tonnes, and a row at a destination takes reclaim at the bin edge of the attribute, as metal rows do.

### 3.3 Step-by-Step Algorithm

#### Step 1: Streamed Validation and Penalty Resolution
Iterate once through the realization chunks. Verify $\sum_{s=0}^{S-1} p_s = 1$ within $10^{-9}$ and check every value for `NaN` or `Inf` (Shield 7: if scenario $s$ contains a non-finite value, raise `InvalidInput` naming scenario $s$). Collect all scenario validation warnings. For any row using `auto_penalty_weight`, compute $\rho = \frac{0.1}{T} \sum_{i=0}^{N-1} \bar v_i^+$ and resolve $c^\pm_{r,t} = w_{\text{auto}} \cdot \rho / \text{RHS}_{r,t}$ (raising `InvalidInput` if $\text{RHS}_{r,t} == 0$ under auto mode), storing the explicit \$/unit values in `resolved_penalties`.

#### Step 2: Block-Major Streamed Bienstock-Zuckerberg LP Relaxation
All second-stage variables ($d^\pm_{r,t,s}, r^{(s)}_{k,j,d,t}, \eta_t, u_{t,s}$) are continuous and appear only in the side constraints and objective; the closure constraints involve $y_{i,t}$ alone.

1. Dualize the surplus, shortfall, stockpile, and CVaR side constraints with dual multipliers $\mu^+_{r,t,s} \ge 0$, $\mu^-_{r,t,s} \ge 0$, and $\nu_{t,s} \ge 0$. Dual feasibility bounds the multipliers inside the penalty and CVaR risk envelopes (with optional CVaR floor multiplier $\xi_t \ge 0$ when `floor_per_period` is active, replacing $\lambda_{\text{cvar}}$ by $\lambda_{\text{cvar}} + \xi_t$):
   $$0 \le \mu^\pm_{r,t,s} \le \left((1 - \lambda_{\text{cvar}}) p_s + \nu_{t,s}\right)\gamma_t c^\pm_r, \qquad 0 \le \nu_{t,s} \le \frac{(\lambda_{\text{cvar}} + \xi_t) p_s}{\alpha}, \qquad \sum_{s=0}^{S-1} \nu_{t,s} = \lambda_{\text{cvar}} + \xi_t$$
   To keep the restricted master LP compact for `mineplanning`'s pure-Rust simplex solver when $S = 50$ to $100$ realizations (where instantiating $R \cdot T \cdot S + T \cdot S \approx 3{,}000$ explicit scenario rows in every simplex solve would slow basis factorizations), the master solver uses L-shaped / Benders aggregation over the scenario subproblems: for any master candidate $\alpha$, each scenario's deviation $d^\pm_{r,t,s}$, period cash flow $\text{CF}_{t,s}$, Value-at-Risk quantile $\eta_t$, and dual multipliers $(\mu^\pm_{r,t,s}, \nu_{t,s})$ are evaluated directly in $O(S \log S + S R T)$ time and added as aggregate multi-cuts to the master LP of size $O(m + R T)$.
2. **Single sequential pass over chunks**: To assemble the pricing node weights $w_{i,t}(\mu, \nu)$ and master partition aggregates for iteration `iter`:
   - Initialize $w_{i,t} = 0$ for $(i, t) \in \{0..N-1\} \times \{0..T-1\}$ and partition aggregates $Q_{k,r,t,s} = 0$ for cell $k \in \{0..m-1\}$.
   - Stream each chunk $C$ of $n_{\text{chunk}}$ blocks (`chunk_blocks = 8192`). Within the chunk, partition blocks across Rayon threads by fixed block index sub-ranges and accumulate across scenarios $s = 0..S-1$ in fixed deterministic index order:
     $$\tilde v_i(\nu, t) = \delta_t \sum_{s=0}^{S-1} \left((1 - \lambda_{\text{cvar}})p_s + \nu_{t,s}\right) v_{i,s}$$
     $$\tilde q_{i,t}(\mu) = \sum_{s=0}^{S-1} \sum_{r=0}^{R-1} \left(\mu^+_{r,t,s} - \mu^-_{r,t,s}\right) q_{r,i,s}$$
     $$w_{i,t} = \left(\tilde v_i(\nu, t) - \tilde q_{i,t}(\mu)\right) - \left(\tilde v_i(\nu, t+1) - \tilde q_{i,t+1}(\mu)\right)\mathbf{1}_{\{t < T-1\}}$$
   - Drop chunk $C$'s memory buffer before reading the next chunk.
3. **Pseudoflow Pricing and Master Simplex Update**: Solve the single $N \cdot T$ maximum-weight closure problem with weights $w_{i,t}$ using `mineplanning`'s Hochbaum pseudoflow solver, refine the partition $\mathcal{P}^{(iter)}$, and solve the restricted master LP with `mineplanning`'s in-house simplex solver until $(Z_{\text{UB}} - Z_{\text{RMP}}) / \max(1, |Z_{\text{UB}}|) \le \text{bz\_rel\_tol}$.

#### Step 3: TopoSort Rounding and 2-Period Window Repair
1. Round $y^{\text{LP}}_{i,t}$ at each $\beta \in \text{alpha\_points}$, evaluating the exact two-stage objective (including per-scenario deviations and period cash-flow CVaR) across all scenarios in a block-major pass, and keep the best schedule.
2. Run single-block moves and 2-period window MIP repair (solved via `mineplanning`'s pure-Rust branch-and-bound solver, restricting free binary variables per window to at most `max_window_free_vars = 2000` boundary blocks). Because the partition aggregates of fixed outside-window blocks are accumulated once per window sweep, each window MIP evaluates in memory without re-streaming unchanged blocks.

### 3.4 Complexity and Numerical Robustness Notes

- **Memory Complexity**: Peak RAM for realization streaming is $O(n_{\text{chunk}} \cdot S \cdot A)$ for the active chunk plus $O(N \cdot T)$ for the time-expanded closure graph and $O(m \cdot S \cdot R \cdot T)$ for the compact master aggregates ($m \ll N \cdot T$). It never allocates $O(N \cdot S \cdot A)$.
- **Numerical Guards**:
  - When $\alpha S$ is not an integer, the Rockafellar-Uryasev LP puts exact fractional weight on the boundary scenario; never round $\alpha S$ to an integer index.
  - When $\alpha S < 5$, attach a provenance warning noting small tail sample size.

## 4. Data Structures

```rust
// crates/stochastic/src/store.rs
pub struct RealizationChunkView<'a> {
    pub first_unit: u32,
    pub num_units: u32,
    pub num_scenarios: u32,
    pub tonnes: &'a [f64],         // length num_units or num_units * S
    pub attributes: Vec<&'a [f64]>, // each length num_units * S, block-major
    pub domains: Option<&'a [i32]>,
}

pub trait ChunkedRealizationSource: Sync {
    fn num_units(&self) -> usize;
    fn num_scenarios(&self) -> usize;
    fn probabilities(&self) -> &[f64];
    fn for_each_chunk(
        &self,
        chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<(), SchedulingError>,
    ) -> Result<(), SchedulingError>;
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── stochastic/
│   ├── Cargo.toml            # depends on minescheduling-core, minescheduling-openpit, minescheduling-underground
│   └── src/
│       ├── lib.rs
│       ├── store.rs          # ChunkedRealizationSource, in-memory and callback chunk streamers
│       ├── recourse.rs       # Per-scenario destination evaluation & Jensen check
│       ├── cvar.rs           # Rockafellar-Uryasev period cash-flow CVaR rows and evaluator
│       ├── bz_stochastic.rs  # Streamed BZ pricing weight builder and master solver
│       └── repair.rs         # Thread-count-independent multi-scenario window MIP repair
└── py/
    └── src/
        └── stochastic.rs     # pyo3 bindings for schedule_stochastic
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m5_stochastic.py`.

1. **Deterministic Equivalence (`test_identical_scenarios_equal_deterministic`, `seed=20261119`)**:
   - Run $S = 5$ identical copies of a single realization with $p_s = 1/5$ and verify that the BZ LP upper bound $V_{\text{LP}}$, the rounded TopoSort objective, and the final repaired schedule are bit-for-bit identical to a deterministic $S = 1$ run.
   - Verify that $S = 1$ with prohibitive surplus penalties ($c^+_r = 10^8$) yields the exact same schedule as the hard-capacity M1 deterministic run.
2. **Recourse Dominates First-Stage and Mean-Attribute EBV (`test_jensen_and_recourse_dominance`, `seed=1055`)**:
   - Across 200 simulated blocks and $S = 20$ realizations, verify blockwise and on the schedule objective that $\text{Obj}(\text{recourse}) \ge \text{Obj}(\text{first\_stage}) \ge \text{Obj}(\text{mean\_grade})$, and verify that a `NaN` injected into scenario 3 raises `InvalidInput` naming scenario 3.
3. **Rockafellar-Uryasev Period Cash-Flow CVaR (`test_period_cvar_definitions_and_risk_shift`, `seed=42`)**:
   - On a $4 \times 2$ section ($T = 3, S = 8, \alpha = 0.25$) with a shallow low-variance ore zone and a deep high-variance zone, verify the Rockafellar-Uryasev period CVaR matches the analytical lower-tail sorted mean with fractional boundary weight, and verify that increasing `period_cvar.weight` from $0.0$ to $0.5$ or increasing `geological_risk_rate` from $0.10$ to $0.25$ shifts high-variance blocks to later periods and increases worst-quartile period cash flow.
4. **Thread-Count Independence and Streamed vs Dense Identity (`test_thread_independence_and_chunk_streaming`, `seed=20261119`)**:
   - Run `schedule_stochastic` with `chunk_blocks=3` vs `chunk_blocks=1024` and across Rayon thread pool sizes of $1, 2$, and $8$ threads. Verify the pricing weights, LP upper bound, and integer schedule `period` array are bit-identical across all combinations.
5. **Per-Period and Per-Scenario Mass and Metal Balance (`test_m5_mass_and_metal_balance`)**:
   - For every period $t \in \{0, \dots, T-1\}$ and every scenario $s \in \{0, \dots, S-1\}$, assert:
     $$\sum_{i=0}^{N-1} M_{i,s} x_{i,t} = \sum_{d \in \mathcal{D}} M^{\text{routed}}_{d,t,s}$$
     $$\sum_{i=0}^{N-1} q_{r,i,s} x_{i,t} - d^+_{r,t,s} \le U_{r,t} + 10^{-9}, \qquad \sum_{i=0}^{N-1} q_{r,i,s} x_{i,t} + d^-_{r,t,s} \ge L_{r,t} - 10^{-9}$$
     and total scenario metal mined equals total scenario metal delivered to plants, waste dumps, and closing stockpile bins within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation problems (performance numbers not measured):

- **Stochastic open-pit and underground scheduling benchmarks**: Multi-realization SGS/turning-bands extensions of `Newman1`, `Zuck_small`, and `Marvin` (20 to 100 realizations) following Ramazan and Dimitrakopoulos (2013), Boland, Dumitrescu, and Froyland (2008), and Rimélé, Dimitrakopoulos, and Gamache (2018).

### References

- Boland, N., Dumitrescu, I., and Froyland, G. (2008). A multistage stochastic programming approach to open pit mine production scheduling with uncertain geology. Optimization Online preprint (2008/10/2123).
- Dimitrakopoulos, R., and Ramazan, S. (2004). Uncertainty-based production scheduling in open pit mining. *SME Transactions*, 316, 106-112.
- Dimitrakopoulos, R. (2011). Stochastic optimization for strategic mine planning: A decade of developments. *Journal of Mining Science*, 47(2), 138-150.
- Lamghari, A., and Dimitrakopoulos, R. (2012). A diversified Tabu search approach for the open-pit mine production scheduling problem with metal uncertainty. *European Journal of Operational Research*, 222(3), 642-652.
- Montiel, L., and Dimitrakopoulos, R. (2015). Optimizing mining complexes with multiple processing and transportation alternatives: An uncertainty-based approach. *European Journal of Operational Research*, 247(1), 166-178.
- Ramazan, S., and Dimitrakopoulos, R. (2013). Production scheduling with uncertain supply: a new solution to the open pit mining problem. *Optimization and Engineering*, 14(2), 361-380.
- Rimélé, A., Dimitrakopoulos, R., and Gamache, M. (2018). A stochastic optimization method with in-pit waste and tailings disposal for open pit life-of-mine production planning. *Resources Policy*, 57, 112-121.
- Rockafellar, R. T., and Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21-41.

## 8. Risks and What is Deliberately Left Out

### Risks
- **Master Problem Row Growth with Many Scenarios and Stockpile Bins**: With $S$ scenarios, $T$ periods, and $\sum_k J_k$ stockpile bins, second-stage side rows grow linearly with $S$. Mitigation: target rows without stockpile coupling collapse into active dual pricing weights in a single chunk pass, and the in-house dual simplex solver exploits the block-diagonal scenario structure of the deviation variables $d^\pm_{r,t,s}$ and $u_{t,s}$ via L-shaped / Benders multi-cut aggregation and bounded-variable dual updates without instantiating dense $S \times S$ basis blocks.

### Deliberately Left Out of M5
- **Pre-computed EBV realization caches and int32 `rmult` truncation**: Excluded; the solver always streams raw attributes in `float64` and evaluates destination recourse on the fly.
- **Inverse-CDF independent histogram sampling of block grades**: Excluded because independent per-block sampling destroys spatial correlation across adjacent SMU blocks.
- **Genetic algorithms with fixed populations or hidden weights**: Excluded in favour of the BZ LP relaxation bound and Rockafellar-Uryasev CVaR formulation.

## 9. Implementation Departures

The shipped M5 differs from this design in these points:

- **Master problem**: the BZ master holds every deviation, `eta_t`, and `u_{t,s}` column explicitly, with no L-shaped or Benders aggregation. Pricing projects the master duals onto the dual envelope of those columns (`mu <= ((1 - w) p + nu) gamma c`, `nu <= (w + xi) p / alpha`, `sum nu = w + xi`) and boxes `eta_t` between cash-flow bounds, so every pricing step gives a valid upper bound.
- **Partition and pricing**: the first partition is period and sign of the expected unit value. The aggregates run in parallel over the periods (every cell lies in one), each summing its units in index order, so they do not depend on the thread count. Above 200 cells the partition is merged along the master basis as in M1 section 3.2, and each pricing starts from the flow of the previous one. The ultimate-pit restriction of M1 is not used: shortfall, grade, and smooth rows, CVaR, stockpiles, and forced extraction can all make a unit outside the expected-value pit worth mining.
- **CVaR floors**: `floor_per_period` rows are hard in the integer phase. The master gives them an elastic slack at cost 1e4 per unit, so a coarse partition stays feasible; the master lower bound counts only once the slack is zero. A schedule that misses a floor raises `InfeasibleSchedule` with row `cvar_floor`.
- **Integer phase**: window MIP repair is replaced. Rounding scores per-unit thresholds at each `alpha_points` value and, for each distinct mined set, the expected-time order and the cone orders of the M1 integer phase filled into the LP's expected period tonnage. When `N * T <= exact_threshold_unit_periods`, branch and bound solves the extensive form within `node_limit` and the M1 work budget, or is skipped when that budget buys fewer than 200 nodes. Otherwise, and after a node-limit stop, streamed single-unit moves improve the best schedule and `perturbations` schedules filled in seeded cone orders. A descent stops after 20 sweeps or when a sweep gains less than 1e-5 of the objective. `window_periods` and `max_window_free_vars` are dropped; `node_limit`, `perturbations`, and `bz_max_iters` are added.
- **Target rows**: `hard` is dropped; a large penalty makes a target hard in effect. Grade rows are linearized as `A - g B` and need explicit penalties per tonne times grade unit.
- **Domains**: `domain_destinations` maps categorical codes to the destinations they may go to; codes outside the map and -1 allow all destinations.
- **Stockpiles (L08)**: stockpiles are second-stage recourse on the scheduled first stage, not columns of the BZ LP. The engine schedules the periods without them; then, per scenario and in parallel by scenario index, an LP over `theta[k,j,t]` (the share of the members of bin `(k, j)` mined in `t` sent to the pile, one share for the whole bin and period), reclaim `r[k,j,d,t]`, closing inventory, and the deviations of the target rows maximizes that scenario's cash flow. Bin edges are global (given, or `edge_method` over the pooled eligible (unit, scenario) grades weighted by `p_s` times tonnes; the pooled sample is in the memory estimate). A unit joins the first listed pile whose window and edges hold its scenario grade and whose reclaim destinations its domain allows. Reclaim is priced at the lowest or highest grade of the bin's mined members in that scenario (lowest for value and shortfall sides, highest for surplus sides), which gives `0 <= v_true - v_bin <= delta_v_bound` per scenario, with penalty terms in the bound. First-stage destinations and CVaR floors are rejected with stockpiles; with a CVaR weight, each scenario's LP still maximizes its own cash flow. L15 moved the bound and the report onto the stockpiles (next item).
- **Stockpiles in the relaxation (L15)**: the BZ master carries, per bin `(k, j)`, period, and scenario, the diverted tonnes `f`, the reclaim `r[d]` to each reclaim destination, and the closing inventory `c`, with the rows `f - E(x) <= 0` (`E` the tonnes of the bin's members mined in the period, linear in the cells), `c_t - c_{t-1} - f_t + sum_d r_t = 0`, and the capacity rows. Bin membership is fixed per unit and scenario, so only the share `theta` of L08 is bilinear; the relaxation replaces `theta V` and `theta (a - g b)` by `f` times the extreme per-tonne value or row term over the bin's members (least value; largest surplus term, smallest shortfall term) and prices reclaim at the optimistic edges over all members (highest grade where a higher grade pays). Every plan of the per-scenario recourse LP is feasible in it at no lower cash flow, and every column is boxed by the bin's member tonnes. Pricing adds the link multiplier times the unit's tonnes to the weight of `x_{i,t}`, and the Lagrangian bound adds, for each stockpile column, its upper bound times its positive reduced cost at the projected side-row multipliers and the master duals of the stockpile rows (link and capacity duals clamped at zero), plus the capacity terms. The `eta_t` box widens by the most the stockpile columns move a period cash flow. `lp_upper_bound` and `master_lower_bound` are now reported with stockpiles and the `stockpile_recourse` warning is gone. The LP fractions, and so the TopoSort candidates, see the stockpiles; the integer phase (candidate scoring, branch and bound, move search) still scores without them, so the chosen periods can differ from L08's in either direction. Oracles: the extensive LP with the same stockpile columns (`exact::build` with the relaxation) matched by the BZ bound within 1e-6, and the L08 hand optimum, where one-member bins make the bound equal to it. `evaluate_fixed_schedule` takes `stockpiles` and runs the same recourse LP on the given periods. `summarize_period_schedule` reports a stochastic result with stockpiles as expected flows (pit to destination, pit to pile, pile to destination with the perfectly mixed reclaimed metal) and adds the risk profile of each pile's inflow, reclaim, and closing tonnes; `ore_mined_tonnes` and `ore_<attr>_metal` count what goes straight from the pit to processing.
- **Scenario subsets and warnings (L08)**: `scenarios` wraps the source in a subset view that copies the chosen scenario columns of each chunk; `scenario_probabilities` is checked over all scenarios and renormalized on the subset. `scenario_warnings` `(scenario, code, message)` are filtered to the scenarios used and kept on `scenario_warnings` of the result with their input indices, separate from `warnings`, whose first field is a period.
- **Provenance (L08)**: the result holds a `provenance` record of every applied parameter, serialized with the result.
- **Lagged precedence (L09)**: `arc_lag_periods` (one integer per arc) makes every arc
  finish-to-start, `t_i >= t_j + 1 + lag`; without it arcs stay `t_i >= t_j`. The core `Problem`
  stores a period offset `1 + lag` per arc (`with_lags`) and raises `earliest` along it. The
  time-expanded graph links `(i, t)` to `(j, t - offset)` and omits nodes before `earliest`,
  so the BZ master and pricing run over the node list `gid` rather than all `N T` pairs.
  `clean_fractions`, the extensive form, the move window, and the rounded schedules use the offsets.
  The deterministic `schedule_units` rejects lagged arcs. The oracle is the NumPy brute force
  over every period assignment with the lagged feasibility rule.
- **Acceptance oracles**: NumPy brute force over every period assignment on 5-unit, 2-period, 4-scenario instances (with and without CVaR, with a CVaR floor), the Rockafellar-Uryasev maximum over breakpoints, `schedule_openpit_dbs` with a hard capacity against a 1e8 surplus penalty at `S = 1`, the `S` identical realizations reduction, and the mean-grade reduction of the first-stage mode. The geological-risk discount is checked through the brute-force cash flows, not as a separate shift property.
- **Fixed-schedule evaluation (L10)**: `evaluate_fixed_schedule` replays a given period vector through the report pass of `schedule_stochastic` and returns a `StochasticSchedule` with `method = "fixed"`. `lp_upper_bound`, `master_lower_bound`, and `toposort_threshold` are `Option<f64>` in Rust (None for an evaluated schedule, NaN in Python), so the JSON round trip keeps working. Its memory estimate leaves out the time-expanded graph, which it never builds. A missed CVaR floor is a `cvar_floor` warning, not an error. `summarize_period_schedule` reports the minimum, mean, maximum, P10, P50, and P90 over the realizations of ore tonnes, ore metal, and cumulative NPV. The value of the stochastic solution and the wait-and-see matrix live in example 07, not in library functions.
- **Reblocked units (L17)**: `aggregate_smu_realizations` and `schedule_reblocked_stochastic` (`crates/stochastic/src/reblock.rs`). `RealizationAggregator` takes chunks of SMU realizations (SMU indices, one SMU-major array per realized attribute, optional caller values), routes each SMU in each scenario, and adds tonnes, attribute mass, and value to `UnitRealizations`: `(u, s, d)` tonnes, `(u, s, d, a)` mass, `(u, s)` value, sized against the memory budget before allocation. SMUs without realizations enter every scenario with their deterministic routing. Per-scenario sums over the SMUs (compensated) are kept beside the unit sums, and `verify_balance` compares the two to 1e-9 relative. The scheduler reads the unit sums through a new optional `routed` payload of `RealizationChunkView`: `Model::unit` builds the coefficient record from it (value, tonnes, metal, and row terms per scenario) and the report adds tonnes and metal per destination, so the BZ relaxation, rounding, branch and bound, and the move search run unchanged. A routed source takes recourse routing only: first-stage destinations, stockpiles, domain destinations, and scenario subsets raise `InvalidInput`. `destination` holds the destination with most tonnes per unit and scenario, and the first-stage value is NaN. Tonnes are not simulated. With `factor = (1, 1, 1)` and realizations on every SMU the schedule equals `schedule_stochastic` on the dense realizations (tested on both paths).
- **Transition depth (L13)**: `optimize_transition_depth` (`crates/stochastic/src/transition.rs`)
  loops over nested shells (AASMP ch. 37 and ch. 19). Per shell it schedules the whole shell
  over the periods before the transition period and the stopes left by the pit and the crown
  pillar from that period on, with this engine, and returns `E[NPV_OP] + E[NPV_UG] - C_z`, the
  value per realization, the stope status, and the tonnes and metal of the pit, pillar, stope,
  and other block sets. It needs three engine terms that `schedule_stochastic` does not expose
  (`UnitTerms`): a per-unit cost subtracted from every destination value, a per-unit earliest
  period (the core `Problem.earliest`, now also honoured by the move search), and forced
  extraction of every unit. Forced extraction fixes the master cells of the last period at 1,
  adds `2 sum |w| + 1` to the pricing weight of every last-period node so the closure holds all
  of them (the weight is taken back out of the bound), bounds `y_{i,T-1}` below by 1 in the
  extensive form, and keeps the move search and its starts from unmining a unit. The stope
  adjacency (eq. 12) and backfill exposure cap of the KB check are not rows here; the caller
  declares a stope DAG that implies them (blueprint 06 §1.7). Oracle: the exact enumeration of
  mining-kb `scheduling-extensions/py/test_op_ug_transition.py`, matched within 1e-6 per shell.
- **Performance**: not measured.

# M3: Open-Pit Dynamic Cut-Off Policy, Grade-Binned Stockpiles, and Blending

## 1. Purpose and User-Facing Workflow

Milestone 3 expands open-pit strategic scheduling with three coupled capabilities:

1. **Dynamic life-of-mine cut-off grade optimization (Lane's algorithm)**: Computes the remaining-reserve value function $V(R)$ by a backward dynamic program along the phase/panel extraction sequence, and reports both the exact backward-DP policy and Lane's limiting ($g_m, g_h, g_k$) and balancing ($g_{mh}, g_{hk}, g_{mk}$) cut-offs per period.
2. **Grade-binned stockpiles with optional successive-LP (SLP) mixing pass**: Per the 2026-11-19 decision, each stockpile is split into fixed grade bins (with default bin edges chosen by an exact 1D dynamic program minimizing the a-priori error bound proxy $\sum_j h_j m_j$). Cumulative reclaim is bounded by cumulative inflow per bin using conservative bin-edge coefficients ($\ell^q_{kj}$ or $u^q_{kj}$) so every row stays linear inside the Bienstock-Zuckerberg solver. An optional successive-LP pass (using `mineplanning`'s pure-Rust simplex solver) then refines reclaim flows under perfect bin mixing within a trust region. The result always reports the binned objective $V_{\text{bin}}$, the true mixed value of the binned plan $V_{\text{true}}(P_0)$, the analytical approximation bound $\Delta V(P_0)$, and (when run) the SLP mixed objective $V_{\text{mix}}$.
3. **Multi-destination routing and linearized head-grade blending**: Routes extracted material across multiple processing plants, leach pads, grade-binned stockpiles, and waste dumps under lower and upper head-grade bounds $[G_{\min}, G_{\max}]$ for both payable and deleterious attributes.

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...
from minescheduling import CapacityLimit, DestinationRule, Horizon

class LaneConfig:
    def __init__(
        self,
        price: float,
        selling_cost: float,
        milling_cost_per_t: float,
        mining_cost_per_t: float,
        fixed_cost_per_year: float,
        recovery: float,
        mining_capacity_tpy: float,
        milling_capacity_tpy: float,
        refining_capacity_py: float,
        discount_rate: float,
    ) -> None: ...

class LaneCutoffSchedule:
    @property
    def period_cutoffs_dp(self) -> NDArray[np.float64]: ...
    @property
    def period_cutoffs_lane_fixed_point(self) -> NDArray[np.float64]: ...
    @property
    def remaining_npv_dp(self) -> NDArray[np.float64]: ...
    @property
    def limiting_cutoffs(self) -> dict[str, NDArray[np.float64]]: ...  # gm, gh, gk, gmh, ghk, gmk
    @property
    def npv_dp(self) -> float: ...
    @property
    def npv_lane_fixed_point(self) -> float: ...
    @property
    def npv_breakeven(self) -> float: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...

class StockpileSpec:
    def __init__(
        self,
        name: str,
        binning_attribute: str,
        *,
        num_bins: int = 4,
        bin_edges: Sequence[float] | None = None,  # None => 1D DP optimal edges
        edge_method: str = "dp",  # "dp" | "quantile"
        max_capacity_tonnes: float | None = None,
        holding_cost_per_t: float = 0.0,
        reclaim_destinations: Sequence[str] = ("mill",),
        reclaim_cost_per_t: float = 0.5,
    ) -> None: ...

class BlendingConstraint:
    def __init__(
        self,
        destination: str,
        attribute: str,
        *,
        min_grade: Sequence[float | None] | float | None = None,
        max_grade: Sequence[float | None] | float | None = None,
        soft_penalty_per_unit: float | None = None,  # None => hard constraint
    ) -> None: ...

class StockpileScheduleResult:
    @property
    def period(self) -> NDArray[np.int32]: ...
    @property
    def routing_fractions(self) -> NDArray[np.float64]: ...  # shape (N, D, T)
    @property
    def bin_edges(self) -> dict[str, NDArray[np.float64]]: ...
    @property
    def bin_inflow_tonnes(self) -> NDArray[np.float64]: ...   # shape (K, J, T)
    @property
    def bin_reclaim_tonnes(self) -> NDArray[np.float64]: ...  # shape (K, J, D, T)
    @property
    def bin_closing_tonnes(self) -> NDArray[np.float64]: ...  # shape (K, J, T)
    @property
    def v_bin(self) -> float: ...
    @property
    def v_true_of_binned_plan(self) -> float: ...
    @property
    def delta_v_bound(self) -> float: ...
    @property
    def v_mix(self) -> float | None: ...
    @property
    def lp_upper_bound(self) -> float: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...

def optimize_lane_cutoffs(
    increment_tonnes: NDArray[np.float64],
    increment_grades: NDArray[np.float64],
    config: LaneConfig,
    *,
    num_reserve_steps: int = 200,
    cutoff_grid: NDArray[np.float64] | None = None,
) -> LaneCutoffSchedule: ...

def schedule_openpit_stockpiles_blending(
    precedence_arcs: NDArray[np.uint32],
    horizon: Horizon,
    destinations: Sequence[DestinationRule],
    stockpiles: Sequence[StockpileSpec],
    capacities: Sequence[CapacityLimit],
    blending: Sequence[BlendingConstraint] = (),
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"
    density_column: str = "density",
    coords: NDArray[np.float64] | None = None,
    tonnes: NDArray[np.float64] | None = None,
    attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    run_mixing_pass: bool = False,
    slp_max_iters: int = 50,
    slp_initial_trust_radius: float = 0.1,
    slp_rel_tol: float = 1e-6,
    max_window_free_vars: int = 2000,
    seed: int = 42,
    toposort_variants: Sequence[int | Mapping[str, Any]] = (),  # L20: extra rounding candidates
    restricted_milp: str | None = None,  # L22: "time_window", "one_dest", "stockpile_dest", "waste_dest"
    milp_node_limit: int | None = None,  # L22
) -> StockpileScheduleResult: ...
```

### 2.2 Usage Sketch

```python
import minescheduling as ms

stockpile = ms.StockpileSpec(
    "lg_pad",
    binning_attribute="cu_pct",
    num_bins=4,
    max_capacity_tonnes=15e6,
    holding_cost_per_t=0.10,
    reclaim_destinations=("mill",),
    reclaim_cost_per_t=0.60,
)
blend = [
    ms.BlendingConstraint("mill", "cu_pct", min_grade=0.45),
    ms.BlendingConstraint("mill", "as_ppm", max_grade=250.0),
]

res = ms.schedule_openpit_stockpiles_blending(
    coords=block_coords,
    tonnes=block_tonnes,
    attributes={"cu_pct": cu_pct, "as_ppm": as_ppm},
    precedence_arcs=slope_arcs,
    horizon=horizon,
    destinations=destinations,
    stockpiles=[stockpile],
    capacities=capacities,
    blending=blend,
    run_mixing_pass=True,
    seed=20261119,
)
assert res.v_bin <= res.v_true_of_binned_plan <= res.v_bin + res.delta_v_bound + 1e-6
assert res.v_mix is not None and res.v_mix >= res.v_true_of_binned_plan - 1e-6
```

## 3. Mathematical Formulation and Algorithms

### 3.1 Lane's Tri-Bottleneck Cut-Off Policy via Backward Dynamic Programming

Given an ordered sequence of reserve increments with total rock tonnage $R_{\text{tot}}$, mining capacity $M$, milling capacity $H$, refining capacity $K$, unit prices/costs $(P, r, c, m, F)$ with net metal price $s = P - r$, metallurgical recovery $y$, and annual discount rate $d$:

At sequence position $R \in [0, R_{\text{tot}}]$ and candidate cut-off grade $g_c$:
- Ore fraction above cut-off: $x(g_c) = \int_{g_c}^\infty f(g; R)\,dg$
- Mean ore grade above cut-off: $\bar g(g_c) = \frac{1}{x(g_c)} \int_{g_c}^\infty g f(g; R)\,dg$
- Recovered metal per tonne of rock: $q(g_c) = x(g_c)\,\bar g(g_c)\,y$
- Binding rock extraction rate per period: $Q(g_c) = \min\left(M,\ \frac{H}{x(g_c)},\ \frac{K}{q(g_c)}\right)$

#### Backward Bellman Equation for $V(R)$
Because the opportunity cost $O_t = d \cdot V_t$ depends on all future cut-offs, a single forward pass with unrefreshed $V_t$ is stale. The engine first solves the 1D backward dynamic program over discretized remaining reserve $R$. Let $\tau(R, g_c) = \min\left(1,\ \frac{R}{Q(g_c)}\right) \in (0, 1]$ be the duration in years required to exhaust the current step of $\min(R, Q(g_c))$ rock tonnes at extraction rate $Q(g_c)$, with exact fractional-period discount factor $(1 + d)^{-\tau(R, g_c)}$:

$$V(R) = \max\left(0,\ \max_{g_c} \frac{\left( Q(g_c)\,[s\,q(g_c) - c\,x(g_c) - m] - F \right)\tau(R, g_c) + V(R - \tau(R, g_c)\,Q(g_c))}{(1 + d)^{\tau(R, g_c)}}\right)$$

with boundary condition $V(0) = 0$. Using $V_t = V(R_t)$ at each period $t$, define total time cost $T_t = F + d \cdot V_t$ and evaluate Lane's three limiting and three balancing cut-offs (Lane 1964, 1988):

$$g_m = \frac{c}{y s}, \qquad g_h = \frac{c + T_t / H}{y s}, \qquad g_k = \begin{cases} \dfrac{c}{y(s - T_t / K)} & \text{if } s > T_t / K \\ +\infty & \text{if } s \le T_t / K \end{cases}$$
$$x(g_{mh}) = \frac{H}{M}, \qquad \bar g(g_{hk})\,y = \frac{K}{H}, \qquad x(g_{mk})\,\bar g(g_{mk})\,y = \frac{K}{M}$$
$$G_{mh} = \operatorname{clamp}(g_{mh}, g_m, g_h), \qquad G_{hk} = \operatorname{clamp}(g_{hk}, g_h, g_k), \qquad G_{mk} = \operatorname{clamp}(g_{mk}, g_m, g_k)$$
$$g^*(t) = \operatorname{median}(G_{mh}, G_{hk}, G_{mk})$$

Notice the explicit guard on $g_k$ when $T_t / K \ge s$ (refining cannot cover time cost at any grade, so $g_k = +\infty$) and the pairwise clamping of the three candidate optima $(G_{mh}, G_{hk}, G_{mk})$ before taking the 3-value median (Lane 1988, Chapter 5).

The engine also runs Lane's iterative forward-backward fixed point to convergence and reports both $V_{\text{DP}}$ and $V_{\text{Lane}}$ side by side.

### 3.2 Grade-Binned Stockpiles and Linearized Blending

#### Optimal Bin Edges by 1D Dynamic Programming
For stockpile $k$ with $J_k$ bins on primary attribute $g^0$, let the eligible blocks ($g^0_i \ge g_{\text{marg}}$) have sorted grades $v_1 < \dots < v_n$ with tonnages $m(v)$. When `bin_edges` is `None` and `edge_method == "dp"`, choose bin edges $a_{k,0} < a_{k,1} < \dots < a_{k,J_k}$ by solving the 1D DP in $O(J_k n^2)$ time that minimizes the a-priori error bound proxy:

$$\min_{a_{k,1} < \dots < a_{k,J_k-1}} \sum_{j=1}^{J_k} (a_{k,j} - a_{k,j-1}) \sum_{v \in [a_{k,j-1}, a_{k,j})} m(v)$$

For each bin $j \in \{1, \dots, J_k\}$ and attribute $q$ (primary or secondary), compute the exact interval bounds over eligible blocks in bin $j$:
$$\ell^q_{kj} = \min_{i \in \text{bin}(k,j)} g^q_i, \qquad u^q_{kj} = \max_{i \in \text{bin}(k,j)} g^q_i, \qquad h^q_{kj} = u^q_{kj} - \ell^q_{kj}$$
If a bin contains zero eligible blocks, drop the empty bin and report it in provenance.

#### Linear Variables, Cumulative Mass Balance, and Conservative Edge Rule
Let $y_{i,t} \in [0, 1]$ be the cumulative fraction of block $i$ extracted by period $t$ ($x_{i,t} = y_{i,t} - y_{i,t-1}$), $w_{i,d,t} \in [0, 1]$ be the fraction of block $i$ routed to destination $d \in \mathcal{D}(i)$ in period $t$ (where a block $i$ with primary grade $g^0_i$ is eligible for at most one fixed bin $j(i)$ per stockpile $k$, and $\sum_{d \in \mathcal{D}(i)} w_{i,d,t} = x_{i,t}$), and $r_{k,j,d,t} \ge 0$ be the tonnage reclaimed from bin $j$ of stockpile $k$ to processing destination $d$ in period $t$.

In the Bienstock-Zuckerberg decomposition:
- Given dual multipliers $\mu^*$ on the capacity, stockpile, and blending side constraints, the Lagrangian reduced value of routing unit $i$ to destination $d \in \mathcal{D}(i)$ in period $t$ is $\tilde v_{i,d,t}(\mu^*)$. Because $\sum_{d \in \mathcal{D}(i)} w_{i,d,t} = x_{i,t}$ with $w_{i,d,t} \ge 0$, optimal destination selection in the pricing subproblem sets $d^*_{i,t}(\mu^*) = \arg\max_{d \in \mathcal{D}(i)} \tilde v_{i,d,t}(\mu^*)$ for each $(i, t)$, reducing the pricing subproblem to a standard $N \cdot T$-node maximum-weight closure problem on $y_{i,t}$ solved by Hochbaum pseudoflow.
- In the restricted master problem (RMP), each partition cell $P_m$ aggregates block extraction $\alpha_m$ and allows destination split variables $w_{m,d}$ across the eligible destinations of cell $P_m$, while the continuous reclaim variables $r_{k,j,d,t}$ ($K \cdot J \cdot |\mathcal{D}_{\text{proc}}| \cdot T$ variables total) live directly in the RMP solved by `mineplanning`'s in-house simplex solver.
- Closing inventory is the linear expression:

$$s_{k,j,t} = \sum_{\tau=0}^t \sum_{i \in \text{bin}(k,j)} M_i\, w_{i,\text{stock}_k,\tau} - \sum_{\tau=0}^t \sum_{d \in \mathcal{D}_{\text{proc}}} r_{k,j,d,\tau}$$

1. **Cumulative reclaim feasibility (non-negative inventory)**:
   $$\sum_{\tau=0}^t \sum_{d \in \mathcal{D}_{\text{proc}}} r_{k,j,d,\tau} - \sum_{\tau=0}^t \sum_{i \in \text{bin}(k,j)} M_i\, w_{i,\text{stock}_k,\tau} \le 0 \quad \forall k, j, t$$
2. **Stockpile total capacity**:
   $$\sum_{j=1}^{J_k} s_{k,j,t} \le \text{Cap}_k^{\max} \quad \forall k, t$$
3. **Conservative head-grade blending rows**:
   For processing destination $d$, attribute $q$, and period $t$:
   - Upper grade bound $G^q_{d,t,\max}$ uses the upper bin edge $u^q_{kj}$:
     $$\sum_{i=0}^{N-1} M_i \left(g^q_i - G^q_{d,t,\max}\right) w_{i,d,t} + \sum_{k} \sum_{j=1}^{J_k} \left(u^q_{kj} - G^q_{d,t,\max}\right) r_{k,j,d,t} \le 0$$
   - Lower grade bound $G^q_{d,t,\min}$ uses the lower bin edge $\ell^q_{kj}$:
     $$\sum_{i=0}^{N-1} M_i \left(G^q_{d,t,\min} - g^q_i\right) w_{i,d,t} + \sum_{k} \sum_{j=1}^{J_k} \left(G^q_{d,t,\min} - \ell^q_{kj}\right) r_{k,j,d,t} \le 0$$
   - In the objective, reclaim $r_{k,j,d,t}$ uses $\ell^q_{kj}$ for attributes with positive net value coefficient $c_{q,d} > 0$ (payable metals) and $u^q_{kj}$ for penalty attributes ($c_{q,d} < 0$).

#### Analytical Error Bound Guarantee
Because any convex combination of material inside $[\ell^q_{kj}, u^q_{kj}]$ remains inside $[\ell^q_{kj}, u^q_{kj}]$ under any operational reclaim policy (perfect mixing, FIFO, LIFO), any schedule $P$ feasible under the conservative edge rules is 100% feasible under true mixed grades, and its true mixed value $V_{\text{true}}(P)$ satisfies:

$$0 \le V_{\text{true}}(P) - V_{\text{bin}}(P) \le \Delta V(P) = \sum_{t=0}^{T-1} \delta_t \sum_{k,j,d,q} |c_{q,d}|\, h^q_{kj}\, r_{k,j,d,t}$$

#### Optional Successive-LP (SLP) Mixing Pass
When `run_mixing_pass=True`, the extraction sequence $x_{i,t}$ from $P_{\text{bin}}$ is held fixed while destination routing and stockpile bin reclaims are refined over aggregate period-bin groups (keeping the SLP subproblem to $< 1{,}000$ variables and rows for the in-house simplex solver):

1. Initialize $P^{(0)} = P_{\text{bin}}$ (the feasible grade-binned schedule), simulate forward perfect mixing inside each bin ($M_{kj,t}$ available pre-reclaim tonnes, $Q^q_{kj,t}$ pre-reclaim attribute mass, mixed grade $\bar g^q_{kj,t} = Q^q_{kj,t} / M_{kj,t}$, falling back to conservative edge when $M_{kj,t} < 10^{-6}\text{ t}$), and set $V^{(0)} = V_{\text{true}}(P^{(0)})$ and trust radius $\Delta_{\text{trust}} = 0.1 \times H^{\max}$.
2. For iteration $\nu = 1, \dots, 50$:
   - Linearize the bilinear reclaimed attribute mass $f(M, Q, r) = (Q^q_{kj,t} / M_{kj,t})\, r_{k,j,d,t}$ by first-order Taylor expansion around $(M^{(\nu-1)}_{kj,t}, Q^{q,(\nu-1)}_{kj,t}, r^{(\nu-1)}_{k,j,d,t})$ with $\bar g^{q,(\nu-1)}_{kj,t} = Q^{q,(\nu-1)}_{kj,t} / M^{(\nu-1)}_{kj,t}$:
     $$\widehat{Q}^{\text{rec},(\nu)}_{k,j,d,q,t} = \bar g^{q,(\nu-1)}_{kj,t}\, r_{k,j,d,t} + \frac{r^{(\nu-1)}_{k,j,d,t}}{M^{(\nu-1)}_{kj,t}} \left( Q^q_{kj,t} - \bar g^{q,(\nu-1)}_{kj,t}\, M_{kj,t} \right)$$
     where pre-reclaim mass $M_{kj,t} = s_{k,j,t-1} + I_{k,j,t}$ and pre-reclaim attribute mass $Q^q_{kj,t} = Q^{\text{close},q}_{k,j,t-1} + Q^{\text{in},q}_{k,j,t}$ are linear functions of the period inflow and prior reclaim variables.
   - Add $L_\infty$ trust-region bounds $|r_{k,j,d,t} - r^{(\nu-1)}_{k,j,d,t}| \le \Delta_{\text{trust}}$ and $|I_{k,j,t} - I^{(\nu-1)}_{k,j,t}| \le \Delta_{\text{trust}}$ and solve the resulting compact LP with `mineplanning`'s pure-Rust simplex solver.
   - Evaluate the candidate flow $P_{\text{cand}}$ under exact forward mixing. If $V_{\text{true}}(P_{\text{cand}}) > V^{(\nu-1)}$ and all true blending rows hold within $10^{-9}$, accept $P^{(\nu)} = P_{\text{cand}}$ and $V^{(\nu)} = V_{\text{true}}(P_{\text{cand}})$; otherwise halve $\Delta_{\text{trust}} \leftarrow \Delta_{\text{trust}} / 2$.
   - Stop when relative gain $(V^{(\nu)} - V^{(\nu-1)}) / \max(1, |V^{(\nu-1)}|) < 10^{-6}$ or $\Delta_{\text{trust}} < 10^{-6} H^{\max}$.
3. Guarantee: $V_{\text{mix}} \ge V_{\text{true}}(P_0) \ge V_{\text{bin}}$.

### 3.3 Complexity and Numerical Robustness Notes

- **Complexity**: Backward DP for Lane's value function $V(R)$ on $G_{\text{steps}}$ reserve slices and $C_{\text{grid}}$ candidate cut-offs takes $O(G_{\text{steps}} \cdot C_{\text{grid}})$. Optimal bin-edge DP takes $O(J_k n^2)$ over distinct rounded grades. Each SLP iteration solves one compact LP over destination routing and bin reclaim flows with the in-house simplex solver.
- **Numerical Guards**:
  - **Zero-denominator blending shield**: Linearized blending rows $\sum M_i(g_i - G_{\max})w_{i,d,t} \le 0$ avoid $0/0$ in waste-only stripping periods; during forward simulation, head-grade checks activate only when plant feed $\sum M_i w_{i,d,t} + \sum r_{k,j,d,t} > 10^{-6}\text{ t}$.
  - **Empty bin in SLP**: When $M_{kj,t} < 10^{-6}\text{ t}$, the derivative of $Q/M$ is ill-conditioned; the linearizer pins the bin grade to its conservative edge $\ell^q_{kj}$ or $u^q_{kj}$.

## 4. Data Structures

```rust
// crates/openpit/src/stockpile.rs
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StockpileBin {
    pub bin_index: u16,
    pub grade_min: f64,
    pub grade_max: f64,
    pub attr_lower: Vec<f64>, // l^q_{kj} per attribute q
    pub attr_upper: Vec<f64>, // u^q_{kj} per attribute q
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StockpileModel {
    pub id: u16,
    pub name: String,
    pub binning_attr_idx: usize,
    pub bins: Vec<StockpileBin>,
    pub max_capacity_tonnes: Option<f64>,
    pub holding_cost_per_t: f64,
    pub reclaim_cost_per_t: f64,
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── openpit/
│   └── src/
│       ├── lane.rs           # Backward DP for V(R), limiting/balancing cut-offs, fixed-point solver
│       ├── stockpile.rs      # 1D DP bin-edge optimizer, cumulative bin inequalities, Delta-V bound
│       ├── blending.rs       # Linearized head-grade rows (hard and soft deviation forms)
│       └── slp_mixing.rs     # Trust-region successive-LP mixing pass over mineplanning simplex
└── py/
    └── src/
        └── stockpile.rs      # pyo3 bindings for LaneConfig, StockpileSpec, BlendingConstraint
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m3_stockpiles_blending.py`.

1. **Lane Backward DP vs Fixed Point and Breakeven (`test_lane_value_function_backward_dp`, `seed=18`)**:
   - On a 5-stage synthetic deposit with lognormal grade distribution, verify $\text{NPV}_{\text{breakeven}} \le \text{NPV}_{\text{one\_pass}} \le \text{NPV}_{\text{Lane\_fixed\_point}} \le \text{NPV}_{\text{backward\_DP}}$, verify cut-off grade decays monotonically to $g_{\text{marg}}$ as $R \to 0$, and verify simulating the DP cut-off policy forward reproduces $V(R_{\text{tot}})$ within $2 \times 10^{-3}$ relative grid tolerance.
2. **DP Bin Edges Beat or Match Quantiles (`test_bin_edges_dp_vs_quantiles`, `seed=1059`)**:
   - Across 40 seeded lognormal grade arrays ($N = 200$, $J = 4$), verify the 1D DP bin edges match exhaustive enumeration of all $\binom{n-1}{J-1}$ cuts on small $n = 25$ to $10^{-12}$, and achieve $\sum_j h_j m_j$ strictly lower than or equal to equal-tonnage quantiles on all 40 cases.
3. **Conservative Edges, True Mixed Feasibility, and SLP Improvement (`test_conservative_edges_and_slp_relations`, `seed=20261119`)**:
   - On a $5 \times 14$ 2D pit ($T = 5$, 1 stockpile with 4 bins, mill capacity $1{,}000\text{ t/period}$, $G_{\min}^{\text{Cu}} = 0.50\%$, $G_{\max}^{\text{As}} = 200\text{ ppm}$), verify:
     - Every period's true mixed mill feed grade satisfies $0.50 \le \bar g_{\text{Cu},t}$ and $\bar g_{\text{As},t} \le 200.0$.
     - $0 \le V_{\text{true}}(P_0) - V_{\text{bin}}(P_0) \le \Delta V(P_0) + 10^{-9}$.
     - With `run_mixing_pass=True`, $V_{\text{mix}} \ge V_{\text{true}}(P_0) \ge V_{\text{bin}}(P_0)$.
     - With blending constraints removed, lower-edge and upper-edge binned LPs bracket the true mixed optimum: $V_{\text{bin}}(\ell) \le V^*_{\text{mix}} \le V_{\text{bin}}(u)$.
4. **Per-Period Mass and Metal Balance with Stockpiles (`test_m3_mass_and_metal_balance`)**:
   - For every period $t \in \{0, \dots, T-1\}$, stockpile $k$, bin $j$, and attribute $q$, assert:
     $$s_{k,j,t} = s_{k,j,t-1} + \sum_{i \in \text{bin}(k,j)} M_i w_{i,\text{stock}_k,t} - \sum_{d \in \mathcal{D}_{\text{proc}}} r_{k,j,d,t} \ge -10^{-9}$$
     $$\sum_{i=0}^{N-1} M_i x_{i,t} = \sum_{d \in \mathcal{D}_{\text{proc}}} M^{\text{direct}}_{d,t} + M^{\text{waste}}_t + \sum_{k,j} \left(s_{k,j,t} - s_{k,j,t-1} + \sum_{d \in \mathcal{D}_{\text{proc}}} r_{k,j,d,t}\right)$$
     $$Q^{\text{stock}}_{k,j,q,t} = Q^{\text{stock}}_{k,j,q,t-1} + \sum_{i \in \text{bin}(k,j)} M_i g^q_i w_{i,\text{stock}_k,t} - \sum_{d \in \mathcal{D}_{\text{proc}}} \bar g^q_{k,j,t}\, r_{k,j,d,t} \ge -10^{-9}$$
     within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation instances (performance numbers not measured):

- **MineLib PCPSP instances with blending and multi-destination routing**: `Marvin` (copper and gold grades, mill vs waste routing), pit-restricted `McLaughlin` ($2{,}140{,}342$ blocks total, restricted to the ultimate-pit envelope so the time-expanded closure graph fits within a 30 GB RAM budget), and synthetic multi-bin stockpile extensions of `Newman1` and `Zuck_small` following Bley et al. (2012) and Moreno et al. (2017).

### References

- Asad, M. W. A., and Topal, E. (2011). Net present value maximization model for optimum cut-off grade policy of open pit mining operations. *Journal of the Southern African Institute of Mining and Metallurgy*, 111(11), 741-750.
- Bley, A., Boland, N., Froyland, G., and Zuckerberg, M. (2012). Solving mixed integer nonlinear programming problems for mine production planning with stockpiling. Optimization Online preprint (2012/08/3579).
- Dagdelen, K., and Kawahata, K. (2008). Value creation through strategic mine planning and cutoff-grade optimization. *Mining Engineering*, 60(1), 39-45.
- Lane, K. F. (1964). Choosing the optimum cut-off grade. *Quarterly of the Colorado School of Mines*, 59(4), 811-829.
- Lane, K. F. (1988). *The Economic Definition of Ore: Cut-Off Grades in Theory and Practice*. Mining Journal Books, London.
- Moreno, E., Rezakhah, M., Newman, A., and Ferreira, F. (2017). Linear models for stockpiling in open-pit mine production scheduling problems. *European Journal of Operational Research*, 260(1), 212-221.
- Rezakhah, M., Moreno, E., and Newman, A. (2020). Practical performance of an open-pit mine scheduling model considering blending and stockpiling. *Computers & Operations Research*, 115, 104638.

## 8. Risks and What is Deliberately Left Out

### Risks
- **Bilinear Non-Convexity in the SLP Mixing Pass**: The successive-LP pass solves a local linear approximation of bilinear mixing $(Q/M)r$ and can converge to a stationary point that depends on the initial trust region. Mitigation: the SLP starts from the certified feasible grade-binned schedule $P_0$, accepts a step only when exact forward simulation confirms both feasibility and objective gain, and always reports $V_{\text{bin}}$, $V_{\text{true}}(P_0)$, $\Delta V(P_0)$, and $V_{\text{mix}}$ as an explicit approximation breakdown.

### Deliberately Left Out of M3
- **Individual parcel tracking (FIFO/LIFO) inside the optimizer**: Excluded by the 2026-11-19 decision; conservative bin edges guarantee physical feasibility for any reclaim rule (FIFO, LIFO, or full mixing) while keeping the schedule linear.
- **Category-exclusivity (`DoNotMix`) or `FillControl` binary variables on stockpiles**: Excluded because binary stockpile flags destroy the Bienstock-Zuckerberg LP structure.
- **Unbounded period-start average grade approximation (`MixedStockpile` in receding-horizon schedulers)**: Excluded because intra-period inflow alters stockpile grade with an unquantified error.

## 9. Departures in the Implementation

- **Joint LP**: the in-house simplex solver solves the joint LP over cumulative
  extraction fractions `y_it`, routing fractions, reclaim, closing inventory, and
  soft deviations directly, with no Bienstock-Zuckerberg decomposition or
  pseudoflow pricing. `lp_upper_bound` is its value with conservative edges, an
  upper bound on `v_bin` of every schedule with the same bins. Its size goes into
  the memory estimate, so a large model raises `InvalidInput` against
  `max_memory_bytes` before the LP is built. TopoSort rounds the fractions at each
  `alpha_points` threshold, `total_tonnes` limits are repaired by delaying
  successor cones, and a routing LP with the periods fixed values each rounding;
  the best wins (`method == "lp_toposort"`). When no rounding meets the mining
  limits, the M1 block engine schedules best-destination values
  (`method == "dbs_fallback"`). `max_window_free_vars` is dropped.
- **TopoSort variants and the destination pass (L20)**: `toposort_variants` adds the
  periods of TopoSort variants (M1, L20) to the roundings; `variant_periods` in
  `crates/openpit/src/routing.rs` builds them. The variants run on a `Problem` that holds
  each block at its best destination: the `total_tonnes` rows as extraction rows, and the
  destination and metal rows with the consumption of that destination. The LP usage of the
  guided capacities comes from the extraction fractions at those destinations, which is
  exact for the `total_tonnes` rows and an approximation of the joint LP's routing for the
  others. The routing LP with the periods fixed is the Optimised-Destinations pass of the
  source (Rudge, Hill, Place and Poblete, Strategic Mine Planning 2026, pp. 487-489), so the
  14 rows of its Table 3 run with their own meaning here: the extraction-only rows leave the
  other rows to that LP, and row 3 rearranges. A rearranged block counts against the
  extraction rows alone. The source charges it to the destination it moves to, which this
  code does not model. The placement of a rearranging variant then depends on the extraction
  rows alone, so `rearrange` gives the periods of the extraction form of the same capacity
  and row 3 gives the periods of row 6: 13 distinct sets of periods from the 14 rows. The
  variants see no stockpile row, lower limit, or blending bound. Periods that break a
  mining limit are dropped before the LP, and periods the LP cannot route after it.
  `lp_upper_bound` is the joint LP as before, which lets every block split between sinks, so
  it bounds every candidate. A winning variant gives `method == "toposort_variant"` and
  `toposort_variant`, its place in the list passed (absent from JSON written before L20,
  read as None). `alpha_points` may be empty when variants are given. When no threshold
  meets the mining limits, the fallback block schedule joins the candidates as before, so the
  candidates with variants hold the candidates without them and `v_bin` does not fall. The
  routing LPs of the candidates run one after another, each under the memory budget. Tests:
  `python/tests/test_l20_toposort_variants.py` (each variant alone with `alpha_points=()`,
  the portfolio, a stockpile case, 1, 2, and 8 threads). Time: not measured.
- **Restricted MILPs (L22)**: `restricted_milp` adds the periods of one restricted MILP to
  the candidates; `solve_restricted` in `crates/openpit/src/restricted.rs` builds and solves
  it. Source: Rudge, Hill, Place and Poblete, Strategic Mine Planning 2026, pp. 489-491.
  The model is a copy of the joint LP with the cumulative extraction columns $y_{i,t}$
  binary, solved by `BranchAndBoundSolver` of `mineplanning-solver` with the settings of the
  M1 MIPs (`search::mip_settings`, no clock).
  - Time windowing (`"time_window"`). With $s_i$ the first period where $y^{LP}_{i,s} >
    10^{-6}$ and $f_i$ the first where $y^{LP}_{i,f} \ge 1 - 10^{-6}$: $y_{i,t} = 0$ for
    $t < s_i$ and $y_{i,t} = 1$ for $t \ge f_i$. Routing columns stay free. A block the LP
    never starts keeps free periods. The source windows every unit; the five-cluster test
    needs the block the LP leaves, so this reading keeps it free.
  - 1-Dest (`"one_dest"`). $\sigma_{i,k}$ is the share of sink $k$ in the LP routing of
    block $i$, summed over the periods; a block the LP leaves has $\sigma = 1$ at its best
    destination. One column $a_{i,t} \in [0, 1]$ per block and period and the rows
    $w_{i,k,t} = \sigma_{i,k}\, a_{i,t}$ fix the split. Periods stay free.
  - Waste-dest and Stockpile-dest. The rows of the diverting sinks become
    $w_{i,k,t} \ge \sigma_{i,k}\, a_{i,t}$: the waste destinations for `"waste_dest"`, the
    stockpile bins that take the block for `"stockpile_dest"`. Any fraction of the block
    may leave its split for such a sink, up to the whole block.
  - Readings chosen here, not reviewed by the owner. The source describes its models on
    clusters of bins and fixes a primary destination per bin. A unit here is one row of
    the arrays with one grade, so the "primary destination" is the LP split of the unit,
    and the diversion is a continuous fraction. `"one_dest"` alone is not a mode of the
    source; it is the model with pre-fixed destinations that its Fig 6 argues against,
    kept so a caller can see that case fail.
  - Node limit. `milp_node_limit`, or `search::affordable_nodes` of the model's rows and
    $N \cdot T$ with a floor of 200. The search is deterministic for a seed.
  - Selection. The periods of the best integer solution go first among the candidates, and
    the routing LP with those periods fixed values them like any rounding, so a tie keeps
    the MILP. `method` is `"milp_<mode>"` when they win. `milp_status` holds
    `"optimal"`, `"node_limit"` or `"infeasible"` (None without a MILP, and for JSON
    written before L22). An infeasible restricted model, or a search that ends with no
    solution, adds no candidate. The candidates with a MILP hold the candidates without
    it, so `v_bin` does not fall. When neither a rounding nor the MILP gives periods, the
    fallback block schedule runs as before.
  - Bound. Each restricted model is the joint LP with integrality and more rows, so its
    value is at most `lp_upper_bound`, which is unchanged.
  - `restricted_milp` with `period` raises `InvalidInput`.
  - Memory. `ensure_budget` checks the copy of the LP and the linking rows against
    `max_memory_bytes` before the copy.
  - Not done. Probing and Diamond cuts (M1, L22) do not enter the joint LP or these MILPs.
    Clusters whose bins have destinations of their own are not modelled.
  - Tests. `crates/openpit/src/restricted.rs`: five clusters with the structure of the
    source's Fig 6 and numbers of our own (a sulphur floor of 3% and a minimum feed at the
    mill). The roundings and the three 1-Dest models find no schedule; time windowing ends
    `optimal` at the value of the best of all period assignments, each routed by the
    fixed-period LP. On four seeded 3 x 2 sections with a stockpile and a head-grade limit,
    the four modes end `optimal`, stay under that enumeration and under the LP bound, and
    repeat bit for bit. `python/tests/test_l22_restricted_milp.py` runs the five clusters
    through Python and the four modes on 60 panels with a copper floor and a stockpile, on
    1 and 4 threads.
  - Time and memory: not measured.
- **Fixed periods**: the extra keyword `period` routes a given schedule (for
  example `schedule_openpit_dbs(...).period`, `method == "fixed"`);
  `lp_upper_bound` is then NaN.
- **Upper relaxation**: `v_mix_upper_bound` is the routing LP of the final periods
  with the edges swapped. Every mixed plan keeps its reclaimed grades inside the
  edges, so it bounds `v_mix` from above. This gives the test of section 6.3 its
  upper side: `V_bin(l) <= V_true(P0) <= V_mix <= V_bin(u)`.
- **Lane outputs per reserve step**: the reserve is cut into equal rock steps,
  and every array of `LaneCutoffSchedule` has one entry per step
  (`cutoff_dp`, `cutoff_lane`, `remaining_npv_dp`, `start_year_dp`, the six
  limiting and balancing cut-offs, and so on) instead of one per period. A step
  lasts `tau = R / Q` years, discounted at its end. `cutoff_dp` is the lowest
  grade milled (+inf when the step mills nothing, NaN once closed). The result
  adds `npv_lane_one_pass`, `mine_life_years_dp`, `lane_iterations`, and
  `lane_converged`.
- **Exact candidates**: the DP tries every distinct parcel grade of a step plus
  "mill nothing", which covers every threshold policy, so `cutoff_grid` is
  dropped. Lane's cut-off clamps each balance between its two limits with a
  3-value median, which also holds when `gk < gh`.
- **Monotone decay**: the test does not check that the cut-off decays to
  `g_marg`; with discrete parcels the exact DP cut-off is not monotone, and with
  `F > 0` Lane's cut-off tends to `gh` at `T = F`, not to `gm`. The test checks
  the `gm` and `gh` formulas, `cutoff_lane >= gm`, and an exact forward
  simulation of the DP policy (to 1e-9, not the 2e-3 grid tolerance).
- **Stockpile eligibility**: `StockpileSpec` adds `min_grade` and `max_grade`.
  Without `min_grade` the floor is the grade at which reclaiming pays,
  `(processing + reclaim) / (recovery * net_price)`, over reclaim destinations
  paying for the binning attribute. Empty bins keep their place in the padded
  arrays (NaN edges) instead of being dropped.
- **Shapes**: `routing_fractions` has shape (N, S), one row per block over the
  destinations and then the stockpiles, because each block has one period.
  `bin_edges` is a list in stockpile order. The result adds `bin_of` (K, N),
  `bin_lower` and `bin_upper` (K, J, Q), and `mixed_grade` (K, J, T, Q), the
  perfect-mixing grade before reclaim (the member mean of an empty bin).
- **Value terms**: each destination pays only for its `metal_attribute`;
  other attributes enter blending and metal rows. Stockpiled tonnes pay the
  mining cost of the first reclaim destination when mined, the holding cost on
  closing inventory, and the reclaim and processing costs when reclaimed.
  Inventory left at the end of the horizon has no value. `destination_tonnes:`
  may name a stockpile, which bounds its inflow.
- **Mixing pass**: the trust region bounds stockpile routing and reclaim; the
  initial radius is `slp_initial_trust_radius` times the largest period feed.
  A step is accepted when `V_true` rises and the worst hard violation at true
  grades does not exceed that of `P0` (at least 1e-9). The reported flows and
  `mixed_grade` belong to the final plan; `v_bin`, `v_true_of_binned_plan`, and
  `delta_v_bound` belong to `P0`.
- **Serialization**: NaN and infinite floats serialize as the strings `"NaN"`,
  `"inf"`, and `"-inf"`, so `from_json(to_json(x))` is exact; result equality
  compares the JSON forms so NaN entries compare equal.
- **Acceptance tests**: besides the four tests of section 6, the file checks a
  closed-form fixed-extraction instance (binned, true, bound, and relaxation
  values by hand), `lp_upper_bound` against brute force over all two-period
  schedules of a five-block pit, and input errors. Test 1 adds brute force over
  every threshold policy on aligned stages.

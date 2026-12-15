# M4: Underground Strategic Period Scheduling of Stopes and Levels

## 1. Purpose and User-Facing Workflow

Milestone 4 unifies underground stope extraction, level development opening, backfill curing, multi-destination routing, grade-binned surface stockpiles, and plant head-grade blending into the multi-period strategic NPV optimizer. Whereas M2 schedules detailed development and stope activities along fixed extraction chains, M4 solves the strategic life-of-mine trade-off: deciding which levels to open in which years, when to extract primary and secondary stopes across multiple levels and lenses, and how to route extracted stope material through surface ROM stockpiles and processing plants to meet head-grade blending bounds.

You pass the stope reserve table (a `table` protocol object from `mineplanning` M4 `StopeSelectionResult.by_stope`, or NumPy arrays), level-access development segments and capital opening costs (from `mineplanning` M6 `DevelopmentLayout` or `LevelOpeningSpec`), primary/secondary shared faces, and curing lags, together with destinations, stockpiles, and blending rules from M3. The engine solves the full-horizon strategic LP relaxation via Bienstock-Zuckerberg decomposition coupled with `mineplanning`'s pure-Rust simplex solver, applies finish-to-start TopoSort rounding, and repairs the integer schedule with multi-period window branch-and-bound (or solves small multi-level instances to exact MIP optimality via `mineplanning`'s pure-Rust branch-and-bound solver).

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...
from minescheduling import (
    BlendingConstraint,
    DestinationRule,
    Horizon,
    RateEntry,
    StockpileSpec,
    UndergroundCapacity,
)

class LevelOpeningSpec:
    def __init__(
        self,
        level_id: NDArray[np.int32],
        capital_cost: NDArray[np.float64],
        access_metres: NDArray[np.float64],
        predecessor_levels: NDArray[np.int32] | None = None,  # shape (E_lvl, 2): [succ_level, pred_level]
        max_levels_opened_per_period: int | None = None,
    ) -> None: ...

class UndergroundStrategicScheduleResult:
    @property
    def stope_id(self) -> NDArray[np.uint32]: ...
    @property
    def stope_start_period(self) -> NDArray[np.int32]: ...
    @property
    def stope_finish_period(self) -> NDArray[np.int32]: ...
    @property
    def stope_routing_fractions(self) -> NDArray[np.float64]: ...  # shape (M, D, T)
    @property
    def level_open_period(self) -> NDArray[np.int32]: ...          # shape (L,)
    @property
    def bin_closing_tonnes(self) -> NDArray[np.float64]: ...       # shape (K, J, T)
    @property
    def npv(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def exact_optimal(self) -> bool: ...
    @property
    def column_names(self) -> tuple[str, ...]: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> "UndergroundStrategicScheduleResult": ...

def schedule_underground_strategic(
    horizon: Horizon,
    levels: LevelOpeningSpec,
    destinations: Sequence[DestinationRule],
    capacities: UndergroundCapacity,
    *,
    stope_table: ProtocolObject | None = None,  # kind "table"
    stope_id: NDArray[np.uint32] | None = None,
    stope_coords: NDArray[np.float64] | None = None,  # shape (M, 3) centroids
    stope_level: NDArray[np.int32] | None = None,
    stope_tonnes: NDArray[np.float64] | None = None,
    stope_attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    stope_mining_cost_per_t: NDArray[np.float64] | None = None,
    stope_backfill_m3: NDArray[np.float64] | None = None,
    stope_backfill_cost_per_m3: NDArray[np.float64] | None = None,
    stope_cure_lag_periods: NDArray[np.uint16] | None = None,
    stope_cure_lag_days: NDArray[np.float64] | None = None,
    shared_stope_faces: NDArray[np.uint32] | None = None,
    vertical_stope_arcs: NDArray[np.uint32] | None = None,
    stockpiles: Sequence[StockpileSpec] = (),
    blending: Sequence[BlendingConstraint] = (),
    stope_drive_metres: NDArray[np.float64] | None = None,
    drive_cost_per_m: float = 0.0,
    rate_table: Sequence[RateEntry] = (),
    primary_flags: NDArray[np.bool_] | None = None,
    level_progression: str = "overhand",
    max_active_levels_per_period: int | None = None,
    run_mixing_pass: bool = False,
    exact_threshold_stope_periods: int = 2000,
    window_periods: int = 2,
    max_window_free_vars: int = 600,
    seed: int = 42,
) -> UndergroundStrategicScheduleResult: ...
```

### 2.2 Usage Sketch

```python
import numpy as np
import minescheduling as ms

horizon = ms.Horizon([1.0] * 8, discount_rate=0.08)
levels = ms.LevelOpeningSpec(
    level_id=np.array([-100, -130, -160, -190], dtype=np.int32),
    capital_cost=np.array([2.5e6, 2.8e6, 3.1e6, 3.4e6]),
    access_metres=np.array([450.0, 500.0, 550.0, 600.0]),
    max_levels_opened_per_period=1,
)
caps = ms.UndergroundCapacity(
    development_metres=[1800.0] * 8,
    hoisting_tonnes=[500_000.0] * 8,
    backfill_m3=[220_000.0] * 8,
    max_active_stopes_per_level=3,
)

res = ms.schedule_underground_strategic(
    horizon=horizon,
    stope_id=stope_ids,
    stope_coords=stope_xyz,
    stope_level=stope_levels,
    stope_tonnes=stope_tonnes,
    stope_attributes={"zn_pct": zn_pct, "pb_pct": pb_pct, "fe_pct": fe_pct},
    stope_mining_cost_per_t=stope_mcost,
    stope_backfill_m3=stope_fill,
    stope_backfill_cost_per_m3=fill_cost,
    stope_cure_lag_periods=cure_lags,
    shared_stope_faces=shared_faces,
    vertical_stope_arcs=vert_arcs,
    levels=levels,
    destinations=destinations,
    capacities=caps,
    stockpiles=[rom_stockpile],
    blending=[ms.BlendingConstraint("mill", "fe_pct", max_grade=8.0)],
    max_active_levels_per_period=2,
    seed=20261119,
)
assert res.npv <= res.lp_upper_bound + 1e-6
```

## 3. Mathematical Formulation and Algorithms

### 3.1 Coupled Level-Stope-Stockpile Formulation

Let $\ell \in \{0, \dots, L-1\}$ index underground levels, $m \in \{0, \dots, M-1\}$ index candidate/selected stopes with level assignment $\ell(m)$, and $t \in \{0, \dots, T-1\}$ index strategic periods.

#### Decision Variables
- $Y_{\ell,t} \in \{0, 1\}$: $1$ if level $\ell$ has completed its decline and level-access development by period $t$ ($Y_{\ell,-1} \equiv 0$). Level opening in period $t$ is $\Delta Y_{\ell,t} = Y_{\ell,t} - Y_{\ell,t-1}$.
- $W^{\text{prod}}_{m,t} \in [0, 1]$: cumulative production fraction of stope $m$ extracted by period $t$; period extraction is $x_{m,t} = W^{\text{prod}}_{m,t} - W^{\text{prod}}_{m,t-1}$.
- $c^{\text{prod}}_{m,t} \in \{0, 1\}$: $1$ if stope $m$ finishes production by period $t$.
- $W^{\text{fill}}_{m,t} \in [0, 1]$ and $c^{\text{fill}}_{m,t} \in \{0, 1\}$: cumulative backfill fraction and backfill completion binary of stope $m$ by period $t$.
- $w_{m,d,t} \in [0, 1]$: fraction of stope $m$ routed to destination $d \in \mathcal{D}$ in period $t$, with $\sum_{d \in \mathcal{D}} w_{m,d,t} = x_{m,t}$.
- $r_{k,j,d,t} \ge 0$: reclaim tonnage from grade bin $j$ of surface ROM stockpile $k$ to plant $d$ in period $t$.
- $u_{m,t} \in \{0, 1\}$ and $v_{\ell,t} \in \{0, 1\}$: active production indicators for stope $m$ and level $\ell$ in period $t$.

#### Objective Function

$$\max \sum_{t=0}^{T-1} \delta_t \left[ \sum_{m=0}^{M-1} \sum_{d \in \mathcal{D}} \text{Val}(m, d, t)\,w_{m,d,t} + \sum_{k,j,d} \text{Val}_{\text{rec}}(k, j, d, t)\,r_{k,j,d,t} - \sum_{m=0}^{M-1} C^{\text{fill}}_m \Delta W^{\text{fill}}_{m,t} - \sum_{\ell=0}^{L-1} C^{\text{lvl}}_\ell \Delta Y_{\ell,t} - \sum_{k,j} C^{\text{hold}}_k s_{k,j,t} \right]$$

#### Constraints

1. **Level-to-Level and Level-to-Stope Precedence**:
   $$Y_{\ell,t} \le Y_{\ell',t} \quad \forall (\ell, \ell') \in \mathcal{E}_{\text{lvl}}, \qquad W^{\text{prod}}_{m,t} \le Y_{\ell(m),t} \quad \forall m, t$$
   where $(\ell, \ell') \in \mathcal{E}_{\text{lvl}}$ means level $\ell$ depends on predecessor level $\ell'$.
2. **Stope Production-to-Backfill and Primary-to-Secondary Sequencing**:
   $$c^{\text{prod}}_{m,t} \le W^{\text{prod}}_{m,t}, \qquad W^{\text{fill}}_{m,t} \le c^{\text{prod}}_{m,t-1}, \qquad c^{\text{fill}}_{m,t} \le W^{\text{fill}}_{m,t}$$
   $$W^{\text{prod}}_{n,t} \le c^{\text{fill}}_{m,\,t - 1 - L_{\text{cure}}(m)} \quad \forall (n, m) \in \mathcal{E}_{\text{P5}} \cup \mathcal{E}_{\text{P6}}$$
   where $(n, m) \in \mathcal{E}_{\text{P5}} \cup \mathcal{E}_{\text{P6}}$ means secondary/successor stope $n$ depends on primary/predecessor stope $m$, and the $-1 - L_{\text{cure}}(m)$ offset enforces strict finish-to-start separation ($t_{\text{start}}(n) \ge t_{\text{finish}}(\text{fill}_m) + 1 + L_{\text{cure}}(m)$).
3. **Development, Hoisting, and Backfill Capacities**:
   $$\sum_{\ell=0}^{L-1} D^{\text{acc}}_\ell \Delta Y_{\ell,t} + \sum_{m=0}^{M-1} D^{\text{drv}}_m x_{m,t} \le U^{\text{dev}}_t$$
   $$\sum_{m=0}^{M-1} M_m x_{m,t} \le U^{\text{hoist}}_t, \qquad \sum_{m=0}^{M-1} V^{\text{fill}}_m \Delta W^{\text{fill}}_{m,t} \le U^{\text{fill}}_t$$
4. **Concurrency Limits (Active Stopes per Level, Active Levels per Period)**:
   $$x_{m,t} \le \rho^{\text{prod}}_{m,t}\, u_{m,t}, \qquad \sum_{m:\,\ell(m)=\ell} u_{m,t} \le N^{\text{active}}_\ell\, v_{\ell,t}, \qquad \sum_{\ell=0}^{L-1} v_{\ell,t} \le L^{\text{active}}_{\max}$$
5. **Stockpile Cumulative Mass Balance and Conservative Bin-Edge Blending**:
   Identical to Milestone 3 Section 3.2 constraints (1)-(3) over stope inflows $w_{m,\text{stock}_k,t}$ and bin reclaims $r_{k,j,d,t}$.

### 3.2 Step-by-Step Algorithm

1. **Pre-Solve Validation and CPM Preprocessing**: Validate bipartite primary/secondary colouring across shared faces and run Tarjan's SCC cycle check on the combined level-and-stope graph. Compute CPM earliest completion periods $ES_\ell, ES_{p(m)}, ES_{b(m)}$ and fix unreachable early variables to zero.
2. **BZ LP Relaxation over the Coupled Closure Graph**: In the LP relaxation, the precedence inequalities $c \le W \le Y$ and $W^{\text{prod}}_{n,t} \le c^{\text{fill}}_{m,t-1-L}$ form a directed closure DAG on the time-expanded nodes $(Y_{\ell,t}, W^{\text{prod}}_{m,t}, c^{\text{prod}}_{m,t}, W^{\text{fill}}_{m,t}, c^{\text{fill}}_{m,t})$. Dualize the periodic capacity, rate-cap, stockpile, concurrency, and blending side constraints into the BZ master problem (solved by `mineplanning`'s in-house simplex solver) and price the closure graph via Hochbaum pseudoflow to obtain certified upper bound $V_{\text{LP}}$.
3. **Exact Small-Instance Branch-and-Bound**: When $M \cdot T \le \text{exact\_threshold\_stope\_periods}$ (default $2{,}000$), pass the complete formulation to `mineplanning`'s pure-Rust branch-and-bound solver (with clique inequalities on touching primary/secondary stopes and knapsack cover cuts on level capacities) to compute the exact MIP optimum.
4. **TopoSort Finish-to-Start Rounding and $k$-Period Window Repair**: Above the exact threshold (for example $M = 500$ stopes over $T = 24$ periods, where $12{,}000$ stope-periods is too large for a monolithic in-house branch-and-bound solve), order levels and stopes by expected completion time $\bar t$, round across $\beta \in \{0.1, \dots, 0.9\}$ enforcing integer level openings $Y_{\ell,t} \in \{0, 1\}$ and finish-to-start backfill cure lags, solve the destination/stockpile routing LP for fixed extraction, and run sliding 2-period window branch-and-bound repair capped at `max_window_free_vars = 600` boundary binaries per window. If `run_mixing_pass=True`, execute the M3 successive-LP mixing pass on the surface ROM stockpile bins.

### 3.3 Complexity and Numerical Robustness Notes

- **Complexity**: The time-expanded closure graph has $(L + 4M)T$ nodes and $O((|\mathcal{E}_{\text{lvl}}| + M + |\mathcal{E}_{\text{P5}}| + |\mathcal{E}_{\text{P6}}|)T)$ arcs. Because underground stope counts $M$ are typically $200$ to $5{,}000$ (one to two orders of magnitude smaller than open-pit block counts), both the BZ relaxation and the 2-period window branch-and-bound subproblems remain compact.
- **Numerical Guards**: Unprofitable deep levels (where discounted stope revenue minus level capital cost $C^{\text{lvl}}_\ell$ is negative) are naturally left unmined ($Y_{\ell,T-1} = 0$) because $Y_{\ell,t}$ is bounded above by $1$, never forced to $1$.

## 4. Data Structures

```rust
// crates/underground/src/strategic.rs
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategicLevel {
    pub index: u16,
    pub level_id: i32,
    pub capital_cost: f64,
    pub access_metres: f64,
    pub predecessor_levels: Vec<u16>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StrategicStope {
    pub index: u32,
    pub stope_id: u32,
    pub level_idx: u16,
    pub coords: [f64; 3],
    pub tonnes: f64,
    pub attributes: Vec<f64>,
    pub mining_cost_per_t: f64,
    pub backfill_m3: f64,
    pub backfill_cost_per_m3: f64,
    pub drive_metres: f64,
    pub cure_lag_periods: u16,
    pub is_primary: bool,
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── underground/
│   └── src/
│       ├── strategic.rs      # Coupled level + stope + stockpile strategic model builder
│       └── level_bnb.rs      # Clique & cover cuts for in-house branch-and-bound on stopes/levels
└── py/
    └── src/
        └── underground.rs    # pyo3 bindings for LevelOpeningSpec, schedule_underground_strategic
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m4_underground_strategic.py`.

1. **Exact Branch-and-Bound Agreement on Multi-Level Instance (`test_strategic_ug_matches_exact_bnb`, `seed=20261119`)**:
   - On a 3-level $\times$ 6-stope deposit ($M = 18$ stopes, $T = 6$ periods, $M \cdot T = 108 \le 2{,}000$), verify `schedule_underground_strategic` sets `exact_optimal == True`, satisfies $V_{\text{NPV}} \le V_{\text{LP}} + 10^{-7}$, and matches an independent brute-force enumeration of level-opening and primary/secondary stope schedules to $10^{-7}$.
2. **Unprofitable Level Pruning (`test_unprofitable_deep_level_left_unopened`, `seed=42`)**:
   - Append a 4th level at $z = -500\text{ m}$ whose access capital cost $C^{\text{lvl}}_3 = \$25\text{M}$ exceeds the undiscounted net value of its stopes ($\$8\text{M}$). Verify the scheduler leaves level 3 unopened (`level_open_period[3] == -1`) and extracts zero tonnes from its stopes.
3. **Window Heuristic vs Exact Optimum (`test_window_heuristic_bound_and_feasibility`, `seed=19`)**:
   - Run the same 18-stope instance with `exact_threshold_stope_periods=0` (forcing the BZ + TopoSort + 2-period window heuristic path). Verify all level-opening, primary/secondary cure lags, active-level limits, and blending bounds hold, and $V_{\text{heuristic}} \le V_{\text{exact}} \le V_{\text{LP}}$.
4. **Per-Period Mass and Metal Balance Assertion (`test_m4_mass_and_metal_balance`)**:
   - For every period $t \in \{0, \dots, T-1\}$ and attribute $q$, assert:
     $$\sum_{m=0}^{M-1} M_m x_{m,t} = \sum_{m=0}^{M-1} \sum_{d \in \mathcal{D}} M_m w_{m,d,t} \le U^{\text{hoist}}_t + 10^{-9}$$
     $$\sum_{m=0}^{M-1} M_m g^q_m x_{m,t} = \sum_{d \in \mathcal{D}_{\text{proc}}} Q^{\text{direct}}_{d,q,t} + Q^{\text{waste}}_{q,t} + \sum_{k,j} Q^{\text{inflow}}_{k,j,q,t}$$
     and cumulative hoisted tonnes and metal equal the exact sum of extracted stope reserves across all levels within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation instances (performance numbers not measured):

- **Multi-level sublevel stoping and poly-metallic blending benchmark problems**: Trout (1995) 55-stope copper-lead-zinc schedule, Carlyle and Eaves (2001) Stillwater underground development and stope scheduling model, and Little, Knights, and Topal (2013) integrated stope and schedule test cases.

### References

- Carlyle, W. M., and Eaves, B. C. (2001). Underground planning at Stillwater Mining Company. *Interfaces*, 31(4), 50-60.
- Copland, T., and Nehring, M. (2016). Integrated optimization of stope boundary selection and scheduling for sublevel stoping operations. *Journal of the Southern African Institute of Mining and Metallurgy*, 116(12), 1135-1142.
- Little, J., Knights, P., and Topal, E. (2013). Integrated optimization of underground mine design and scheduling. *Journal of the Southern African Institute of Mining and Metallurgy*, 113(10), 775-785.
- Martinez, M. A., and Newman, A. M. (2011). A solution approach for optimizing long- and short-term production scheduling at LKAB's Kiruna mine. *European Journal of Operational Research*, 211(1), 184-197.
- Nehring, M., Topal, E., and Knights, P. (2010). Dynamic short term production scheduling and machine allocation in underground mining using mathematical programming. *Mining Technology*, 119(4), 212-220.
- Newman, A. M., Rubio, E., Caro, R., Weintraub, A., and Eurek, K. (2010). A review of operations research in mine planning. *Interfaces*, 40(3), 222-245.
- Trout, L. P. (1995). Underground mine production scheduling using mixed integer programming. In *Proceedings of the 25th International Symposium on the Application of Computers and Operations Research in the Mineral Industries (APCOM 1995)*, pp. 395-400. Australasian Institute of Mining and Metallurgy.

## 8. Risks and What is Deliberately Left Out

### Risks
- **Coupling Between Level Capital Costs and Stope Selection**: As documented in `mineplanning` `docs/design/M4-solver-conflict-graph-and-stope-selection.md` and `docs/design/M6-underground-development-and-dubins.md`, a level's development cost can make an entire level sub-economic. Mitigation: `mineplanning` performs iterative level-cost feedback during stope selection, and `minescheduling` M4 includes explicit binary level-opening variables $Y_{\ell,t}$ so any level whose discounted cash flow cannot cover $C^{\text{lvl}}_\ell$ is deferred or dropped.

### Deliberately Left Out of M4
- **Dynamic stope boundary reshaping inside the scheduler**: Stope shapes and conflict-clique selection belong to `mineplanning` (M2/M4); `minescheduling` takes the selected stope set (or candidate scenario sets) as fixed geometric inputs.
- **Block caving and sublevel caving draw-column interaction rules**: Caving is out of scope per the ecosystem charter.

## 9. Departures in the Implementation

- **LP bound**: up to 2,000 stope-periods the in-house simplex solver solves the LP
  relaxation whole. Above that, `relax.rs` reads the same LP back as a closure problem and
  solves it by Bienstock-Zuckerberg decomposition. The cumulative binaries are the nodes.
  The routing fractions of a stope become a chain of nodes over sinks and periods that ends
  in `y[m,t]`. Every other row is a side row, and the stockpile and `v[l,t]` columns stay in
  the master LP, each with a finite range. The rows `dy[m,t] <= v[l(m),t]` join the master
  when its solution breaks them, the most broken row of each level and period first. Each
  iteration gives a Lagrangian bound, so `lp_upper_bound` holds wherever the loop stops; it
  ends within the relative tolerance of `BzSettings` of the LP optimum. A model whose lower
  limits forbid an empty schedule goes to the simplex solver at any size. The model size
  goes into the memory estimate, so a large model raises `InvalidInput` against
  `max_memory_bytes` before the LP is built.
- **Tighter rows**: with both activity limits set, `sum_{m in l} dy[m,t] <= N v[l,t]`
  replaces the limit `N` alone. The scheduler sets to zero the columns before the first period
  in which a level can be open, given its ancestors, the opening limit, and the development
  limit, and before the first period in which a stope can be mined.
- **Whole-period stopes**: each stope is mined in one period and backfilled in one later
  period, so `y[m,t]`, `F[m,t]`, and `Y[l,t]` are cumulative binaries and the partial
  fractions `W` and completion binaries `c` of section 3.1 collapse into them. Strategic
  periods are long next to a stope's life, and the activity scheduler of M2 covers
  partial progress. `rate_table` is dropped for the same reason: hoisting and backfill
  limits cap a period's work. The active-stope binary `u` is the mining event `dy`
  itself, and `v[l,t]` exists only when `max_active_levels_per_period` is set.
- **Costs**: `stope_mining_cost_per_t` is charged on top of the destination's mining
  cost, and ore drive metres count against the development limit in the stope's
  mining period at `drive_cost_per_m`. Every cost falls in the period of its event.
- **Search**: the constructive pass places stopes in arc order at their LP period for
  every `alpha_points` threshold, plus one pass over every stope. A level and the levels it
  waits for open one by one, each as late as the limits allow, so a chain of levels longer
  than `max_levels_opened_per_period` spreads over several periods. A serial list schedule
  follows: it takes the stopes in a given order, brings the stopes each one waits for, and
  sends each to its best destinations with room. It then drops the stopes and levels that
  lose value together (a maximum closure) and puts off openings and fills that nothing
  waits for. `order.rs` searches over the order: 8 rounds of 16 annealing chains start from
  the LP order and from the value of each stope's cone per scarce resource. The work is a
  fixed number of list schedules, and every chain draws from its own numbered stream. The
  routing LP values the winner and the other candidates. Moves that drop a level with the
  levels and stopes after it follow. The search adds no clique or cover cuts.
- **What the list schedule leaves out**: it ignores stockpiles and soft blending penalties,
  and treats hard blending bounds period by period. The routing LP sees all of them, but a
  mine that earns only by blending through a stockpile can end with a poor or empty
  heuristic schedule. Of six random instances with a hard blending bound one did: 0
  against an optimum of 1.01 M.
- **Windows**: a window frees the binaries of the stopes and levels whose event falls
  in or after it, nearest first, up to `max_window_free_vars`, and ties each freed
  family's columns between the window's end and its old event to the window's last
  column. A new schedule is kept only when a routing LP with its binaries fixed beats
  the incumbent. The windows share a work budget proportional to `M * T`, and a window
  whose share buys fewer than 20 nodes is skipped, as all are in the 100 and 500 stope
  probes. The exact path takes the smaller of `node_limit` and the nodes its own
  budget buys.
- **Outputs**: `stope_period` and `fill_period` replace `stope_start_period` and
  `stope_finish_period`. `routing_fractions` has shape (M, S) over destinations then
  stockpiles, since a stope's tonnes all leave in its mining period. `routing` is the
  `StockpileScheduleResult` of the mined stopes with fixed periods, which carries the
  bin flows (`bin_closing_tonnes` among them). The result adds `level_table()` and
  `period_table()`.
- **Level progression (L09)**: `level_progression` takes one string for the whole mine or one
  per `vertical_stope_arcs` row, as in M2, and the stope arc cycle check rejects a mix that
  makes a cycle.
- **Extra keywords**: `destination_limits` (per-period `CapacityLimit` rows on the
  routed tonnes and metal), `alpha_points`, `node_limit`, and `max_memory_bytes`.
  `predecessor_levels` takes `(succ, pred)` level id pairs.
- **Test sizes**: brute force over every mining and fill period of 18 stopes is out of
  reach, so the exact test uses 3 levels of 2 stopes over 4 periods (two instances, one
  with a gap between the LP bound and the optimum). The heuristic test uses 4 levels of
  3 stopes over 5 periods and checks it against the exact optimum of the same instance,
  and the unprofitable level test uses 2 levels. The mill routing of the brute force is
  a closed-form fractional knapsack under the mill limit.

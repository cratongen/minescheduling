# M2: Underground Development and Stope Activity Scheduling with Sequencing

## 1. Purpose and User-Facing Workflow

Milestone 2 delivers underground activity and stope sequencing. You pass in selected stope shapes and reserves (from `mineplanning` M4 `StopeSelectionResult.by_stope` as a `table` protocol object or NumPy arrays) and 3D decline, level access, and footwall ore drive development segments (from `mineplanning` M6 `DevelopmentLayout.segments` as a `table` or `polylines` protocol object, or NumPy arrays), together with a first-match advance and production rate table, per-stope backfill curing lags, and period resource capacities (development jumbo metres, hoisting/mill ore tonnes, backfill plant cubic metres, and maximum active stopes per level).

The engine builds the complete finish-to-start activity network (rules P1 through P6), assigns or validates primary and secondary stope sequences across touching faces via bipartite two-colouring (rejecting odd cycles with a clear diagnostic), validates the full network for cycles using Tarjan's strongly connected components check, and schedules all activities across discrete periods using the shared Bienstock-Zuckerberg LP relaxation with completion binaries, finish-to-start rounding repair, and critical-path (CPM) forward/backward verification.

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...
from minescheduling import Horizon

class RateEntry:
    def __init__(
        self,
        filter_expr: str,  # e.g. "kind == 'decline'", "kind == 'stope' and level <= -300"
        rate_per_year: float | None = None,
        *,
        rate_per_period: float | None = None,
    ) -> None: ...

class UndergroundCapacity:
    def __init__(
        self,
        development_metres: Sequence[float | None] | None = None,
        hoisting_tonnes: Sequence[float | None] | None = None,
        backfill_m3: Sequence[float | None] | None = None,
        max_active_stopes_per_level: int | None = None,
    ) -> None: ...

class UndergroundActivityScheduleResult:
    @property
    def activity_id(self) -> NDArray[np.uint32]: ...
    @property
    def activity_kind(self) -> NDArray[np.uint8]: ...  # 0=Decline,1=Access,2=Drive,3=Stope,4=Fill
    @property
    def start_period(self) -> NDArray[np.int32]: ...
    @property
    def finish_period(self) -> NDArray[np.int32]: ...
    @property
    def progress_fractions(self) -> NDArray[np.float64]: ...  # shape (A, T)
    @property
    def is_primary_stope(self) -> NDArray[np.bool_]: ...
    @property
    def early_start(self) -> NDArray[np.float64]: ...
    @property
    def late_start(self) -> NDArray[np.float64]: ...
    @property
    def total_float(self) -> NDArray[np.float64]: ...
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
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> "UndergroundActivityScheduleResult": ...

def colour_primary_secondary_stopes(
    num_stopes: int,
    shared_faces: NDArray[np.uint32],  # shape (F, 2)
    *,
    strike_order: NDArray[np.float64] | None = None,
) -> NDArray[np.bool_]: ...

def schedule_underground_activities(
    horizon: Horizon,
    rate_table: Sequence[RateEntry],
    capacities: UndergroundCapacity,
    *,
    dev_table: ProtocolObject | None = None,  # kind "table" or "polylines"
    stope_table: ProtocolObject | None = None,  # kind "table"
    precedence_arcs: NDArray[np.uint32] | None = None,  # combined (E_ug, 2) from mineplanning.DevelopmentLayout
    dev_segment_id: NDArray[np.uint32] | None = None,
    dev_kind: NDArray[np.uint8] | None = None,  # 0=Decline, 1=LevelAccess, 2=OreDrive
    dev_level: NDArray[np.int32] | None = None,
    dev_length_m: NDArray[np.float64] | None = None,
    dev_cost_per_m: NDArray[np.float64] | None = None,
    dev_precedence_arcs: NDArray[np.uint32] | None = None,  # shape (E_dev, 2)
    stope_id: NDArray[np.uint32] | None = None,
    stope_level: NDArray[np.int32] | None = None,
    stope_tonnes: NDArray[np.float64] | None = None,
    stope_attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    stope_net_value: NDArray[np.float64] | None = None,
    stope_backfill_m3: NDArray[np.float64] | None = None,
    stope_backfill_cost: NDArray[np.float64] | None = None,
    stope_cure_lag_periods: NDArray[np.uint16] | None = None,
    stope_cure_lag_days: NDArray[np.float64] | None = None,
    dev_to_stope_arcs: NDArray[np.uint32] | None = None,  # shape (E_acc, 2): [stope_idx, dev_idx]
    shared_stope_faces: NDArray[np.uint32] | None = None,  # shape (F, 2)
    vertical_stope_arcs: NDArray[np.uint32] | None = None,  # shape (E_vert, 2): [succ_stope_idx, pred_stope_idx]
    primary_flags: NDArray[np.bool_] | None = None,
    level_progression: str = "overhand",  # "overhand" | "underhand"
    max_window_free_vars: int = 600,
    seed: int = 42,
) -> UndergroundActivityScheduleResult: ...
```

### 2.2 Usage Sketch

```python
import numpy as np
import minescheduling as ms

horizon = ms.Horizon([1.0 / 12.0] * 24, discount_rate=0.10)  # 24 monthly periods
rates = [
    ms.RateEntry("kind == 'decline'", rate_per_period=120.0),
    ms.RateEntry("kind == 'access'", rate_per_period=100.0),
    ms.RateEntry("kind == 'drive'", rate_per_period=90.0),
    ms.RateEntry("kind == 'stope'", rate_per_period=25000.0),
    ms.RateEntry("kind == 'backfill'", rate_per_period=15000.0),
]
caps = ms.UndergroundCapacity(
    development_metres=[350.0] * 24,
    hoisting_tonnes=[60000.0] * 24,
    backfill_m3=[35000.0] * 24,
    max_active_stopes_per_level=2,
)

ug_res = ms.schedule_underground_activities(
    horizon=horizon,
    dev_segment_id=dev_ids,
    dev_kind=dev_kinds,
    dev_level=dev_levels,
    dev_length_m=dev_lengths,
    dev_cost_per_m=dev_costs,
    dev_precedence_arcs=dev_arcs,
    stope_id=stope_ids,
    stope_level=stope_levels,
    stope_tonnes=stope_tonnes,
    stope_attributes={"au_gpt": stope_au},
    stope_net_value=stope_values,
    stope_backfill_m3=stope_fill_m3,
    stope_backfill_cost=stope_fill_costs,
    stope_cure_lag_periods=cure_lags,
    dev_to_stope_arcs=access_arcs,
    shared_stope_faces=shared_faces,
    vertical_stope_arcs=vert_arcs,
    rate_table=rates,
    capacities=caps,
    seed=20261119,
)
```

## 3. Mathematical Formulation and Algorithms

### 3.1 Activity Set and Precedence Rules (P1-P6)

Each development segment $d \in \{0, \dots, D-1\}$ creates one activity of quantity $q_d$ (metres). Each stope $m \in \{0, \dots, M-1\}$ creates two activities: stope production $p(m)$ of quantity $q_{p(m)}$ (tonnes) and stope backfill $b(m)$ of quantity $q_{b(m)}$ ($\text{m}^3$). The total number of activities is $A = D + 2M$.

From the first-match rate table, activity $a \in \{0, \dots, A-1\}$ obtains either an annual working rate $r_a > 0$ (`rate_per_year`, units per year, scaled by period duration $\Delta_t$ in years to $r_a \Delta_t$) or a direct per-period working rate $R_{a,t} > 0$ (`rate_per_period`, units per period, where $R_{a,t} = r_a \Delta_t$ when `rate_per_year` is given; passing both or neither raises `InvalidInput`). Its maximum progress fraction in period $t$ is $\rho_{a,t} = \min\left(1,\ \frac{R_{a,t}}{q_a}\right)$. If any activity matches no entry in `rate_table`, the engine raises `MissingColumn` before solving. When curing lags are provided in days (`stope_cure_lag_days`, as stored on `mineplanning` M4 `StopeSelectionResult.by_stope`), they convert to integer period lags via $L_{\text{cure}}(m) = \lceil \text{cure\_lag\_days}[m] / (365.25 \cdot \Delta_t) \rceil$.

To match the family-wide arc convention in `00-architecture.md` and `mineplanning::PrecedenceGraph` (where row `[succ, pred]` means `succ` depends on predecessor `pred`), every internal precedence arc is stored as $(j, i) \in \mathcal{E}_{\text{ug}}$ (successor activity $j$ depends on completion of predecessor activity $i$ with lag $L_{ji} \in \mathbb{Z}_{\ge 0}$ periods), an AND-join finish-to-start link generated by six rules:

- **P1 (Decline sequence)**: Decline segment $k+1$ depends on predecessor decline segment $k$, lag $L = 0$.
- **P2 (Level reached)**: Level access crosscut $\ell$ depends on the decline segment reaching level $\ell$, lag $L = 0$.
- **P3 (Development before stope)**: Stope production $p(m)$ depends on level access $\ell$ and every footwall ore drive segment passing stope $m$, lag $L = 0$.
- **P4 (Fill after mining)**: Stope backfill $b(m)$ depends on stope production $p(m)$, lag $L = 0$.
- **P5 (Neighbour waits for cure)**: For every shared face $(m, n)$ with primary stope $m$ and secondary stope $n$, secondary stope production $p(n)$ depends on primary stope backfill $b(m)$ with curing lag $L = L_{\text{cure}}(m)$ periods.
- **P6 (Level progression)**: In `overhand` mode, for stope $m$ on lower level $\ell$ directly beneath stope $n$ on upper level $\ell + 1$, upper stope production $p(n)$ depends on lower stope backfill $b(m)$ with lag $L_{\text{cure}}(m)$; in `underhand` mode, the dependency reverses so lower production $p(m)$ depends on upper backfill $b(n)$ with lag $L_{\text{cure}}(n)$.

### 3.2 Variables, Objective, and Completion Constraints

Why proportional precedence is insufficient: in open-pit scheduling, $W_{j,t} \le W_{i,t}$ allows successor $j$ to start when predecessor $i$ is 50% complete. In underground mining, a stope cannot be blasted when its ore drive is only halfway driven, nor can a secondary stope be mined when primary paste backfill is half poured. Therefore, for each arc predecessor activity $i$, introduce a binary completion indicator $c_{i,t} \in \{0, 1\}$ equal to $1$ if and only if activity $i$ is 100% complete by the end of period $t$, alongside cumulative progress fraction $W_{a,t} \in [0, 1]$ ($W_{a,-1} \equiv 0$):

$$\max_{W, c} \sum_{t=0}^{T-1} \delta_t \sum_{a=0}^{A-1} v_a (W_{a,t} - W_{a,t-1})$$

subject to:

1. **Progress monotonicity and activity rate cap**:
   $$0 \le W_{a,t} - W_{a,t-1} \le \rho_{a,t} \quad \forall a \in \{0, \dots, A-1\},\ \forall t \in \{0, \dots, T-1\}$$
   $$W_{a,T-1} \le 1 \quad \forall a$$
2. **Completion threshold**:
   $$c_{i,t} - W_{i,t} \le 0 \quad \forall i,\ \forall t \in \{0, \dots, T-1\}$$
   $$c_{i,t-1} - c_{i,t} \le 0 \quad \forall i,\ \forall t \in \{1, \dots, T-1\}$$
3. **Finish-to-start precedence with lag**:
   $$W_{j,t} - c_{i,\,t - 1 - L_{ji}} \le 0 \quad \forall (j, i) \in \mathcal{E}_{\text{ug}},\ \forall t \in \{0, \dots, T-1\}$$
   where $c_{i,\tau} \equiv 0$ for $\tau < 0$. Notice the strict index offset $-1 - L_{ji}$: if predecessor $i$ finishes during period $t_{\text{finish}}(i)$ (so $c_{i,t} = 0$ for $t < t_{\text{finish}}(i)$ and $c_{i,t} = 1$ for $t \ge t_{\text{finish}}(i)$), then $W_{j,t} > 0$ requires $c_{i,\,t - 1 - L_{ji}} = 1 \iff t - 1 - L_{ji} \ge t_{\text{finish}}(i) \iff t_{\text{start}}(j) \ge t_{\text{finish}}(i) + 1 + L_{ji}$. Using $t - L_{ji}$ without the $-1$ offset would allow a lag-$0$ successor to start in the same period $t_{\text{finish}}(i)$ in which predecessor $i$ finishes.
4. **Period resource capacities**:
   - Development metres: $\sum_{a \in \mathcal{A}_{\text{dev}}} q_a (W_{a,t} - W_{a,t-1}) \le U^{\text{dev}}_t$
   - Hoisting / mill tonnes: $\sum_{m=0}^{M-1} q_{p(m)} (W_{p(m),t} - W_{p(m),t-1}) \le U^{\text{hoist}}_t$
   - Backfill volume: $\sum_{m=0}^{M-1} q_{b(m)} (W_{b(m),t} - W_{b(m),t-1}) \le U^{\text{fill}}_t$
   - Active stopes per level $\ell$: Let $u_{m,t} \in \{0, 1\}$ indicate active production of stope $m$ in period $t$, with $W_{p(m),t} - W_{p(m),t-1} \le \rho_{p(m),t}\, u_{m,t}$ and $\sum_{m \in \text{level }\ell} u_{m,t} \le N^{\text{active}}_{\ell}$.
5. **Integrality**:
   $$c_{i,t} \in \{0, 1\},\quad u_{m,t} \in \{0, 1\},\quad W_{a,t} \in [0, 1]$$

### 3.3 Step-by-Step Algorithm

#### Step 1: Primary/Secondary Two-Colouring and Odd-Cycle Diagnostics
When `primary_flags` is `None`, construct the undirected shared-face graph $G_{\text{face}} = (\{0, \dots, M-1\}, \mathcal{F})$. For each connected component, pick the vertex with minimum `strike_order` (or minimum stope ID), label it `primary = true` (colour 0), and run Breadth-First Search (BFS) assigning alternating colours $1 - \text{colour}(u)$ to neighbours. If an edge $(u, v) \in \mathcal{F}$ connects two vertices of the same colour, reconstruct the odd cycle by tracing parent pointers back to their lowest common ancestor and raise `InvalidInput` reporting the exact stope IDs on the odd cycle. We never introduce either-order binary variables $o_{mn} \in \{0, 1\}$ with big-$M$ constraints, because at $o_{mn} = 0.5$ the LP relaxation allows two touching stopes to be extracted simultaneously.

#### Step 2: Activity DAG Assembly and Tarjan Cycle Check
Assemble all directed arcs P1-P6 into `ActivityPrecedenceGraph` and run Tarjan's SCC algorithm. Any cycle (such as contradictory overhand/underhand links or user-supplied primary flags that form a directed cycle) raises `InvalidInput` with the cycle trace.

#### Step 3: Critical-Path (CPM) Forward and Backward Bounds
Compute minimum duration in periods $D^{\min}_a = \max\left(1, \left\lceil \frac{q_a}{R_a} \right\rceil\right)$ (or under variable period durations $\Delta_t$, the smallest integer $d \ge 1$ such that $\sum_{u=t}^{t+d-1} \rho_{a,u} \ge 1 - 10^{-9}$ from start period $t = ES_a$), earliest start period $ES_a$, and earliest finish period $EF_a$ for every activity $a$ in topological order under infinite period capacities:
$$ES_a = \max_{\substack{(a, i) \in \mathcal{E}_{\text{ug}} \\ \text{(or } 0 \text{ if } \text{pred}(a) = \emptyset\text{)}}} \left( EF_i + 1 + L_{ai} \right), \qquad EF_a = ES_a + D^{\min}_a - 1$$
Notice the $+ 1$ in $ES_a = \max(EF_i + 1 + L_{ai})$: because $EF_i$ is the inclusive 0-based index of the period in which predecessor $i$ completes ($EF_i = ES_i + D^{\min}_i - 1$), a finish-to-start successor with lag $L_{ai} = 0$ cannot start until period $EF_i + 1$.
Fix $W_{a,t} = 0$ for all $t < ES_a$ and $c_{a,t} = 0$ for all $t < EF_a$, eliminating unreachable early variables before building the solver graph.

#### Step 4: LP Relaxation and Finish-to-Start Rounding Repair
1. **Closure vs Side-Constraint Split in BZ**: In the LP relaxation ($c_{i,t} \in [0, 1]$), the inequalities $W_{a,t-1} - W_{a,t} \le 0$, $c_{i,t-1} - c_{i,t} \le 0$, $c_{i,t} - W_{i,t} \le 0$, and $W_{j,t} - c_{i,\,t - 1 - L_{ji}} \le 0$ have the pure closure form $y_u - y_v \le 0$ ($y \in [0, 1]$) required by Hochbaum's pseudoflow algorithm. By contrast, the per-period activity rate bounds $W_{a,t} - W_{a,t-1} \le \rho_{a,t}$ have difference-bound form with right-hand side $\rho_{a,t} \in (0, 1]$ and cannot be placed inside the maximum-closure graph without violating Picard's closure reduction. Therefore, the rate bounds $W_{a,t} - W_{a,t-1} \le \rho_{a,t}$ and the period resource capacities are treated as side constraints in the Bienstock-Zuckerberg master LP (solved by `mineplanning`'s in-house simplex solver) and dualized with multipliers $\lambda_{a,t} \ge 0$ into the pseudoflow node weights $w_{a,t}$, yielding a valid certified LP upper bound $V_{\text{LP}}$ and fractional progress $W^{\text{LP}}_{a,t}$.
2. Compute expected completion period $\bar t_a = 1 + \sum_{t=0}^{T-1}(1 - W^{\text{LP}}_{a,t})$ and sort activities in topological order of $\bar t_a$.
3. **Finish-to-Start constructive repair (Shield 10)**: For each threshold $\beta \in \{0.1, \dots, 0.9\}$, schedule activities in topological order. Activity $a$ cannot start at period $t$ unless every predecessor $(a, i) \in \mathcal{E}_{\text{ug}}$ has achieved $c_{i,\,t - 1 - L_{ai}} = 1$ (meaning $W_{i,\,t - 1 - L_{ai}} = 1.0$, full completion by period $t - 1 - L_{ai}$, not proportional completion). Advance activity $a$ across periods $t \ge \max(t_\beta(a), \max_{(a,i)} (t_{\text{finish}}(i) + 1 + L_{ai}))$ at rate $\min(\rho_{a,t},\ \text{remaining period capacity until } W_{a,t} = 1)$.
4. Run 2-period window branch-and-bound repair using `mineplanning`'s in-house MIP solver with integral $c_{i,t} \in \{0, 1\}$ and $u_{m,t} \in \{0, 1\}$ (restricting free binary variables per window to at most `max_window_free_vars = 600` boundary activities so each window solve completes rapidly), then run a final CPM forward/backward pass to compute `early_start`, `late_start`, and `total_float`.

### 3.4 Complexity and Numerical Robustness Notes

- **Complexity**: Bipartite two-colouring and Tarjan SCC take $O(A + |\mathcal{E}_{\text{ug}}|)$. CPM forward/backward pass takes $O(A + |\mathcal{E}_{\text{ug}}|)$. Topological FS repair takes $O(|\text{alpha\_points}| \cdot (A \cdot T + |\mathcal{E}_{\text{ug}}|))$.
- **Numerical Guards**: Activity completion is tested at $W_{i,t} \ge 1 - 10^{-9}$ and snapped to $1.0$ so floating-point accumulation across multi-period development headings ($1/3 + 1/3 + 1/3$) never delays successor stopes by an extra period.

## 4. Data Structures

```rust
// crates/underground/src/activity.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivityKind {
    Decline = 0,
    LevelAccess = 1,
    OreDrive = 2,
    StopeProduction = 3,
    Backfill = 4,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActivityNode {
    pub id: u32,
    pub external_id: u32,
    pub kind: ActivityKind,
    pub level: i32,
    pub quantity: f64,
    pub max_rate_per_year: f64,
    pub net_value: f64,
    pub primary: Option<bool>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ActivityArc {
    pub pred: u32,
    pub succ: u32,
    pub lag_periods: u16,
    pub rule: [u8; 2], // b"P1" .. b"P6"
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── underground/
│   ├── Cargo.toml            # depends on minescheduling-core, mineplanning-core, mineplanning-solver
│   └── src/
│       ├── lib.rs
│       ├── activity.rs       # ActivityNode, ActivityArc, P1-P6 network builder
│       ├── rates.rs          # First-match RateEntry evaluator
│       ├── colouring.rs      # Bipartite 2-colouring for primary/secondary stopes + odd-cycle trace
│       ├── cpm.rs            # Early/late start and float calculation, FS verifier
│       └── scheduler.rs      # BZ + completion-binary FS repair + window B&B driver
└── py/
    └── src/
        └── underground.rs    # pyo3 bindings for underground activity scheduling
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m2_underground_activity.py`.

1. **Bipartite Colouring and Odd-Cycle Detection (`test_primary_secondary_colouring_and_odd_cycle`)**:
   - On a 4-level $\times$ 7-stope regular grid, verify `colour_primary_secondary_stopes` produces a valid alternating primary/secondary assignment and P5+P6 arcs form a cycle-free DAG in both `overhand` and `underhand` modes.
   - Add a diagonal shared face creating a 3-stope triangle $(0, 1), (1, 2), (2, 0)$ and verify `InvalidInput` is raised naming stopes `[0, 1, 2]`.
2. **Proportional vs Finish-to-Start Repair (`test_proportional_relaxation_needs_fs_repair`, `seed=20261119`)**:
   - On a single level where an ore drive takes $2.0$ periods at rate $50\text{ m/period}$ ($100\text{ m}$ total) before stope 0 can start, verify the proportional LP relaxation starts stope 0 in period 0 at 50% drive progress, whereas `schedule_underground_activities` enforces $c_{\text{drive}, 1} = 1$ and starts stope 0 no earlier than period 2.
3. **End-to-End Hand-Checked CPM and Sequencing Schedule (`test_ug_precedence_and_cure_lags_hand_checked`, `seed=42`)**:
   - Schedule a 2-level mine with 4 decline segments, 2 level accesses, 4 ore drives, and 6 stopes (3 primary, 3 secondary with a 2-period backfill cure lag). Verify every P1-P6 inequality $t_{\text{start}}(j) \ge t_{\text{finish}}(i) + 1 + L_{ij}$, verify active stopes per level never exceed `max_active_stopes_per_level = 2`, and verify start/finish periods match the analytical CPM solution.
4. **Per-Period Mass, Metal, Metres, and Backfill Balance (`test_m2_mass_and_metal_balance`)**:
   - Assert for every period $t \in \{0, \dots, T-1\}$:
     $$\sum_{d \in \mathcal{A}_{\text{dev}}} q_d (W_{d,t} - W_{d,t-1}) \le U^{\text{dev}}_t + 10^{-9}$$
     $$\sum_{m=0}^{M-1} M_m (W_{p(m),t} - W_{p(m),t-1}) = M_{\text{hoist}, t} \le U^{\text{hoist}}_t + 10^{-9}$$
     $$\sum_{m=0}^{M-1} V^{\text{fill}}_m (W_{b(m),t} - W_{b(m),t-1}) = V_{\text{fill}, t} \le U^{\text{fill}}_t + 10^{-9}$$
   - Assert across the full schedule that for all scheduled stopes ($W_{p(m),T-1} = 1$), cumulative scheduled development metres, stope ore tonnes, contained metal $\sum_t \sum_m M_m g_{m,q} (W_{p(m),t} - W_{p(m),t-1})$, and backfill cubic metres equal the input totals within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation problem families (performance numbers not measured):

- **Underground mine development and stope scheduling instances**: Multi-level sublevel open stoping networks following Trout (1995), Nehring, Topal, and Little (2010), and Brickey (2015) / Newman et al. underground scheduling test topologies.

### References

- Brickey, A. J. (2015). *Underground production scheduling optimization with ventilation constraints*. PhD dissertation, Colorado School of Mines.
- Little, J., Knights, P., and Topal, E. (2013). Integrated optimization of underground mine design and scheduling. *Journal of the Southern African Institute of Mining and Metallurgy*, 113(10), 775-785.
- Nehring, M., Topal, E., and Little, J. (2010). A new mathematical programming model for production schedule optimization in underground mining operations. *Journal of the Southern African Institute of Mining and Metallurgy*, 110(8), 437-446.
- Tarjan, R. (1972). Depth-first search and linear graph algorithms. *SIAM Journal on Computing*, 1(2), 146-160.
- Topal, E. (2008). Early start and late start algorithms to improve the solution time for long-term underground mine production scheduling. *Journal of the Southern African Institute of Mining and Metallurgy*, 108(2), 99-107.
- Trout, L. P. (1995). Underground mine production scheduling using mixed integer programming. In *Proceedings of the 25th International Symposium on the Application of Computers and Operations Research in the Mineral Industries (APCOM 1995)*, pp. 395-400. Australasian Institute of Mining and Metallurgy.

## 8. Risks and What is Deliberately Left Out

### Risks
- **LP Relaxation Looseness on Completion Binaries**: In the continuous relaxation, $c_{i,t} = W_{i,t}$ allows fractional start cascade across long development chains. Mitigation: Step 3 pre-tightens variable domains using exact CPM earliest-start bounds $ES_a$, so $c_{i,t} \equiv 0$ and $W_{i,t} \equiv 0$ are fixed to zero for all $t < ES_a$ in both the LP relaxation and the window MIPs.

### Deliberately Left Out of M2
- **Either-order disjunctive binaries ($o_{mn} \in \{0, 1\}$)** between adjacent stopes are left out because their big-$M$ LP relaxation collapses at $o_{mn} = 0.5$; users compare alternative primary/secondary patterns as explicit scenarios.
- **OR-join ("Earliest predecessor") dependencies** are left out because backward-pass float is ill-defined under OR-joins; alternative level accesses are selected at the layout stage in `mineplanning`.
- **Shift-level equipment cycle simulation, haul-truck queuing, and blast-radius deadlock retries** are operational dispatch concerns and are non-goals of `minescheduling`.

## 9. Departures in the Implementation

- **Arc inputs**: the combined `precedence_arcs` keyword (L09) takes `[succ, pred]` rows over
  segments `0..D-1` and stopes `D + k`, as `DevelopmentLayout.precedence_arcs` gives them. The
  Python wrapper splits it into `dev_precedence_arcs` (segment rows) and `dev_to_stope_arcs`
  (stope rows) before the Rust call. A stope as predecessor raises `InvalidInput`, and so does
  passing it together with either split array. P4 to P6 come from the stope inputs.
- **Level progression (L09)**: `level_progression` is one string for the whole mine or one per
  `vertical_stope_arcs` row, which covers per-mining-block directions: each pair takes the
  direction of its block. Rust holds it as `Vec<LevelProgression>` of length 1 or E_vert. The
  Tarjan check of step 2 rejects a mix that makes a cycle.
- **Vertical pairs**: `vertical_stope_arcs` rows are unordered pairs of stopes on
  different levels. The larger `level` is the upper stope, and `level_progression`
  sets the direction of the P6 arc. A pair on one level raises `InvalidInput`.
- **Duplicate arcs** between the same two activities merge into one arc with the
  largest lag.
- **LP bound**: the in-house simplex solver solves the LP relaxation of the full
  time-indexed model (after CPM fixing) directly, with no Bienstock-Zuckerberg
  decomposition or pseudoflow pricing. `lp_upper_bound` is that LP value. The
  model size goes into the memory estimate, so a large network raises
  `InvalidInput` against `max_memory_bytes` before the LP is built. Under an
  active-stope limit the model has one more row per stope and period,
  `D c_p(m),t <= sum_{s<=t} u_m,s`, with `D` the fewest periods in which the stope can
  complete by `t`. The limit hardly binds in the LP without it.
- **Horizon rules**: an activity that starts must finish inside the horizon
  (`W_a,T-1 <= c_a,T-1`), and a mined stope must be filled inside it
  (`c_p(m),T-1 <= c_b(m),T-1`). An activity whose earliest finish falls past the
  horizon, or that depends on one, gets no variables.
- **Values**: `stope_backfill_cost` is the total fill cost of a stope, so the fill
  activity's value is `-backfill_cost`. A segment's value is
  `-length_m * cost_per_m`.
- **Zero quantities**: a zero-volume fill (the default when `stope_backfill_m3` is
  absent) still takes one period, so P4 to P6 lags keep their meaning.
- **Cure days**: `stope_cure_lag_days` converts with the shortest period length,
  `ceil(days / (365.25 * min_t Delta_t) - 1e-9)`, so the lag is never shorter than
  the given days in any period.
- **Solver path**: a constructive pass runs once in CPM order and once for every
  threshold in `alpha_points`, followed by moves that shift costly activities with
  float to their latest finish, insert skipped stopes, and retry single-activity
  moves. A seeded search over the order of the stopes follows (`order.rs`, shared with
  M4): a serial list schedule places each stope with the activities it waits for, a
  maximum closure drops the ones that lose value together, and the costs move late.
  When the full model has at most `max_window_free_vars` binaries, branch
  and bound solves it whole (`method` `"exact"`, or `"exact_node_limit"` when the
  node limit stops it). Larger models use the two-period window sweep
  (`method == "heuristic"`) where its work budget, proportional to activities times
  periods, buys at least 20 nodes per window. The budget also caps the exact path
  below `node_limit`. Every MIP solution is rebuilt with exact arithmetic along its
  own progress profile and kept only when its NPV beats the current schedule.
- **Extra keywords**: `alpha_points`, `node_limit`, and `max_memory_bytes`. The
  `stope_table` accepts `diluted_tonnes`, `value`, `backfill_volume_m3`, and
  `is_primary` as aliases, and `cure_lag_days` as a column.
- **Rate filters**: the fields are `kind`, `level`, `id` (segment or stope id), and
  `quantity`; kinds `level_access`, `ore_drive`, `stope_production`, and `fill` are
  aliases of `access`, `drive`, `stope`, and `backfill`.
- **Acceptance tests**: besides the four tests of section 6, the file checks the
  schedule against an independent brute force over start periods on small
  networks (equal NPV without capacities, at least the brute-force value with a
  development limit), protocol-table inputs, determinism, serialization, and input
  errors. Test 2 computes the proportional relaxation's period-0 stope fraction in
  closed form rather than solving that LP.

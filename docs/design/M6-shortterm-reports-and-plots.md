# M6: Short-Term Scheduling, Period Reports, and Matplotlib Plots

## 1. Purpose and User-Facing Workflow

Milestone 6 completes the operational and reporting layer of `minescheduling` with three deliverables:

1. **Nested discrete-bucket short-term scheduling**: Per the 2026-11-19 decision, the short-term scheduler operates on discrete calendar buckets (months, weeks, shifts) equipped with an equipment and plant availability calendar. Because it uses the same discrete-period mathematical machinery as the long-term scheduler, short-term plans nest inside and reconcile exactly with the parent long-term strategic period: short-term bucket durations sum to the parent period duration, and short-term extracted tonnages, destination deliveries, and stockpile flows reconcile with the long-term period targets. It supports both open-pit grade-control polygons / bench blocks (with dig-line precedence and shovel/plant rate capacities) and underground short-term development and stope buckets.
2. **Unified reporting tables (`crates/report`)**: Generates period-by-period summary tables as protocol kind `table` (mined rock tonnes, ore tonnes by destination, head grades, contained and recovered metal, stockpile inflows, reclaims, and closing bin balances, discounted cash flows, cumulative NPV, and LP optimality gap) and activity Gantt tables of the same kind, with Arrow exports to `polars`, `pandas`, and `pyarrow`.
3. **Static `matplotlib` visualization (`minescheduling.plot`)**: Plotting functions accepting `ax=None` and returning `(fig, ax)` for period tonnage and head-grade bar/line charts, stockpile bin inventory profiles, cumulative NPV and cash-flow curves (with stochastic P10/P50/P90 and CVaR bands), and underground development/stope Gantt charts.

## 2. Python API and Usage Sketch

### 2.1 Signatures

```python
from typing import Mapping, Protocol, Sequence
import numpy as np
from numpy.typing import NDArray

class ProtocolObject(Protocol):
    def __minetypes__(self) -> dict: ...
from minescheduling import BlendingConstraint, DestinationRule, StockpileSpec

class AvailabilityCalendar:
    def __init__(
        self,
        bucket_labels: Sequence[str],
        bucket_hours: Sequence[float],
        parent_period_index: Sequence[int],  # maps each bucket b to long-term period t
        *,
        resource_availability: Mapping[str, Sequence[float]] | None = None,  # fraction in [0, 1]
        discount_rate_annual: float = 0.0,
    ) -> None: ...
    @property
    def num_buckets(self) -> int: ...
    @property
    def bucket_hours(self) -> NDArray[np.float64]: ...
    @property
    def parent_period_index(self) -> NDArray[np.int32]: ...

class EquipmentRateLimit:
    def __init__(
        self,
        resource_name: str,
        target: str,  # "total_tonnes" | "destination_tonnes:<name>" | "dev_metres" | "backfill_m3"
        nominal_rate_per_hour: float,
        *,
        max_units_active: int = 1,
    ) -> None: ...

class ParentPeriodTarget:
    def __init__(
        self,
        parent_period: int,
        unit_mask: NDArray[np.bool_],  # units assigned to this parent period in the long-term plan
        *,
        target_ore_tonnes: Mapping[str, float] | None = None,
        target_metal: Mapping[str, float] | None = None,
        strict_reconciliation: bool = True,  # if True, bucket totals must equal parent period totals
    ) -> None: ...

class ShortTermScheduleResult:
    @property
    def coords(self) -> NDArray[np.float64]: ...
    @property
    def x(self) -> NDArray[np.float64]: ...
    @property
    def y(self) -> NDArray[np.float64]: ...
    @property
    def z(self) -> NDArray[np.float64]: ...
    @property
    def bucket(self) -> NDArray[np.int32]: ...  # primary extraction bucket (-1 if unmined)
    @property
    def extraction_fractions(self) -> NDArray[np.float64]: ...  # shape (N, B)
    @property
    def routing_fractions(self) -> NDArray[np.float64]: ...     # shape (N, D, B)
    @property
    def parent_reconciliation_error(self) -> dict[str, float]: ...
    @property
    def objective(self) -> float: ...
    @property
    def lp_upper_bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    def __minetypes__(self) -> dict: ...  # kind "table"
    def __arrow_c_stream__(self) -> object: ...
    def to_polars(self) -> object: ...
    def to_pandas(self) -> object: ...
    def to_pyarrow(self) -> object: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(data: str) -> "ShortTermScheduleResult": ...

def schedule_shortterm(
    precedence_arcs: NDArray[np.uint32],
    calendar: AvailabilityCalendar,
    destinations: Sequence[DestinationRule],
    equipment_limits: Sequence[EquipmentRateLimit],
    *,
    block_model: ProtocolObject | None = None,  # kind "block_model" or "grid"
    polygons_table: ProtocolObject | None = None,  # kind "table"
    coords: NDArray[np.float64] | None = None,
    tonnes: NDArray[np.float64] | None = None,
    attributes: Mapping[str, NDArray[np.float64]] | ProtocolObject | None = None,  # arrays, or kind "table"
    blending: Sequence[BlendingConstraint] = (),
    stockpiles: Sequence[StockpileSpec] = (),
    parent_targets: Sequence[ParentPeriodTarget] = (),
    max_units_per_bench_per_bucket: int | None = None,
    allow_partial_polygons: bool = True,
    max_window_free_vars: int = 400,
    seed: int = 42,
) -> ShortTermScheduleResult: ...

def summarize_period_schedule(
    schedule: object,  # OpenPitScheduleResult | StockpileScheduleResult | UndergroundStrategicScheduleResult | ShortTermScheduleResult
) -> ProtocolObject: ...  # kind "table"

# python/minescheduling/plot.py
def plot_period_tonnage_grade(
    report: ProtocolObject,  # kind "table"
    *,
    grade_attribute: str | None = None,
    ax: object | None = None,
) -> tuple[object, object]: ...

def plot_stockpile_inventory(
    report: ProtocolObject,  # kind "table"
    *,
    stockpile_name: str | None = None,
    by_bin: bool = True,
    ax: object | None = None,
) -> tuple[object, object]: ...

def plot_cumulative_npv(
    report: ProtocolObject,  # kind "table"
    *,
    show_lp_bound: bool = True,
    ax: object | None = None,
) -> tuple[object, object]: ...

def plot_underground_gantt(
    ug_schedule: object,
    *,
    level_filter: Sequence[int] | None = None,
    ax: object | None = None,
) -> tuple[object, object]: ...
```

### 2.2 Usage Sketch

```python
import numpy as np
import minescheduling as ms
import minescheduling.plot as msplot

# 12 weekly buckets inside Year 1 (parent_period = 0)
calendar = ms.AvailabilityCalendar(
    bucket_labels=[f"W{w}" for w in range(1, 13)],
    bucket_hours=[168.0] * 12,
    parent_period_index=[0] * 12,
    resource_availability={
        "shovel_fleet": [0.85, 0.85, 0.85, 0.70, 0.85, 0.85, 0.85, 0.85, 0.60, 0.85, 0.85, 0.85],
        "crusher": [0.92] * 12,
    },
)
limits = [
    ms.EquipmentRateLimit("shovel_fleet", "total_tonnes", nominal_rate_per_hour=3500.0, max_units_active=2),
    ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", nominal_rate_per_hour=1250.0),
]
parent = ms.ParentPeriodTarget(
    parent_period=0,
    unit_mask=year1_polygon_mask,
    strict_reconciliation=True,
)

st_res = ms.schedule_shortterm(
    coords=poly_coords,
    tonnes=poly_tonnes,
    attributes={"cu_pct": poly_cu, "as_ppm": poly_as},
    precedence_arcs=digline_arcs,
    calendar=calendar,
    destinations=destinations,
    equipment_limits=limits,
    blending=[ms.BlendingConstraint("mill", "cu_pct", min_grade=0.55, max_grade=0.85)],
    parent_targets=[parent],
    seed=20261119,
)

report = ms.summarize_period_schedule(st_res)
df = report.to_polars()
fig, ax = msplot.plot_period_tonnage_grade(report, grade_attribute="cu_pct")
```

## 3. Mathematical Formulation and Algorithms

### 3.1 Nested Calendar Bucket Model and Long-Term Reconciliation

Let $b \in \{0, \dots, B-1\}$ index discrete short-term calendar buckets (months, weeks, or shifts) with duration $H_b > 0$ hours and parent long-term period mapping $\pi(b) \in \{0, \dots, T-1\}$. Let $\mathcal{B}_t = \{b \in \{0, \dots, B-1\} \mid \pi(b) = t\}$ be the ordered partition of long-term period $t$ into short-term buckets.

For resource $e \in \mathcal{R}$ (shovel fleet, crusher, jumbo fleet, backfill plant) with nominal hourly rate $R^{\text{nom}}_e$, maximum active units $K_e$, and availability factor $\alpha_{b,e} \in [0, 1]$ in bucket $b$, the effective bucket capacity is:

$$U_{e,b} = H_b \cdot \alpha_{b,e} \cdot K_e \cdot R^{\text{nom}}_e$$

Let $p \in \{0, \dots, P-1\}$ index short-term extraction units (grade-control polygons, bench blast blocks, or underground development/stope segments) with rock tonnage $M_p$ and parent period assignment $\tau(p) \in \{0, \dots, T-1\}$ from the long-term schedule.

#### Decision Variables
- $y_{p,b} \in \{0, 1\}$ (or $[0, 1]$ if `allow_partial_polygons=True` on polygon boundaries, with binary start/completion indicators $c_{p,b} \in \{0, 1\}$): cumulative fraction of unit $p$ extracted by the end of bucket $b$, with bucket extraction $x_{p,b} = y_{p,b} - y_{p,b-1}$.
- $w_{p,d,b} \in [0, 1]$: fraction of unit $p$ routed to destination $d$ in bucket $b$.
- $r_{k,j,d,b} \ge 0$: reclaim tonnage from grade bin $j$ of stockpile $k$ to destination $d$ in bucket $b$.
- $d^\pm_{r,b} \ge 0$: soft target blend or rate deviation variables per bucket $b$.

#### Constraints

1. **Dig-Line and Bench/Activity Precedence**:
   $$y_{p,b} - y_{q,b} \le 0 \quad \forall (p, q) \in \mathcal{E}_{\text{st}},\ \forall b \in \{0, \dots, B-1\}$$
   When finish-to-start polygon or underground activity rules apply, $y_{p,b} \le c_{q,\,b - 1 - L_{pq}}$ with completion binary $c_{q,b} \le y_{q,b}$.
2. **Availability-Scaled Equipment and Plant Capacities**:
   $$\sum_{p=0}^{P-1} q_{e,p}\, x_{p,b} + \sum_{k,j} q^{\text{rec}}_{e,k,j}\, r_{k,j,d(e),b} \le U_{e,b} \quad \forall e \in \mathcal{R},\ \forall b \in \{0, \dots, B-1\}$$
3. **Exact Nesting and Reconciliation with the Parent Long-Term Period**:
   For every unit $p$ assigned to long-term period $t = \tau(p)$ (`unit_mask[p] == True` in `ParentPeriodTarget` for period $t$):
   - Unit $p$ cannot be extracted before the first bucket of period $t$:
     $$y_{p,b} = 0 \quad \forall b < \min \mathcal{B}_t$$
   - Under `strict_reconciliation=True`, unit $p$ must be 100% extracted by the last bucket $b_{\text{end}}(t) = \max \mathcal{B}_t$ of period $t$:
     $$\sum_{b \in \mathcal{B}_t} x_{p,b} = y_{p,b_{\text{end}}(t)} - y_{p,\min\mathcal{B}_t - 1} = 1$$
   - Consequently, summing short-term bucket extractions over $b \in \mathcal{B}_t$ reproduces the exact long-term period rock tonnage and contained metal:
     $$\sum_{b \in \mathcal{B}_t} \sum_{p=0}^{P-1} M_p x_{p,b} = \sum_{p:\,\tau(p)=t} M_p = M^{\text{LT}}_t, \qquad \sum_{b \in \mathcal{B}_t} \sum_{p=0}^{P-1} M_p g^q_p x_{p,b} = Q^{\text{LT}}_{q,t}$$
   - When $\sum_{b \in \mathcal{B}_t} U_{e,b} < M^{\text{LT}}_t$ (the short-term availability calendar cannot physically accommodate the long-term target), the pre-solve capacity check raises `InfeasibleSchedule` naming the bottleneck resource $e$, period $t$, required tonnage $M^{\text{LT}}_t$, and available capacity $\sum_{b \in \mathcal{B}_t} U_{e,b}$ (or switches to minimum-shortfall penalty mode when `strict_reconciliation=False`).
4. **Head-Grade Blending and Grade-Binned Stockpile Conservation per Bucket**:
   Identical to Milestone 3 Section 3.2 constraints (1)-(3) evaluated over buckets $b \in \{0, \dots, B-1\}$.

### 3.2 Step-by-Step Algorithm

1. **Pre-Solve Availability and Reconciliation Feasibility Check**: Run Tarjan's SCC cycle check on $\mathcal{E}_{\text{st}}$. For each parent period $t$, check that $\sum_{b \in \mathcal{B}_t} U_{e,b} \ge \sum_{p:\,\tau(p)=t} M_p$ before solving. Fix $y_{p,b} = 0$ for all $b < \min \mathcal{B}_{\tau(p)}$ and $y_{p,b} = 1$ for all $b \ge \max \mathcal{B}_{\tau(p)}$.
2. **Bienstock-Zuckerberg LP Relaxation on the Bucket-Expanded Graph**: Because the bucket model has the exact same mathematical structure as the long-term PCPSP, solve the LP relaxation via the shared BZ engine in `minescheduling-core` (pricing on the bucket-expanded closure graph with Hochbaum pseudoflow and solving the master LP with `mineplanning`'s pure-Rust simplex solver).
3. **TopoSort Bucket Rounding and Window MIP Repair**: Round to discrete buckets (or solve directly via `mineplanning`'s pure-Rust branch-and-bound solver when active polygon-buckets $\le 2{,}000$), followed by sliding 2-bucket window branch-and-bound repair capped at `max_window_free_vars = 400` active boundary polygon-buckets per window.
4. **Report Aggregation**: `minescheduling_report::summarize` aggregates block/polygon/stope flows into structured columnar arrays, returns an immutable protocol object of kind `table` with units preserved, verifies the mass and metal balance invariant per bucket and per parent period, and computes cumulative cash flows and optimality gaps.

### 3.3 Complexity and Numerical Robustness Notes

- **Complexity**: Restricting each unit $p$ to the buckets $\mathcal{B}_{\tau(p)}$ of its parent long-term period reduces the active variables from $P \cdot B$ to $\sum_{t=0}^{T-1} P_t |\mathcal{B}_t| = P \cdot \bar B_{\text{per\_period}}$ (for example, 12 monthly buckets per year rather than $12 \times 15 = 180$ buckets), decomposing multi-year short-term schedules by parent period coupled only through closing stockpile inventories $s_{k,j,b_{\text{end}}(t)}$.
- **Numerical Guards**: Availability factors $\alpha_{b,e}$ outside $[0, 1]$ or negative bucket hours raise `InvalidInput`. In zero-availability maintenance shutdown buckets ($\alpha_{b,e} = 0 \implies U_{e,b} = 0$), all corresponding extraction variables $x_{p,b}$ are fixed to $0$ during preprocessing.

## 4. Data Structures

```rust
// crates/shortterm/src/calendar.rs
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AvailabilityCalendar {
    pub labels: Vec<String>,
    pub bucket_hours: Vec<f64>,
    pub parent_period: Vec<u16>,
    pub discount_factors: Vec<f64>,
    pub availability: BTreeMap<String, Vec<f64>>, // deterministic key ordering
}

// crates/report/src/table.rs
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodSummaryRow {
    pub period_index: u16,
    pub label: String,
    pub duration_years: f64,
    pub discount_factor: f64,
    pub total_mined_tonnes: f64,
    pub waste_tonnes: f64,
    pub ore_tonnes_by_dest: Vec<f64>,
    pub head_grade_by_dest_attr: Vec<f64>,
    pub contained_metal_by_attr: Vec<f64>,
    pub recovered_metal_by_attr: Vec<f64>,
    pub stockpile_inflow_tonnes: Vec<f64>,
    pub stockpile_reclaim_tonnes: Vec<f64>,
    pub stockpile_closing_tonnes: Vec<f64>,
    pub undiscounted_cash_flow: f64,
    pub discounted_cash_flow: f64,
    pub cumulative_npv: f64,
}
```

## 5. Rust Crate and Module Layout

```
crates/
├── shortterm/
│   ├── Cargo.toml            # depends on minescheduling-core, minescheduling-openpit, minescheduling-underground
│   └── src/
│       ├── lib.rs
│       ├── calendar.rs       # AvailabilityCalendar, bucket capacity scaling
│       ├── reconciliation.rs # Parent-period window clamping and reconciliation checks
│       └── scheduler.rs      # Short-term polygon/bench/activity BZ + B&B driver
├── report/
│   ├── Cargo.toml            # depends on minescheduling-core
│   └── src/
│       ├── lib.rs
│       ├── table.rs          # period summary column builders, balance check
│       └── gantt.rs          # Underground activity Gantt table builder
└── py/
    └── src/
        ├── shortterm.rs      # pyo3 bindings for schedule_shortterm
        └── report.rs         # pyo3 bindings returning a table protocol object
python/minescheduling/
├── __init__.py
├── _minescheduling.pyi
├── plot.py                   # matplotlib chart functions returning (fig, ax)
├── checks.py                 # python-callable mass/metal/precedence audit helpers
├── datasets.py               # seeded synthetic open-pit and underground datasets
└── errors.py                 # MineschedulingError, InvalidInput, MissingColumn, InfeasibleSchedule, SolverError
```

## 6. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m6_shortterm_reports.py`.

1. **Exact Long-Term to Short-Term Reconciliation (`test_shortterm_nested_reconciliation`, `seed=20261119`)**:
   - Run a 2-year strategic open-pit schedule ($T = 2$), then schedule the 60 polygons of Year 0 across 12 monthly buckets and the 60 polygons of Year 1 across 12 monthly buckets ($B = 24$) with an availability calendar (including a planned crusher maintenance dip in month 4).
   - Verify that every dig-line precedence arc holds, monthly tonnages respect $U_{e,b} = H_b \alpha_{b,e} K_e R^{\text{nom}}_e$, and the sum of monthly mined rock tonnes, ore tonnes, and metal over months $0..11$ and $12..23$ equals the Year 0 and Year 1 strategic totals within relative tolerance $10^{-9}$.
2. **Shutdown Bucket and Infeasible Availability Detection (`test_shutdown_bucket_and_bottleneck_error`)**:
   - Set $\alpha_{3,\text{shovel}} = 0.0$ in bucket 3 and verify zero tonnes are mined in bucket 3.
   - Set $\alpha_{b,\text{shovel}} = 0.05$ across all buckets of Year 0 under `strict_reconciliation=True` and verify `schedule_shortterm` raises `InfeasibleSchedule` naming `"shovel_fleet"`, parent period `0`, required tonnage, and available capacity.
3. **Report Table Conversions and Conservation (`test_report_tables_and_dataframe_exports`, `seed=42`)**:
   - Verify `summarize_period_schedule` returns an object whose `__minetypes__()` dict has `"protocol": 1` and `"kind": "table"`, that those columns match `.to_polars()`, `.to_pandas()`, and `.to_pyarrow()`, and that `to_json()` / `from_json()` and `pickle.dumps()` / `pickle.loads()` round-trip.
4. **Matplotlib Plotting Contract (`test_plot_functions_return_fig_ax`, `seed=42`)**:
   - Call `plot_period_tonnage_grade`, `plot_stockpile_inventory`, `plot_cumulative_npv`, and `plot_underground_gantt` both with `ax=None` and with a pre-created `matplotlib.axes.Axes`. Verify each returns `(fig, ax)` without error and creates the expected artists.
5. **Per-Bucket and Per-Period Mass and Metal Balance (`test_m6_mass_and_metal_balance`)**:
   - For every bucket $b \in \{0, \dots, B-1\}$ and every parent period $t \in \{0, \dots, T-1\}$, assert:
     $$\sum_{p=0}^{P-1} M_p x_{p,b} = \sum_{d \in \mathcal{D}} M_{d,b} \le U_{\text{mine},b} + 10^{-9}$$
     $$\sum_{b \in \mathcal{B}_t} \sum_{p=0}^{P-1} M_p x_{p,b} = M^{\text{LT}}_t, \qquad \sum_{b \in \mathcal{B}_t} \sum_{p=0}^{P-1} M_p g^q_p x_{p,b} = Q^{\text{LT}}_{q,t}$$
     and verify that the `table` protocol columns sum to total scheduled rock tonnes, ore tonnes, contained metal, recovered metal, closing stockpile inventory, and discounted NPV within relative tolerance $10^{-9}$.

## 7. Published Benchmark Problems and References

Validation problems (performance numbers not measured):

- **Short-term and medium-term open-pit and underground scheduling benchmarks**: Multi-month and weekly subdivisions of MineLib `Newman1` and `Zuck_small` schedules, and nested long- and short-term schedules following Martinez and Newman (2011) and Blom, Pearce, and Stuckey (2019).

### References

- Blom, M., Pearce, A. R., and Stuckey, P. J. (2019). Short-term planning for open pit mines: a review. *International Journal of Mining, Reclamation and Environment*, 33(5), 318-339.
- Eivazy, H., and Askari-Nasab, H. (2012). A mixed integer linear programming model for short-term open pit mine production scheduling. *Mining Technology*, 121(2), 97-108.
- L'Heureux, G., Gamache, M., and Soumis, F. (2013). Mixed integer programming model for short term planning in open-pit mines. *Mining Technology*, 122(2), 101-109.
- Martinez, M. A., and Newman, A. M. (2011). A solution approach for optimizing long- and short-term production scheduling at LKAB's Kiruna mine. *European Journal of Operational Research*, 211(1), 184-197.
- Nehring, M., Topal, E., and Knights, P. (2010). Dynamic short term production scheduling and machine allocation in underground mining using mathematical programming. *Mining Technology*, 119(4), 212-220.

## 8. Risks and What is Deliberately Left Out

### Risks
- **Over-Constrained Strict Parent-Period Reconciliation with Tight Short-Term Blending**: When a long-term schedule was solved with annual average blending bounds, forcing every weekly bucket inside that year to meet the same tight head-grade bounds without short-term stockpile buffering can be infeasible. Mitigation: allow short-term ROM pad bins to buffer intra-period grade fluctuations across buckets $b \in \mathcal{B}_t$, and permit soft bucket-level grade deviation penalties while keeping parent-period mass and metal reconciliation exact.

### Deliberately Left Out of M6
- **Continuous event-time simulation with real-time timestamps**: Excluded by the 2026-11-19 decision in favour of discrete calendar buckets (months, weeks, shifts) with an availability calendar, so short-term and long-term plans share one solver engine and reconcile exactly.
- **Discrete-event haulage queuing, truck-shovel match-factor simulation, and GPS fleet dispatch**: Excluded as operational simulation non-goals.
- **Interactive 3D GUI or web viewers**: All plots in `minescheduling.plot` are static `matplotlib` 2D charts returning `(fig, ax)`.

## 9. Implementation Departures

The shipped M6 differs from this design in these points:

- **Solver**: one joint model, solved exactly. With ``allow_partial_polygons=True`` the in-house simplex solves the LP (``method == "lp"``, the gap is rounding only). With ``False`` the in-house branch-and-bound solves the MIP with binary cumulative columns (``method == "mip"``, or ``"mip_node_limit"`` after ``node_limit`` stops it, with the proven bound in ``lp_upper_bound``). There is no BZ master, TopoSort rounding, or window repair, so ``max_window_free_vars`` is dropped.
- **Stockpiles**: ``stockpiles`` is dropped; short-term schedules route straight to destinations. The risk in section 8 stays: tight bucket blending under strict reconciliation needs soft blending bounds.
- **Bench pacing**: ``max_units_per_bench_per_bucket`` is dropped. ``arc_lag_buckets`` (a lag per precedence arc, ``y[p,b] <= y[q,b-lag]``) covers dig-line spacing and finish-to-start rules, and ``node_limit`` and ``max_memory_bytes`` are added.
- **Masks and targets**: a unit outside every ``ParentPeriodTarget`` mask is optional over all buckets. ``target_ore_tonnes`` maps destination names to tonnes, and ``target_metal`` counts contained metal sent to processing destinations; both are equality rows. Overlapping masks and two targets for one parent period raise ``InvalidInput``.
- **Calendar**: a resource that ``resource_availability`` does not list is always available. ``EquipmentRateLimit`` also accepts ``attribute:<name>``. A strict parent period that needs more of a limit than its buckets offer raises ``InfeasibleSchedule`` before the solve, with ``required`` and ``available`` next to ``row`` and ``period``.
- **Reports**: the ``report`` crate takes generic flows (period, source pit or pile, sink destination or pile, tonnes, metal) and named columns, in place of a ``PeriodSummaryRow`` struct; the Python adapters build the flows for each schedule kind. ``summarize_period_schedule`` also reads ``StochasticScheduleResult`` (with a ``destinations=`` argument, since that result does not keep its rules) and adds P10, P50, and P90 cumulative NPV and the period CVaR. ``activity_gantt_table`` is added.
- **Plots**: ``plot_period_tonnage_grade``, ``plot_stockpile_inventory``, ``plot_cumulative_npv``, and ``plot_underground_gantt`` accept a ``PeriodReport`` or a schedule, and the Gantt chart also draws short-term units.
- **Examples**: the example passes a hand-built protocol kind ``table`` object and NumPy arrays; no sibling library is imported.
- **Acceptance oracles**: a NumPy brute force over every bucket assignment of 5-unit, 3-bucket MIP instances with lags (optional and strict), an LP closed form for a unit split by capacity, a two-year DBS split into 24 months with a crusher shutdown checked rule by rule, the pre-solve shortfall amounts, report columns recomputed in NumPy for every schedule kind, and bit-identical MIP results across 1, 2, and 4 threads.
- **Performance**: not measured.


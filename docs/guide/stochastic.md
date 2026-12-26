# Two-stage stochastic scheduling

`schedule_stochastic` chooses one extraction period per block or stope across an ensemble of
equally probable grade realizations, while destination routing, target deviations, and period
CVaR adapt to each realization. `evaluate_fixed_schedule` replays any fixed schedule on the
same ensemble, and `optimize_transition_depth` compares open-pit to underground transition
shells under uncertainty.

## Two-stage formulation

Let binary $x_{i,t}$ equal 1 when unit `i` is mined in period `t`. In realization `s`, period
cash flow equals discounted routing value minus risk-discounted target deviation penalties:

$$CF_{t,s} = \delta_t \sum_i v_{i,s}\, x_{i,t} - \gamma_t \sum_r \left(c^+_r d^+_{r,t,s} + c^-_r d^-_{r,t,s}\right)$$

Here $\delta_t$ is the economic discount factor (`horizon.discount_factors`), $\gamma_t$ is the
geological-risk factor (`horizon.risk_discount_factors` from `geological_risk_rate`), and
$d^+$, $d^-$ are surplus above and shortfall below each `TargetDeviationRow` bound. The solver
maximizes the convex combination of expected cash flow and lower-tail period CVaR:

$$(1 - w) \sum_t \sum_s p_s CF_{t,s} + w \sum_t \mathrm{CVaR}_\alpha(CF_t)$$

with tail fraction `alpha` and weight `w` from `PeriodCvarConfig`. `floor_per_period` enforces
hard rows $\mathrm{CVaR}_\alpha(CF_t) \ge \text{floor}_t$.

### Target deviation rows and fleet smoothing

Each `TargetDeviationRow` tracks one quantity per period and realization:

| Kind | Quantity |
| --- | --- |
| `total_tonnes` | Total rock tonnes mined |
| `ore_tonnes:<dest>` | Tonnes routed to `<dest>` |
| `metal:<attr>` | Tonnes times `<attr>` sent to processing destinations |
| `grade:<dest>:<attr>` | Head grade of `<attr>` at `<dest>` (linearized as `A - g * B`; requires explicit penalty) |
| `attribute:<attr>` | Tonnes times `<attr>` over mined units |
| `attribute:<attr>:<dest>` | Tonnes times `<attr>` sent to `<dest>` |

When you leave a tonnes or metal penalty as `None`, the solver sets an automatic penalty scaled
to `auto_penalty_weight` and records the values in `resolved_penalties`. Always pass explicit
penalties when comparing two schedules across identical economic assumptions.

Set `smooth=True` on a non-grade row (without stockpiles) to penalize period-to-period changes
from period 1 onward. A smooth row on `attribute:truck_hours` with `shortfall_penalty` prevents
fleet demand from dropping after a peak (Spleit, AASMP ch. 36).

### Recourse routing, domains, and lagged precedence

`destination_stage` controls how destinations adapt across realizations:

- `"recourse"` (default): route each mined unit to its highest-value destination in each
  realization (ties break to waste, then list order).
- `"first_stage"`: assign each unit one fixed destination of highest expected value.
- `"both"`: optimize under recourse and report the value of recourse information.

Pass categorical `(N, S)` `domains` with `domain_destinations` to restrict which destinations
each domain may access (`-1` and unlisted codes allow any destination). For underground stopes,
pass integer `arc_lag_periods` so every arc `(i, j)` becomes finish-to-start with
$t_i \ge t_j + 1 + L$.

## Solver pipeline and streaming chunks

1. One streamed pass validates finite non-negative grades, checks `max_memory_bytes`, and
   resolves automatic penalties.
2. Bienstock-Zuckerberg decomposition solves the LP relaxation with explicit deviation and CVaR
   columns in the master LP and pseudoflow closure pricing, yielding `lp_upper_bound`.
3. Rounding evaluates thresholds in `alpha_points` and list schedules ordered by expected
   extraction time and cone value per tonne, scored under the exact two-stage objective.
4. When `N * T <= exact_threshold_unit_periods`, branch and bound solves the extensive form
   (`"exact"` or `"exact_node_limit"`). Above that threshold, streamed single-unit moves and
   seeded cone perturbations refine the plan (`"heuristic"`).
5. A final streamed pass populates the result and `verify()` checks mass balance per period and
   realization, objective summation, and `objective <= lp_upper_bound`.

Pass `chunk_supplier` yielding `RealizationChunk` batches of `chunk_blocks` units to avoid
materializing dense `(N, S)` matrices in Python. Sums execute in fixed unit order, so identical
inputs and `seed` give bit-identical results across chunk sizes and thread counts.

## Stockpiles under uncertainty

Pass `stockpiles=[ms.StockpileSpec(...)]` (with `destination_stage` `"recourse"` or `"both"`
and no CVaR floor) to divert low-grade ore per realization. Global bin edges come from
`bin_edges` or probability-and-tonnage-weighted `edge_method`. After periods are fixed, a
per-realization LP chooses stockpile diversion and reclaim fractions under conservative bin
edges, certifying $0 \le V_{\text{true}} - V_{\text{bin}} \le \Delta V$ in every realization.
`lp_upper_bound` includes the stockpile relaxation, and `summarize_period_schedule` reports
expected, min, max, P10, P50, and P90 stockpile flows.

## Evaluating fixed schedules, subsets, and provenance

`evaluate_fixed_schedule` holds any fixed period vector (for example from a deterministic
mean-grade schedule) and runs the exact second stage over all realizations, returning a
`StochasticScheduleResult` with `method == "fixed"`. Passing both results to
`summarize_period_schedule(..., destinations=destinations)` yields P10, P50, and P90 risk
profiles and lets you measure the value of the stochastic solution (VSS) and wait-and-see EVPI.

Use `scenarios=[...]` to run on a subset of realizations (probabilities renormalize and
`scenario_ids` maps columns back), attach non-blocking `scenario_warnings`, and inspect
`provenance` for every applied solver parameter.

## Open-pit to underground transition depth

`optimize_transition_depth` evaluates candidate nested pit shells (MacNeil and Dimitrakopoulos,
AASMP ch. 37). For each candidate shell `z` with transition period `u_z`, crown pillar mask,
and pre-discounted `transition_capital` $C_z$, the solver:

1. Schedules all blocks inside shell `z` before period `u_z`.
2. Removes stopes intersecting the pit or crown pillar and any stopes that depend on them.
3. Schedules surviving stopes from period `u_z` onward under `stope_precedence_arcs` and
   `stope_arc_lag_periods`.
4. Computes $E[\text{NPV}_{\text{OP}}] + E[\text{NPV}_{\text{UG}}] - C_z$ and the full
   `npv_by_scenario` distribution.

`study.verify()` confirms that pit, crown pillar, stope, and host-rock tonnages partition the
deposit and match scheduled tonnages. See
[Example 07: Transition depth](../examples/07-transition-depth/README.md) and
[Case study 3](../case-studies/03-stochastic-risk-and-transition-study.md).

## Reblocked stochastic units

Pass `ReblockedUnits` from `reblock_smus` and a chunk generator of `(smu_indices, attributes)`
batches to `aggregate_smu_realizations`. Each SMU routes to its best destination per
realization before summing into coarse units, keeping only unit-level aggregates in memory.
SMUs omitted from chunks retain their deterministic grades. Pass the resulting
`UnitRealizations` to `schedule_reblocked_stochastic` and call `units.to_smus(res.period)` to
map unit periods back to SMUs.

## Try it

Schedule a 6 by 3 section across 8 copper realizations with a 20% tail CVaR weight of 0.3:

```python
import minescheduling as ms
import numpy as np

T, S = 3, 8
nx, nz = 6, 3
n = nx * nz
arcs = np.array(
    [(k * nx + i, (k - 1) * nx + j) for k in range(1, nz) for i in range(nx) for j in (i - 1, i, i + 1) if 0 <= j < nx]
)
rng = np.random.default_rng(2026)
trend = 0.3 + 0.15 * np.repeat(np.arange(nz), nx)
cu = trend[:, None] * rng.lognormal(0.0, 0.5, size=(n, S))
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=60.0, processing_cost_per_t=12.0
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
]
targets = [
    ms.TargetDeviationRow("mining", "total_tonnes", upper=[7000.0] * T, surplus_penalty=50.0),
    ms.TargetDeviationRow("milling", "ore_tonnes:mill", upper=[5000.0] * T),
]
res = ms.schedule_stochastic(
    n,
    S,
    arcs,
    ms.Horizon([1.0] * T, discount_rate=0.08),
    destinations,
    targets,
    tonnes=np.full(n, 1000.0),
    realizations={"cu": cu},
    period_cvar=ms.PeriodCvarConfig(0.2, weight=0.3),
    seed=42,
)
print(res)
print(res.period.reshape(nz, nx))
for t in range(T):
    cash = res.period_cash_flow_by_scenario[t]
    print(f"period {t}: expected cash flow {cash.mean():9.0f}, lower-tail CVaR {res.period_cvar[t]:9.0f}")
```

```text
StochasticScheduleResult(18/18 units mined over 3 periods and 8 scenarios, objective=219939, lp_upper_bound=227138, method='exact')
[[0 1 0 0 0 0]
 [2 1 1 1 0 0]
 [2 2 1 1 2 1]]
period 0: expected cash flow     54087, lower-tail CVaR     23916
period 1: expected cash flow    110118, lower-tail CVaR     93420
period 2: expected cash flow     77186, lower-tail CVaR     52550
```

See [Example 05: Stochastic scheduling](../examples/05-stochastic/README.md) for stockpiles,
fleet smoothing, lagged stope precedence, and stochastic phases.

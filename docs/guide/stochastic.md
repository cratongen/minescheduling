# Two-stage stochastic scheduling

`schedule_stochastic` fixes one extraction period per block or stope across a set of equally
probable grade realizations, and lets the destination of each unit change from one realization
to the next.

## What it decides

`schedule_stochastic` picks one extraction period for each unit (an open-pit block or
an underground stope) and holds it across a set of grade realizations. You pass the
realizations as equally indexed arrays of shape `(N, S)`, for example `S` conditional
simulations of copper grade. In each realization, grade control then sends every mined
unit to its best destination, and the target deviations and the cash-flow tail follow
from that routing. The period is the first-stage decision. Routing, deviations, and
the CVaR terms are the second stage.

Use it when a schedule built on the mean grade model misses its ore, metal, or grade
targets in many realizations, and you want the sequence that earns the most in
expectation after you pay for those misses.

## The model

With `x[i,t]` = 1 when unit `i` is mined in period `t`, the cash flow of period `t` in
realization `s` is

$$CF_{t,s} = \delta_t \sum_i v_{i,s}\, x_{i,t} - \gamma_t \sum_r \left(c^+_r d^+_{r,t,s} + c^-_r d^-_{r,t,s}\right)$$

where `v[i,s]` is the unit's value at its destination in realization `s`, `delta_t` the
economic discount factor (`horizon.discount_factors`), `gamma_t` the geological-risk
factor (`horizon.risk_discount_factors`, from `geological_risk_rate`), and `d+` and
`d-` the surplus above and shortfall below the bounds of target row `r`. The schedule
maximizes

$$(1 - w) \sum_t \sum_s p_s CF_{t,s} + w \sum_t \mathrm{CVaR}_\alpha(CF_t)$$

with `w` and `alpha` from `PeriodCvarConfig`. `CVaR_alpha` is the mean of the worst
`alpha` share of the period's outcomes, in the Rockafellar-Uryasev form
`max_eta eta - (1/alpha) sum_s p_s max(0, eta - CF[t,s])`. `floor_per_period` adds hard
rows `CVaR_alpha(CF_t) >= floor_t`. A unit needs the units its precedence arcs name in
the same or an earlier period.

### Lagged precedence

Underground stopes wait for their neighbours' backfill to cure. Pass `arc_lag_periods`, one
whole number of periods per row of `precedence_arcs`, and every arc becomes finish-to-start:
unit `i` may be mined only in period `t_j + 1 + lag` or later, so a lag of 0 already means
the next period. In the relaxation the arc reads `y[i,t] <= y[j,t-1-lag]`, which keeps the
closure form that pricing needs. Each unit's earliest period rises along the lagged chains, and
the time-expanded graph leaves out the periods before it. Rounding, branch and bound, and the
move search all honour the lags, and `provenance["lagged_precedence"]` records that they
applied. A unit whose chain ends past the horizon stays unmined.

### Target rows

A `TargetDeviationRow` measures one quantity per period and realization:

| Kind | Quantity |
|------|----------|
| `total_tonnes` | tonnes mined |
| `ore_tonnes:<dest>` | tonnes sent to `<dest>` |
| `metal:<attr>` | tonnes times `<attr>` sent to processing destinations |
| `grade:<dest>:<attr>` | head grade of `<attr>` at `<dest>` |
| `attribute:<attr>` | tonnes times `<attr>` over the mined units |
| `attribute:<attr>:<dest>` | tonnes times `<attr>` sent to `<dest>` |

The scheduler keeps grade rows linear: the surplus of a grade row is
`max(0, A - g_max B)` with `A` the metal and `B` the tonnes at the destination, so its
penalty is per tonne times grade unit, and you must pass it. When you leave a tonnes
or metal penalty as None, the scheduler sets it to
`auto_penalty_weight * rho / mean(bounds)` with `rho = (0.1 / T) sum_i max(0, E[v_i])`.
`resolved_penalties` reports the values it used. Make a target hard by giving it a
large penalty.

An `attribute` row adds up any quantity you can state per tonne, such as truck hours per
tonne for a block's haul. Pass the attribute among the realizations, with the same values in
every column when it does not vary.

With `smooth=True`, a row takes no bounds and charges the change of its quantity from one
period to the next: from the second period on, the rise costs `surplus_penalty` per unit and
the fall costs `shortfall_penalty`. Pass one of the two; the other is 0. A smooth row on
truck hours with only `shortfall_penalty` keeps the fleet demand from falling after a peak,
the fleet-smoothing row of Spleit (AASMP ch. 36). `row_quantity` reports the quantity of each
period, and `surplus` and `shortfall` its rise and fall. Grade rows cannot be smooth, and
smooth rows do not run with stockpiles.

### Destinations

`destination_stage` sets how routing adapts:

- `"recourse"` (default): each mined unit goes, in each realization, to the
  destination of highest value. Ties go to waste first, then to list order.
- `"first_stage"`: each unit gets the one destination of highest expected value, the
  same in every realization.
- `"both"`: schedules with recourse and reports the value of recourse information,
  `sum_i delta_{t_i} (recourse_value_i - first_stage_value_i)` over the mined units.

Pass categorical `domains` of shape `(N, S)` with `domain_destinations`, a map from
domain code to the destination names it may go to. Codes outside the map, and -1, may
go anywhere.

## How it is solved

1. One streamed pass validates every realization, checks the memory budget, and
   resolves the automatic penalties. A NaN or negative grade raises `InvalidInput`
   and names the unit and the scenario.
2. Bienstock-Zuckerberg decomposition solves the LP relaxation. The master LP holds
   the unit cells and, explicitly, every deviation and CVaR column of every
   realization. Pricing projects the master duals onto the dual feasible set of those
   columns and solves a maximum closure on the time-expanded precedence graph with
   the pseudoflow solver of the `mineplanning` workspace. Each pricing step gives a
   certified upper bound, reported as `lp_upper_bound`. A CVaR floor that a coarse
   partition cannot meet gets an elastic slack in the master until the partition can.
3. Rounding turns the LP fractions into integer schedules at each threshold of
   `alpha_points`: per-unit thresholds, and the units in one order filled into the LP's
   expected tonnage per period. The orders are the LP expected extraction time and the
   cones that pay most, in expected value, per tonne. The exact two-stage objective
   scores each schedule, and the best wins.
4. When `N * T <= exact_threshold_unit_periods`, branch and bound solves the
   extensive form from that schedule (`method == "exact"`, or `"exact_node_limit"`
   when it stops at `node_limit` or at a work budget proportional to `N * T`; a model too
   large for that budget skips it). Otherwise, and after a node-limit stop, streamed
   single-unit moves improve the schedule and `perturbations` others, built from seeded cone
   orders, and the best wins (`method == "heuristic"`). Each runs at most 20 passes over the
   realizations.
5. A last streamed pass builds the report. `verify()` checks that routed tonnes close
   on mined tonnes in every period and realization, that the period terms add up to
   `objective`, and that `objective <= lp_upper_bound`.

The scheduler reads the realizations in chunks of `chunk_blocks` consecutive units on
every pass and keeps only per-cell and per-period aggregates between passes. A
`chunk_supplier` lets you hand over one chunk at a time, read from disk or simulated
on the fly. Sums run in unit order, so the same inputs and seed give bit-identical
results for any chunk size and any thread count. Branch and bound stops on node
counts, never on a clock.

## Inputs

`tonnes` has shape `(N,)` or `(N, S)`. `realizations` maps each attribute that a
destination or a target row reads to an `(N, S)` array. With `block_model`, an object
with `__minetypes__()` (protocol version 1, kind `block_model` or `grid`), tonnes come
from the density column times the cell volume, and a realization can be a list of
`S` column names. Columns named `<attr>_0` to `<attr>_<S-1>` are found without help.
`scenario_probabilities` must be positive and sum to 1 within 1e-9; None gives
`1 / S` each.

## Outputs

`StochasticScheduleResult` is protocol kind `table` with one row per period and
realization: probability, cash flow, mined tonnes, tonnes and metal per destination,
and the quantity, surplus, and shortfall of every target row. It exports to Arrow,
polars, pandas, and pyarrow. `destination_by_scenario` has shape `(N, S)`;
`period_cash_flow_by_scenario`, `mined_tonnes`, `surplus(name)`, and `shortfall(name)`
have shape `(T, S)`; `period_cvar` and `period_var` have shape `(T,)`. `warnings` flags
a tail of fewer than 5 scenarios (`alpha * S < 5`) and a decomposition stopped at
`bz_max_iters`. The result supports `to_json`/`from_json` and pickling.

## Stockpiles

Pass `stockpiles=[ms.StockpileSpec(...)]` to hold low-grade ore for later periods in each
realization. The bin edges are global: `bin_edges` when you give them, or else edges that
`edge_method` picks from every eligible grade of every realization, weighted by probability
times tonnes. In realization `s`, a mined unit joins the bin that holds its binning grade, in
the first listed stockpile whose `[min_grade, max_grade]` window holds it and whose reclaim
destinations its domain allows. A unit can therefore sit in different bins in different
realizations.

The LP relaxation carries the stockpiles (see below), so its fractions and its bound account
for them. Once the periods are fixed, for each realization, an LP chooses `stockpile_fraction[k, j, t, s]`, the share of the members of bin `j` mined in
period `t` that go to stockpile `k` instead of their destination, and the tonnes reclaimed
from each bin to each reclaim destination. It maximizes that realization's cash flow net of the
target penalties, under the closing inventory `c[t] = c[t-1] + inflow[t] - reclaim[t] >= 0`
and `max_capacity_tonnes`. Diverted tonnes pay the mining cost of the first reclaim
destination, closing inventory pays `holding_cost_per_t`, and reclaimed tonnes pay
`reclaim_cost_per_t` plus the processing cost.

Reclaimed material enters the value and the target rows at a conservative edge of its bin, the
lowest or highest grade of the bin's mined members in that realization. Perfect mixing keeps
the true reclaimed grade between those two, so for every realization

$$0 \le V_{\text{true}} - V_{\text{bin}} \le \Delta V$$

with `v_bin`, `v_true_of_binned_plan`, and `delta_v_bound` of shape `(S,)`, and
`mean_delta_v_bound` their probability-weighted mean. The cash flows, surplus, and shortfall
of the result are priced at the edges. `destination_tonnes` and `destination_metal` count
what reaches each destination, reclaim included at the mixed grade, and `bin_inflow_tonnes`,
`bin_reclaim_tonnes`, `bin_closing_tonnes`, `bin_inflow_metal`, and `bin_closing_metal` give
the flows per bin, period, and realization. `verify()` checks the mass balance with the
stockpiles and the bound above.

The decomposition holds, per bin, period, and realization, the diverted tonnes, the reclaim to
each reclaim destination, and the closing inventory, tied to the tonnes of the bin's members
mined in that period. A diverted tonne gives up the lowest value per tonne among the bin's
members, and reclaim counts at the most favourable grade of the members. Any plan the
per-realization LP can pick fits inside this relaxation at no lower cash flow, so
`lp_upper_bound` bounds the objective with the stockpiles and `verify()` checks it. Stockpiles
need `destination_stage` `"recourse"` or `"both"`, and no CVaR floor. With a CVaR weight, each
realization's LP still maximizes its own cash flow; the CVaR is then measured on the result.

`evaluate_fixed_schedule(..., stockpiles=[...])` runs the same per-realization stockpile LP on
the periods you give, so replaying a stockpile result with its stockpiles returns its cash flows
and bin flows. `summarize_period_schedule` reports the expected inflow, reclaim, and closing
tonnes of each stockpile, and their minimum, mean, maximum, P10, P50, and P90 over the
realizations.

## Scenario subsets, warnings, and provenance

`scenarios=[4, 1]` runs on those realizations of the input, in that order.
`scenario_probabilities` keeps one entry per input realization and must sum to 1; the run
renormalizes the chosen ones. `scenario_ids` on the result maps each result column back to
its input index.

`scenario_warnings` takes `(scenario, code, message)` tuples, for example the validation
warnings a geostatistical store attached to its realizations. They never stop a run. The
result's `scenario_warnings` keeps those of the realizations it used, with their input
indices, so a run on a subset carries only that subset's warnings. `warnings` stays the list of
`(period or -1, code, message)` notes from the run itself.

`provenance` is a dict of every parameter as applied: the input and used scenarios, the
renormalized probabilities, the horizon, destinations, target rows, stockpiles, CVaR settings,
the domain map, and every search setting (`chunk_blocks`, `bz_rel_tol`, `bz_max_iters`,
`alpha_points`, `exact_threshold_unit_periods`, `node_limit`, `perturbations`,
`max_memory_bytes`, `seed`). It survives `to_json`/`from_json` and pickling.

## Evaluating a fixed schedule

`evaluate_fixed_schedule` takes a period per unit and the realization inputs of
`schedule_stochastic`, keeps the periods, and runs the same second stage: routing per
realization, target deviations, and the period CVaR. You get a `StochasticScheduleResult`
with `method == "fixed"` and NaN LP bounds. Replaying the schedule of a stochastic result on
its own inputs returns its cash flows bit for bit. Replaying the schedule of
`schedule_openpit_dbs` or of a mean-grade model scores a conventional schedule on the same
realizations, and `summarize_period_schedule` then reports the minimum, mean, maximum, P10,
P50, and P90 of ore tonnes, ore metal, and cumulative NPV in each period: the risk profile.
The function does not check precedence. Give target rows explicit penalties when you compare
schedules, since automatic penalties depend on the realizations a schedule is built on.

The [07-risk-profiles example](../examples/07-risk-profiles/README.md) compares a stochastic
and a mean-model schedule this way, and computes the value of the stochastic solution and the
wait-and-see value with its cross-evaluation matrix (Froyland et al., AASMP ch. 10).

## Transition depth

`optimize_transition_depth` compares candidate open-pit to underground transition depths, one per
nested shell (MacNeil and Dimitrakopoulos, AASMP ch. 37). For shell `z` with transition period
`u_z` and capital `C_z` it:

1. schedules every block of the shell over the periods before `u_z`, all of them mined;
2. drops from the candidate's stope layout each stope with a block in the pit or in the crown
   pillar of `z`, then each stope that needs a dropped stope;
3. schedules the remaining stopes over the whole horizon, none before `u_z`;
4. values the candidate at `E[NPV_OP] + E[NPV_UG] - C_z`, each expectation being the objective
   of its schedule.

A stope is a group of blocks, so its tonnes and grades come from its blocks in each realization.
`block_cost` and `stope_cost` charge a per-unit cost in the mining period whatever the
destination: haulage that grows with depth, or the discounted development, drilling, extraction,
and fill cost of a stope. `TransitionStudyResult.npv_by_scenario` gives the distribution of each
candidate's value over the realizations, `stope_status` says why each stope was dropped, and
`balance` holds the tonnes and metal of the pit, crown pillar, stope, and other block sets, which
`verify` checks add up to every block and match what the schedules mine. The source has no case
study; the tests reproduce the exact toy of the mining-kb check
`scheduling-extensions/py/test_op_ug_transition.py`. Example
[08-transition-depth](../examples/08-transition-depth/README.md) runs the study on a seeded vein
section.

The open pit must end before the underground starts, as in the source (simultaneous OP+UG
overlap is not modelled). `transition_capital` is subtracted directly as a present value
(pre-discounted by the caller, not discounted again by `horizon` at `u_z`). The KB check forbids
adjacent stopes in one period and caps backfill exposure; here you declare a stope sequence with
`stope_precedence_arcs` and lags that implies those rules, as the blueprint prescribes.

## Reblocked units

`schedule_reblocked_stochastic` schedules the units of `reblock_smus` (see
[Open-pit direct block scheduling and phases](openpit-dbs.md)) against realizations of their
SMUs. The period of a unit is the first stage. In the second stage each SMU goes to its own
best destination in each realization, so the tonnes a unit sends to the mill change with the
realization.

`aggregate_smu_realizations` prepares that. You hand it chunks of SMU realizations, each a
tuple `(smu, attributes)` with K SMU indices and one (K, S) array per realized attribute. It
routes each SMU in each realization, adds tonnes, attribute mass, and value to the unit, and
drops the chunk. Only the unit sums stay in memory: U x S x D tonnes, the same per attribute,
and U x S values.

- **Partial coverage.** Realizations can cover part of the SMUs, for example the ore zone. An
  SMU without realizations keeps its deterministic grade, destination, and value in every
  realization. An SMU may appear in one chunk only.
- **Your own values.** Units reblocked with `values` need a third entry in every chunk: the
  value of each SMU at each destination in each realization, shape (K, S, D).
- **Balance.** `UnitRealizations.verify_balance()` compares, in every realization, the tonnes
  and the attribute mass at each destination and the value summed over the units with the
  sums over the SMUs. The aggregation runs the check before it returns.
- **Rows.** The target rows measure SMU sums. `ore_tonnes:mill` counts the tonnes of the SMUs
  routed to the mill in that realization, and a grade row divides their metal by their tonnes.
- **Result.** A `StochasticScheduleResult` with one entry per unit; `units.to_smus(res.period)`
  gives the period of each SMU. `destination_by_scenario` holds the destination that takes
  most of the tonnes of the unit, and `first_stage_value` is NaN, because a unit has no
  single destination.

Reblocked units take recourse routing only. Stockpiles, `domain_destinations`, first-stage
destinations, scenario subsets, and `evaluate_fixed_schedule` do not read them. With
`factor=(1, 1, 1)` and realizations on every SMU the schedule equals the one of
`schedule_stochastic`. Example [10-reblocked-units](../examples/10-reblocked-units/README.md)
streams realizations for half of the SMUs of a small pit.

## Limits

- The LP fractions see the stockpiles, but rounding, branch and bound, and the move search
  score schedules without them, so the periods can miss a better use of the stockpiles.
- Above the exact threshold, the move search can stop below the optimum. On the first
  schedule of example 05 with the exact path forced, branch and bound found 609506 against
  600237 for the move search, 1.5% higher. Check `gap_rel`.

## Performance

Not measured.

## Try it

```python
import minescheduling as ms
import numpy as np

T, S = 3, 8
nx, nz = 6, 3  # a section of 3 benches, top bench first
n = nx * nz
arcs = np.array(
    [(k * nx + i, (k - 1) * nx + j) for k in range(1, nz) for i in range(nx) for j in (i - 1, i, i + 1) if 0 <= j < nx]
)
rng = np.random.default_rng(2026)
trend = 0.3 + 0.15 * np.repeat(np.arange(nz), nx)
cu = trend[:, None] * rng.lognormal(0.0, 0.5, size=(n, S))  # S equally probable realizations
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

The rows are benches, top first. The CVaR column is the mean cash flow of the worst 20% of the
realizations in that period.

The full script, with every invariant asserted, is the [05-stochastic example](../examples/05-stochastic/README.md).

# Two-stage stochastic scheduling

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

### Target rows

A `TargetDeviationRow` measures one quantity per period and realization:

| Kind | Quantity |
|------|----------|
| `total_tonnes` | tonnes mined |
| `ore_tonnes:<dest>` | tonnes sent to `<dest>` |
| `metal:<attr>` | tonnes times `<attr>` sent to processing destinations |
| `grade:<dest>:<attr>` | head grade of `<attr>` at `<dest>` |

The scheduler keeps grade rows linear: the surplus of a grade row is
`max(0, A - g_max B)` with `A` the metal and `B` the tonnes at the destination, so its
penalty is per tonne times grade unit, and you must pass it. When you leave a tonnes
or metal penalty as None, the scheduler sets it to
`auto_penalty_weight * rho / mean(bounds)` with `rho = (0.1 / T) sum_i max(0, E[v_i])`.
`resolved_penalties` reports the values it used. Make a target hard by giving it a
large penalty.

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
3. TopoSort rounding turns the LP fractions into integer schedules, two per threshold
   of `alpha_points`: per-unit thresholds, and the units in order of LP expected
   extraction time filled into the LP's expected tonnage per period. The exact
   two-stage objective scores each one, and the best wins.
4. When `N * T <= exact_threshold_unit_periods`, branch and bound solves the
   extensive form from that schedule (`method == "exact"`, or `"exact_node_limit"`
   when it stops at `node_limit`). Otherwise, and after a node-limit stop, streamed
   single-unit moves and `perturbations` seeded kicks improve it
   (`method == "heuristic"`).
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

## Limits

- Stockpiles and lagged underground precedence are not part of this scheduler. Units
  follow plain precedence arcs.
- Above the exact threshold, the move search can stop well below the optimum. On the
  example instance with the exact path forced, branch and bound found an objective
  about 30% higher than the move search. Check `gap_rel`.

## Performance

Not measured.

## Example

```python
--8<-- "examples/05-stochastic/stochastic.py"
```

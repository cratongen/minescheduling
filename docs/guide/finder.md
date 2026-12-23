# Which page do I need?

Find your scheduling question and follow the link. **Learn** pages explain the ideas from first
principles, **Guide** pages detail the mathematical models and solver rules, **Examples** show
one focused task on runnable data, **Case studies** connect a full mine plan end to end, and
**API** pages list every parameter.

## New to mine production scheduling

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| Why is production scheduling different from ultimate pit optimization? | Learn [1. Scheduling as optimization](../learn/01-scheduling-as-optimization.md) |
| How does Bienstock-Zuckerberg find the LP upper bound, and how do phases come out? | Learn [2. Open-pit DBS and phases](../learn/02-openpit-dbs-and-phases.md) |
| How do Lane cut-offs, stockpiles, and blending interact? | Learn [3. Cut-offs, stockpiles and blending](../learn/03-cutoffs-stockpiles-and-blending.md) |
| How are development, primary-secondary stopes, and cure lags scheduled? | Learn [4. Underground scheduling](../learn/04-underground-scheduling.md) |
| How do I handle geological uncertainty and break yearly plans into months? | Learn [5. Uncertainty and short-term](../learn/05-uncertainty-and-short-term.md) |
| How is the library laid out? | Guide [How minescheduling is organized](organization.md) |
| I want one runnable quick start from scratch. | [Home quick start](../index.md#quick-start) |

</div>

## Open-pit scheduling, phases, and waste dumps

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| I have a block model and slope arcs and want an NPV-maximizing schedule. | Guide [Open-pit DBS and phases](openpit-dbs.md), Example [01. Open-pit DBS and phases](../examples/01-openpit-dbs/README.md) |
| How do I turn a direct block schedule into nested pushback phases with minimum widths? | Guide [Open-pit DBS and phases](openpit-dbs.md), Example [01. Open-pit DBS and phases](../examples/01-openpit-dbs/README.md) |
| How do I benchmark designed pushbacks against nested pit shells? | Example [01. Open-pit DBS and phases](../examples/01-openpit-dbs/README.md), API [Open pit](../api/openpit.md) |
| My bench panels are too big for one period and need a parallel or radial advance direction. | Example [11. Mining direction inside the bench panels](../examples/11-mining-direction/README.md) |
| My block model is at 2 m SMU detail, too fine to schedule directly. | Example [10. Reblocked units over SMU detail](../examples/10-reblocked-units/README.md) |
| Rounding leaves a wide optimality gap on my open-pit LP. | Example [12. TopoSort variants](../examples/12-toposort-variants/README.md), Example [13. Restricted MILPs and tighter LP bounds](../examples/13-restricted-milp/README.md) |
| I need to place stripped waste and growth medium into multi-lift dumps. | Example [09. Waste dump placement](../examples/09-waste-dumps/README.md) |
| I want a complete open-pit life-of-mine study from phases to dumps. | Case study [1. Open-pit life-of-mine plan](../case-studies/01-openpit-life-of-mine-plan.md) |

</div>

## Cut-off policy, stockpiles, and blending

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| What cut-off grade sequence balances mining, milling, and refining bottlenecks? | Guide [Cut-off policy](cutoff-policy.md), Example [03. Cut-off, stockpiles and blending](../examples/03-stockpiles-blending/README.md) |
| How should I split a low-grade stockpile into grade bins? | Guide [Stockpiles and blending](stockpiles-blending.md), API `stockpile_bin_edges` in [Stockpiles](../api/stockpiles.md) |
| I have a mill contaminant cap (arsenic) or head-grade floor (copper, sulphur). | Example [03. Cut-off, stockpiles and blending](../examples/03-stockpiles-blending/README.md), Example [13. Restricted MILPs](../examples/13-restricted-milp/README.md) |
| Rounding fails to find a feasible schedule under a strict head-grade floor. | Example [13. Restricted MILPs and tighter LP bounds](../examples/13-restricted-milp/README.md) |
| How tight is the grade-mixing approximation of a binned stockpile? | Guide [Stockpiles and blending](stockpiles-blending.md) (`v_bin`, `v_true_of_binned_plan`, `delta_v_bound`, `run_mixing_pass`) |

</div>

## Underground scheduling

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| I need to schedule declines, accesses, ore drives, stopes, and backfill together. | Guide [Underground activity scheduling](underground-activity.md), Example [02. Underground activities](../examples/02-underground-activity/README.md) |
| How do I colour touching stopes into primary and secondary sets? | API `colour_primary_secondary_stopes` in [Underground](../api/underground.md) |
| I have mixed overhand and underhand mining blocks with cure lags. | Example [02. Underground activities](../examples/02-underground-activity/README.md) |
| Which levels should open in which year given capital cost and access metres? | Guide [Underground strategic scheduling](underground-strategic.md), Example [04. Underground strategic](../examples/04-underground-strategic/README.md) |
| I want an end-to-end underground study from strategic levels to monthly Gantt charts. | Case study [2. Underground mine-to-mill schedule](../case-studies/02-underground-mine-to-mill-schedule.md) |

</div>

## Uncertainty, risk, and OP-to-UG transition

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| I have multiple grade realizations from `boitata` and want one robust extraction schedule. | Guide [Two-stage stochastic scheduling](stochastic.md), Example [05. Stochastic scheduling](../examples/05-stochastic/README.md) |
| How do I penalize bad downside periods (CVaR) or smooth truck fleet hours? | Example [05. Stochastic scheduling](../examples/05-stochastic/README.md) |
| How much is a stochastic schedule worth compared to a mean-grade schedule (VSS, EVPI)? | Example [07. Risk profiles of a fixed schedule](../examples/07-risk-profiles/README.md) |
| How do I replay an existing fixed schedule against new realizations? | API `evaluate_fixed_schedule` in [Stochastic](../api/stochastic.md) |
| At what depth should an open pit transition to an underground mine? | Example [08. Open-pit to underground transition depth](../examples/08-transition-depth/README.md) |
| I want a full stochastic risk and transition depth study. | Case study [3. Stochastic risk and transition study](../case-studies/03-stochastic-risk-and-transition-study.md) |

</div>

## Short-term, reporting, verification, and data exchange

<div class="bt-compare" markdown>

| Question | Read |
| --- | --- |
| How do I disaggregate a yearly schedule into monthly buckets with maintenance downtime? | Guide [Short-term scheduling](shortterm.md), Example [06. Short-term and reports](../examples/06-shortterm-reports/README.md) |
| How do I produce period summary tables, Gantt tables, and plots? | Guide [Period tables and plots](period-tables-plots.md), API [Reports and plots](../api/period-tables.md) |
| How do I verify precedence, capacities, and mass/metal balances? | Guide [Invariant checks](invariant-checks.md) |
| How do I pass data between `boitata`, `mineplanning`, and `minescheduling`? | [Protocol](../protocol.md) |

</div>

!!! seealso "See also"
    - [Case studies](../case-studies/index.md): full mine planning studies from question to decision.
    - [Glossary](glossary.md): short definitions of the optimization and mining terms used across the site.

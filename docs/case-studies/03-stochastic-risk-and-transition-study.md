# 3. Stochastic risk and transition study

## The planning question

Real mineral deposits carry spatial grade uncertainty across every bench and stope. Using
ensembles of spatially correlated 3D realisations from `ms.datasets.porphyry_cu_au`
(`S = 20`, so `alpha = 0.25` averages `alpha * S = 5` worst-case realisations without
triggering `small_tail_sample`) and `ms.datasets.deep_porphyry_transition` (`S = 12`),
management needs two strategic decisions backed by full P10-P90 risk profiles:

1. **Uncertainty & haulage fleet stability:** on the 3D Cordillera Cu-Au porphyry
   (`22 Mt/yr` mining, `[8.0, 10.5] Mt/yr` mill target band), how much value is gained by
   scheduling jointly across 20 realisations with downside period CVaR (`25%` tail, weight
   `0.30`) and truck-fleet smoothing vs scheduling on the deterministic mean grade?
2. **Open-pit to underground transition depth:** on a deep gold pipe extending `420 m`
   vertically across four candidate pit depths (`90`, `150`, `210`, and `270 m`), where
   should open-pit mining stop, leave a `60 m` crown pillar, invest `$46M` to `$92M` in
   decline capital, and transition to underground sublevel open stoping?

## Part 1: Two-stage stochastic schedule, CVaR, and fleet smoothing

We compare two 6-year 3D schedules under identical deviation penalties (`$45/t` mining
surplus, `$22/t` mill shortfall/surplus outside `[8.0, 10.5] Mt/yr`):

- **Stochastic + CVaR schedule:** `schedule_stochastic` optimizes across all 20 correlated
  3D realisations with `PeriodCvarConfig(0.25, weight=0.30)`.
- **Deterministic mean-model schedule:** optimized on the blockwise mean grade and then
  replayed on all 20 realisations via `evaluate_fixed_schedule` under the exact same
  economic and CVaR objective.

<div class="bt-compare" markdown>

| Plan (replayed on all 20 3D realisations) | Risk-adjusted objective (M$) | Gain over mean-model (VSS) | Period CVaR (M$, Y1..Y6) | Check |
| --- | --- | --- | --- | --- |
| Stochastic + CVaR (`schedule_stochastic`) | 776.8 | `+$13.8M` (`+1.8%`) | `[119.0, 181.5, 101.5, 113.0, 53.7, 17.9]` | `verify() <= 1e-9` |
| Mean-model (`evaluate_fixed_schedule`) | 763.0 | baseline | lower downside protection | `verify() <= 1e-9` |

</div>

![Cumulative NPV P10-P90 bands comparing stochastic and mean-model schedules, plus expected cash flow versus period CVaR](images/cs03_risk_and_vss.png)

Adding a smooth deviation row on depth-dependent `truck_hours`
(`TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=1800.0)`)
eliminates the severe haulage fleet swings of the unsmoothed plan (which dropped from
`51.0k` down to `41.9k` truck hours in Year 4 before spiking to `63.9k` in Year 6),
delivering a steady ~10-truck fleet profile (`48.7 -> 50.2 -> 51.7 -> 52.0 -> 51.8 -> 52.5 k hrs/yr`)
while keeping concentrator feed centered inside `[8.0, 10.5] Mt/yr`:

![Mill feed stability across 20 realizations and yearly truck fleet smoothing](images/cs03_fleet_and_mill.png)

## Part 2: Open-pit to underground transition depth

On `ms.datasets.deep_porphyry_transition` across 12 correlated grade realisations, four
nested pit shells deepen the open pit in `60 m` increments (`90 m`, `150 m`, `210 m`, and
`270 m`). Open-pit haulage and stripping costs escalate with depth (`$3.0 + $3.60/bench`
per tonne), while a deeper pit requires a shorter decline (`$92M` down to `$46M`
pre-discounted transition capital). `optimize_transition_depth` runs a strictly sequential
two-stage stochastic schedule for both the pit (`6.0 Mt/yr` cap) and the surviving
underground stopes (`1.35 Mt/yr` cap) beneath each `60 m` crown pillar:

<div class="bt-compare" markdown>

| Candidate | Pit depth | Transition year `u` | E[OP] (M$) | E[UG] (M$) | Capital (M$) | E[NPV] (M$) | P10 to P90 (M$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shell 0 | 90 m | Y2 | 222.0 | 696.0 | 92.0 | 826.0 | `712.9` to `958.3` |
| **Shell 1 (best)** | **150 m** | **Y3** | **372.1** | **560.5** | **74.0** | **858.6** | **`735.3` to `1,004.0`** |
| Shell 2 | 210 m | Y4 | 508.0 | 405.2 | 58.0 | 855.1 | `715.6` to `1,003.6` |
| Shell 3 | 270 m | Y5 | 649.6 | 242.2 | 46.0 | 845.8 | `703.2` to `991.7` |

</div>

![Winning transition depth cross-section and value breakdown with P10-P90 spread across four shells](images/cs03_transition_depth.png)

Shell 1 (`150 m` pit depth, transition in Year 3) dominates on **both** expected NPV
(`$858.6M`) and downside resilience (`P10 = $735.3M`, `+$19.7M` above runner-up Shell 2).
Stopping too early at `90 m` incurs `$92M` of decline capital before capturing shallow
low-strip ore, while pushing the pit to `210 m` or `270 m` escalates waste haulage and
sterilizes high-grade underground stopes. Every candidate closes tonnage across pit, crown
pillar, stopes, and unmined host rock (`study.verify() <= 1e-9`).

## Decision summary

!!! key "Planning recommendation"
    1. Replace deterministic mean-grade scheduling with two-stage stochastic scheduling
       plus period CVaR and truck-fleet smoothing: it adds `+$13.8M` in risk-adjusted
       value across 20 3D realisations and stabilizes haulage demand at ~`51k truck hrs/yr`.
    2. Set the open-pit to underground transition at **Shell 1 (150 m depth, Year 3)**,
       maximizing both expected NPV (`$858.6M`) and the P10 downside floor (`$735.3M`).

!!! seealso "Related pages"
    - [Two-stage stochastic scheduling guide](../guide/stochastic.md)
    - [Example 05: Stochastic scheduling](../examples/05-stochastic/README.md)
    - [Example 07: Risk profiles of a fixed schedule](../examples/07-risk-profiles/README.md)
    - [Example 08: Open-pit to underground transition depth](../examples/08-transition-depth/README.md)

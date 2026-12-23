# 3. Stochastic risk and transition study

## The planning question

A steep copper-gold deposit starts near surface and continues to depth. Geostatistical
simulation (for example from `boitata`) provides 12 equally probable grade realizations rather
than one smoothed kriged map. Management needs two strategic decisions backed by risk profiles
instead of single-point averages:

1. **Uncertainty & fleet stability:** how much value is gained by scheduling directly across
   all 12 realizations with downside period CVaR protection (`25%` tail, weight `0.3`) and
   haulage fleet smoothing, compared with scheduling on the mean grade?
2. **Open-pit to underground transition depth:** across four nested pit shells bottoming at
   levels `2, 4, 6, 8`, at which depth should the pit stop, leave a 2-level crown pillar,
   invest in decline capital, and hand over to underground stoping?

## Part 1: Two-stage stochastic schedule, CVaR, and fleet smoothing

We build two schedules on the same 5-bench by 10-column section using explicit deviation
penalties (`$50/t` mining surplus, `$20/t` mill shortfall and surplus against `[8, 10] kt/yr`):

- **Stochastic + CVaR schedule:** `schedule_stochastic` sees all 12 realizations jointly with
  `PeriodCvarConfig(0.25, weight=0.3)`.
- **Deterministic mean-model schedule:** built on the blockwise mean grade and then replayed
  across all 12 realizations via `evaluate_fixed_schedule` under the exact same costs and CVaR
  metric.

<div class="bt-compare" markdown>

| Plan (replayed on all 12 realizations) | Risk-adjusted objective ($) | Gain over mean-model (VSS) | Period CVaR (k$, Y1..Y4) | Check |
| --- | --- | --- | --- | --- |
| Stochastic + CVaR (`schedule_stochastic`) | 601,083 | `+$31,575` (`+5.5%`) | `[60.1, 139.9, 157.6, 134.8]` | `verify() <= 1e-9` |
| Mean-model (`evaluate_fixed_schedule`) | 569,508 | baseline | lower in early periods | `verify() <= 1e-9` |

</div>

![Cumulative NPV P10-P90 bands comparing stochastic and mean-model schedules, plus expected cash flow versus period CVaR](images/cs03_risk_and_vss.png)

Adding a smooth deviation row on depth-dependent `truck_hours` (`TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=2000.0)`)
also eliminates fleet utilisation drops across the 4-year ramp-up, stepping cleanly from
`140 -> 206 -> 242 -> 312` truck hours while keeping mill feed tightly centered inside the
`[8, 10] kt` plant band:

![Mill feed stability across 12 realizations and yearly truck fleet smoothing](images/cs03_fleet_and_mill.png)

## Part 2: Open-pit to underground transition depth

On a 18-column by 14-level vertical section through a steep gold vein across 12 realizations,
four nested shells deepen the pit two levels at a time (`L2`, `L4`, `L6`, `L8`). Haulage cost
increases with depth (`2 + 3 * z` per kt), while a deeper pit requires a shorter decline
(`$10.0M` down to `$4.6M` capital). `optimize_transition_depth` runs a two-stage stochastic
schedule for both the pit and the surviving underground stopes beneath each crown pillar:

<div class="bt-compare" markdown>

| Candidate | Pit bottom | Transition year `u` | E[OP] (k$) | E[UG] (k$) | Capital (k$) | E[NPV] (k$) | P10 to P90 (k$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shell 0 | Level 2 | 2 | 2,952 | 13,786 | 10,000 | 6,738 | `4,465` to `10,580` |
| **Shell 1 (best)** | **Level 4** | **3** | **4,751** | **10,929** | **7,600** | **8,079** | **`5,618` to `11,401`** |
| Shell 2 | Level 6 | 4 | 5,583 | 7,675 | 5,800 | 7,458 | `4,924` to `11,330` |
| Shell 3 | Level 8 | 5 | 5,647 | 4,484 | 4,600 | 5,530 | `3,347` to `9,148` |

</div>

![Winning transition depth cross-section and value breakdown with P10-P90 spread across four shells](images/cs03_transition_depth.png)

Shell 1 (pit bottom at level 4, transition in year 3) dominates on **both** expected NPV
(`$8,079k`) and downside resilience (`P10 = $5,618k`, `$694k` higher than the runner-up Shell 2).
Shell 0 pays excessive decline capital (`$10.0M`), while pushing the pit to Level 6 or Level 8
escalates deep waste haulage and sterilizes high-grade underground stopes. Every candidate
closes block tonnage across pit, crown pillar, stopes, and unmined host rock (`study.verify() <= 1e-9`).

## Decision summary

!!! key "Planning recommendation"
    1. Replace deterministic mean-grade scheduling with two-stage stochastic scheduling plus
       period CVaR: it adds `+$31.6k` (`+5.5%`) in expected risk-adjusted value and protects
       early-period mill feed across realizations.
    2. Set the open-pit to underground transition at **Shell 1 (level 4, transition year 3)**,
       which maximizes both expected NPV (`$8.08M`) and the P10 downside floor (`$5.62M`).

!!! seealso "Related pages"
    - [Two-stage stochastic scheduling guide](../guide/stochastic.md)
    - [Example 05: Stochastic scheduling](../examples/05-stochastic/README.md)
    - [Example 07: Risk profiles of a fixed schedule](../examples/07-risk-profiles/README.md)
    - [Example 08: Open-pit to underground transition depth](../examples/08-transition-depth/README.md)

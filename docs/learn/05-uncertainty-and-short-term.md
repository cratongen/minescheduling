# 5. Uncertainty and short-term

!!! learn "What you will learn"
    - How two-stage stochastic scheduling hedges geological uncertainty with one shared extraction plan and per-realization routing.
    - How to interpret period CVaR, the Value of the Stochastic Solution (VSS), and EVPI.
    - How `schedule_shortterm` disaggregates yearly schedules into monthly equipment buckets while guaranteeing exact reconciliation.

## Why scheduling on the mean grade misleads

A single kriged block model smooths local grade highs and lows. A schedule built on that mean
model sees deterministic ore tonnes and often commits the pit to bench sequences that starve
or swamp the mill once real grade variability appears.

**Two-stage stochastic scheduling** (`schedule_stochastic`) ingests $S$ equally probable
geological realizations (for example from `boitata` SGS or `transiograms`) and separates
decisions into two stages:

- **Stage 1 (here and now):** pick one extraction period per block (or stope) shared across
  all $S$ realizations, respecting precedence and optional `arc_lag_periods`.
- **Stage 2 (recourse):** in each realization $s$, route mined blocks to destinations (or
  stockpiles) and measure shortfalls or surpluses against `TargetDeviationRow` targets.

Adding `PeriodCvarConfig(alpha, weight)` forms a convex combination of expected value and the
mean cash flow of the worst $\alpha$ fraction of realizations in each period (with risk weight
$w \in [0, 1)$), pulling downside risk out of early cash flows.

<figure class="bt-figure">
--8<-- "svg/l05-two-stage-shortterm.svg"
<figcaption><b>Figure 1.</b> Left: one first-stage extraction sequence faces S realizations with recourse routing and period CVaR protection. Right: short-term scheduling disaggregates annual parent periods into fine operational buckets under equipment availability calendars.</figcaption>
</figure>

??? math "Two-stage objective, VSS, and EVPI"
    Let $p_s$ be the probability of realization $s$, $V_s(x, r_s)$ the discounted net cash flow
    less target deviation penalties in realization $s$, and $\text{CVaR}_{\alpha,t}$ the
    lower-tail conditional value-at-risk of period $t$ cash flow. For risk weight $w \in [0, 1)$,
    the scheduler maximizes the coherent mean-CVaR convex combination

    $$(1 - w)\sum_{s=1}^S p_s\, V_s(x, r_s) + w \sum_{t=0}^{T-1} \text{CVaR}_{\alpha,t}.$$

    Replaying a fixed extraction plan via `evaluate_fixed_schedule` yields two exact benchmarks:

    - **Value of the Stochastic Solution:** $\text{VSS} = E[\text{stochastic}] - E[\text{mean-model replayed}] \ge 0$.
    - **Expected Value of Perfect Information:** $\text{EVPI} = \text{Wait-and-See} - E[\text{stochastic}] \ge 0$.

## From yearly strategy to monthly buckets

A strategic yearly schedule cannot schedule a 4-day crusher shutdown or track shovel hours per
month. `schedule_shortterm` takes the units mined in each parent period, an
`AvailabilityCalendar` carrying bucket durations and resource availability factors (such as
`0.2` in a maintenance month), `EquipmentRateLimit` rates, and `ParentPeriodTarget` rules. It
reconciles every parent year's tonnes and metal exactly across its child months.

![Two-stage stochastic P10-P90 cumulative NPV and 24-month short-term disaggregation](images/l05_stochastic_and_shortterm.png)

On the left, hedging across 16 spatially correlated 3D Cordillera realisations raises expected objective by `+$10.2M` (`VSS`) and lifts both the P10 floor and P90 ceiling across the 6-year horizon. On the right, the first 2 years of Cordillera pit extraction (`18 Mt/yr`) split into 24 monthly operational buckets (`obj = $427.5M`) where Month 4 drops cleanly to match a `25%` crusher reline availability window while still reconciling every annual tonne and copper metal total.

```python
import minescheduling as ms

# Every schedule result verifies its own invariants on demand:
#   assert openpit_res.verify_balance() <= 1e-9
#   assert stochastic_res.verify() <= 1e-9
#   assert shortterm_res.verify() <= 1e-9
print("minescheduling version:", ms.__version__)
```

!!! key "Key idea"
    Long-term stochastic scheduling protects a plan against geological variability across years;
    short-term scheduling reconciles that plan against equipment availability across months; and
    `verify()` / `verify_balance()` guarantees every number closes at every handoff.

!!! pitfall "Pitfall"
    When comparing a stochastic schedule against a mean-model schedule to compute VSS, always
    supply explicit penalties on `TargetDeviationRow`. Automatic penalties scale with the
    input realizations, which would otherwise score the two models on different penalty scales.

!!! check "Check before you move on"
    1. Why is first-stage extraction identical across all realizations while destination routing adapts per realization?
    2. What does a large EVPI tell a resource team about infill drilling?
    3. How do `ParentPeriodTarget` and `AvailabilityCalendar` interact when a maintenance outage cuts capacity?

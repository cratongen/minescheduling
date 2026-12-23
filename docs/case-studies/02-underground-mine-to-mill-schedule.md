# 2. Underground mine-to-mill schedule

## The planning question

An underground gold mine spans three stacked levels (`-300 m`, `-250 m`, and `-200 m`) with
four stopes per level along strike. Opening each level requires upfront capital and access
development metres; touching stopes must alternate primary and secondary with cemented backfill
curing before adjacent extraction; and the processing plant has a scheduled Q2 crusher reline
at `35%` availability. Mine planners need three connected schedules:

1. **Strategic (6 years):** which levels justify their opening capital, and when should each
   stope be mined and filled alongside a low-grade stockpile?
2. **Tactical activity Gantt (20 months):** given decline, access, and ore drive rates plus a
   45-day paste-fill cure lag, what is the exact critical path, and what happens if one vertical
   panel switches from overhand to underhand retreat?
3. **Short-term mill feed (quarterly buckets):** how does hoisted ore disaggregate into
   quarterly plant feed while absorbing the crusher reline and reconciling every parent year?

## Step 1: Strategic level opening and stope timing

`schedule_underground_strategic` jointly decides level openings (`LevelOpeningSpec`), stope
mining and backfill periods, primary-secondary alternation, 120-day cure lags, and routing
between the mill (`150 kt/yr` cap) and a 2-bin low-grade stockpile. Branch and bound proves the
exact optimum:

<div class="bt-compare" markdown>

| Metric | Value | Notes |
| --- | --- | --- |
| Stopes scheduled | 6 / 12 | All 4 stopes on `-300 m`, 2 high-grade stopes on `-250 m` |
| Level opening periods | `[0, 3, -1]` | Level `-300 m` opens Y1, `-250 m` opens Y4, `-200 m` never opens |
| Schedule NPV | `$30,073,006` | `method == "exact"` |
| LP upper bound | `$30,236,889` | Optimality gap `0.54%` |
| Invariant check | `verify()` passed | Level order, cure lags, capacities, and routing balances close |

</div>

![Strategic stope mining and backfill schedule with yearly ore routing and cumulative NPV](images/cs02_strategic_levels.png)

The low-grade upper level (`-200 m`, `$3.8M` capital) never covers its development cost, so the
optimizer leaves it unmined rather than destroying NPV.

## Step 2: Detailed monthly development-to-backfill Gantt

Zooming into the two active levels over 20 monthly periods, `schedule_underground_activities`
explicitly schedules 4 decline segments, 2 level accesses, 4 ore drives, 6 stopes, and 6
backfill activities (`22` activities total) under a 45-day cure lag (`2` whole monthly periods),
`350 m/mo` development cap, `60 kt/mo` hoisting cap, and at most `2` active stopes per level.

We compare pure **overhand** progression against a **mixed** progression where the eastern
vertical stope pair `(2, 5)` retreats underhand:

<div class="bt-compare" markdown>

| Progression | Activities completed | Schedule NPV ($) | LP upper bound ($) | Method |
| --- | --- | --- | --- | --- |
| Overhand (all vertical pairs upward) | 22 / 22 | 7,463,278 | 7,488,459 | `exact`, `verify() <= 1e-9` |
| Mixed (eastern panel underhand) | 21 / 22 | 5,785,897 | 5,816,083 | `exact`, `verify() <= 1e-9` |

</div>

![Monthly underground activity Gantt charts comparing overhand and mixed overhand-underhand sequencing](images/cs02_activity_gantt.png)

In the overhand plan, primary stopes `[0, 2, 3, 5]` lead the critical path (`total_float == 0`
from decline segment 0 straight through lower access, drives, and secondary fill). Flipping
stopes 2 and 5 to underhand forces stope 2 to wait until stope 5 above it is mined, filled, and
cured for two months; that cascade pushes stope 4 past month 20 and costs `$1.68M` in NPV.

## Step 3: Quarterly short-term disaggregation with crusher reline

Finally, `schedule_shortterm` takes the 6 strategically mined stopes as a protocol kind `table`
and splits each active parent year into quarterly buckets (`12` buckets total) using
`AvailabilityCalendar` (`crusher = 0.35` in Q2) and strict `ParentPeriodTarget` reconciliation:

![Short-term quarterly mill feed across crusher reline and cumulative discounted cash flow](images/cs02_shortterm_feed.png)

Every parent year's tonnes and gold ounces reconcile to machine precision (`verify() == 0.0e+00`)
while respecting the reduced Q2 crusher throughput and hoisting rate.

## Decision summary

!!! key "Planning recommendation"
    1. Defer or drop level `-200 m` until gold prices or resource conversion justify its `$3.8M`
       capital outlay; focus capital on `-300 m` (Y1) and `-250 m` (Y4).
    2. Keep overhand retreat across all three vertical panels unless ground conditions require
       underhand mining on the eastern panel, which carries a quantified `$1.68M` NPV penalty.
    3. Use `schedule_shortterm` with `AvailabilityCalendar` to absorb planned plant maintenance
       windows without breaking annual metal reconciliation.

!!! seealso "Related pages"
    - [Underground strategic scheduling guide](../guide/underground-strategic.md)
    - [Underground activity scheduling guide](../guide/underground-activity.md)
    - [Short-term scheduling guide](../guide/shortterm.md)
    - [Example 02: Underground activities](../examples/02-underground-activity/README.md)
    - [Example 04: Underground strategic](../examples/04-underground-strategic/README.md)

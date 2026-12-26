# 2. Underground mine-to-mill schedule

## The planning question

The Archean Orogenic Au Vein (`ms.datasets.orogenic_au_vein_schedule`, matching the dipping
shear geometry and `$90/g` Au economics of `mineplanning`) spans five `20 m` sublevels (`-280`
to `-200 m RL`) with 8 stopes per level (40 stopes total, 24 to 42 kt each). Opening each level
requires `$2.2M` to `$3.6M` in capital plus `420` to `560 m` of access development. Adjacent
stopes alternate primary and secondary with a `45-day` cemented paste-fill cure lag, and the
mill faces a planned Y1-Q2 crusher and SAG reline at `45%` availability. You need three linked
schedules:

1. **Strategic (7 years).** Which levels justify their opening capital, and when should stopes
   mine and paste-fill alongside a low-grade stockpile?
2. **Tactical activity Gantt (24 months).** Across three active sublevels (`-240`, `-220`,
   `-200 m RL`), what is the development-to-backfill schedule under pure overhand retreat vs
   mixed overhand and underhand sequencing?
3. **Short-term mill feed (quarterly buckets).** How does hoisted ore disaggregate into
   quarterly plant feed across the Q2 crusher reline while reconciling every parent year?

## Step 1: Strategic level opening and stope timing

`schedule_underground_strategic` jointly optimizes level openings (`LevelOpeningSpec`), stope
mining and paste backfill periods, primary-secondary alternation, 45-day cure lags, and routing
between the mill (`450 kt/yr` cap) and a 2-bin low-grade stockpile:

<div class="bt-compare" markdown>

| Metric | Value | Notes |
| --- | --- | --- |
| Stopes scheduled | 12 / 40 | `477 kt @ 6.54 g/t Au` across the richest plunging shoots |
| Level opening periods | `[0, 3, -1, -1, -1]` | `-280 RL` opens Y1, `-260 RL` opens Y4; upper levels deferred |
| Schedule NPV | `$160.24M` | Proven optimal (`LP = $160.24M`, 0.00% gap) |
| Invariant check | `verify()` passed | Level order, cure lags, capacities, and balances close |

</div>

![Strategic stope mining and backfill schedule with yearly ore routing and cumulative NPV](images/cs02_strategic_levels.png)

With `max_active_levels_per_period=2` and `$2.2M` to `$3.6M` capital per level, the solver
targets the high-grade lower sublevels (`-280` and `-260 m RL`). It reaches `$160.24M` NPV at
`6.54 g/t Au` head grade and avoids spending capital on upper low-grade fringes.

## Step 2: Detailed 24-month development-to-backfill Gantt

Across three active sublevels (`-240`, `-220`, `-200 m RL`) over 24 monthly periods,
`schedule_underground_activities` schedules 12 development headings (4 decline legs, 3 level
accesses, 5 footwall ore drives), 9 stopes (26 to 40 kt each), and 9 paste-backfill activities
under a 45-day cure lag, `340 m/mo` development cap, `65 kt/mo` hoisting cap, and at most `2`
active stopes per level.

Compare pure overhand progression (bottom-up from `-240` to `-200 m RL`) against a mixed
progression where the upper sublevel (`-200 m RL`) retreats underhand once the upper decline
reaches `-200 m RL`:

<div class="bt-compare" markdown>

| Progression | Schedule NPV (M$) | LP upper bound (M$) | Gap | Check |
| --- | --- | --- | --- | --- |
| Overhand (all 6 vertical pairs upward) | 65.03 | 65.11 | 0.12% | `verify() <= 1e-9` |
| Mixed (upper level underhand retreat) | 79.55 | 79.60 | 0.06% | `verify() <= 1e-9` |

</div>

![Monthly underground activity Gantt charts comparing overhand and mixed overhand-underhand sequencing](images/cs02_activity_gantt.png)

Switching the upper sublevel to underhand retreat removes months of waiting for the decline to
reach `-240 m RL` before first ore. Early cash flow lifts discounted NPV by `+$14.52M`
(`+22.3%`, from `$65.03M` to `$79.55M`).

## Step 3: Quarterly short-term disaggregation with crusher reline

Pass the strategically mined stopes as a protocol `table` to `schedule_shortterm` and split
each active parent year into quarterly buckets using `AvailabilityCalendar` (`crusher = 0.45`
in Y1-Q2) and strict `ParentPeriodTarget` reconciliation:

![Short-term quarterly mill feed across crusher reline and cumulative discounted cash flow](images/cs02_shortterm_feed.png)

Every parent year's tonnes and gold ounces reconcile to machine precision
(`verify() == 0.0e+00`, `$225.66M` short-term discounted objective) while shifting feed around
the Y1-Q2 crusher reline.

## Decision summary

!!! key "Planning recommendation"
    1. Stage underground capital sequentially: open `-280 m RL` in Year 1 and `-260 m RL` in
       Year 4 (`$160.24M` NPV at `6.54 g/t Au`) before spending capital on upper fringe levels.
    2. Where geotechnical ground support allows engineered paste-fill sills, adopt mixed
       overhand and underhand sequencing on the upper sublevel to capture `+$14.52M` in early
       production NPV.
    3. Disaggregate annual stopes into quarterly buckets with `AvailabilityCalendar` so crusher
       relines meet annual metal budgets.

!!! seealso "Related pages"
    - [Underground scheduling guide](../guide/underground.md)
    - [Short-term scheduling and reports guide](../guide/shortterm-reports.md)
    - [Example 02: Underground activities](../examples/02-underground-activity/README.md)
    - [Example 04: Underground strategic](../examples/04-underground-strategic/README.md)

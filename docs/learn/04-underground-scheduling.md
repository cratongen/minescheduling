# 4. Underground scheduling

!!! learn "What you will learn"
    - How development networks, primary-secondary stope colouring, and backfill cure lags form a finish-to-start DAG.
    - When to use detailed activity scheduling (`schedule_underground_activities`) versus strategic level opening (`schedule_underground_strategic`).
    - How `optimize_transition_depth` evaluates switching from an open pit to an underground mine beneath a crown pillar.

## Development, stopes, and cure lags

Unlike open-pit cones where a deeper block can sometimes be mined in the same yearly period as
the bench above it, underground mining enforces strict **finish-to-start** dependencies and
geotechnical waiting periods:

1. **Decline, level access, and ore drives** must finish before a stope on that heading opens.
2. **Touching stopes along strike** cannot be open simultaneously. A 2-colouring of the
   shared-face graph (`colour_primary_secondary_stopes`) splits stopes into **primary** and
   **secondary** sets.
3. **Backfill and cure lag:** once a primary stope is extracted and backfilled, paste or
   cemented rockfill must cure for `stope_cure_lag_days` (rounded up to whole scheduling
   periods) before adjacent secondary stopes or overlying stopes can start.
4. **Overhand vs underhand progression:** vertically stacked stopes can retreat upward
   (overhand, waiting for the stope below to fill and cure) or downward (underhand, waiting for
   the sill pillar above to fill and cure), even mixed across panels in the same mine.

<figure class="bt-figure">
--8<-- "svg/l04-underground-sequence.svg"
<figcaption><b>Figure 1.</b> The underground finish-to-start chain: decline and drives open a level, primary stopes are mined and backfilled, and secondary or vertically adjacent stopes wait for curing before extraction begins.</figcaption>
</figure>

??? math "Finish-to-start lags and level opening"
    For every lagged precedence arc $(s, p)$ with cure lag $L_{sp}$ periods, any scheduled
    successor activity $s$ must obey

    $$\text{start}_s \;\ge\; \text{finish}_p + 1 + L_{sp}, \qquad
    L_{sp} = \left\lceil \frac{\text{cure\_lag\_days}_p}{\text{period\_days}} \right\rceil.$$

    In strategic multi-year scheduling (`schedule_underground_strategic`), each level $\ell$
    carries an opening binary variable $o_{\ell t}$ spending level capital and access metres.
    No stope on level $\ell$ may be mined before $\ell$ opens, and at most
    `max_active_levels_per_period` levels operate concurrently. When cure lags are passed in
    days (`stope_cure_lag_days`), `schedule_underground_strategic` evaluates elapsed curing
    time against cumulative `Horizon.period_years` rather than collapsing globally to the
    shortest period on non-uniform horizons. Every mined stope must also be backfilled in a
    strictly later period inside the horizon ($0 \le p_m < f_m < T$), so period $T - 1$ only
    backfills earlier stopes; append a final backfill period when production in the last
    operating year is required.

## Activity Gantt vs strategic level selection

`schedule_underground_activities` tracks fractional progress across monthly periods with
equipment rates (`RateEntry`), hoisting, development metres, backfill volume, and total float
along the critical path. On the three-level Archean orogenic gold mine
(`ms.datasets.orogenic_au_vein_schedule`, 24 months, 12 headings, 9 stopes of 26 to 40 kt,
45-day paste-fill cure lag = 2 monthly periods), branch and bound proves the exact optimum at
`NPV = $65.03M` (`LP bound = $65.11M`):

```python
import minescheduling as ms
import numpy as np

# Colouring shared stope faces splits 9 stopes on three levels into primaries and secondaries:
faces = [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]]
is_primary = ms.colour_primary_secondary_stopes(9, faces)
print("primary stopes:", np.flatnonzero(is_primary).tolist())
```

![Two-level underground activity Gantt schedule with development, primary-secondary stopes, and backfill](images/l04_underground_and_transition.png)

When planning over multi-year horizons where entire levels may be uneconomic to develop, use
`schedule_underground_strategic` with `LevelOpeningSpec`: it jointly decides which levels
open, when each stope is mined and filled, and how hoisted ore routes between the mill and a
low-grade stockpile ([Example 04](../examples/04-underground-strategic/README.md)).

## Open-pit to underground transition depth

For steep orebodies that start near surface, deeper pushbacks face rising strip ratios and
longer haulage ramps, while starting underground earlier pays higher decline capital and
forfeits cheap surface ore. `optimize_transition_depth` evaluates each candidate pit shell by:

1. Scheduling the pit shell up to its transition period `u`.
2. Removing all stopes absorbed by the pit or locked in the **crown pillar** beneath it.
3. Scheduling the surviving underground stopes from period `u` onward across the same grade
   realizations (strictly sequential open-pit then underground, without simultaneous OP+UG
   overlap), deducting `transition_capital` directly as a pre-discounted present value, and
   reporting `E[NPV]`, `P10`, and `P90`.

!!! key "Key idea"
    Use `schedule_underground_strategic` to decide which levels and stopes justify capital over
    years, and `schedule_underground_activities` to prove exact development-to-backfill
    feasibility and critical-path float over months.

!!! pitfall "Pitfall"
    Underestimating cure lag periods when moving from days to months can silently overstate
    early production. Always verify `start[s] >= finish[p] + 1 + lag` through `res.verify()`.

!!! check "Check before you move on"
    1. Why does a 45-day cure lag translate to 2 whole periods on a monthly horizon?
    2. What does `total_float == 0` indicate on an activity schedule?
    3. Why do pit, crown pillar, stope, and host-rock tonnes have to partition the deposit in `optimize_transition_depth`?

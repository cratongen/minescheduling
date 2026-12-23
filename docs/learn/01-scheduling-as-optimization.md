# 1. Scheduling as optimization

!!! learn "What you will learn"
    - Why an ultimate pit limit alone does not tell you **when** to mine each block.
    - How a precedence DAG and time discounting turn a block model into a binary linear program.
    - How to read `lp_upper_bound` and `gap_rel` next to the schedule's NPV.

## From ultimate pit to production schedule

An ultimate pit optimizer answers one static question: which blocks should ever be mined to
maximize undiscounted profit subject to wall-slope constraints? That problem has no capacities
and no clock, so a single maximum-weight closure solves it exactly in polynomial time.

Real mines have a mining fleet, a processing plant, and a discount rate. You cannot mine the
whole deposit in year 1, and a dollar earned in year 1 is worth more than a dollar earned in
year 5. Production scheduling assigns every mining unit `i` to a discrete period `t in {0, ..., T-1}`
(or leaves it unmined at `-1`) so that:

1. **Slope or operational precedence holds:** every predecessor `j` of block `i` is mined no
   later than `i`.
2. **Every period capacity holds:** mined tonnes, mill feed, hoisting, or development metres
   stay within the limits of each period `t`.
3. **Discounted cash flow (NPV) is maximized.**

<figure class="bt-figure">
--8<-- "svg/l01-dag-discounting.svg"
<figcaption><b>Figure 1.</b> Left: a cone precedence DAG where block B5 requires B0, B1, and B2 above it. Centre: end-of-period discounting rewards pulling high-margin ore forward and deferring stripping. Right: the continuous LP relaxation provides a certified upper bound on every feasible integer schedule.</figcaption>
</figure>

??? math "The by-period formulation"
    Let $y_{it} \in \{0, 1\}$ equal $1$ if block $i$ is mined **by the end of** period $t$
    (the "by" formulation), with $y_{i,-1} = 0$. The incremental extraction in period $t$ is
    $x_{it} = y_{it} - y_{i,t-1} \ge 0$. For end-of-period discount factor
    $\delta_t = (1 + d)^{-\tau_t}$ and best-destination block value $v_i$:

    $$\max \sum_{i=1}^N \sum_{t=0}^{T-1} c_{it}\, y_{it}, \qquad
    c_{it} = (\delta_t - \delta_{t+1})\, v_i \;\;(t < T-1), \quad c_{i,T-1} = \delta_{T-1}\, v_i$$

    subject to:

    - Precedence on every arc $(i, j) \in A$: $y_{it} \le y_{jt}$ for all $t$.
    - Monotonicity: $y_{i,t-1} \le y_{it}$ for all $i, t$.
    - Period capacity rows $r$: $L_{rt} \le \sum_i q_{ri}(y_{it} - y_{i,t-1}) \le U_{rt}$.

    Relaxing $y_{it} \in \{0, 1\}$ to $y_{it} \in [0, 1]$ yields a linear program whose optimal
    value is `lp_upper_bound`. Because every binary schedule is also feasible for the LP,
    $\text{NPV} \le \text{LP upper bound}$ always holds. Note that `Horizon` uses end-of-period
    discounting $\delta_t = (1 + d)^{-\tau_t}$ exclusively (where $\tau_t = \sum_{u \le t} d_u$
    is cumulative time to the end of period $t$); multi-year tail periods therefore discount at
    period end rather than mid-period.

## Seeing discounting and the LP bound in action

Running the 3D Cordillera Cu-Au porphyry (`ms.datasets.porphyry_cu_au(scale="compact", n_periods=8)`, 1,568 blocks beneath 3D terrain, `18 Mt/yr` mining and `8.5 Mt/yr` mill) under three annual discount rates (`0%`, `8%`, `15%`) shows both effects at once: higher discount rates lower NPV, widen the spread between early ore and deferred waste, and leave a tight, measurable integrality gap against the LP upper bound.

```python
import minescheduling as ms

p = ms.datasets.porphyry_cu_au(seed=2026, scale="compact", n_periods=8)
for d in (0.0, 0.08, 0.15):
    res = ms.schedule_openpit_dbs(
        p["arcs"], ms.Horizon([1.0] * 8, discount_rate=d), p["destinations"], p["capacities"],
        block_model=p["model"], exact_threshold_block_periods=0, seed=2026,
    )
    assert res.verify_balance() <= 1e-9
    print(f"d={int(100*d):2d}%: NPV=${res.npv/1e6:6.1f}M, LP=${res.lp_upper_bound/1e6:6.1f}M, gap={100*res.gap_rel:.2f}%")
```

![Discount factor decay and schedule NPV versus LP upper bound across discount rates](images/l01_discounting_and_gap.png)

At `d = 0%`, discounting does not penalize delaying ore, so schedule NPV (`$1,445.2M`) matches the LP upper bound (`$1,445.2M`). At `d = 8%` and `d = 15%`, fractional LP splits sit just above whole-block extraction (`$1,161.6M` vs `$1,165.6M`, and `$984.8M` vs `$990.5M`), certifying optimality gaps below `0.6%`.

!!! key "Key idea"
    Always read a schedule's NPV next to `lp_upper_bound`. A small `gap_rel` proves no hidden
    sequencing trick can extract much more value under the stated capacities and precedence.

!!! pitfall "Pitfall"
    Arcs in `minescheduling` are oriented `(successor, predecessor)`. Passing `(predecessor, successor)`
    flips the cone upside down and produces an inverted schedule or `InfeasibleSchedule`.

!!! check "Check before you move on"
    1. Why is `NPV <= lp_upper_bound` guaranteed for every feasible schedule?
    2. What does `period[i] == -1` mean?
    3. Why does a `0%` discount rate shrink the integrality gap on a fixed pit?

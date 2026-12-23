# 1. Open-pit life-of-mine plan

## The planning question

An open-pit copper operation has a 6-year planning horizon, a mining fleet capped at `45 kt/yr`,
a concentrator capped at `22 kt/yr`, and a smelter contract that caps mill feed arsenic at
`200 ppm`. Mine planners need four linked answers from one consistent block model:

1. What is the maximum achievable NPV under slope precedence and capacities, and how close
   does a feasible schedule sit to the LP upper bound?
2. How much NPV is lost when the direct block schedule is converted into mineable pushback
   phases with a `20 m` minimum mining and pushback width?
3. How do Lane cut-offs, a 4-bin low-grade stockpile, and the `200 ppm` arsenic cap change
   routing and cash flow?
4. How should the stripped waste and growth medium be placed across a tailings wall and
   multi-lift East and West dumps without causing severe truck-fleet swings?

## Step 1: Direct block schedule and pushback phases

We start with a seeded 18 by 6 block section (`108` blocks), 45-degree cone precedence arcs,
a `10%` annual discount rate, and the 14 TopoSort rounding variants enabled on
`schedule_openpit_dbs`. We then cut the schedule's expected extraction times (`t_bar`) into
nested pushback phases using `generate_schedule_phases(..., exact_width_mip=True)` and schedule
the resulting phase benches with `capacity_probing=True` and `diamond_cuts=True`.

<div class="bt-compare" markdown>

| Stage | Blocks mined | Schedule NPV ($) | LP upper bound ($) | Optimality gap | Method / check |
| --- | --- | --- | --- | --- | --- |
| Direct block schedule (DBS) | 84 / 108 | 735,067 | 761,027 | 3.41% | `heuristic`, balance <= 1e-9 |
| Pushback phases (3 phases, width >= 20 m) | 83 / 108 | - | - | width loss 2.7 kt | exact width MIP optimal |
| Phase-bench schedule (plain LP) | 83 / 108 | 640,295 | 738,270 | 13.27% | `exact`, balance <= 1e-9 |
| Phase-bench schedule (probing + Diamond cuts) | 83 / 108 | 640,295 | 653,388 | 2.00% | `exact`, balance <= 1e-9 |

</div>

![Direct block schedule periods and exact-width pushback phases](images/cs01_pit_and_phases.png)

Three findings stand out immediately:

- **Tight DBS benchmark:** the heuristic block schedule sits within `3.41%` of the global LP
  upper bound (`$735,067` vs `$761,027`), with zero precedence or balance violations.
- **Cost of geometric discipline:** enforcing three nested `20 m` pushbacks drops only `2.7 kt`
  of width-loss rock (one block), while constraining bench sequencing lowers NPV from `$735k`
  to `$640k`. Planners can now price geometric practicality directly against value.
- **Tighter LP certificate:** turning on `capacity_probing` and `diamond_cuts` cuts the
  phase-bench LP gap from `13.27%` down to `2.00%` (`$738k -> $653k`) on the exact same
  proven optimal schedule.

## Step 2: Lane cut-offs, stockpiles, and arsenic blending

Before routing blocks through the stockpile, `optimize_lane_cutoffs` evaluates the deposit's
5-stage grade-tonnage curve under mining (`45 kt/yr`), milling (`22 kt/yr`), and refining
(`18 kt/yr` metal equivalent) limits: exact DP reaches `$1,864,730` versus `$1,864,672` for
Lane's fixed-point policy and `$1,823,184` for static breakeven, starting at a cut-off of
`0.591% Cu` and declining toward breakeven as reserves deplete.

Next, `schedule_openpit_stockpiles_blending` adds a 4-bin low-grade stockpile (`$0.1/t`
holding, `$0.6/t` reclaim) and the `200 ppm` mill arsenic cap across all 6 periods:

<div class="bt-compare" markdown>

| Period | Mined (t) | Mill direct (t) | Mill reclaim (t) | Waste (t) | Stockpile close (t) | Mill As (ppm) | Discounted CF ($) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | 43,200 | 16,128 | 0 | 25,872 | 1,200 | 200.0 | 52,080 |
| P2 | 35,100 | 21,600 | 400 | 13,500 | 800 | 140.7 | 212,878 |
| P3 | 27,000 | 21,600 | 400 | 5,400 | 400 | 142.7 | 174,271 |
| P4 | 40,500 | 21,600 | 400 | 18,900 | 0 | 146.6 | 118,541 |
| P5 | 43,200 | 18,900 | 0 | 24,300 | 0 | 164.8 | 116,606 |
| P6 | 37,800 | 15,823 | 0 | 21,977 | 0 | 200.0 | 37,797 |

</div>

![Blended material routing with arsenic cap and cumulative NPV against LP bounds](images/cs01_stockpile_and_npv.png)

The arsenic cap binds cleanly in P1 and P6 (`200.0 ppm` exactly). In P1, `1,200 t` of marginal
ore enters the low-grade stockpile and is reclaimed at `400 t/yr` across P2 through P4 to keep
the concentrator full at `22,000 t/yr`. The binned value (`$711,728`) sits within `$445` of
the true mixed value (`$712,173`), confirming tight grade-bin discretization.

## Step 3: Multi-lift waste dump placement

Taking the stripped waste stream from Step 2 (swelled at `1.35` from `2.7 t/m3`) plus `4.5`
units of growth medium (GM) stripped in P1 to P3, `schedule_waste_dumps` builds a tailings wall
(required full by P2), a two-lift East dump capped by rehandled GM, and a two-lift West dump
restricted in P1:

<div class="bt-compare" markdown>

| Dump objective | Total haulage work | Total period-to-period change | Peak period work | Check |
| --- | --- | --- | --- | --- |
| `"work"` | 117.64 | 46.12 | 34.49 | `verify() <= 1e-9` |
| `"balance"` | 127.47 | 41.06 | 34.49 | `verify() <= 1e-9` |
| `"weighted"` | 118.57 | 44.27 | 34.49 | `verify() <= 1e-9` |

</div>

![Waste dump haulage work comparison and weighted landform lift build-out](images/cs01_waste_dumps.png)

## Decision summary

!!! key "Planning recommendation"
    1. Adopt the 3-phase pushback geometry (`2.7 kt` width loss) and track the `$712k`
       arsenic-blended stockpile plan as the operational baseline.
    2. Use `"weighted"` waste dump placement: it adds only `0.8%` total haulage work over pure
       `"work"` (`118.57` vs `117.64`) while smoothing period-to-period truck swings and
       completing the TSF wall by P2 and the East GM cap in P6.
    3. Every handoff (`dbs`, `pb_tight`, `sp`, and all three dump runs) passes `verify()` /
       `verify_balance() <= 1e-9`.

!!! seealso "Related pages"
    - [Open-pit DBS and phases guide](../guide/openpit-dbs.md)
    - [Example 01: Open-pit DBS and phases](../examples/01-openpit-dbs/README.md)
    - [Example 03: Cut-off, stockpiles and blending](../examples/03-stockpiles-blending/README.md)
    - [Example 09: Waste dump placement](../examples/09-waste-dumps/README.md)

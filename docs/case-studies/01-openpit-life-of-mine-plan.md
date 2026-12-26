# 1. Open-pit life-of-mine plan

## The planning question

The Cordillera Cu-Au Porphyry (`ms.datasets.porphyry_cu_au`, sharing geology and 2026
economics with `mineplanning`) runs over an 8-year horizon with a `22 Mt/yr` haulage cap, a
`10 Mt/yr` flotation concentrator, and a smelter off-take cap of `180 ppm` arsenic in mill
feed. You need four linked answers from one 3D block model:

1. What maximum NPV is achievable under 3D slope precedence and mining or milling caps, and how
   close does a feasible direct block schedule sit to the global LP upper bound?
2. How much NPV do you trade when cutting the direct block schedule into pushback phases with
   `60 m` minimum mining and cutback width, and how far do `capacity_probing` and
   `diamond_cuts` tighten the phase-bench LP bound?
3. How do Lane cut-offs, a 3-bin low-grade stockpile, and the `180 ppm` enargite arsenic cap
   reshape routing and cash flow?
4. How should stripped waste and topsoil route across a tailings buttress and multi-lift West
   and South valley dumps without large annual haulage swings?

## Step 1: 3D direct block schedule and pushback phases

Load the reblocked 3D Cordillera porphyry (`10 x 10 x 6` scheduling panels of `60 x 60 x 30 m`
beneath valley-and-ridge terrain, 468 rock panels). Apply an `8%` annual discount rate and
2026 Cu economics (`$9,200/t` Cu, `$650/t` TC/RC, `89%` mill recovery, `$15.50/t` milling,
`$2.85/t` mining). Run `schedule_openpit_dbs` with all 14 TopoSort rounding variants, group
expected extraction times (`t_bar`) into nested pushback phases with
`generate_schedule_phases(..., exact_width_mip=True)`, and schedule the phase benches with
`capacity_probing=True` and `diamond_cuts=True`.

<div class="bt-compare" markdown>

| Stage | Rock mined (Mt) | Schedule NPV (M$) | LP upper bound (M$) | Optimality gap | Method / check |
| --- | --- | --- | --- | --- | --- |
| Direct block schedule (3D DBS) | 104.4 | 905.5 | 915.9 | 1.14% | `heuristic`, balance <= 1e-9 |
| Pushback phases (5 phases, width >= 60 m) | 104.4 | - | - | width loss 0.0 Mt | exact width MIP optimal |
| Phase-bench schedule (plain LP) | 104.4 | 788.4 | 915.8 | 13.91% | `exact`, balance <= 1e-9 |
| Phase-bench schedule (probing + Diamond cuts) | 104.4 | 788.4 | 791.2 | 0.35% | `exact`, balance <= 1e-9 |

</div>

![Direct block schedule periods and exact-width pushback phases](images/cs01_pit_and_phases.png)

Three numbers quantify the trade-offs:

- **3D DBS benchmark.** The heuristic schedule sits within `1.14%` of the global
  Bienstock-Zuckerberg LP upper bound (`$905.5M` vs `$915.9M`) across `104.4 Mt` of rock with
  zero precedence or mass-balance violations.
- **Cost of geometric discipline.** Cutting 5 width-enforced pushbacks
  (`[41.7, 12.5, 13.7, 20.5, 15.9] Mt`, zero width loss) and enforcing bench-by-bench phase
  sequencing lowers NPV from `$905.5M` to `$788.4M`, pricing practical shovel access directly.
- **Tighter LP certificate.** Enabling `capacity_probing` and `diamond_cuts` shrinks the
  phase-bench LP gap from `13.91%` to `0.35%` (`$915.8M` to `$791.2M`) on the exact same
  schedule.

## Step 2: Lane cut-offs, stockpiles, and arsenic blending

On the 5-stage Cordillera grade-tonnage curve (`36 Mt/stage`, `22 Mt/yr` mining, `10 Mt/yr`
milling, `95 kt/yr` copper refining), `optimize_lane_cutoffs` reaches `$2,301.7M` with exact
dynamic programming vs `$2,245.4M` for Lane's fixed-point policy and `$1,937.4M` for static
breakeven (`+$364.3M` above static cut-offs). Cut-offs start at `0.408% Cu` and fall toward
breakeven as reserves deplete.

Next, `schedule_openpit_stockpiles_blending` adds a 3-bin low-grade stockpile (`0.18` to
`0.45% Cu`, `$0.15/t` holding, `$1.20/t` reclaim) and the `180 ppm` concentrator arsenic cap
across all 8 periods:

![Blended material routing with arsenic cap and cumulative NPV against LP bounds](images/cs01_stockpile_and_npv.png)

Holding mill feed under `180 ppm` arsenic across the upper-east enargite zone produces
`$737.5M` NPV (`v_bin = v_true = v_mix = $737.5M` against an `$874.5M` LP bound). Every period
passes the `<= 180.0 ppm` mill arsenic check.

## Step 3: Multi-lift waste dump placement

Take the stripped waste stream from Step 2 (swelled at `1.35` from `2.65 t/m3` into loose
`Mm3`) plus `2.4 Mm3` of topsoil stripped in Years 1 to 4. `schedule_waste_dumps` builds a
tailings dam buttress (required full by Year 3), a two-lift West valley dump capped by
rehandled topsoil, and a two-lift South valley dump permitted from Year 2:

<div class="bt-compare" markdown>

| Dump objective | Total haulage work (Mm3*km) | Total period-to-period change | Peak period work (Mm3*km) | Check |
| --- | --- | --- | --- | --- |
| `"work"` | 64.2 | 27.2 | 15.4 | `verify() <= 1e-9` |
| `"balance"` | 67.8 | 12.5 | 14.8 | `verify() <= 1e-9` |
| `"weighted"` | 66.5 | 12.5 | 14.8 | `verify() <= 1e-9` |

</div>

![Waste dump haulage work comparison and weighted landform lift build-out](images/cs01_waste_dumps.png)

## Decision summary

!!! key "Planning recommendation"
    1. Adopt the 5-phase pushback design (`0.0 Mt` width loss, `0.35%` proven LP gap) and carry
       the `$737.5M` arsenic-blended stockpile plan as the operational LOM baseline.
    2. Use `"weighted"` waste dump placement: it adds `3.6%` haulage work over pure `"work"`
       (`66.5` vs `64.2 Mm3*km`) while cutting annual fleet swings from `27.2` to `12.5`,
       completes the TSF buttress on time, and caps West L2 with rehandled topsoil.
    3. Every handoff (`dbs`, `pb_tight`, `sp`, and all three dump runs) passes `verify()` and
       `verify_balance() <= 1e-9`.

!!! seealso "Related pages"
    - [Open-pit DBS and phases guide](../guide/openpit-dbs.md)
    - [Cut-off policy, stockpiles and blending guide](../guide/stockpiles-blending.md)
    - [Example 01: Open-pit DBS and phases](../examples/01-openpit-dbs/README.md)
    - [Example 03: Cut-off, stockpiles and blending](../examples/03-stockpiles-blending/README.md)

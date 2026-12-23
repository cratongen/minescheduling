# Open-pit DBS and phases

This example schedules a seeded open-pit section of 14 by 5 blocks over five years with a mill,
a waste dump, a mining limit and a milling limit. It cuts the schedule into pushback phases,
compares the phase-bench NPV of the clustered phases with the LP bound, and schedules the phase
benches. The asserts check precedence, both capacities, the mass balance, the LP bound, and that
every phase is precedence-closed.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/01-openpit-dbs/openpit_dbs.py
```

## Output

```text
OpenPitScheduleResult(53/70 blocks mined over 5 periods, npv=765825, lp_upper_bound=805036, method='heuristic')
LP upper bound 805,036, schedule NPV 765,825, gap 4.9%
                period: ['P1' 'P2' 'P3' 'P4' 'P5']
          mined_tonnes: [29700. 27000. 27000. 29700. 29700.]
           mill_tonnes: [10800. 16200. 16200. 16200. 10800.]
          waste_tonnes: [18900. 10800. 10800. 13500. 18900.]
        mined_cu_metal: [14174.5 15767.9 17811.5 14106.7 12843. ]
         mill_cu_metal: [10399.2 13564.8 15516.  12240.9  8612.5]
        waste_cu_metal: [3775.3 2203.1 2295.5 1865.7 4230.5]
             cash_flow: [177052.4 229080.7 297761.5 177080.5 114159.6]
  discounted_cash_flow: [160956.7 189322.9 223712.6 120948.3  70884.2]
PhaseDesignResult(3 phases, width loss 43200 t) phase tonnes [94500. 16200.  5400.]
V_SD undesigned 602784 at K - 1, K + 1 [585684.     nan]
component tonnes per phase [array([94500.]), array([16200.]), array([2700., 2700.])]
OpenPitScheduleResult(43/70 blocks mined over 5 periods, npv=830643, lp_upper_bound=830643, method='exact')
PhaseDesignResult(3 phases, width loss 43200 t) emptied [] proven optimal True
width loss value 122626 exact 122626
PhaseBenchmarkResult(v_sd=549327, v_ns=765825, v_lp_design=646756, design_effect=-158280)
V_NS 765,825 under V_LP on the shells 793,232
```

The block schedule sits 4.9% below its LP bound. The width rule drops 43 200 t out of the last
phase, and the last phase splits into two components of 2700 t. The phase-bench schedule mines
the 43 blocks of the designed phases under a loose mining limit and no milling limit, so its NPV
does not compare with the block schedule's.

The exact width MIP keeps the same three phases here and proves every bench MIP optimal. The
benchmark scales each block by a seeded design fraction and drops the blocks outside the
phases, so the LP bound on the designed set sits 158 280 below the full LP bound. The designed
phases schedule to 549 327 against their own bound of 646 756, and the period-shell stand-in
schedules to 765 825 against its bound of 793 232. The guide page is
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md).

![Vertical section of block extraction periods and designed pushback phases](pit_section.png)

![Period tonnes by destination and cumulative NPV against the LP upper bound](tonnage_npv.png)

## The script

[Download openpit_dbs.py](openpit_dbs.py)

```python
--8<-- "examples/01-openpit-dbs/openpit_dbs.py"
```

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
OpenPitScheduleResult(52/70 blocks mined over 5 periods, npv=764110, lp_upper_bound=805036, method='heuristic')
LP upper bound 805,036, schedule NPV 764,110, gap 5.1%
                period: ['P1' 'P2' 'P3' 'P4' 'P5']
          mined_tonnes: [29700. 27000. 24300. 29700. 29700.]
           mill_tonnes: [10800. 16200. 16200. 16200. 13500.]
          waste_tonnes: [18900. 10800.  8100. 13500. 16200.]
        mined_cu_metal: [14174.5 15767.9 17142.4 14913.  11593.5]
         mill_cu_metal: [10399.2 13564.8 15516.  12240.9  9268.9]
        waste_cu_metal: [3775.3 2203.1 1626.5 2672.1 2324.6]
             cash_flow: [177052.4 229080.7 303161.5 177080.5 104864.6]
  discounted_cash_flow: [160956.7 189322.9 227769.7 120948.3  65112.6]
PhaseDesignResult(3 phases, width loss 43200 t) phase tonnes [94500. 16200.  5400.]
V_SD undesigned 602784 at K - 1, K + 1 [585684.     nan]
component tonnes per phase [array([94500.]), array([16200.]), array([2700., 2700.])]
OpenPitScheduleResult(43/70 blocks mined over 5 periods, npv=830643, lp_upper_bound=830643, method='exact')
PhaseDesignResult(3 phases, width loss 43200 t) emptied [] proven optimal True
width loss value 122626 exact 122626
PhaseBenchmarkResult(v_sd=549327, v_ns=764110, v_lp_design=646756, design_effect=-158280)
V_NS 764,110 under V_LP on the shells 790,814
```

The block schedule sits 5.1% below its LP bound. The width rule drops 43 200 t out of the last
phase, and the last phase splits into two components of 2700 t. The phase-bench schedule mines
the 43 blocks of the designed phases under a loose mining limit and no milling limit, so its NPV
does not compare with the block schedule's.

The exact width MIP keeps the same three phases here and proves every bench MIP optimal. The
benchmark scales each block by a seeded design fraction and drops the blocks outside the
phases, so the LP bound on the designed set sits 158 280 below the full LP bound. The designed
phases schedule to 549 327 against their own bound of 646 756, and the period-shell stand-in
schedules to 764 110 against its bound of 790 814. The guide page is
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md).

## The script

[Download openpit_dbs.py](openpit_dbs.py)

```python
--8<-- "examples/01-openpit-dbs/openpit_dbs.py"
```

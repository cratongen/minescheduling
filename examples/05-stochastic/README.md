# Stochastic scheduling

This example schedules a section of 5 benches by 10 blocks over four years against 20 copper
realizations. It holds one period per block across all realizations, routes each realization
on its own, penalizes misses of the mining, milling and head-grade targets, and adds 0.3 times
the lower-tail CVaR of period cash flow. A second run adds a low-grade stockpile on the first 10
realizations and carries a validation warning on realization 3; its LP bound holds the
stockpile flows, and its period report gives the stockpile inventory per year with P10 and P90
over the realizations. A third run adds truck hours per
tonne, which grow with depth, and a smooth row that charges each yearly fall in fleet hours. A
fourth run schedules eight underground stopes along strike. A secondary stope starts two years
or more after both touching primaries: the year they are mined, then a year of backfill cure
(`arc_lag_periods`). A fifth run puts a rich pod in the west and cuts pushback phases from the
first-stage LP fractions. The asserts check precedence and the cure lags, the mass balance in every
period and realization with and without the stockpile, the copper sent from the stopes, the
bound on the binned stockpile value, the truck hours of each year, and the report.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/05-stochastic/stochastic.py
```

## Output

```text
StochasticScheduleResult(50/50 units mined over 4 periods and 20 scenarios, objective=600237, lp_upper_bound=697412, method='heuristic')
periods by bench (-1 left in place)
[[0 0 0 0 0 1 1 1 2 2]
 [0 0 0 0 1 1 1 2 2 2]
 [0 0 0 1 1 1 2 2 3 3]
 [0 0 1 1 1 2 2 3 3 3]
 [3 2 1 1 2 2 3 3 3 3]]
penalties per unit (shortfall, surplus): {'mining': (0.0, 50.0), 'milling': (2.767701311171668, 2.2141610489373345), 'head': (200.0, 0.0)}
value of recourse information: 5111.2
period 0: expected cash flow     122353, CVaR     -25117, mill tonnes 10000 to 14000
period 1: expected cash flow     198404, CVaR     144879, mill tonnes 11000 to 14000
period 2: expected cash flow     173797, CVaR     138726, mill tonnes 9000 to 12000
period 3: expected cash flow     189400, CVaR     146411, mill tonnes 9000 to 10000
stockpile bin edges: [0.3   0.42  0.554 0.699]
period 0: into stockpile     842 t, reclaimed       0 t
period 1: into stockpile     100 t, reclaimed     200 t
period 2: into stockpile     100 t, reclaimed     107 t
period 3: into stockpile       0 t, reclaimed     736 t
binned value 712318, true mixed value 713246, mean bound 14122
scenario warnings: [(3, 'variogram_misfit', 'realization 3 misses the model variogram at short lags')]
objective 649850, LP bound with the stockpile 815640
   low_grade_inflow_tonnes  low_grade_closing_tonnes  low_grade_closing_tonnes_p10  low_grade_closing_tonnes_p90
0                    842.0                     842.0                           0.0                        2068.0
1                    100.0                     742.0                           0.0                        2000.0
2                    100.0                     736.0                           0.0                        1000.0
3                      0.0                       0.0                           0.0                           0.0
truck hours per year without the fleet row: [204. 244. 220. 232.]
truck hours per year with the fleet row:    [150. 244. 244. 262.]
mean yearly fall in truck hours, without and with: 6.0 0.0
stope periods (primaries 0, 2, 4, 6): [1, 3, 1, 3, 0, 2, 0, 2] exact
PhaseDesignResult(3 phases, width loss 0 t) phase tonnes [14000. 11000. 10000.] emptied [2]
[[ 0  0  0  0  0  1  1  2  2 -1]
 [ 0  0  0  0  1  1  2  2 -1 -1]
 [ 0  0  0  1  1  2  2 -1 -1 -1]
 [ 0  0  1  1  2  2 -1 -1 -1 -1]
 [ 1  1  1  2  2 -1 -1 -1 -1 -1]]
```

The schedule mines all 50 blocks. Mill tonnes vary between realizations in every year because
routing adapts to each realization's grades. The first year digs down the west side to the fourth
bench, where the copper is richer, so its expected cash flow is positive, but its CVaR is
negative. With the stockpile, the first year sends 842 t of low-grade ore to the pile on average,
and the last year reclaims 736 t. Valued at the perfectly mixed grades, the stockpile plan earns more than its
binned value, by less than the bound. The LP bound of the stockpile run, 815640, sits above its
objective, 649850. In year 1 the pile holds 742 t on average, but between 0 t and 2000 t from
P10 to P90: some realizations send nothing to it. The first schedule needs 244 truck hours in year 2 and
220 in year 3, so a fleet sized for year 2 sits idle in year 3. With the fleet row, the hours
never fall, from 150 in year 1 to 262 in year 4, and you can add trucks as the pit deepens. In the stope run,
primaries 4 and 6 go in year 0 and secondaries 5 and 7 in year 2, one year of mining plus one of
cure later. Secondary 3 touches primaries 2 and 4, so it waits for the later of the two. In the fifth run
the LP mines the western pod first, the clustering finds four phases, and the width rule empties
the third, so three precedence-closed phases remain. The guide page is
[Two-stage stochastic scheduling](../../guide/stochastic.md).

![First-stage extraction periods and expected cash flow versus period CVaR](stochastic_pit_and_cvar.png)

![Stochastic stockpile inventory P10-P90 spread and truck fleet smoothing](stockpile_and_fleet.png)

## The script

[Download stochastic.py](stochastic.py)

```python
--8<-- "examples/05-stochastic/stochastic.py"
```

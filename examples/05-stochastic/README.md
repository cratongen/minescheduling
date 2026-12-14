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
StochasticScheduleResult(50/50 units mined over 4 periods and 20 scenarios, objective=463471, lp_upper_bound=697412, method='heuristic')
periods by bench (-1 left in place)
[[0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 1 1 1 1 1 1]
 [1 1 2 1 1 1 1 1 1 2]
 [2 2 2 3 3 2 2 2 2 2]
 [3 2 3 3 3 3 2 2 3 3]]
penalties per unit (shortfall, surplus): {'mining': (0.0, 50.0), 'milling': (2.767701311171668, 2.2141610489373345), 'head': (200.0, 0.0)}
value of recourse information: 5388.7
period 0: expected cash flow     -65328, CVaR    -214933, mill tonnes 9000 to 13000
period 1: expected cash flow     173455, CVaR      92778, mill tonnes 12000 to 14000
period 2: expected cash flow     232463, CVaR     203541, mill tonnes 12000 to 13000
period 3: expected cash flow     210027, CVaR     178744, mill tonnes 9000 to 9000
stockpile bin edges: [0.3   0.42  0.554 0.699]
period 0: into stockpile    2686 t, reclaimed       0 t
period 1: into stockpile       0 t, reclaimed     200 t
period 2: into stockpile     100 t, reclaimed     586 t
period 3: into stockpile       0 t, reclaimed    2000 t
binned value 608928, true mixed value 613061, mean bound 37521
scenario warnings: [(3, 'variogram_misfit', 'realization 3 misses the model variogram at short lags')]
objective 530778, LP bound with the stockpile 815640
   low_grade_inflow_tonnes  low_grade_closing_tonnes  low_grade_closing_tonnes_p10  low_grade_closing_tonnes_p90
0                   2686.0                    2686.0                           0.0                        4294.0
1                      0.0                    2486.0                           0.0                        4294.0
2                    100.0                    2000.0                        1000.0                        2000.0
3                      0.0                       0.0                           0.0                           0.0
truck hours per year without the fleet row: [156. 228. 290. 226.]
truck hours per year with the fleet row:    [112. 208. 266. 314.]
mean yearly fall in truck hours, without and with: 16.0 0.0
stope periods (primaries 0, 2, 4, 6): [1, 3, 1, 3, 0, 2, 0, 2] exact
PhaseDesignResult(3 phases, width loss 0 t) phase tonnes [14000. 11000. 10000.] emptied [2]
[[ 0  0  0  0  0  1  1  2  2 -1]
 [ 0  0  0  0  1  1  2  2 -1 -1]
 [ 0  0  0  1  1  2  2 -1 -1 -1]
 [ 0  0  1  1  2  2 -1 -1 -1 -1]
 [ 1  1  1  2  2 -1 -1 -1 -1 -1]]
```

The schedule mines all 50 blocks. Mill tonnes vary between realizations in the first three
years because routing adapts to each realization's grades. The first year mines the top bench, the
poorest, and has a negative expected cash flow. With the stockpile, the first year sends low-grade
ore to the pile, which lifts its head grade toward the 0.45 target, and the last year reclaims
2000 t on average. Valued at the perfectly mixed grades, the stockpile plan earns more than its
binned value, by less than the bound. The LP bound of the stockpile run, 815640, sits above its
objective, 530778. In year 1 the pile holds 2486 t on average, but between 0 t and 4294 t from
P10 to P90: some realizations send nothing to it. The first schedule needs 290 truck hours in year 3 and
226 in year 4, so a fleet sized for year 3 sits idle in year 4. With the fleet row, the hours
climb every year from 112 to 314, and you can add trucks as the pit deepens. In the stope run,
primaries 4 and 6 go in year 0 and secondaries 5 and 7 in year 2, one year of mining plus one of
cure later. Secondary 3 touches primaries 2 and 4, so it waits for the later of the two. In the fifth run
the LP mines the western pod first, the clustering finds four phases, and the width rule empties
the third, so three precedence-closed phases remain. The guide page is
[Two-stage stochastic scheduling](../../guide/stochastic.md).

## The script

[Download stochastic.py](stochastic.py)

```python
--8<-- "examples/05-stochastic/stochastic.py"
```

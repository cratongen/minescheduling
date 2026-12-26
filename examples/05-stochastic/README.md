# Stochastic scheduling

Schedule a 5-bench by 10-block section over four years against 20 copper realizations in five
linked runs:

1. Two-stage stochastic open-pit scheduling with period CVaR (`weight=0.3`), recourse routing,
   and mining, milling, and head-grade deviation penalties.
2. Low-grade stockpile routing over a 10-realization subset with a non-blocking validation
   warning, full LP upper bound, and P10 to P90 inventory reports.
3. Depth-dependent truck hours per tonne with a smooth fleet row that eliminates yearly drops
   in haulage demand.
4. Eight underground stopes along strike with lagged finish-to-start backfill cure precedence
   (`arc_lag_periods`).
5. Pushback phases generated directly from first-stage stochastic LP fractions.

Run this script from a built clone ([Install](../../install.md)):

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

In the base run, mill feed varies across realizations as recourse routing adapts to each grade
scenario. With the stockpile enabled, Year 1 sends `842 t` on average to the low-grade pile and
Year 4 reclaims `736 t`, with true mixed value (`713 246`) sitting above binned value
(`712 318`) by less than the mean bound (`14 122`). Adding the smooth fleet row removes the
Year 3 drop in truck hours (`244` to `220` becomes non-decreasing `150`, `244`, `244`, `262`).
In the stope run, every secondary waits two periods after its touching primaries. Read the
[Two-stage stochastic scheduling guide](../../guide/stochastic.md) for the model details.

![First-stage extraction periods and expected cash flow versus period CVaR](stochastic_pit_and_cvar.png)

![Stochastic stockpile inventory P10-P90 spread and truck fleet smoothing](stockpile_and_fleet.png)

## The script

[Download stochastic.py](stochastic.py)

```python
--8<-- "examples/05-stochastic/stochastic.py"
```

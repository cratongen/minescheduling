# Stochastic scheduling

This example schedules a section of 5 benches by 10 blocks over four years against 20 copper
realizations. It holds one period per block across all realizations, routes each realization
on its own, penalizes misses of the mining, milling and head-grade targets, and adds 0.3 times
the lower-tail CVaR of period cash flow. The asserts check precedence, the mass balance in every
period and realization, and the report.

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
```

The schedule mines all 50 blocks. Mill tonnes vary between realizations in the first three
years because routing adapts to each realization's grades. The first year mines the top bench, the
poorest, and has a negative expected cash flow. The guide page is
[Two-stage stochastic scheduling](../../guide/stochastic.md).

## The script

[Download stochastic.py](stochastic.py)

```python
--8<-- "examples/05-stochastic/stochastic.py"
```

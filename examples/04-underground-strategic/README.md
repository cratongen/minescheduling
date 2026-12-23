# Underground strategic

This example picks the mining and fill year of 12 stopes on three levels, and the opening year
of each level, over six years. Each level waits for the level below it, touching stopes
alternate between primary and secondary, and a low-grade stockpile and a mill limit take the
mined tonnes. The asserts check level order and access, fill after mining, every stope arc with
its cure lag, the capacities, the routing balances and the LP bound.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/04-underground-strategic/underground_strategic.py
```

## Output

```text
UndergroundStrategicScheduleResult(6/12 stopes and 2/3 levels over 6 periods, npv=2.93506e+07, lp_upper_bound=2.9507e+07, method='exact')
level opening periods [0, 3, -1]
stope  0 level -300   primary au 2.48: mined  0, filled  1
stope  1 level -300 secondary au 5.02: mined  3, filled  4
stope  2 level -300   primary au 4.07: mined  0, filled  1
stope  3 level -300 secondary au 3.54: mined  4, filled  5
stope  4 level -250   primary au 3.45: mined  4, filled  5
stope  5 level -250 secondary au 5.85: mined -1, filled -1
stope  6 level -250   primary au 6.48: mined  3, filled  4
stope  7 level -250 secondary au 2.48: mined -1, filled -1
stope  8 level -200   primary au 1.07: mined -1, filled -1
stope  9 level -200 secondary au 1.18: mined -1, filled -1
stope 10 level -200   primary au 0.96: mined -1, filled -1
stope 11 level -200 secondary au 1.24: mined -1, filled -1
NPV 29,350,564, LP upper bound 29,507,008, method exact
```

The poor upper level (-200) never opens, so its four stopes stay in place, and two stopes of
level -250 are left too. The guide page is
[Underground strategic scheduling](../../guide/underground-strategic.md).

![Strategic stope sequence, level openings, ore routing, and cumulative NPV](stope_schedule.png)

## The script

[Download underground_strategic.py](underground_strategic.py)

```python
--8<-- "examples/04-underground-strategic/underground_strategic.py"
```

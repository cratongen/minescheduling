# Reblocked units over SMU detail

This example schedules a pit of 4,686 SMUs of 2 m as 64 units of 10 m. `reblock_smus` sends
each SMU to its own best destination, then sums the tonnes, the copper, and the value of the
5 x 5 x 5 SMUs inside each cell of the unit lattice. The pit shell and the surface cut 60 of
the 64 units, and a cut unit keeps the tonnes of the SMUs it holds.

The first table shows what the SMU detail is worth. A 10 m unit routed whole, on its mean
grade, takes its waste SMUs to the mill or its ore SMUs to the dump.

`schedule_reblocked_units` schedules the units under a mining limit and a mill limit and
returns one row per SMU: the period of its unit and its own destination. The mill limit counts
the ore SMUs of each unit only.

Realizations exist for the 2,351 SMUs near the copper zone. A generator hands them over in
chunks of 500 SMUs, and `aggregate_smu_realizations` routes each SMU in each realization and
adds it to its unit; the other SMUs keep their grade in all 12 realizations.
`schedule_reblocked_stochastic` then picks one period per unit for all realizations, with a
mill target of 60% to 100% of the mill limit.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/10-reblocked-units/reblocked_units.py
```

## Output

```text
ReblockedUnits(4686 SMUs, 64 units of 5 x 5 x 5)
units cut by the pit shell or the surface: 60 of 64
units that send SMUs to both the mill and the dump: 45
                 mill kt   head cu %   value k$
SMU detail          32.3       0.769        605
whole units         33.3       0.656        435
deterministic: NPV 527 k$, LP bound 531 k$, exact
period  units   mined kt   mill kt   head cu %
     0     17       29.2      10.1       0.824
     1     14       26.0      10.0       0.885
     2     20       28.2       9.8       0.662
     3      3        7.2       1.9       0.521
realizations on 2351 of 4686 SMUs, 12 realizations
mill kt by realization: 29.9 to 30.7
stochastic: objective 538 k$, LP bound 540 k$, exact
period  units   mill kt: mean    min    max   short of target in
     0     16           10.0    9.8   10.2    0 of 12
     1     12            7.7    7.5    8.0    0 of 12
     2      9            6.1    5.9    6.3    5 of 12
     3     17            6.1    6.0    6.3    5 of 12
units in another period than on the deterministic grades: 21
```

Routed whole, the units send 33.3 kt to the mill at 0.656% Cu, against 32.3 kt at 0.769% Cu
for the SMUs routed one by one, and the pit is worth 170 k$ less before discounting. The
deterministic schedule fills the mill in the first three periods. Across the realizations the
mill feed of the pit ranges from 29.9 to 30.7 kt, below the 32.3 kt of the deterministic
grades. The stochastic schedule moves 21 of the 64 units to another period and still misses
the mill floor in periods 2 and 3 in 5 of the 12 realizations.

Every unit sum balances against its SMUs to 1e-9 relative, per unit and per realization, and
both schedules hold the unit precedence. The guide pages are
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md) and
[Two-stage stochastic scheduling](../../guide/stochastic.md).

![SMU-detail versus whole-unit routing and deterministic versus stochastic mill feed](reblocked_comparison.png)

## The script

[Download reblocked_units.py](reblocked_units.py)

```python
--8<-- "examples/10-reblocked-units/reblocked_units.py"
```

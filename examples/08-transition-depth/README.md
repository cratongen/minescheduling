# Open-pit to underground transition depth

This example compares three transition depths on a seeded vertical section through a steep gold
vein (16 columns by 12 levels of 10 kt blocks, 10 grade realizations). Each nested shell deepens
the pit by two levels. Under each shell a crown pillar two levels thick crosses the vein. One stope
layout covers the vein below level 3 in stopes of two columns by two levels, and each secondary
stope waits one period after the primary beside it.

`optimize_transition_depth` runs the loop of MacNeil and Dimitrakopoulos (AASMP ch. 37) for each
shell. It schedules the whole shell as the open pit before the transition period, drops the stopes
that the pit or the crown pillar takes, and schedules the rest from the transition period on. Both
schedules are two-stage stochastic schedules over the same realizations. The value of a candidate
is the expected value of the open pit plus that of the underground, less the transition capital.
Haulage cost per tonne grows with depth, and a deeper pit needs a shorter decline, so its capital
falls.

The table gives the transition period `u`, the stopes left to schedule, the expected values in
k$, and P10 and P90 of the candidate value over the realizations. The last lines print the tonnes
of the block sets of each shell in the first realization and the two invariant checks.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/08-transition-depth/transition_depth.py
```

## Output

```text
shell  bottom  u  stopes   E[OP]   E[UG]  capital   E[NPV]     P10     P90  (k$)
    0       2  2       8    2933    9468     9000     3401    1054    4445
    1       4  3       6    4445    6749     7000     4194    1724    5857
    2       6  4       4    5345    3911     5500     3756    1836    4678
best transition: shell 1, pit bottom at level 4
   pit kt by shell: [180.0, 400.0, 700.0]
pillar kt by shell: [80.0, 80.0, 80.0]
 stope kt by shell: [280.0, 200.0, 120.0]
 other kt by shell: [1380.0, 1240.0, 1020.0]
open pit mines the whole shell: True
sets close on every block and the schedules check out: True
```

Shell 1 wins. Shell 0 keeps eight stopes but pays 9000 k$ of capital, and shell 2 hauls 700 kt
out of a deep pit and leaves four stopes. The pit, pillar, stope, and other sets add up to the
1920 kt of the section for every shell. The guide page is
[Two-stage stochastic scheduling](../../guide/stochastic.md).

![Best transition depth cross-section and value breakdown across candidate shells](transition_study.png)

## The script

[Download transition_depth.py](transition_depth.py)

```python
--8<-- "examples/08-transition-depth/transition_depth.py"
```

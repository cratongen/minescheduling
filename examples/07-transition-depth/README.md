# Open-pit to underground transition depth

Evaluate four candidate open-pit to underground transition depths (`90`, `150`, `210`, and
`270 m`) on a deep gold pipe (`ms.datasets.deep_porphyry_transition`, 12 spatially correlated
grade realizations). Leave a `60 m` crown pillar above sublevel open stopes and account for
depth-escalating haulage costs and `$46M` to `$92M` in decline transition capital.

Run this script from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/07-transition-depth/transition_depth.py
```

## Output

```text
shell  depth(m)  u  stopes   E[OP]   E[UG]  capital   E[NPV]     P10     P90  (M$)
    0       90  2      10   222.0   696.0     92.0    826.0   712.9   958.3
    1      150  3       8   372.1   560.5     74.0    858.6   735.3  1004.0
    2      210  4       6   508.0   405.2     58.0    855.1   715.6  1003.6
    3      270  5       4   649.6   242.2     46.0    845.8   703.2   991.7
best transition: shell 1, pit depth 150 m
   pit Mt by shell: [2.7, 6.0, 10.5, 15.9]
pillar Mt by shell: [1.2, 1.2, 1.2, 1.2]
 stope Mt by shell: [5.4, 4.2, 3.0, 1.8]
 other Mt by shell: [28.5, 26.4, 23.1, 18.9]
```

Shell 1 (`150 m` pit depth, transitioning in Year 3) delivers both the highest expected NPV
(`$858.6M`) and the strongest P10 downside floor (`$735.3M`). Read the
[Two-stage stochastic scheduling guide](../../guide/stochastic.md#open-pit-to-underground-transition-depth)
for the candidate evaluation rules.

![Winning open-pit to underground transition layout and E[NPV] P10-P90 spread](transition_study.png)

## The script

[Download transition_depth.py](transition_depth.py)

```python
--8<-- "examples/07-transition-depth/transition_depth.py"
```

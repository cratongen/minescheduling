# Underground activities

Schedule 24 months of underground development, stoping, and cemented paste backfill across
three sublevels (`-240`, `-220`, `-200 m RL`) of the Archean orogenic gold vein
(`ms.datasets.orogenic_au_vein_schedule`). Compare pure overhand progression against mixed
overhand and underhand retreat under a 45-day paste-fill cure lag.

Run this script from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/02-underground-activity/underground_activity.py
```

## Output

```text
UndergroundActivityScheduleResult(26/30 activities over 24 periods, npv=6.50326e+07, lp_upper_bound=6.51082e+07, method='exact')
primary stopes [0, 2, 3, 5, 6, 8]
 0  decline  0: months  0.. 1, total float 1
 1  decline  1: months  2.. 3, total float 1
 2  decline  2: months  4.. 5, total float 1
 3  decline  3: months  6.. 7, total float 1
 4   access  4: months 16..16, total float 13
 5   access  5: months 10..10, total float 5
 6   access  6: months  8.. 8, total float 1
 7    drive  7: months 17..18, total float 13
 8    drive  8: months 19..19, total float 13
 9    drive  9: months 11..12, total float 5
10    drive 10: months 13..14, total float 5
11    drive 11: months  9..10, total float 1
12    stope  0: months 11..12, total float 1
13    stope  1: months 16..17, total float 4
14    stope  2: months 11..11, total float 1
15    stope  3: months 16..17, total float 1
16    stope  4: months -1..-1, total float nan
17    stope  5: months 15..16, total float 1
18    stope  6: months 21..21, total float 1
19    stope  7: months -1..-1, total float nan
20    stope  8: months 20..21, total float 1
21 backfill  0: months 13..13, total float 1
22 backfill  1: months 22..23, total float 4
23 backfill  2: months 12..12, total float 1
24 backfill  3: months 18..18, total float 1
25 backfill  4: months -1..-1, total float nan
26 backfill  5: months 17..17, total float 1
27 backfill  6: months 23..23, total float 1
28 backfill  7: months -1..-1, total float nan
29 backfill  8: months 23..23, total float 1
Overhand NPV $65.03M, LP upper bound $65.11M, method exact
Mixed    NPV $79.55M, LP upper bound $79.60M, method exact
```

Switching the upper `-200 m RL` sublevel to underhand retreat pulls ore production forward and
lifts 24-month discounted NPV by `+$14.52M` (`$65.03M` to `$79.55M`) while meeting every 45-day
cure lag and hoisting cap. Read the [Underground scheduling guide](../../guide/underground.md)
for precedence rules and advance rates.

![24-month underground development, stope, and paste backfill Gantt comparison](gantt_comparison.png)

## The script

[Download underground_activity.py](underground_activity.py)

```python
--8<-- "examples/02-underground-activity/underground_activity.py"
```

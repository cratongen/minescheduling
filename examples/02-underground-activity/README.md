# Underground activities

This example schedules 24 months of underground development, stoping, and cemented paste
backfill on three sublevels (`-240`, `-220`, `-200 m RL`) of the Archean orogenic gold
vein (`ms.datasets.orogenic_au_vein_schedule`), comparing pure overhand progression
against mixed overhand/underhand retreat under a 45-day paste-fill cure lag.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/02-underground-activity/underground_activity.py
```

## Output

```text
UndergroundActivityScheduleResult(26/30 activities over 24 periods, npv=6.50326e+07, lp_upper_bound=6.51082e+07, method='exact')
primary stopes [0, 2, 3, 5, 6, 8]
Overhand NPV $65.03M, LP upper bound $65.11M, method exact
Mixed    NPV $79.55M, LP upper bound $79.60M, method exact
```

Switching the upper `-200 m RL` sublevel to underhand retreat pulls production forward
and lifts 24-month discounted NPV by `+$14.52M` (`$65.03M -> $79.55M`) while respecting
every 45-day cure lag and hoisting cap. The guide page is
[Underground activity scheduling](../../guide/underground-activity.md).

![24-month underground development, stope, and paste backfill Gantt comparison](gantt_comparison.png)

## The script

[Download underground_activity.py](underground_activity.py)

```python
--8<-- "examples/02-underground-activity/underground_activity.py"
```

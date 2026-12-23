# Underground strategic

This example solves the multi-year strategic level-opening, stope mining, paste backfill,
and low-grade stockpiling schedule on the 5-level, 40-stope Archean orogenic gold vein
(`ms.datasets.orogenic_au_vein_schedule`), checking level precedence, cure lags, and
exact mass balance.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/04-underground-strategic/underground_strategic.py
```

## Output

```text
UndergroundStrategicScheduleResult(12/40 stopes and 2/5 levels over 7 periods, npv=1.60239e+08, lp_upper_bound=1.60239e+08, method='exact')
level IDs: [-280, -260, -240, -220, -200] opening periods: [0, 3, -1, -1, -1]
scheduled 12/40 stopes: 477.4 kt @ 6.54 g/t Au, NPV $160.24M (LP $160.24M)
```

Branch and bound proves exact optimality (`$160.24M` NPV, 0.00% gap), opening `-280 RL`
in Year 1 and `-260 RL` in Year 4 while deferring capital on upper lower-grade levels.
The guide page is [Underground strategic scheduling](../../guide/underground-strategic.md).

![Strategic 40-stope mining and paste backfill schedule by sublevel](stope_schedule.png)

## The script

[Download underground_strategic.py](underground_strategic.py)

```python
--8<-- "examples/04-underground-strategic/underground_strategic.py"
```

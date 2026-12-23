# Underground activities

This example schedules the development and stopes of a two-level underground mine over 20
monthly periods: four decline segments, two level accesses, four ore drives, six stopes and
their backfill. Touching stopes alternate between primary and secondary, and each stope above
another waits for its backfill and 45 days of curing. The asserts check every finish-to-start
lag, the primary and secondary order, the capacities, and the stope tonnes and metal.
A second run passes the development network as one `precedence_arcs` array, the form
`mineplanning`'s `DevelopmentLayout.precedence_arcs` takes, and mines stopes 2 and 5 as an
underhand block while the other two vertical pairs stay overhand.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/02-underground-activity/underground_activity.py
```

## Output

```text
UndergroundActivityScheduleResult(22/22 activities over 20 periods, npv=7.46328e+06, lp_upper_bound=7.48846e+06, method='exact')
primary stopes [0, 2, 3, 5]
 0  decline  0: periods  0.. 0, total float 0
 1  decline  1: periods  1.. 1, total float 0
 2  decline  2: periods  2.. 2, total float 0
 3  decline  3: periods  3.. 3, total float 0
 4   access  4: periods  8.. 8, total float 7
 5   access  5: periods  4.. 4, total float 0
 6    drive  6: periods  9..10, total float 7
 7    drive  7: periods 12..13, total float 7
 8    drive  8: periods  5.. 6, total float 0
 9    drive  9: periods  7.. 8, total float 0
10    stope  0: periods  7.. 7, total float 3
11    stope  1: periods 14..14, total float 0
12    stope  2: periods  9..10, total float 0
13    stope  3: periods 11..11, total float 3
14    stope  4: periods 18..18, total float 0
15    stope  5: periods 14..14, total float 0
16 backfill  0: periods  8.. 8, total float 3
17 backfill  1: periods 15..15, total float 0
18 backfill  2: periods 11..11, total float 0
19 backfill  3: periods 15..15, total float 3
20 backfill  4: periods 19..19, total float 0
21 backfill  5: periods 15..15, total float 0
NPV 7,463,278, LP upper bound 7,488,459, method exact
mixed blocks: stope start periods [7, 16, 11, 11, -1, 7]
NPV 5,785,897, LP upper bound 5,816,083, method exact
```

Every activity is scheduled and branch and bound proves the optimum (`method exact`). Total
float 0 marks the critical path, from the decline through the lower access and drives to the
last stopes and fills. In the second run, stope 5 starts in period 7 because nothing sits
above it, and stope 2 waits for its fill and cure until period 11. Stope 1 then waits for stope
2 as before, and stope 4, overhand above stope 1, would need period 20, so it stays unmined
and the NPV drops. The guide page is
[Underground activity scheduling](../../guide/underground-activity.md).

![Activity Gantt charts comparing overhand and mixed overhand-underhand schedules](gantt_comparison.png)

## The script

[Download underground_activity.py](underground_activity.py)

```python
--8<-- "examples/02-underground-activity/underground_activity.py"
```

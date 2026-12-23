# Risk profiles of a fixed schedule

This example takes the section of [example 05](../05-stochastic/README.md) with 10 copper
realizations and builds two schedules: a stochastic schedule on all 10 realizations, and a
mean-model schedule on the mean grade of each block. `evaluate_fixed_schedule` replays both on
the 10 realizations, and `summarize_period_schedule` prints their risk profiles side by side:
the minimum, mean, and maximum over the realizations of mill tonnes, mill copper, and cumulative
NPV in each period.

The script then computes two numbers from the same replays. The value of the stochastic solution
is the expected objective of the stochastic schedule minus that of the mean-model schedule. The
wait-and-see value averages, over the realizations, the optimum of a schedule built for that
realization alone, and the value of perfect information is wait-and-see minus the stochastic
objective. Branch and bound proves all 12 schedules optimal, so both values are exact. The
cross-evaluation matrix replays each of the 10 single-realization schedules on every
realization (Froyland et al. in AASMP ch. 10 build the same matrix), and each column peaks on
the diagonal.

All target rows carry explicit penalties. Automatic penalties scale with the realizations a
schedule is built on, and the comparison needs one set of costs for every schedule.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/07-risk-profiles/risk_profiles.py
```

## Output

```text
risk profiles over 10 realizations: stochastic | mean-model, minimum / mean / maximum
mill tonnes (kt)
  period 0:     9.0 /    11.2 /    13.0 |     6.0 /     8.4 /    10.0
  period 1:    10.0 /    10.6 /    11.0 |    10.0 /    11.4 /    12.0
  period 2:    10.0 /    11.4 /    12.0 |    12.0 /    13.4 /    14.0
  period 3:    13.0 /    13.7 /    14.0 |    13.0 /    13.7 /    14.0
mill copper (t)
  period 0:  4694.5 /  5597.4 /  7320.4 |  2672.4 /  4168.4 /  5382.1
  period 1:  4513.6 /  6366.5 /  8459.8 |  4501.1 /  6397.8 /  8561.3
  period 2:  4506.7 /  6833.4 /  8615.7 |  5464.6 /  8231.1 / 10518.9
  period 3:  7748.7 /  9088.5 / 10972.1 |  7748.7 /  9088.5 / 10972.1
cumulative NPV (k$)
  period 0:    67.8 /   121.6 /   187.0 |    36.2 /   102.5 /   160.3
  period 1:   186.1 /   290.6 /   449.1 |   170.2 /   252.1 /   328.8
  period 2:   298.3 /   448.6 /   650.1 |   258.5 /   423.4 /   614.0
  period 3:   429.8 /   637.5 /   820.2 |   409.3 /   612.3 /   798.1
expected objective: stochastic 637529, mean-model 612269
value of the stochastic solution: 25260
cross-evaluation, k$ (row: schedule of realization m, column: realization s)
[[838 532 564 579 756 596 398 549 455 625]
 [663 607 598 490 678 584 392 443 395 675]
 [608 552 655 579 724 589 412 643 481 702]
 [742 523 579 646 793 584 413 637 466 631]
 [745 537 565 584 832 589 427 595 420 712]
 [673 507 562 559 684 663 400 632 411 533]
 [635 556 593 585 752 638 446 619 452 671]
 [565 439 533 544 710 554 381 680 365 525]
 [600 523 609 574 680 572 387 638 524 692]
 [754 552 610 552 727 593 394 542 505 776]]
wait-and-see 666518, value of perfect information 28989
```

The stochastic schedule earns 25 260 more in expectation, 4% of its objective. The mean model
sees one ore tonnage per block, so its plan feeds the mill 6000 t to 10 000 t in period 0 and
12 000 t to 14 000 t in period 2, against a target of 8000 t to 10 000 t. The stochastic schedule
moves ore from period 2 to period 0, and its worst, mean, and best cumulative NPV beat those of
the mean model in every period. The gain depends on the penalties: with 5 instead of 20 per tonne
missed at the mill, both models reach the same optimum and the value is 0. Along each row of the matrix, NPV spans at least 284 k$ across the
realizations. Down each column, the 10 schedules differ by up to 273 k$, so a schedule tuned to
one realization can lose much of its value on another. The guide page is [Two-stage stochastic scheduling](../../guide/stochastic.md).

![Mill feed and cumulative NPV risk profiles comparing stochastic and mean-model schedules](risk_profiles.png)

![Cross-evaluation matrix across the 10 single-realization schedules](cross_evaluation.png)

## The script

[Download risk_profiles.py](risk_profiles.py)

```python
--8<-- "examples/07-risk-profiles/risk_profiles.py"
```

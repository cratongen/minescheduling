# Risk profiles of a fixed schedule

This example takes the section of [example 05](../05-stochastic/README.md) with 10 copper
realizations and builds two schedules: a stochastic schedule on all 10 realizations, and a
mean-model schedule on the mean grade of each block. `evaluate_fixed_schedule` replays both on
the 10 realizations, and `summarize_period_schedule` prints their risk profiles side by side:
the minimum, mean, and maximum over the realizations of mill tonnes, mill copper, and cumulative
NPV in each period.

The script then computes two numbers from the same replays. The value of the stochastic solution
is the expected objective of the stochastic schedule minus that of the mean-model schedule. The
move search found the stochastic schedule, and its objective does not exceed the stochastic
optimum, so the difference is a lower bound. The wait-and-see value averages, over the
realizations, the optimum of a schedule built for that realization alone (branch and bound, all
10 runs exact). The cross-evaluation matrix replays each of those 10 schedules on every
realization (Froyland et al. in AASMP ch. 10 build the same matrix). Each column peaks on the
diagonal, and wait-and-see minus the stochastic objective bounds the value of perfect information
from above.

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
  period 0:     9.0 /    11.5 /    14.0 |     8.0 /    11.4 /    14.0
  period 1:    13.0 /    13.6 /    14.0 |    13.0 /    13.7 /    14.0
  period 2:    11.0 /    11.8 /    12.0 |    11.0 /    11.9 /    12.0
  period 3:    10.0 /    10.0 /    10.0 |     9.0 /     9.9 /    10.0
mill copper (t)
  period 0:  3460.1 /  4586.5 /  5966.7 |  3160.8 /  4357.9 /  6523.3
  period 1:  5967.0 /  7926.7 /  9647.4 |  5984.2 /  7452.4 /  9107.2
  period 2:  6028.5 /  7033.3 /  7879.8 |  6258.0 /  8240.7 /  9506.6
  period 3:  6446.3 /  8339.4 / 10435.7 |  5782.0 /  7834.8 / 10209.8
cumulative NPV (k$)
  period 0:    43.6 /    82.5 /   144.1 |    22.9 /    72.2 /   158.7
  period 1:   191.2 /   286.8 /   371.5 |   181.2 /   253.9 /   307.0
  period 2:   323.0 /   462.8 /   561.5 |   322.6 /   479.4 /   583.9
  period 3:   522.0 /   698.3 /   878.3 |   520.3 /   695.9 /   872.0
expected objective: stochastic 698250, mean-model 695934
value of the stochastic solution: at least 2316
cross-evaluation, k$ (row: schedule of realization m, column: realization s)
[[875 654 676 706 899 711 535 712 550 800]
 [845 668 686 688 885 700 535 698 545 816]
 [822 656 703 694 892 711 535 712 547 810]
 [854 641 674 716 894 699 532 715 552 799]
 [853 645 675 710 905 700 532 721 551 803]
 [802 625 671 666 856 726 518 709 516 728]
 [831 656 693 694 894 702 541 717 545 807]
 [772 618 670 702 877 648 512 731 547 775]
 [839 639 673 700 887 696 526 708 558 811]
 [780 625 682 672 844 685 513 697 540 823]]
wait-and-see 724617, value of perfect information at most 26367
```

The two schedules have close expected objectives. The stochastic schedule sends more copper to
the mill on average in periods 0, 1, and 3, and its worst cumulative NPV beats the mean-model
worst case in every period. Along each row of the matrix, NPV spans more than 300 k$ across the
realizations. Down each column, the 10 schedules differ by 103 k$ at most, so geology moves the
NPV more than the choice of schedule. The guide page is [Two-stage stochastic scheduling](../../guide/stochastic.md).

## The script

[Download risk_profiles.py](risk_profiles.py)

```python
--8<-- "examples/07-risk-profiles/risk_profiles.py"
```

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
optimum, so the difference is a lower bound, and it can be negative. The wait-and-see value averages, over the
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
  period 0:    10.0 /    12.4 /    14.0 |    10.0 /    12.4 /    14.0
  period 1:    12.0 /    13.1 /    14.0 |    12.0 /    13.1 /    14.0
  period 2:    10.0 /    11.4 /    12.0 |    10.0 /    11.5 /    12.0
  period 3:    10.0 /    10.0 /    10.0 |     9.0 /     9.9 /    10.0
mill copper (t)
  period 0:  5072.8 /  6380.8 /  8110.5 |  5072.8 /  6380.8 /  8110.5
  period 1:  6631.3 /  7747.9 /  9124.0 |  6631.3 /  7747.9 /  9124.0
  period 2:  4916.9 /  6367.8 /  7500.2 |  5195.3 /  6747.1 /  7733.2
  period 3:  5982.3 /  7389.2 /  8878.3 |  5431.1 /  7009.9 /  8956.3
cumulative NPV (k$)
  period 0:    98.4 /   159.3 /   248.9 |    98.4 /   159.3 /   248.9
  period 1:   250.7 /   361.2 /   525.8 |   250.7 /   361.2 /   525.8
  period 2:   388.8 /   513.5 /   670.2 |   397.7 /   528.3 /   739.5
  period 3:   534.6 /   712.1 /   900.7 |   535.1 /   712.9 /   899.5
expected objective: stochastic 712059, mean-model 712855
value of the stochastic solution: at least -796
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
wait-and-see 724617, value of perfect information at most 12558
```

The two schedules agree in periods 0 and 1 and differ by 0.1% in expected objective. The move
search stopped 796 below the mean-model schedule, so the lower bound says nothing here. Pass
`threshold=2000` to both `schedule` calls and branch and bound proves the same optimum, 712 966, for
the two models: on this section the stochastic solution adds no value. Along each row of the matrix, NPV spans more than 300 k$ across the
realizations. Down each column, the 10 schedules differ by 103 k$ at most, so geology moves the
NPV more than the choice of schedule. The guide page is [Two-stage stochastic scheduling](../../guide/stochastic.md).

## The script

[Download risk_profiles.py](risk_profiles.py)

```python
--8<-- "examples/07-risk-profiles/risk_profiles.py"
```

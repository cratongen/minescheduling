# Short-term and period tables

This example builds a two-year block schedule of a seeded section, then splits each year into
12 months under a shovel rate and a crusher rate. The crusher works 20% of month 4 for
maintenance. The blocks reach the short-term scheduler as a protocol kind `table` object. The
example then builds the period table and draws three figures. The asserts check that each
year's months mine that year's tonnes and metal, the crusher limit in month 4, precedence, and
that the discounted cash flow of the table equals the LP objective.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/06-shortterm-reports/shortterm_reports.py
```

## Output

```text
OpenPitScheduleResult(16/32 blocks mined over 2 periods, npv=656045, lp_upper_bound=703300, method='exact')
ShortTermScheduleResult(16/16 units mined over 24 buckets, objective=682617, lp_upper_bound=682617, method='lp')
    period  mined_tonnes  mill_tonnes  mill_cu_grade  cumulative_npv
0   Y1-M01      2340.000      1350.00       1.034470    54101.773405
1   Y1-M02      2340.000      1350.00       0.999431   105261.687840
2   Y1-M03      2340.000      1350.00       0.939189   151728.813824
3   Y1-M04       990.000       270.00       1.633488   169743.944520
4   Y1-M05      2340.000      1350.00       0.942657   215722.267676
5   Y1-M06      2340.000      1350.00       0.942657   261337.101695
6   Y1-M07      2160.000      1350.00       0.911442   304779.307876
7   Y1-M08      2160.000      1350.00       0.911442   347878.074606
8   Y1-M09      1479.375      1350.00       0.739791   380252.820445
9   Y1-M10      1575.000      1350.00       0.705204   409865.990647
10  Y1-M11      1535.625      1316.25       0.705204   438510.572637
11  Y1-M12         0.000         0.00            NaN   438510.572637
12  Y2-M01      2340.000      1350.00       0.669797   463718.813671
13  Y2-M02      2340.000      1350.00       0.669797   488727.766840
14  Y2-M03      2340.000      1350.00       0.669797   513539.007650
15  Y2-M04      2340.000      1350.00       0.669797   538154.099146
16  Y2-M05      2340.000      1350.00       0.669797   562574.592019
17  Y2-M06      1800.000      1350.00       0.593334   582906.210805
18  Y2-M07      1350.000      1350.00       0.529616   599856.248906
19  Y2-M08      1350.000      1350.00       0.529616   616672.285715
20  Y2-M09      1350.000      1350.00       0.529616   633355.380601
21  Y2-M10      1350.000      1350.00       0.529616   649906.584558
22  Y2-M11      1350.000      1350.00       0.529616   666326.940271
23  Y2-M12      1350.000      1350.00       0.529616   682617.482183
```

Month 4 mines 990 t against 2340 t in a full month, because the crusher runs 20% of the time.
Month 12 of the first year is idle: the year's blocks are done by month 11. The guide pages are
[Short-term scheduling](../../guide/shortterm.md) and
[Period tables and plots](../../guide/period-tables-plots.md).

![Tonnes per destination and mill head grade by month](tonnage_grade.png)

![Cumulative NPV and the LP upper bound](cumulative_npv.png)

![Gantt bars of the short-term units](gantt.png)

## The script

[Download shortterm_reports.py](shortterm_reports.py)

```python
--8<-- "examples/06-shortterm-reports/shortterm_reports.py"
```

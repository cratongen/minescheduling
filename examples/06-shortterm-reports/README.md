# Short-term and reports

This example disaggregates the first two years of the 3D Cordillera Cu-Au porphyry
(`ms.datasets.porphyry_cu_au(scale="stochastic", n_periods=2)`, `18 Mt/yr`) into 24
monthly buckets under an `AvailabilityCalendar` with a planned `25%` crusher reline in
`Y1-M04`, asserting exact annual tonnage and metal reconciliation and rendering the
companion 24-month underground Gantt.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/06-shortterm-reports/shortterm_reports.py
```

## Output

```text
OpenPitScheduleResult(259/600 blocks mined over 2 periods, npv=4.07202e+08, lp_upper_bound=4.46595e+08, method='heuristic')
ShortTermScheduleResult(259/259 units mined over 24 buckets, objective=4.27508e+08, lp_upper_bound=4.27508e+08, method='lp')
   period  mined_tonnes    mill_tonnes  mill_cu_grade  cumulative_npv
0  Y1-M01     2017629.0  482421.877958       0.916672    2.029267e+07
1  Y1-M02     2017629.0  482421.877958       0.916672    4.045571e+07
2  Y1-M03     2017629.0  482421.877958       0.916672    6.048993e+07
3  Y1-M04     2017629.0  317589.750000       1.186078    7.802563e+07
4  Y1-M05     2017629.0  556995.732918       0.856020    9.923340e+07
```

During the `Y1-M04` crusher reline, mill feed steps down from `482 kt` to `318 kt` while
preferentially routing higher-grade `1.19% Cu` ore to preserve monthly cash flow, and
every parent year reconciles to `1e-7`. The guide page is
[Short-term scheduling](../../guide/shortterm.md).

![Monthly tonnage and copper head grade across the Y1-M04 crusher reline](tonnage_grade.png)

![Short-term cumulative discounted cash flow](cumulative_npv.png)

![Companion 24-month underground Gantt](gantt.png)

## The script

[Download shortterm_reports.py](shortterm_reports.py)

```python
--8<-- "examples/06-shortterm-reports/shortterm_reports.py"
```

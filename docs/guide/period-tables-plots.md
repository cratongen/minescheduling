# Period tables and plots

`summarize_period_schedule` turns any schedule into one table of tonnes, grades, metal,
stockpiles and cash flow per period. `activity_gantt_table` gives the Gantt bars of an
underground or short-term schedule, and `minescheduling.plot` draws both with matplotlib.

## Period tables

`summarize_period_schedule` turns any schedule into a `PeriodReport`, protocol kind
`table` with one row per period or bucket. It reads `OpenPitScheduleResult`,
`StockpileScheduleResult`, `UndergroundStrategicScheduleResult`,
`ShortTermScheduleResult`, and `StochasticScheduleResult` (pass its `destinations`; the
report adds the P10, P50, and P90 of cumulative discounted cash flow, of each stockpile's
inflow, reclaim, and closing tonnes, and the period CVaR). Columns cover mined, ore, and waste tonnes, tonnes and head grade per
destination, mined and recovered metal, stockpile inflow, reclaim, and closing tonnes
per pile and per grade bin, cash flow, discounted cash flow, cumulative NPV, and the LP
upper bound. The summary checks mass, metal, and stockpile inventory balances to 1e-9
relative and raises `SolverError` when they fail.

`activity_gantt_table` gives one bar per activity (`activity`, `kind`, `level`, `start`,
`finish`) for underground activity and strategic schedules and for short-term units.

Every table exports with `to_pandas`, `to_polars`, `to_pyarrow`, and
`__arrow_c_stream__`, and every result supports `to_json`, `from_json`, and pickling.

## Plots

`minescheduling.plot` needs `pip install "minescheduling[plot]"`. Each function takes
`ax=None` and returns `(fig, ax)`:

- `plot_period_tonnage_grade`: stacked tonnes per destination with a head-grade line.
- `plot_stockpile_inventory`: closing tonnes per pile, or per bin with `by_bin=True`.
- `plot_cumulative_npv`: cumulative NPV, the P10 to P90 band when present, and the bound.
- `plot_underground_gantt`: the Gantt bars coloured by kind.

## Try it

```python
import minescheduling as ms

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=40.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
res = ms.schedule_openpit_dbs(
    arcs,
    ms.Horizon([1.0] * T, discount_rate=0.10),
    destinations,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)],
    block_model=model,
    seed=7,
)
report = ms.summarize_period_schedule(res)
print(report)
print(report.to_pandas()[["period", "mined_tonnes", "mill_tonnes", "mill_cu_grade", "cumulative_npv"]].round(2))
```

```text
PeriodReport(3 periods, columns=['period', 'period_index', 'duration_years', 'discount_factor', 'mined_tonnes', 'ore_mined_tonnes', 'waste_mined_tonnes', 'mill_tonnes', 'waste_tonnes', 'mill_cu_grade', 'mined_cu_metal', 'recovered_cu_metal', 'cash_flow', 'discounted_cash_flow', 'cumulative_npv', 'lp_upper_bound'])
  period  mined_tonnes  mill_tonnes  mill_cu_grade  cumulative_npv
0     P1       29700.0      16200.0           0.58        67615.07
1     P2       29700.0       8100.0           0.90       150591.37
2     P3       24300.0      10800.0           0.52       164886.26
```

Draw the tonnage bars with the mill head grade, and the cumulative NPV against the LP bound:

```python
import matplotlib

matplotlib.use("Agg")
from minescheduling import plot

fig, ax = plot.plot_period_tonnage_grade(report)
fig2, ax2 = plot.plot_cumulative_npv(report)
print(type(ax).__name__, ax.get_xlabel(), ax.get_ylabel())
```

```text
Axes period tonnes
```

The [06-shortterm-reports example](../examples/06-shortterm-reports/README.md) shows the three
figures of a monthly schedule.

# Short-term scheduling and reports

`schedule_shortterm` disaggregates long-term period plans into calendar buckets (months, weeks,
or shifts) under equipment rates and maintenance shutdowns while reconciling every parent
period. `summarize_period_schedule`, `activity_gantt_table`, and `minescheduling.plot` turn any
schedule into checked period tables, Gantt bars, and Matplotlib figures.

## Short-term calendar model

You pass three operational inputs to `schedule_shortterm`:

- `AvailabilityCalendar`: bucket labels, bucket hours $H_b$, parent long-term period index per
  bucket, annual discount rate, and per-resource availability $\alpha_{b,e} \in [0, 1]$
  (resources omitted from the dict default to availability `1.0`).
- `EquipmentRateLimit`: hourly rate $R_e$ and fleet count $K_e$ capping `total_tonnes`,
  `destination_tonnes:<dest>`, `attribute:<attr>`, `dev_metres`, or `backfill_m3`. Note that
  `attribute:<attr>` sums the raw extensive per-unit value `attr[p]` (such as total truck hours
  per polygon) without multiplying by `tonnes`.
- `ParentPeriodTarget`: one entry per long-term period listing which units belong to that
  parent period, plus optional destination tonnage or metal equalities.

Let $y_{p,b}$ be the cumulative fraction of unit `p` mined by the end of bucket `b`, and
$w_{p,d,b}$ the fraction sent to destination `d`. The solver maximizes discounted bucket cash
flow net of soft blending penalties:

$$\sum_b \delta_b \Big(\sum_{p,d} v_{p,d}\, w_{p,d,b} - \text{soft blending penalties}_b\Big), \qquad \delta_b = (1 + r)^{-\sum_{k \le b} H_k / 8766}$$

subject to routing $\sum_d w_{p,d,b} = y_{p,b} - y_{p,b-1}$, parent-period bucket windows,
precedence $y_{p,b} \le y_{q,b-\text{lag}}$, strict reconciliation ($y_{p,\text{last}} = 1$ for
every unit in a strict parent target), equipment caps
$\sum \text{consumption} \cdot w \le H_b \alpha_{b,e} K_e R_e$, head-grade blending bounds,
and parent equalities. Units outside every parent mask stay optional and may mine in any bucket.

With `allow_partial_polygons=True` (default), units split across buckets and simplex solves the
LP to optimality (`method == "lp"`). Set `allow_partial_polygons=False` to force whole-unit
bucket assignments via branch and bound capped by `node_limit`.

Before solving, `schedule_shortterm` verifies whether each strict parent period's bucket hours
can cover its units' resource demand. Any shortfall raises `InfeasibleSchedule` naming `.row`,
`.period`, `.required`, and `.available`. Infeasibility inside the LP triggers an elastic
diagnostic naming the worst violated row.

## Period reports and Gantt tables

`summarize_period_schedule` converts any `OpenPitScheduleResult`, `StockpileScheduleResult`,
`UndergroundStrategicScheduleResult`, `ShortTermScheduleResult`, or `StochasticScheduleResult`
(pass `destinations=` for stochastic results) into a `PeriodReport` (protocol kind `table`, one
row per period or bucket). Columns include:

- Period label, duration, and discount factor.
- Mined, ore, and waste tonnes, plus per-destination tonnes and head grades.
- Mined and recovered metal, plus stockpile inflow, reclaim, and closing tonnes per pile and
  per grade bin.
- Cash flow, discounted cash flow, cumulative NPV, and `lp_upper_bound`.
- For stochastic schedules: P10, P50, P90, min, mean, and max quantiles of cumulative NPV, ore
  tonnes, and stockpile flows, plus period CVaR.

`summarize_period_schedule` checks mass, metal, and stockpile inventory closure to `1e-9`
relative tolerance (`report.balance_error`) and raises `SolverError` on any mismatch.

`activity_gantt_table` builds a `Table` of Gantt bars (`activity`, `kind`, `level`, `start`,
`finish`) from underground activity, underground strategic, or short-term schedules. Every
table exports through `__arrow_c_stream__`, `to_pandas()`, `to_polars()`, and `to_pyarrow()`.

## Matplotlib plots

Install Matplotlib with `pip install "minescheduling[plot]"` and import
`from minescheduling import plot`. Each helper accepts `ax=None` and returns `(fig, ax)`:

- `plot_period_tonnage_grade(report)`: stacked destination tonnes with a mill head-grade line.
- `plot_stockpile_inventory(report, by_bin=False)`: closing stockpile tonnes per pile or bin.
- `plot_cumulative_npv(report)`: cumulative NPV, P10 to P90 band when present, and LP bound.
- `plot_underground_gantt(result)`: horizontal Gantt bars coloured by activity kind.

## Try it

Disaggregate six grade-control polygons across two quarters (six months) with a 50% crusher
shutdown in month 2:

```python
import minescheduling as ms
import numpy as np


class Polygons:
    """Six grade-control polygons as a protocol kind 'table' object."""

    def __minetypes__(self):
        return {
            "protocol": 1,
            "kind": "table",
            "columns": {
                "x": np.arange(6) * 10.0,
                "y": np.zeros(6),
                "z": np.zeros(6),
                "tonnes": np.full(6, 3000.0),
                "cu": np.array([0.9, 1.4, 0.3, 1.1, 0.2, 0.8]),
            },
        }


calendar = ms.AvailabilityCalendar(
    ["M1", "M2", "M3", "M4", "M5", "M6"],
    [730.0] * 6,
    [0, 0, 0, 1, 1, 1],
    resource_availability={"crusher": [1.0, 0.5, 1.0, 1.0, 1.0, 1.0]},
    discount_rate_annual=0.1,
)
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
limits = [
    ms.EquipmentRateLimit("shovel", "total_tonnes", 5.0),
    ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 4.0),
]
quarter = np.array([0, 0, 0, 1, 1, 1])
targets = [ms.ParentPeriodTarget(q, quarter == q) for q in (0, 1)]
res = ms.schedule_shortterm(
    [[1, 0], [4, 3]], calendar, destinations, limits, polygons_table=Polygons(), parent_targets=targets
)
print(res)
print(np.round(res.destination_tonnes), "t per destination and month")
print(f"worst balance error {res.verify():.0e}")
```

```text
ShortTermScheduleResult(6/6 units mined over 6 buckets, objective=494359, lp_upper_bound=494359, method='lp')
[[2920. 1460. 2920. 2920. 2920.  160.]
 [   0.  970.  730.    0.    0. 3000.]] t per destination and month
worst balance error 0e+00
```

Summarize an open-pit schedule into a `PeriodReport` and render period tonnage and NPV plots:

```python
import matplotlib

matplotlib.use("Agg")
from minescheduling import plot

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
op_dests = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=40.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
op = ms.schedule_openpit_dbs(
    arcs,
    ms.Horizon([1.0] * T, discount_rate=0.10),
    op_dests,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)],
    block_model=model,
    seed=7,
)
report = ms.summarize_period_schedule(op)
print(report.to_pandas()[["period", "mined_tonnes", "mill_tonnes", "mill_cu_grade", "cumulative_npv"]].round(2))
fig, ax = plot.plot_period_tonnage_grade(report)
fig2, ax2 = plot.plot_cumulative_npv(report)
print(type(ax).__name__, ax.get_xlabel(), ax.get_ylabel())
```

```text
  period  mined_tonnes  mill_tonnes  mill_cu_grade  cumulative_npv
0     P1       29700.0      16200.0           0.58        67615.07
1     P2       29700.0       8100.0           0.90       150591.37
2     P3       24300.0      10800.0           0.52       164886.26
Axes period tonnes
```

See [Example 06: Short-term and reports](../examples/06-shortterm-reports/README.md) for a
24-month Cordillera porphyry disaggregation and companion Gantt figure.

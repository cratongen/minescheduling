# Short-term scheduling, period reports, and plots

## What it decides

`schedule_shortterm` takes the units a long-term schedule mines in each period
(polygons, bench blocks, or underground activities) and spreads them over calendar
buckets: months, weeks, or shifts. You give it an `AvailabilityCalendar` (bucket hours,
the parent long-term period of each bucket, and the working fraction of each resource),
`EquipmentRateLimit` rows, and one `ParentPeriodTarget` per long-term period. Under
strict reconciliation, the buckets of a parent period mine every unit of that period and
nothing else, so their tonnes and metal add up to the long-term plan.

## The model

With `y[p,b]` the cumulative fraction of unit `p` mined by the end of bucket `b` and
`w[p,d,b]` the fraction sent to destination `d` in bucket `b`, the schedule maximizes

$$\sum_b \delta_b \Big(\sum_{p,d} v_{p,d}\, w_{p,d,b} - \text{soft blending penalties}_b\Big)$$

where `v[p,d]` is the unit's value at the destination (from `DestinationRule`) and
`delta_b = (1 + r) ** (-(H_1 + ... + H_b) / 8766)` discounts the end of bucket `b`. The rows
are:

| Row | Equation |
|-----|----------|
| routing | `sum_d w[p,d,b] = y[p,b] - y[p,b-1]` |
| window | a unit of a parent target is mined only in that period's buckets |
| precedence | `y[p,b] <= y[q,b-lag]` for every arc `(p, q)` |
| strict reconciliation | `y[p, last bucket of the period] = 1` |
| equipment | `sum consumption * w <= H_b * alpha_{b,e} * K_e * R_e` |
| blending | head-grade bounds per bucket, hard or soft |
| parent targets | destination tonnes and processed metal of the period, as equalities |

`H_b` is the bucket's hours, `alpha` the resource's availability (1 for a resource the
calendar does not list), `K_e` the units at work, and `R_e` the hourly rate. A limit
measures `total_tonnes`, `destination_tonnes:<dest>`, `attribute:<attr>` (tonnes times
the attribute), `dev_metres`, or `backfill_m3` (unit attributes of those names). Units
outside every mask are optional and may go in any bucket.

With `allow_partial_polygons=True` (the default) units split across buckets and the
in-house simplex solves the LP to optimality. With `False` each unit goes to one bucket
and the in-house branch-and-bound solves the MIP; `node_limit` caps it and
`lp_upper_bound` then holds the proven bound. `arc_lag_buckets` sets a lag per arc, so
`1 + L` in MIP mode is a finish-to-start rule with `L` idle buckets.

## Errors that name the bottleneck

Before solving, the scheduler checks each strict parent period: when its units need more
of a resource than the period's buckets offer, it raises `InfeasibleSchedule` with
`row` (the resource), `period` (the parent period), and `required` and `available`. A
shutdown bucket (`alpha = 0`) counts as zero hours. When the shortfall only shows up
inside the LP, an elastic solve names the most violated row.

## Period reports

`summarize_period_schedule` turns any schedule into a `PeriodReport`, protocol kind
`table` with one row per period or bucket. It reads `OpenPitScheduleResult`,
`StockpileScheduleResult`, `UndergroundStrategicScheduleResult`,
`ShortTermScheduleResult`, and `StochasticScheduleResult` (pass its `destinations`; the
report adds the P10, P50, and P90 of cumulative discounted cash flow and the period
CVaR). Columns cover mined, ore, and waste tonnes, tonnes and head grade per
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

## Example

```python
--8<-- "examples/06-shortterm-reports/shortterm_reports.py"
```

## Performance

Not measured.

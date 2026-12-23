# Short-term scheduling

`schedule_shortterm` spreads the units of each long-term period over calendar buckets (months,
weeks or shifts) under equipment rates and an availability calendar, and reconciles the buckets
with their parent period.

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
measures `total_tonnes`, `destination_tonnes:<dest>`, `attribute:<attr>` (the raw extensive
per-unit value `attr[p]`, such as total truck hours per polygon, NOT multiplied by `tonnes`,
unlike `TargetDeviationRow`'s `attribute:<attr>` in `schedule_stochastic`), `dev_metres`, or
`backfill_m3` (unit attributes of those names). Units outside every mask are optional and may
go in any bucket.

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

## Try it

```python
import minescheduling as ms
import numpy as np


class Polygons:
    """Six grade-control polygons, as a protocol kind "table" object."""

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


# Six months in two quarters; the crusher stops for half of month 2.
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

The first row is the mill and the second the waste dump. The crusher works half of month 2, so
the mill takes 1460 t that month against 2920 t in a full month. The three polygons of each
quarter are mined inside that quarter's months.

The full script, with every invariant asserted, is the
[06-shortterm-reports example](../examples/06-shortterm-reports/README.md).

## Performance

Not measured.

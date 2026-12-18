# Invariant checks

Every scheduler checks its own answer before it returns, and every result can check it again
on demand. A broken rule raises `SolverError` and names the rule. A capacity that rounding
cannot meet raises `InfeasibleSchedule` and names the row.

## What each result checks

| Result | Method | What it rechecks |
| --- | --- | --- |
| `OpenPitScheduleResult` | `verify_balance()` | Mined tonnes and metal of each period against the destination totals, to 1e-9 relative. The scheduler also checks precedence and every capacity row before it returns, and with `bin_sequence` that every panel mines a prefix of its bins in one period or two consecutive ones. |
| `DumpScheduleResult` | `verify()` | Volume balance per source and period, flows only on open pairs, dump capacities, stockpile inventories that end empty, `full_by` deadlines, the lift order, and the haulage work. It returns the worst violation relative to the largest volume or capacity and raises above 1e-6. |
| `ReblockedUnits` | `verify_balance()` | Tonnes, value, and tonnes and attribute mass at each destination of every unit against its SMUs, to 1e-9 relative, and every SMU inside the lattice cell of its unit |
| `UnitRealizations` | `verify_balance()` | In every realization, tonnes and attribute mass at each destination and the value summed over the units against the sums over the SMUs, to 1e-9 relative |
| `StockpileScheduleResult` | `verify_balance()` | Bin mass and metal balances and the routing fractions, to 1e-9 relative |
| `UndergroundActivityScheduleResult` | `verify()` | Precedence and lags, rates, capacities, backfill and the NPV. It returns the largest `abs(sum_t progress - 1)` over scheduled activities. |
| `UndergroundStrategicScheduleResult` | `verify()` | Level order and access, fill after mining and inside the horizon, stope arcs with cure lags, development, hoisting and backfill limits, active levels and stopes, the routing balances, the NPV from its parts, and `npv <= lp_upper_bound` |
| `StochasticScheduleResult` | `verify()` | Routed tonnes against mined tonnes in every period and realization, the period terms against the objective, and `objective <= lp_upper_bound` |
| `ShortTermScheduleResult` | `verify()` | Unit windows, precedence with lags, completion of strict parent-period units, equipment limits (1e-6 relative, the solver's tolerance), hard blending bounds, parent-period targets, and mass and metal balances per bucket and per parent period (1e-9 relative) |
| `PeriodReport` | `balance_error` | The worst mass, metal or inventory balance error found while summarizing; above 1e-9 relative, `summarize_period_schedule` raises `SolverError` |

`verify_balance()` returns the worst relative balance error and `verify()` the worst
residual, so `assert res.verify() <= 1e-9` is the check the examples use.

## The LP bound

Each long-term scheduler reports `lp_upper_bound`, the value of an LP relaxation of its model,
next to the NPV or objective of the schedule. The schedule is feasible for the full model, so
its value can never exceed the bound. `gap_abs` and `gap_rel` give the distance. A model below the
exact threshold goes to branch and bound (`method == "exact"`), which proves the optimum unless
it stops at its node limit (`"exact_node_limit"`). Above the threshold you get a heuristic
schedule and a gap you can read.

## Check a schedule yourself

The checks are short in NumPy, so you can rerun them on any result:

```python
import minescheduling as ms
import numpy as np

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
period = res.period
mined = period[arcs[:, 0]] >= 0
pred = period[arcs[:, 1]][mined]
print("precedence holds:", bool(np.all((pred >= 0) & (pred <= period[arcs[:, 0]][mined]))))
table = res.period_table()
print("mining limit holds:", bool(np.all(table["mined_tonnes"] <= 30000.0 * (1 + 1e-9))))
mass = table["mill_tonnes"] + table["waste_tonnes"] - table["mined_tonnes"]
print("mass balance error:", float(np.abs(mass).max()))
print("NPV <= LP bound:", res.npv <= res.lp_upper_bound)
print("verify_balance() <= 1e-9:", res.verify_balance() <= 1e-9)
```

```text
precedence holds: True
mining limit holds: True
mass balance error: 0.0
NPV <= LP bound: True
verify_balance() <= 1e-9: True
```

## The acceptance tests

`python/tests/test_m1_openpit_dbs.py` to `test_m6_shortterm_reports.py` are the acceptance
checks of the six milestones. They compare each solver against an independent oracle on small
seeded cases:

- the exact open-pit branch against brute force over every schedule;
- the activity schedule against brute force over start periods and a hand-checked critical path;
- the cut-off DP against every threshold policy, and the bin edges against exhaustive
  enumeration;
- the strategic underground schedule against brute force over every stope mining and fill
  period and every level opening;
- per-period mass and metal balances recomputed in NumPy.

`mise run test` runs them with the Rust tests. Each example script asserts the same invariants
on its own data, and `mise run examples` reruns them all.

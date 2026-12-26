# Invariant checks and protocol

Every scheduler checks precedence, capacities, and mass balance before returning, and every
result exposes a method to recheck those invariants on demand. This page also documents the
`__minetypes__` version-1 protocol used to exchange block models, tables, and polylines across
the cratongen library family without shared imports.

## Self-checking result invariants

A broken internal invariant raises `SolverError` naming the violated rule. An unsatisfied hard
capacity, blending, or parent-period limit raises `InfeasibleSchedule` naming `.period`,
`.row`, and `.violation`.

| Result type | Check method | Verified invariants |
| --- | --- | --- |
| `OpenPitScheduleResult` | `verify_balance()` | Period mined tonnes and metal match destination totals to `1e-9` relative; solver also verifies precedence, capacities, and sequenced-bin prefixes |
| `DumpScheduleResult` | `verify()` | Source volume balance, open-pair routing, dump capacities, empty final stockpiles, `full_by` deadlines, lift precedence, and haulage work (raises above `1e-6`) |
| `ReblockedUnits` | `verify_balance()` | Unit tonnes, values, and per-destination attribute mass match constituent SMUs to `1e-9` relative |
| `UnitRealizations` | `verify_balance()` | Realization tonnes, attribute mass, and value sums match constituent SMUs to `1e-9` relative |
| `StockpileScheduleResult` | `verify_balance()` | Bin mass, metal, inventory closure, and routing fractions to `1e-9` relative |
| `UndergroundActivityScheduleResult` | `verify()` | Precedence and cure lags, advance rates, capacities, required backfill, NPV, and `abs(sum_t progress - 1)` |
| `UndergroundStrategicScheduleResult` | `verify()` | Level order and access, fill after mining inside horizon, stope cure lags, capacities, active levels and stopes, routing balance, and `npv <= lp_upper_bound` |
| `StochasticScheduleResult` | `verify()` | Routed tonnes match mined tonnes in every period and realization, period terms sum to objective, and `objective <= lp_upper_bound` |
| `TransitionStudyResult` | `verify()` | Pit, crown pillar, stope, and unmined rock tonnages partition the deposit and match OP and UG schedule totals |
| `ShortTermScheduleResult` | `verify()` | Bucket windows, precedence lags, strict parent completion, equipment limits (`1e-6` relative), hard blending bounds, parent targets, and mass/metal balance (`1e-9` relative) |
| `PeriodReport` | `balance_error` | Worst mass, metal, or inventory closure residual across periods (`summarize_period_schedule` raises `SolverError` above `1e-9`) |

Every strategic and stochastic solver also reports `lp_upper_bound`, `gap_abs`, `gap_rel`, and
`method` (`"exact"`, `"exact_node_limit"`, or `"heuristic"`). Because every returned schedule
is feasible for the full problem, its NPV or objective never exceeds `lp_upper_bound`.

## The `__minetypes__` protocol (version 1)

`minescheduling` imports no other cratongen library. Any object whose class implements
`__minetypes__()` returning a version-1 dict works directly, as does a plain Python dict with
the same keys or raw NumPy arrays.

### Inputs accepted

| Kind | Parameters | Keys read |
| --- | --- | --- |
| `block_model` | `block_model=` on open-pit, stockpile, stochastic, and short-term schedulers | `layout` (`"regular"` or `"masked"`), `origin`, `size`, `count`, `columns`, `units`, `crs`, `length_unit`; `index` for `"masked"` |
| `grid` | Same parameters | Treated as a `"regular"` `block_model` |
| `table` | `attributes=`, `polygons_table=`, `stope_table=`, `dev_table=`, `stope_attributes=` | Numeric `columns` with one row per block, polygon, stope, or segment |
| `polylines` | `dev_table=` on `schedule_underground_activities` | One feature per segment; missing `length_m` computes from polyline coordinates |

`minescheduling` does not read `mesh` objects directly. Clip solids into block fractions or
stope tables in `mineplanning` or `wireframes` before calling a scheduler.

### Outputs produced

| Kind | Producers |
| --- | --- |
| `table` | Every schedule result, `PeriodReport`, `activity_gantt_table`, and `Table` (also exports `__arrow_c_stream__`, `to_pandas()`, `to_polars()`, and `to_pyarrow()`) |
| `block_model` | `OpenPitScheduleResult.to_block_model(base)` returns a new dict adding `period`, `destination`, and `expected_extraction_time` without mutating `base` |

### Grid and conversion rules

- `origin` is the minimum corner of cell `(0, 0, 0)`, not its centre.
- Linear cell indices run `x` fastest, then `y`, then `z`: `p = ix + nx * (iy + ny * iz)`.
- 3D columns have shape `(nz, ny, nx)`. 1D columns of length `nx * ny * nz` follow linear order.
- Masked models list active linear indices in `index`, with one column value per active cell.
- Lengths must be metres (`length_unit`). Density must be `t/m3`, `g/cm3`, or unitless; `0` or
  `NaN` density marks zero-tonnage air blocks.
- Sub-blocked models, rotated grids, mismatched `crs`, and protocol versions other than `1`
  raise `InvalidInput`.
- Explicit array arguments override table columns of the same name.
- Stochastic realizations arrive as `(N, S)` arrays or block-model columns named `<attr>_0` to
  `<attr>_<S-1>`.

## Try it

Verify invariants independently in NumPy and round-trip a `__minetypes__` block model:

```python
import minescheduling as ms
import numpy as np

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])


class BlockModel:
    """Any object exposing __minetypes__() works interchangeably with a dict."""

    def __minetypes__(self):
        return model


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
    block_model=BlockModel(),
    seed=7,
)
period = res.period
mined = period[arcs[:, 0]] >= 0
pred = period[arcs[:, 1]][mined]
print("precedence holds:", bool(np.all((pred >= 0) & (pred <= period[arcs[:, 0]][mined]))))
table = res.period_table()
mass = table["mill_tonnes"] + table["waste_tonnes"] - table["mined_tonnes"]
print("mass balance error:", float(np.abs(mass).max()))
print("NPV <= LP bound:", res.npv <= res.lp_upper_bound)
print("verify_balance() <= 1e-9:", res.verify_balance() <= 1e-9)
out = res.to_block_model(model)
print(out["kind"], sorted(set(out["columns"]) - set(model["columns"])), out["columns"]["period"].shape)
```

```text
precedence holds: True
mass balance error: 0.0
NPV <= LP bound: True
verify_balance() <= 1e-9: True
block_model ['destination', 'expected_extraction_time', 'period'] (4, 1, 10)
```

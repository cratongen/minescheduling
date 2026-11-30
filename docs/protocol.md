# Protocol

minescheduling exchanges data with the other cratongen libraries through `__minetypes__`
dicts, version 1. It imports none of them. An object takes part when its type has a
`__minetypes__()` method that returns the dict. Where a function takes a block model, a plain
mapping with the same keys works too, and every input also accepts raw NumPy arrays.

## What minescheduling reads

| Kind | Where | What it reads |
| --- | --- | --- |
| `block_model` | `block_model=` of the open-pit, stockpile, stochastic and short-term schedulers | Layout `regular` or `masked`, `origin`, `size`, `count`, `columns`, `units`, `crs`, `length_unit`; `index` for a masked model |
| `grid` | the same arguments | Read as a regular `block_model` |
| `table` | `attributes=`, `polygons_table=`, `stope_table=`, `dev_table=`, `stope_attributes=` | Numeric `columns` of one row per block, polygon, stope or segment |
| `polylines` | `dev_table=` of `schedule_underground_activities` | One feature per development segment; without a `length_m` column, the length comes from the polyline coordinates |

minescheduling reads no `mesh` yet: pass stope solids as a `table` of tonnes and grades.

## What minescheduling writes

| Kind | Produced by |
| --- | --- |
| `table` | Every schedule result, `PeriodReport`, `activity_gantt_table` and `Table`. Each also has `__arrow_c_stream__`, `to_pandas`, `to_polars` and `to_pyarrow`. |
| `block_model` | `OpenPitScheduleResult.to_block_model(base)`: a new dict with the `period`, `destination` and `expected_extraction_time` columns added; `base` stays unchanged |

## The grid rule

- `origin` is the minimum corner of cell `(0, 0, 0)`, not its centre.
- The linear cell index runs x fastest, then y, then z: `p = ix + nx * (iy + ny * iz)`.
- A 3D column has shape `(nz, ny, nx)`. A 1D column of length `nx * ny * nz` works too, in
  the linear order above.
- A masked model lists its cells in `index` (linear indices), and its columns have one value per
  listed cell.

## Conversion rules

- Lengths are metres. Any other `length_unit` raises `InvalidInput`.
- Tonnes are density times cell volume. The density column must be in t/m3 or g/cm3 (or carry
  no unit). NaN or zero density marks air, which weighs nothing.
- A sub-blocked model raises `InvalidInput`: regularize it to parent blocks or SMUs first.
- A rotated model (`rotation` other than zero) raises `InvalidInput`.
- An attributes `table` whose `crs` differs from the block model's raises `InvalidInput` and
  names both.
- A protocol version other than 1 raises `InvalidInput`.
- Explicit arrays override table columns of the same name.
- Realizations for `schedule_stochastic` come as `(N, S)` arrays, or as block model columns
  named `<attr>_0` to `<attr>_<S-1>`. Categorical domains come as an `(N, S)` integer array
  with `domain_destinations`; -1, or a code outside that map, may go to any destination.

## Try it

```python
import minescheduling as ms
import numpy as np

model = ms.datasets.synthetic_section(4, 2, seed=0)
print(model["protocol"], model["kind"], model["layout"], model["count"], model["columns"]["cu"].shape)


class BlockModel:
    """Any object whose type has __minetypes__ works; the dict is the one above."""

    def __minetypes__(self):
        return model


arcs = ms.datasets.cone_arcs(model["count"])
horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
mill = ms.DestinationRule(
    "mill", "mill", metal_attribute="cu", recovery=0.9, net_price=40.0, processing_cost_per_t=12.0
)
waste = ms.DestinationRule("waste", "waste")
caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[11000.0, 11000.0])]
a = ms.schedule_openpit_dbs(arcs, horizon, [mill, waste], caps, block_model=BlockModel())
b = ms.schedule_openpit_dbs(arcs, horizon, [mill, waste], caps, block_model=model)
print(np.array_equal(a.period, b.period))
```

```text
1 block_model regular (4, 1, 2) (2, 1, 4)
True
```

The same dict gives the same schedule whether it arrives through an object or as a mapping.
The result is itself a `table`, and `to_block_model` hands the schedule back on the grid:

```python
d = a.__minetypes__()
print(d["kind"], list(d["columns"])[:6])
out = a.to_block_model(model)
print(out["kind"], sorted(set(out["columns"]) - set(model["columns"])), out["columns"]["period"].shape)
```

```text
table ['x', 'y', 'z', 'tonnes', 'value', 'period']
block_model ['destination', 'expected_extraction_time', 'period'] (2, 1, 4)
```

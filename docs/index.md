---
title: minescheduling
---

# minescheduling

<div class="ms-hero" markdown>

![minescheduling](brand/wordmark-black.svg#only-light){ width="372" }
![minescheduling](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="ms-pitch">Mine production scheduling for open pits and underground mines: pick the period each block, stope or activity is mined, route it to a destination, and read the LP upper bound next to the schedule's NPV.</p>

[Install](install.md){ .md-button .md-button--primary }
[Guide](guide/openpit-dbs.md){ .md-button }
[Examples](examples/01-openpit-dbs/README.md){ .md-button }

</div>

minescheduling is for mine planners who have a block model, a stope list or a development
network, and want a schedule they can check. You give it periods, destinations, capacities and
precedence. It returns the period of every unit, the tonnes and metal per period and destination,
the discounted cash flow, and an LP upper bound, so you can read how far the schedule sits from
the best one possible.

The core is Rust and the Python package is `import minescheduling as ms`. NumPy is the only
runtime dependency. The LP and MIP solvers are the pure-Rust crates of the mineplanning
workspace, with no C or C++ solver. Every randomized step takes a `seed`, and the same inputs
give the same schedule on any number of threads.

## Quick start

minescheduling is not on PyPI yet. Build it from a clone with mise ([Install](install.md)):

```sh
mise install
mise run py:build
```

Schedule a seeded open-pit section of 10 by 4 blocks over three years, with a mill, a waste dump
and a mining limit of 30 000 t a year:

```python
import minescheduling as ms

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 blocks above it
destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=40.0,
        processing_cost_per_t=12.0, mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)]
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
res = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=7)
print(res)
print(res.period.reshape(4, 10)[::-1])  # top bench first; -1 stays in place
print(f"gap {100 * res.gap_rel:.2f}%, balance error {res.verify_balance():.0e}")
```

```text
OpenPitScheduleResult(31/40 blocks mined over 3 periods, npv=164886, lp_upper_bound=166708, method='exact')
[[ 2  2  0  0  0  0  0  0  1  1]
 [-1  2  2  0  0  0  0  1  1  1]
 [-1 -1  2  2  1  0  1  1  1 -1]
 [-1 -1 -1  2  2  2  1  1 -1 -1]]
gap 1.09%, balance error 2e-16
```

The schedule mines 31 of the 40 blocks and leaves the deep flanks (-1) in place. No block is
mined before the three blocks above it. The NPV sits 1.09% below the LP upper bound, and the tonnes and metal of
every period close on the mined blocks.

## Areas

| Area | Functions | Guide | Example |
| --- | --- | --- | --- |
| Open-pit direct block scheduling and phases | `schedule_openpit_dbs`, `generate_schedule_phases`, `schedule_phase_benches`, `benchmark_designed_phases` | [guide](guide/openpit-dbs.md) | [01](examples/01-openpit-dbs/README.md), [11](examples/11-mining-direction/README.md), [12](examples/12-toposort-variants/README.md), [13](examples/13-restricted-milp/README.md) |
| Waste dump placement | `schedule_waste_dumps` | [guide](guide/openpit-dbs.md) | [09](examples/09-waste-dumps/README.md) |
| Reblocked units over SMU detail | `reblock_smus`, `schedule_reblocked_units`, `aggregate_smu_realizations`, `schedule_reblocked_stochastic` | [open pit](guide/openpit-dbs.md), [stochastic](guide/stochastic.md) | [10](examples/10-reblocked-units/README.md) |
| Underground activity scheduling | `schedule_underground_activities`, `colour_primary_secondary_stopes` | [guide](guide/underground-activity.md) | [02](examples/02-underground-activity/README.md) |
| Cut-off policy | `optimize_lane_cutoffs` | [guide](guide/cutoff-policy.md) | [03](examples/03-stockpiles-blending/README.md) |
| Stockpiles and blending | `stockpile_bin_edges`, `schedule_openpit_stockpiles_blending` | [guide](guide/stockpiles-blending.md) | [03](examples/03-stockpiles-blending/README.md), [12](examples/12-toposort-variants/README.md), [13](examples/13-restricted-milp/README.md) |
| Underground strategic scheduling | `schedule_underground_strategic` | [guide](guide/underground-strategic.md) | [04](examples/04-underground-strategic/README.md) |
| Two-stage stochastic scheduling | `schedule_stochastic`, `evaluate_fixed_schedule` | [guide](guide/stochastic.md) | [05](examples/05-stochastic/README.md), [07](examples/07-risk-profiles/README.md) |
| Short-term scheduling | `schedule_shortterm` | [guide](guide/shortterm.md) | [06](examples/06-shortterm-reports/README.md) |
| Period tables and plots | `summarize_period_schedule`, `activity_gantt_table`, `minescheduling.plot` | [guide](guide/period-tables-plots.md) | [06](examples/06-shortterm-reports/README.md) |
| Invariant checks | `verify` and `verify_balance` on every result | [guide](guide/invariant-checks.md) | every example |

## In the cratongen family

minescheduling imports no other cratongen library. Data crosses between them as plain
`__minetypes__` dicts (protocol version 1) or NumPy arrays, so you can pass the output of one
library to the next without a shared dependency.

- From `boitata` or `orebodies` it takes block models (kind `block_model`
  or `grid`) and equally probable grade realizations (one column per realization).
- From `transiograms` it takes categorical domain
  realizations for the stochastic scheduler, as `(N, S)` integer arrays.
- From `mineplanning` it takes pits, phases, stopes and development as kind `block_model`,
  `table` or `polylines`, or as arrays.
- It hands back every schedule and period summary as kind `table` (with
  `__arrow_c_stream__`), and a block schedule as a new kind `block_model` dict with
  `period`, `destination` and `expected_extraction_time` columns.

The grid rule is the same across the family: `origin` is the minimum corner of cell
`(0, 0, 0)`, x runs fastest and z slowest, and 3D columns have shape `(nz, ny, nx)`. The
[Protocol](protocol.md) page lists the kinds and keys minescheduling reads and writes.

## Where to go next

| Page | What it covers |
| --- | --- |
| [Install](install.md) | A build from a clone with mise, and the commands every change runs |
| [Guide](guide/openpit-dbs.md) | One page per area: the model, the solver, the inputs and outputs, and a run you can paste |
| [Protocol](protocol.md) | The `__minetypes__` kinds minescheduling reads and writes, and the rules it applies |
| [Examples](examples/01-openpit-dbs/README.md) | One page per example script, with its output and figures |
| [API reference](api/core.md) | Every public class and function, from the docstrings |
| [Brand](brand.md) | The mark, the palette and the type of this site |

Performance: not measured.

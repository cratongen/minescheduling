---
title: minescheduling
hide: [navigation, toc]
---

# minescheduling

<div class="ms-hero" markdown>

![minescheduling](brand/wordmark-black.svg#only-light){ width="372" }
![minescheduling](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="ms-pitch">Open-pit and underground mine production scheduling on a pure-Rust solver core. Choose when each block, stope, or activity is mined, route material to destinations and stockpiles, and read the LP upper bound beside the schedule NPV.</p>

<div class="ms-hero-actions" markdown>
[Install](install.md){ .md-button .md-button--primary }
[Guide](guide/openpit-dbs.md){ .md-button }
[Examples](examples/01-openpit-dbs/README.md){ .md-button }
[API](api/core.md){ .md-button }
</div>

</div>

## Start here

<ol class="bt-path" markdown>
<li markdown="block">**[Install](install.md)**

Install from PyPI with `pip install "minescheduling[plot]"` or build from source.
</li>
<li markdown="block">**[Guide](guide/openpit-dbs.md)**

Model formulations, solver pipelines, invariant checks, and the `__minetypes__` protocol across six domain pages.
</li>
<li markdown="block">**[Examples](examples/01-openpit-dbs/README.md)**

Seven runnable scripts with verified outputs and figures for open-pit, underground, stockpile, stochastic, short-term, and transition scheduling.
</li>
<li markdown="block">**[Case studies](case-studies/index.md)**

Three end-to-end mine planning studies on 3D deposits, from inputs and invariants to engineering decisions.
</li>
</ol>

## Quick start

Schedule a seeded 10 by 4 open-pit block section over three years with a mill, a waste dump,
and a 30 000 t/yr mining cap:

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

The schedule mines 31 of the 40 blocks and leaves the deep flanks (`-1`) in place. Every block
waits for the three blocks above it. The NPV sits 1.09% below the LP upper bound, and period
tonnes and metal close on the mined blocks.

## Modules

<div class="grid cards" markdown>

-   :material-pickaxe: **[Open-pit DBS and phases](guide/openpit-dbs.md)**

    ---

    Direct block scheduling, Bienstock-Zuckerberg LP bounds, pushback phases, bench panels, mining direction, waste dumps, and SMU reblocking.

-   :material-layers-triple-outline: **[Cut-off policy, stockpiles and blending](guide/stockpiles-blending.md)**

    ---

    Exact dynamic Lane cut-offs, grade-binned stockpiles, head-grade blending limits, and restricted MILPs.

-   :material-tunnel-outline: **[Underground scheduling](guide/underground.md)**

    ---

    Development-to-backfill activity scheduling with primary-secondary colouring and cure lags, plus multi-year strategic level opening.

-   :material-dice-multiple-outline: **[Two-stage stochastic scheduling](guide/stochastic.md)**

    ---

    Joint scheduling over grade realizations with recourse routing, period CVaR, fleet smoothing, risk profiles, and transition depth.

-   :material-calendar-clock-outline: **[Short-term scheduling and reports](guide/shortterm-reports.md)**

    ---

    Equipment availability calendars, parent-period reconciliation, period summary tables, Gantt tables, and Matplotlib plots.

-   :material-check-decagram-outline: **[Invariant checks and protocol](guide/invariants-and-protocol.md)**

    ---

    Self-checking `verify()` and `verify_balance()` methods on every result and zero-dependency `__minetypes__` data exchange.

</div>

## In the cratongen family

`minescheduling` imports no other cratongen library. You exchange data across the family as
plain `__minetypes__` version-1 dicts, Arrow streams, or NumPy arrays:

- Pass block models (`kind == "block_model"` or `"grid"`) and grade realizations from `boitata`
  or `orebodies`.
- Pass categorical domain realizations from `transiograms` as `(N, S)` integer arrays.
- Pass slope arcs, pits, phases, stopes, and development networks from `mineplanning` as
  `block_model`, `table`, or `polylines` dicts.
- Export every schedule summary as a `Table` (`kind == "table"`, with `__arrow_c_stream__`)
  and write open-pit block schedules back to a `block_model` dict.

Read [Invariant checks and protocol](guide/invariants-and-protocol.md) for exact dict keys and
grid rules.

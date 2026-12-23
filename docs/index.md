---
title: minescheduling
hide: [navigation, toc]
---

# minescheduling

<div class="ms-hero" markdown>

![minescheduling](brand/wordmark-black.svg#only-light){ width="372" }
![minescheduling](brand/wordmark-white.svg#only-dark){ width="372" }

<p class="ms-pitch">Open-pit and underground mine production scheduling on a pure-Rust solver core: pick the period each block, stope, or activity is mined, route it to a destination, and read the LP upper bound beside the schedule's NPV.</p>

<div class="ms-hero-actions" markdown>
[Get started](#start-here){ .md-button .md-button--primary }
[Examples](examples/01-openpit-dbs/README.md){ .md-button }
[API reference](api/core.md){ .md-button }
</div>

</div>

## Start here

<ol class="bt-path" markdown>
<li markdown="block">**[Install](install.md)**

Install from PyPI with `pip install "minescheduling[plot]"` or build from source.
</li>
<li markdown="block">**[Learning track](learn/01-scheduling-as-optimization.md)**

Five conceptual chapters from precedence DAGs and discounting to stochastic risk.
</li>
<li markdown="block">**[Quick tour](examples/01-openpit-dbs/README.md)**

From a seeded block section to a checked open-pit schedule and pushback phases.
</li>
<li markdown="block">**[Case studies](case-studies/index.md)**

Three complete mine planning studies, from inputs and invariants to decisions.
</li>
</ol>

## Quick start

Schedule a seeded open-pit section of 10 by 4 blocks over three years, with a mill, a waste dump,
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

The schedule mines 31 of the 40 blocks and leaves the deep flanks (`-1`) in place. No block is
mined before the three blocks above it. The NPV sits 1.09% below the LP upper bound, and the
tonnes and metal of every period close on the mined blocks.

## With a coding agent

Point your coding agent at the installed package and the guide pages so it reads exact
signatures, checks `verify()` or `verify_balance()` after every run, and uses the
`__minetypes__` protocol without guessing argument names:

```sh
mise run py:build
mise exec -- uv run --no-sync python -c "import minescheduling as ms; print(ms.__all__)"
```

## Modules

<div class="grid cards" markdown>

-   :material-school-outline: **[Learn](learn/index.md)**

    ---

    Five chapters of mine production scheduling from first principles, with animated diagrams, equations, and runnable code.

-   :material-sitemap-outline: **[Guide](guide/organization.md)**

    ---

    [How minescheduling is organized](guide/organization.md), [which page answers your question](guide/finder.md), and the [glossary](guide/glossary.md).

-   :material-book-open-page-variant-outline: **[Case studies](case-studies/index.md)**

    ---

    Three end-to-end studies: open-pit life-of-mine, underground mine-to-mill, and stochastic risk with transition depth.

-   :material-pickaxe: **[Open-pit DBS and phases](guide/openpit-dbs.md)**

    ---

    Direct block scheduling, Bienstock-Zuckerberg bounds, pushback phases, bench panels, mining direction, and TopoSort variants.

-   :material-dump-truck: **[Waste dumps and reblocking](examples/09-waste-dumps/README.md)**

    ---

    Landform waste dump placement (`schedule_waste_dumps`) and SMU-preserving reblocking (`reblock_smus`, `schedule_reblocked_units`).

-   :material-layers-triple-outline: **[Cut-offs, stockpiles and blending](guide/stockpiles-blending.md)**

    ---

    Lane cut-off policy by dynamic programming, grade-binned stockpiles, head-grade blending, and restricted MILPs.

-   :material-tunnel-outline: **[Underground scheduling](guide/underground-activity.md)**

    ---

    Development-to-stope activity scheduling, primary-secondary colouring, backfill cure lags, and strategic level opening.

-   :material-dice-multiple-outline: **[Two-stage stochastic and transition](guide/stochastic.md)**

    ---

    Scheduling across grade realizations with recourse routing, period CVaR, risk profiles, VSS, EVPI, and OP-to-UG transition depth.

-   :material-calendar-clock-outline: **[Short-term scheduling and reports](guide/shortterm.md)**

    ---

    Equipment availability calendars, parent-period reconciliation, period summary tables, Gantt tables, and `minescheduling.plot`.

-   :material-check-decagram-outline: **[Invariant checks and protocol](guide/invariant-checks.md)**

    ---

    Self-checking `verify()` and `verify_balance()` on every result, plus zero-dependency `__minetypes__` data exchange across the cratongen family.

</div>

## In the cratongen family

`minescheduling` imports no other cratongen library. Data crosses between them as plain
`__minetypes__` dicts (protocol version 1) or NumPy arrays, with NumPy as the only runtime
dependency:

- From `boitata` or `orebodies`, it accepts block models (`kind == "block_model"` or `"grid"`)
  and equally probable grade realizations.
- From `transiograms`, it accepts categorical domain realizations as `(N, S)` integer arrays.
- From `mineplanning`, it accepts pits, phases, stopes, and development networks as `block_model`,
  `table`, or `polylines` dicts.
- It returns every schedule summary as a `Table` (protocol `kind == "table"`, with
  `__arrow_c_stream__`) and block schedules as a new `block_model` dict.

See [Protocol](protocol.md) for the exact keys and grid rules (`origin` at minimum corner,
`x` fastest, `z` slowest, 3D arrays shaped `(nz, ny, nx)`).

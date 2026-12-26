<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cratongen/minescheduling/main/docs/brand/mark-white.svg">
    <img src="https://raw.githubusercontent.com/cratongen/minescheduling/main/docs/brand/mark-black.svg" alt="minescheduling" width="120">
  </picture>
</p>

<h1 align="center">minescheduling</h1>

<p align="center">
  Open-pit and underground mine production scheduling on a pure-Rust solver core.<br>
  <a href="https://cratongen.github.io/minescheduling/">Docs</a> ·
  <a href="https://cratongen.github.io/minescheduling/examples/01-openpit-dbs/">Examples</a> ·
  <a href="https://cratongen.github.io/minescheduling/api/core/">API</a>
</p>

<p align="center">
  <a href="https://github.com/cratongen/minescheduling/actions/workflows/ci.yml"><img src="https://github.com/cratongen/minescheduling/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/cratongen/minescheduling/actions/workflows/docs.yml"><img src="https://github.com/cratongen/minescheduling/actions/workflows/docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/cratongen/minescheduling/actions/workflows/release.yml"><img src="https://github.com/cratongen/minescheduling/actions/workflows/release.yml/badge.svg" alt="Release"></a>
  <a href="https://pypi.org/project/minescheduling/"><img src="https://img.shields.io/pypi/v/minescheduling" alt="PyPI"></a>
  <a href="https://github.com/cratongen/minescheduling/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-black.svg" alt="License: MIT"></a>
</p>

`minescheduling` schedules open-pit and underground mine production in Python on a pure-Rust solver core. You pass block models, stope tables, or realization arrays, and each solver returns a period schedule, its LP upper bound, and self-checking balance invariants.

Use `import minescheduling as ms` to solve six linked scheduling problems:

- Open-pit direct block scheduling, Bienstock-Zuckerberg LP bounds, pushback phases, bench panels, waste dump placement, and SMU-preserving reblocking.
- Dynamic Lane cut-off policies, grade-binned stockpiles, head-grade blending, and restricted MILPs.
- Underground activity scheduling with primary-secondary colouring and backfill cure lags, plus strategic multi-level opening.
- Two-stage stochastic scheduling over equally probable grade realizations with period CVaR, fleet smoothing, and open-pit to underground transition depth.
- Short-term calendar-bucket scheduling reconciled to parent long-term periods.
- Period summary tables, Gantt tables, and Matplotlib figures.

NumPy is the only required Python dependency. The optional `plot` extra adds Matplotlib. Data exchanges with other cratongen libraries use NumPy arrays, Arrow streams, and the `__minetypes__` version-1 dict protocol.

## Install

```sh
pip install minescheduling
pip install "minescheduling[plot]"
```

Prebuilt `cp311-abi3` wheels cover Linux (`x86_64` and `aarch64`, manylinux and musllinux), macOS (Intel and Apple Silicon), and Windows (`x64`) on Python 3.11 and newer. Read the [install guide](https://cratongen.github.io/minescheduling/install/) for source builds with [mise](https://mise.jdx.dev/) and the sibling `mineplanning` checkout layout.

## Quick start

Schedule a seeded 10 by 4 block section over three years under a 30 000 t/yr mining cap:

```python
import minescheduling as ms

T = 3
model = ms.datasets.synthetic_section(10, 4, seed=7)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T)]
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
res = ms.schedule_openpit_dbs(arcs, horizon, destinations, capacities, block_model=model, seed=7)
assert res.verify_balance() <= 1e-9
assert res.npv <= res.lp_upper_bound + 1e-6
print(res)
```

## Documentation and examples

- [Documentation site](https://cratongen.github.io/minescheduling/): guides, curated examples, case studies, and API reference.
- [Examples](https://github.com/cratongen/minescheduling/tree/main/examples): seven runnable scripts covering open-pit DBS and phases, underground activities, stockpiles and blending, strategic underground scheduling, stochastic scheduling, short-term reports, and transition depth.
- [Case studies](https://cratongen.github.io/minescheduling/case-studies/): three end-to-end mine planning studies on 3D deposits.

## Agent plugin

The repository ships a skill plugin for coding agents. It documents precedence arc direction, grid indexing, hard bounds, cure lags, and balance checks, and instructs the agent to read exact signatures from the installed package.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/minescheduling
/plugin install minescheduling@minescheduling
```

In [Codex](https://developers.openai.com/codex) and the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/minescheduling
codex plugin add minescheduling@minescheduling
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/minescheduling/tree/main/packaging/plugin
```

## License

MIT

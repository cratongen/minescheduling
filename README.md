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

`minescheduling` is a Rust-core, Python-exposed library for open-pit and underground mine production scheduling: direct block and phase-bench scheduling (Bienstock-Zuckerberg LP relaxation, TopoSort rounding, local-search repair), dynamic Lane cut-off policies, grade-binned stockpiles and blending, underground development and stope activity scheduling with primary/secondary colouring and backfill cure lags, strategic underground stope scheduling, two-stage stochastic scheduling over realizations with period CVaR, short-term calendar-bucket scheduling, and period tables and plots.

Imported as `import minescheduling as ms`, it uses pure-Rust solver crates shared with `mineplanning` at the Rust level, has NumPy as its only required Python dependency (optional `plot` extra for Matplotlib), and exchanges block models, grids, tables, meshes, and polylines through the `__minetypes__` protocol and NumPy arrays.

## Install

```sh
pip install minescheduling
```

Published on PyPI as `0.1.0` and imported as `import minescheduling as ms`. Wheels (`cp311-abi3`) cover Linux (x86_64 and aarch64, manylinux and musllinux), macOS (Intel and Apple Silicon), and Windows (x64) for Python >= 3.11. NumPy is the only required dependency; `pip install "minescheduling[plot]"` adds Matplotlib.

See the [install page](https://cratongen.github.io/minescheduling/install/) for source builds with [mise](https://mise.jdx.dev/), sibling `mineplanning` checkout layout, and verification tasks.

## Agent plugin

Without help, a coding agent guesses at `minescheduling` calls. The plugin gives it the library's rules (precedence arc orientation, grid convention, hard bounds, cure lags, balance checks) and tells it to read signatures from the installed package, so the code it writes matches your version. One plugin serves Claude, Codex, ChatGPT and Antigravity.

In [Claude Code](https://claude.com/claude-code):

```text
/plugin marketplace add cratongen/minescheduling
/plugin install minescheduling@minescheduling
```

In [Codex](https://developers.openai.com/codex), and from there in the ChatGPT desktop app:

```sh
codex plugin marketplace add cratongen/minescheduling
codex plugin add minescheduling@minescheduling
```

In [Antigravity](https://antigravity.google):

```sh
agy plugin install https://github.com/cratongen/minescheduling/tree/main/packaging/plugin
```

## Examples

The [examples folder](https://github.com/cratongen/minescheduling/tree/main/examples) holds 13 worked scripts covering open-pit DBS, underground activities, stockpiles and blending, strategic underground scheduling, stochastic scheduling, short-term buckets, reblocked units, and mining direction; the [docs render them with outputs and figures](https://cratongen.github.io/minescheduling/examples/01-openpit-dbs/).

## License

MIT

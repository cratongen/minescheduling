# Install

Install `minescheduling` from PyPI:

```sh
pip install minescheduling           # numpy is the only runtime dependency
pip install "minescheduling[plot]"   # adds matplotlib for schedules and Gantt plots
```

Prebuilt `cp311-abi3` wheels are published for Linux (`x86_64` and `aarch64`, manylinux and
musllinux), macOS (Intel and Apple Silicon), and Windows (`x64`) on CPython 3.11 and newer.

## From source

To build from a clone you need:

- [mise](https://mise.jdx.dev/), which installs the pinned Python (3.13 for development, 3.11 as
  the oldest supported) and uv from `mise.toml`.
- Rust through rustup. `rust-toolchain.toml` pins Rust 1.97.1, and rustup reads it.
- A checkout of `mineplanning` beside the minescheduling checkout. The Rust workspace takes the
  solver crates `mineplanning-core` and `mineplanning-solver` from `../mineplanning` by path:

```text
cratongen/
  mineplanning/      # the solver crates, read by path
  minescheduling/    # this repository
```

The Python package does not import `mineplanning`. Only the Rust build reads it.

## Build

In the minescheduling checkout:

```sh
mise install          # Python and uv from mise.toml
mise run py:build     # uv sync, then maturin develop --release into .venv
```

Then check the import:

```sh
mise exec -- uv run --no-sync python -c "import minescheduling as ms; print(ms.__version__)"
```

NumPy is the only runtime dependency. `minescheduling.plot` needs matplotlib, which the
development environment installs. In another environment, the `plot` extra adds it.

## Work on minescheduling

```sh
mise run build        # cargo build --workspace
mise run test         # cargo tests, maturin develop, pytest
mise run lint         # rustfmt --check, clippy -D warnings, ruff check and format --check
mise run verify       # lint, then test
mise run examples     # rerun every examples/NN-*/*.py script
```

`mise run verify` must pass before a change is done.

## Docs site

The site is MkDocs with the Material theme. The pages are in `docs/`, the navigation is in
`mkdocs.yml`, and the theme is `docs/brand/tokens.css` plus
`docs/stylesheets/minescheduling.css`.

```sh
mise run docs         # serve on http://127.0.0.1:8000 with live reload
mise run docs-build   # mkdocs build --strict into site/, then the theme check
```

Both tasks build the extension first, because the API pages read the package. A hook copies
each example page, its script and its committed figures from `examples/` into `docs/examples/`
before the build. The build never runs an example.

`.github/workflows/docs.yml` runs `mise run docs-build` on every push to `main` and by hand,
in `cratongen/minescheduling` only. The `cratongen` organization is on the free plan, which
serves GitHub Pages from public repositories only, so the deploy job is skipped while the
repository is private. Once the owner makes the repository public:

1. Open Settings, then Pages, and set Source to GitHub Actions.
2. Open Actions, then docs, then Run workflow on `main`. The site goes live at
   <https://cratongen.github.io/minescheduling/>.

The source is at <https://github.com/cratongen/minescheduling>.

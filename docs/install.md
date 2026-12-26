# Install

Install `minescheduling` from PyPI:

```sh
pip install minescheduling           # numpy is the only runtime dependency
pip install "minescheduling[plot]"   # adds matplotlib for schedule and Gantt plots
```

Prebuilt `cp311-abi3` wheels support Linux (`x86_64` and `aarch64`, manylinux and musllinux),
macOS (Intel and Apple Silicon), and Windows (`x64`) on CPython 3.11 and newer.

## Build from source

To build from a clone, install three prerequisites:

- [mise](https://mise.jdx.dev/), which installs the pinned Python versions (3.13 for
  development, 3.11 as the floor) and `uv` from `mise.toml`.
- Rust through `rustup`, which reads the toolchain pinned in `rust-toolchain.toml`.
- A sibling checkout of `mineplanning` beside `minescheduling`. The Rust workspace reads
  `mineplanning-core` and `mineplanning-solver` from `../mineplanning` by path:

```text
cratongen/
  mineplanning/      # solver crates read by path
  minescheduling/    # this repository
```

The Python package never imports `mineplanning`. Only the Rust build reads those crates.

Run these commands inside the `minescheduling` checkout:

```sh
mise install          # install Python and uv from mise.toml
mise run py:build     # run uv sync, then maturin develop --release into .venv
```

Verify the installed extension:

```sh
mise exec -- uv run --no-sync python -c "import minescheduling as ms; print(ms.__version__)"
```

## Development tasks

Run these `mise` tasks during development:

```sh
mise run build        # cargo build --workspace
mise run test         # cargo tests, maturin develop, pytest
mise run lint         # rustfmt --check, clippy -D warnings, ruff check and format --check
mise run verify       # run lint, then test
mise run examples     # rerun every examples/NN-*/*.py script
```

Run `mise run verify` before finishing a change.

## Documentation site

The documentation uses MkDocs with the Material theme. Source pages live in `docs/`,
navigation lives in `mkdocs.yml`, and styling lives in `docs/brand/tokens.css` and
`docs/stylesheets/minescheduling.css`.

```sh
mise run docs         # serve on http://127.0.0.1:8000 with live reload
mise run docs-build   # run mkdocs build --strict into site/, then test_docs_theme.py
```

Both tasks compile the extension first because `mkdocstrings` inspects the installed package.
`docs/hooks.py` copies each example page, script, and committed figure from `examples/` into
`docs/examples/` before the build. The docs build never executes example scripts.

`.github/workflows/docs.yml` runs `mise run docs-build` on every push to `main` and publishes
to <https://cratongen.github.io/minescheduling/>. The source repository lives at
<https://github.com/cratongen/minescheduling>.

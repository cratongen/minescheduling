"""The docs site: API coverage, example pages, and the code on the pages.

Every public name in `minescheduling.__all__` has a mkdocstrings entry on an API page. Every
example script has a page beside it that is in the site navigation, shows the script, and shows
the output the script prints. Every ``python`` block on the docs pages runs, and prints the
``text`` block that follows it.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import minescheduling as ms
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
pytestmark = pytest.mark.skipif(not (ROOT / "mkdocs.yml").is_file(), reason="needs the source checkout")

API_PAGES = sorted((DOCS / "api").glob("*.md"))
SCRIPTS = sorted((ROOT / "examples").glob("[0-9][0-9]-*/*.py"))
CODE_PAGES = sorted(
    p.relative_to(ROOT).as_posix()
    for p in [*DOCS.glob("*.md"), *(DOCS / "guide").glob("*.md")]
    if "```python" in p.read_text(encoding="utf-8")
)
BLOCK = re.compile(r"```(python|text)\n(.*?)\n```", re.DOTALL)
RUNNER = """
import contextlib, io, json, sys, traceback
blocks = json.load(sys.stdin)
ns = {"__name__": "__main__"}
results = []
for code in blocks:
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, "<doc>", "exec"), ns)
    except BaseException:
        results.append({"stdout": out.getvalue(), "error": traceback.format_exc(limit=3)})
        break
    results.append({"stdout": out.getvalue(), "error": None})
print(json.dumps(results))
"""


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"MPLBACKEND": "Agg"}


def _normalise(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def _nav() -> str:
    return (ROOT / "mkdocs.yml").read_text(encoding="utf-8")


def test_every_public_name_has_an_api_entry():
    documented = set()
    for page in API_PAGES:
        documented |= set(
            re.findall(r"^::: minescheduling\.(\w+)\s*$", page.read_text(encoding="utf-8"), re.MULTILINE)
        )
    missing = sorted(set(ms.__all__) - documented)
    assert not missing, f"public names with no ::: entry under docs/api: {missing}"
    unknown = sorted(documented - set(ms.__all__) - {"plot"})
    assert not unknown, f"API entries for names outside __all__: {unknown}"


def test_every_api_page_is_in_the_navigation():
    nav = _nav()
    for page in API_PAGES:
        assert f"api/{page.name}" in nav, page.name


def test_every_example_script_has_a_page_in_the_navigation():
    assert SCRIPTS
    nav = _nav()
    for script in SCRIPTS:
        page = script.parent / "README.md"
        assert page.is_file(), f"{script.relative_to(ROOT)} has no README.md page"
        text = page.read_text(encoding="utf-8")
        rel = script.relative_to(ROOT).as_posix()
        assert f'--8<-- "{rel}"' in text, f"{page.relative_to(ROOT)} does not show {rel}"
        assert f"examples/{script.parent.name}/README.md" in nav, f"{script.parent.name} is not in mkdocs.yml"
        for figure in re.findall(r"!\[[^]]*\]\(([^)]+\.png)\)", text):
            assert (script.parent / figure).is_file(), f"{page.relative_to(ROOT)} shows a missing {figure}"


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.parent.name)
def test_example_prints_the_output_its_page_shows(script, tmp_path):
    source = script.read_text(encoding="utf-8")
    for mod in ("pandas", "polars", "pyarrow"):
        if re.search(rf"\b(?:import {mod}|from {mod}\b|to_{mod}\()", source):
            pytest.importorskip(mod)
    page = (script.parent / "README.md").read_text(encoding="utf-8")
    shown = re.search(r"## Output\n\n```text\n(.*?)\n```", page, re.DOTALL)
    assert shown, f"{script.parent.name}/README.md has no Output block"
    alone = tmp_path / script.name
    shutil.copy2(script, alone)
    run = subprocess.run(
        [sys.executable, "-I", alone.name],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        env=_env(),
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert _normalise(run.stdout) == _normalise(shown.group(1))


def _pairs(page: str) -> list[tuple[str, str | None]]:
    pairs: list[tuple[str, str | None]] = []
    for kind, body in BLOCK.findall((ROOT / page).read_text(encoding="utf-8")):
        if kind == "python" and not body.startswith("--8<--"):
            pairs.append((body, None))
        elif kind == "text" and pairs and pairs[-1][1] is None:
            pairs[-1] = (pairs[-1][0], body)
    return pairs


@pytest.mark.parametrize("page", CODE_PAGES)
def test_documented_code_runs_and_prints_what_the_page_says(page, tmp_path):
    pairs = _pairs(page)
    assert pairs
    joined = "\n".join(code for code, _ in pairs)
    for mod in ("matplotlib", "pandas", "polars", "pyarrow"):
        if re.search(rf"\b(?:import {mod}|from {mod}\b|to_{mod}\()", joined):
            pytest.importorskip(mod)
    run = subprocess.run(
        [sys.executable, "-I", "-c", RUNNER],
        check=False,
        input=json.dumps([code for code, _ in pairs]),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=tmp_path,
        env=_env(),
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    results = json.loads(run.stdout.splitlines()[-1])
    assert len(results) == len(pairs)
    for (code, expected), got in zip(pairs, results, strict=True):
        assert got["error"] is None, f"{page}: block\n{code}\nraised\n{got['error']}"
        if expected is not None:
            assert _normalise(got["stdout"]) == _normalise(expected), f"{page}: block\n{code}"


def _sources() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "mkdocs.yml", *(ROOT / "examples").rglob("*.md")]
    files += [p for p in DOCS.rglob("*") if p.suffix in {".md", ".css", ".js", ".py", ".svg"}]
    with contextlib.suppress(FileNotFoundError):
        files += [p for p in (ROOT / "site").rglob("*") if p.suffix in {".html", ".css", ".js"}]
    skip = ("docs/examples/", "docs/design/")
    return [p for p in files if p.is_file() and not any(s in p.as_posix() for s in skip)]


def test_site_sources_and_built_site_have_no_em_dash():
    bad = []
    for path in _sources():
        if "\u2014" in path.read_text(encoding="utf-8", errors="replace"):
            bad.append(path.relative_to(ROOT).as_posix())
    assert not bad, bad

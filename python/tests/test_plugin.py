import functools
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import minescheduling as ms
import minescheduling.plot as ms_plot
import pytest

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "packaging" / "plugin"
SKILL_DIR = PLUGIN / "skills" / "minescheduling"
SKILL = SKILL_DIR / "SKILL.md"
CLAUDE = PLUGIN / ".claude-plugin" / "plugin.json"
PORTABLE = PLUGIN / "plugin.json"
CLAUDE_MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
CODEX_MARKETPLACE = ROOT / ".agents" / "plugins" / "marketplace.json"
FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
MD_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
SIBLING_MARKER = re.compile(r"^#\s*sibling:\s*(\w+)", re.MULTILINE)
BANNED_SLOP = re.compile(
    r"\b(additionally|crucial|delve|enhance|foster|landscape|pivotal|showcase|testament|underscore|vibrant|leverage|utilize|seamlessly)\b",
    re.IGNORECASE,
)

pytestmark = pytest.mark.skipif(not PLUGIN.is_dir(), reason="packaging/plugin not present")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def frontmatter() -> dict[str, str]:
    head = SKILL.read_text(encoding="utf-8").split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.splitlines())


def doc_files() -> list[Path]:
    files = [SKILL]
    refs = SKILL_DIR / "references"
    if refs.is_dir():
        files.extend(sorted(refs.glob("*.md")))
    return files


def all_doc_text() -> str:
    return "\n\n".join(path.read_text(encoding="utf-8") for path in doc_files())


def code_blocks() -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for path in doc_files():
        for idx, source in enumerate(FENCE.findall(path.read_text(encoding="utf-8"))):
            label = f"{path.name}[{idx}]:{source.splitlines()[-1][:36]}"
            blocks.append((label, source))
    return blocks


@functools.cache
def _can_import_isolated(pkg: str) -> bool:
    if pkg in sys.stdlib_module_names or pkg == "minescheduling":
        return True
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import {pkg}"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result.returncode == 0


def test_manifests_carry_the_library_version():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert {load(CLAUDE)["version"], load(PORTABLE)["version"]} == {version, ms.__version__}


def test_manifests_agree_on_what_the_plugin_is():
    claude, portable = load(CLAUDE), load(PORTABLE)
    for field in ("name", "description", "author", "homepage", "repository", "license", "keywords"):
        assert claude[field] == portable[field], field
    assert claude["name"] == "minescheduling"
    assert portable["extensions"]["com.openai"]["interface"]["longDescription"] == portable["description"]
    assert load(CLAUDE_MARKETPLACE)["plugins"][0]["description"] == portable["description"]
    assert (
        claude["license"]
        == tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["license"]
    )


def test_both_marketplaces_point_at_the_plugin_folder():
    claude = load(CLAUDE_MARKETPLACE)["plugins"]
    codex = load(CODEX_MARKETPLACE)["plugins"]
    assert [entry["name"] for entry in claude] == [entry["name"] for entry in codex] == ["minescheduling"]
    assert (ROOT / claude[0]["source"]).resolve() == PLUGIN.resolve()
    assert (ROOT / codex[0]["source"]["path"]).resolve() == PLUGIN.resolve()
    assert {"installation", "authentication"} <= set(codex[0]["policy"])
    assert codex[0]["category"]


def test_portable_manifest_stays_within_the_listing_limits():
    portable = load(PORTABLE)
    interface = portable["extensions"]["com.openai"]["interface"]
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert len(portable["suggestedPrompts"]) <= 3


def test_skill_frontmatter_and_length_budget():
    text = SKILL.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 400
    fields = frontmatter()
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    assert 0 < len(fields["description"]) <= 1024
    assert not set("<>") & set(fields["description"])


def test_skill_names_only_what_the_library_exports():
    text = all_doc_text()
    exported = {"__all__", *ms.__all__}
    missing = set()
    for name, attr in set(re.findall(r"\bms\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?", text)):
        if name not in exported or (attr and not hasattr(getattr(ms, name), attr)):
            missing.add(f"ms.{name}.{attr}" if attr else f"ms.{name}")
    for name in set(re.findall(r"\bms_plot\.([A-Za-z_]\w*)", text)):
        if name not in ms_plot.__all__:
            missing.add(f"ms_plot.{name}")
    assert missing == set()


def test_docs_cover_full_public_api():
    text = all_doc_text()
    missing_top = {sym for sym in ms.__all__ if not re.search(rf"\b{re.escape(sym)}\b", text)}
    missing_datasets = {sym for sym in ms.datasets.__all__ if not re.search(rf"\b{re.escape(sym)}\b", text)}
    missing_plot = {sym for sym in ms_plot.__all__ if not re.search(rf"\b{re.escape(sym)}\b", text)}
    assert missing_top == set()
    assert missing_datasets == set()
    assert missing_plot == set()


def test_docs_prose_hygiene_and_local_links():
    for path in doc_files():
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash in {path}"
        for ch in ("\u2018", "\u2019", "\u201c", "\u201d"):
            assert ch not in text, f"curly quote {ch!r} in {path}"
        slop = BANNED_SLOP.findall(text)
        assert slop == [], f"banned words {slop} in {path}"
        for target in MD_LINK.findall(text):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (path.parent / target.split("#", 1)[0]).resolve()
            assert resolved.is_file(), f"broken link {target!r} in {path}"


_BLOCKS = code_blocks()


@pytest.mark.parametrize(("label", "source"), _BLOCKS, ids=[label for label, _ in _BLOCKS])
def test_skill_block_runs(label, source):
    required = set(SIBLING_MARKER.findall(source)) | set(
        re.findall(r"^(?:import|from) (\w+)", source, re.MULTILINE)
    )
    for name in sorted(required):
        if not _can_import_isolated(name):
            pytest.skip(f"{name} is not installed in isolated Python")
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-I", "-c", source],
            check=False,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
        )
    assert result.returncode == 0, f"{label}\n{result.stderr[-2000:]}"

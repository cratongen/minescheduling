import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import minescheduling as ms
import pytest

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "packaging" / "plugin"
SKILL = PLUGIN / "skills" / "minescheduling" / "SKILL.md"
CLAUDE = PLUGIN / ".claude-plugin" / "plugin.json"
PORTABLE = PLUGIN / "plugin.json"
CLAUDE_MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
CODEX_MARKETPLACE = ROOT / ".agents" / "plugins" / "marketplace.json"
FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)

pytestmark = pytest.mark.skipif(not PLUGIN.is_dir(), reason="packaging/plugin not present")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frontmatter():
    head = SKILL.read_text(encoding="utf-8").split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.splitlines())


def skill_blocks():
    if not SKILL.is_file():
        return []
    return FENCE.findall(SKILL.read_text(encoding="utf-8"))


def test_manifests_carry_the_library_version():
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert {load(CLAUDE)["version"], load(PORTABLE)["version"]} == {version, ms.__version__}


def test_manifests_agree_on_what_the_plugin_is():
    claude, portable = load(CLAUDE), load(PORTABLE)
    for field in ("name", "description", "author", "homepage", "repository", "license"):
        assert claude[field] == portable[field], field
    assert claude["name"] == "minescheduling"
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


def test_skill_frontmatter_is_the_part_every_agent_accepts():
    fields = frontmatter()
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    assert 0 < len(fields["description"]) <= 1024
    assert not set("<>") & set(fields["description"])


def test_skill_names_only_what_the_library_exports():
    text = SKILL.read_text(encoding="utf-8")
    exported = {"__all__", *ms.__all__}
    missing = set()
    for name, attr in set(re.findall(r"\bms\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?", text)):
        if name not in exported or (attr and not hasattr(getattr(ms, name), attr)):
            missing.add(f"{name}.{attr}" if attr else name)
    assert missing == set()


def test_skill_has_no_em_dash():
    assert "\u2014" not in SKILL.read_text(encoding="utf-8")


@pytest.mark.parametrize("source", skill_blocks(), ids=lambda source: source.splitlines()[-1][:40])
def test_skill_block_runs(source):
    for name in set(re.findall(r"^(?:import|from) (\w+)", source, re.MULTILINE)):
        pytest.importorskip(name)
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-I", "-c", source],
            check=False,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
        )
    assert result.returncode == 0, result.stderr[-2000:]

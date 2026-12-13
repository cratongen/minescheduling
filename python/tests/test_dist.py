"""The built wheel and sdist in $MINESCHEDULING_DIST, as PyPI and a pip user see them.

``mise run dist:check`` builds them and runs this file; the regular suite
skips it because it needs the release build.
"""

import os
import sys
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
DIST = os.environ.get("MINESCHEDULING_DIST")

pytestmark = pytest.mark.skipif(not DIST, reason="needs MINESCHEDULING_DIST, set by mise run dist:check")


def one(pattern: str) -> Path:
    found = sorted(Path(DIST).glob(pattern))
    assert len(found) == 1, found
    return found[0]


def wheel_files() -> dict[str, bytes]:
    with zipfile.ZipFile(one("*.whl")) as wheel:
        return {name: wheel.read(name) for name in wheel.namelist()}


def test_wheel_is_one_abi3_wheel_from_python_3_11() -> None:
    assert "-cp311-abi3-" in one("*.whl").name


def test_wheel_ships_the_typed_package_and_licence() -> None:
    names = set(wheel_files())
    version = one("*.whl").name.split("-")[1]
    for name in (
        "minescheduling/py.typed",
        "minescheduling/_minescheduling.pyi",
        "minescheduling/__init__.py",
    ):
        assert name in names
    assert f"minescheduling-{version}.dist-info/licenses/LICENSE" in names


def test_wheel_metadata_is_complete() -> None:
    files = wheel_files()
    metadata = next(data for name, data in files.items() if name.endswith(".dist-info/METADATA"))
    message = Parser().parsestr(metadata.decode("utf-8"))
    project = PYPROJECT["project"]
    assert message["License-Expression"] == project["license"]
    assert message["Description-Content-Type"].startswith("text/markdown")
    assert message.get_payload().strip() == (ROOT / "README.md").read_text(encoding="utf-8").strip()
    urls = {value.split(",", 1)[0] for value in message.get_all("Project-URL")}
    assert urls == set(project["urls"])
    assert set(message.get_all("Classifier")) == set(project["classifiers"])
    assert message["Keywords"] and message["Author"]
    assert message.get_all("Requires-Dist")[0] == "numpy>=1.26"


def test_extension_is_stripped_and_carries_no_build_paths() -> None:
    files = wheel_files()
    extension = next(
        data
        for name, data in files.items()
        if name.startswith("minescheduling/_minescheduling.") and not name.endswith(".pyi")
    )
    for path in (str(Path.home()), str(ROOT), str(ROOT.parent / "mineplanning")):
        assert path.encode() not in extension, path
    if sys.platform.startswith("linux"):
        assert b".symtab" not in extension


def test_sdist_holds_what_a_source_build_needs() -> None:
    with tarfile.open(one("*.tar.gz")) as sdist:
        names = {name.split("/", 1)[1] for name in sdist.getnames() if "/" in name}
    for name in (
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "python/minescheduling/py.typed",
        "minescheduling/Cargo.toml",
        "minescheduling/Cargo.lock",
        "mineplanning/Cargo.toml",
        "mineplanning/crates/core/Cargo.toml",
        "mineplanning/crates/core/src/lib.rs",
        "mineplanning/crates/solver/Cargo.toml",
        "mineplanning/crates/solver/src/lib.rs",
    ):
        assert name in names, name

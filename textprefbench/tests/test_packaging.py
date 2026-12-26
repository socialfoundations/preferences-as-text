"""The wheel holds every module and the package data (model settings TOMLs, resources) and no other source file
(such as a module a stale build/ folder still holds), its extras and the command, and nothing of tests/ or tools/.
The sdist holds the same sources, the docs and the changelog, and no tests (MANIFEST.in: they need the repository).

The wheel and the sdist are $TEXTPREFBENCH_WHEEL and $TEXTPREFBENCH_SDIST (the CI build job sets them to what it
built), else built here from a copy of the source folder without build isolation; skipped when setuptools>=77 is
missing.
"""
from __future__ import annotations

import configparser
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "src" / "textprefbench"
EXTRAS = {"vllm", "api", "baselines", "link", "tags", "test", "all"}


def source_files() -> set[str]:
    """Every file of src/textprefbench as a wheel member name, whatever its type (so a data file that the package-data
    globs of pyproject.toml miss is missed by the wheel, not by this list); bytecode caches, hidden files (e.g.
    .DS_Store) and the files of hidden folders (tool caches such as .mypy_cache) left out."""
    return {f"textprefbench/{rel.as_posix()}" for rel in (path.relative_to(SOURCE) for path in SOURCE.rglob("*")
                                                          if path.is_file())
            if "__pycache__" not in rel.parts and rel.suffix != ".pyc"
            and not any(part.startswith(".") for part in rel.parts)}


def test_source_files_include_every_kind_of_file(tmp_path, monkeypatch):
    """A file in a new folder or with a new suffix is expected too."""
    source = tmp_path / "textprefbench"
    for rel in ("__init__.py", "llm/models/group/x.toml", "resources/words.txt", "__pycache__/a.cpython-311.pyc",
                "llm/.DS_Store", ".mypy_cache/3.11/cache.db", "llm/.cache/x.toml"):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        (source / rel).write_text("")
    monkeypatch.setattr(sys.modules[__name__], "SOURCE", source)
    assert source_files() == {"textprefbench/__init__.py", "textprefbench/llm/models/group/x.toml",
                              "textprefbench/resources/words.txt"}


def _needs_setuptools(variable: str) -> None:
    try:
        major = int(version("setuptools").split(".")[0])
    except PackageNotFoundError:
        major = 0
    if major < 77:
        pytest.skip(f"building needs setuptools>=77 (or set {variable})")


@pytest.fixture(scope="module")
def wheel(tmp_path_factory) -> zipfile.ZipFile:
    if given := os.environ.get("TEXTPREFBENCH_WHEEL"):
        return zipfile.ZipFile(given)
    _needs_setuptools("TEXTPREFBENCH_WHEEL")
    out = tmp_path_factory.mktemp("wheel")
    copy = shutil.copytree(PROJECT, out / "project", ignore=shutil.ignore_patterns(  # the build writes into it
        "tests", "__pycache__", "build", "dist", "*.egg-info", ".mypy_cache"))
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--quiet",
                    "--wheel-dir", str(out), str(copy)], check=True, capture_output=True, timeout=600,
                   env={**os.environ, "PIP_NO_INDEX": "1"})
    (path,) = out.glob("textprefbench-*.whl")
    return zipfile.ZipFile(path)


def test_package_data_in_wheel(wheel: zipfile.ZipFile):
    names = set(wheel.namelist())
    expected = source_files()
    assert any(not name.endswith(".py") for name in expected)  # the package data is among them
    assert {name for name in names if name.startswith("textprefbench/")} == expected  # none missing, none stale
    assert any(name.endswith("llm/models/default.toml") for name in names)
    assert any(name.endswith("llm/models/api/default.toml") for name in names)
    assert {name for name in names if name.startswith(("tests/", "tools/", "textprefbench/tests"))} == set()
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in names)


def test_wheel_metadata(wheel: zipfile.ZipFile):
    from textprefbench import __version__

    dist_info = next(name.split("/")[0] for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))
    metadata = Parser().parsestr(wheel.read(f"{dist_info}/METADATA").decode())
    assert metadata["Name"] == "textprefbench" and metadata["Version"] == __version__
    assert set(metadata.get_all("Provides-Extra")) == EXTRAS
    assert metadata["Requires-Python"] == ">=3.11"
    points = configparser.ConfigParser()
    points.read_string(wheel.read(f"{dist_info}/entry_points.txt").decode())
    assert points["console_scripts"]["textprefbench"] == "textprefbench.cli:main"
    assert f"{dist_info}/licenses/LICENSE" in wheel.namelist()


@pytest.fixture(scope="module")
def sdist(tmp_path_factory) -> list[str]:
    """The names of the files of the sdist, without its top folder."""
    if given := os.environ.get("TEXTPREFBENCH_SDIST"):
        path = Path(given)
    else:
        _needs_setuptools("TEXTPREFBENCH_SDIST")
        out = tmp_path_factory.mktemp("sdist")
        # tests/ is copied: the sdist must leave it out
        copy = shutil.copytree(PROJECT, out / "project", ignore=shutil.ignore_patterns(
            "__pycache__", "build", "dist", "*.egg-info", ".pytest_cache", ".mypy_cache"))
        done = subprocess.run([sys.executable, "-c", "import sys; from setuptools import build_meta; "
                               "print(build_meta.build_sdist(sys.argv[1]))", str(out)], cwd=copy, check=True,
                              capture_output=True, text=True, timeout=600)
        path = out / done.stdout.splitlines()[-1]
    with tarfile.open(path) as archive:
        return [member.name.split("/", 1)[1] for member in archive.getmembers() if member.isfile()
                and "/" in member.name]


def test_sdist_content(sdist: list[str]):
    """No tests or tools (they need the repository), the docs and the changelog."""
    names = set(sdist)
    assert {name for name in names if name.startswith(("tests/", "tools/"))} == set()
    assert {"README.md", "LICENSE", "CHANGELOG.md", "pyproject.toml"} <= names
    docs = {f"docs/{path.name}" for path in (PROJECT / "docs").glob("*.md")}
    assert docs and docs <= names
    expected = {f"src/{name}" for name in source_files()}
    assert {name for name in names if name.startswith("src/textprefbench/")} == expected
    assert not any("__pycache__" in name or name.endswith(".pyc") for name in names)

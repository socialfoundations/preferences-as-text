"""tools/make_link_reference.py: the `--reviews` folder must be a link output of this download and version, written
in the pinned environment, before its digests become the derived reference."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import fakes
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from textprefbench import data, fileio
from textprefbench._version import __version__
from textprefbench.link import tables

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_tpb_make_link_reference", PROJECT / "tools" / "make_link_reference.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """(benchmark, its MANIFEST.json.in SHA-256, a reviews folder that passes every check)."""
    bench = data.Benchmark(fakes.make_dataset_dir(tmp_path / "bench", datasets=["amazon_x"], linked=True))
    sha256 = fileio.sha256_file(bench.file(tables.MANIFEST_IN))
    folder = tmp_path / "reviews"
    folder.mkdir()
    pq.write_table(pa.table({"user_id": ["u"], "text": ["t"]}), folder / "amazon_x-test-reviews.parquet")
    (folder / tables.LINKED).write_text(json.dumps({"version": __version__, "manifest_in_sha256": sha256}))
    monkeypatch.setattr(tables, "check_strict_environment", lambda bench: [])
    return bench, sha256, folder


def test_a_folder_of_this_download_and_environment_is_taken(setup):
    bench, sha256, folder = setup
    tool.check_provenance(bench, folder, sha256)
    assert list(tool.derived_entries(folder)) == ["amazon_x/reviews/test"]


@pytest.mark.parametrize("change, message", [
    ({"manifest_in_sha256": "0" * 64}, "another benchmark revision"),
    ({"version": "0.0.1"}, "written by textprefbench 0.0.1"),
    (None, "holds no readable LINKED.json"),
])
def test_a_folder_of_another_download_or_version_is_refused(setup, change, message):
    bench, sha256, folder = setup
    path = folder / tables.LINKED
    if change is None:
        path.unlink()
    else:
        path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(SystemExit, match=message):
        tool.check_provenance(bench, folder, sha256)


def test_outside_the_pinned_environment_is_refused(setup, monkeypatch):
    bench, sha256, folder = setup
    monkeypatch.setattr(tables, "check_strict_environment", lambda bench: ["pandas 3.1.2 (needs 2.3.3)"])
    with pytest.raises(SystemExit, match=r"needs the pinned environment .*pandas 3.1.2"):
        tool.check_provenance(bench, folder, sha256)


def test_a_file_of_another_pyarrow_is_refused(setup, monkeypatch):
    _, _, folder = setup
    monkeypatch.setattr(pa, "__version__", "1.0.0")
    with pytest.raises(SystemExit, match="amazon_x-test-reviews.parquet was written by .*not the pinned"):
        tool.derived_entries(folder)


def test_build_checks_the_reviews_folder(setup):
    bench, sha256, folder = setup
    (folder / tables.LINKED).write_text("{}")
    current = {"manifest_in_sha256": sha256, "tables": {"x": {}}}
    with pytest.raises(SystemExit, match="another benchmark revision"):
        tool.build(bench, None, folder, current)

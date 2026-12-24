"""Link outputs against the private full rebuild (V2) and the upstream files. Counts and booleans only:
never print text or ids.

- $TEXTPREFBENCH_V2: its 96 tables verify against the package reference by content, and by size and SHA-256 too in
  the pinned environment of linking/requirements.txt.
- $TEXTPREFBENCH_RAW (a folder with the upstream files in amazon/ and goodreads/): each dataset of
  TEXTPREFBENCH_LINK_DATASETS (comma-separated, default goodreads_mystery_thriller_crime; "all" for the six) is
  rebuilt from it and verified (with --strict in the pinned environment), and its reviews are compared with the
  reference. The upstream files are linked into a temporary folder, so that nothing is written next to them. One
  Goodreads dataset takes about two minutes; all six read 128.5 GB: a cluster job.
"""
from __future__ import annotations

import os

import pytest

from textprefbench import data, datasets, identity, sources
from textprefbench.link import rebuild, tables

pytestmark = [pytest.mark.benchmark, pytest.mark.private]


def _datasets() -> list[str]:
    names = os.environ.get("TEXTPREFBENCH_LINK_DATASETS", "goodreads_mystery_thriller_crime")
    return list(datasets.DATASETS) if names == "all" else [name.strip() for name in names.split(",") if name.strip()]


def test_v2_verifies_by_content(benchmark_root, v2_root):
    counts = rebuild.verify(data.Benchmark(benchmark_root), v2_root)
    assert counts == {"tables": 96, "rows": 34_421_040, "missing": []}


def test_v2_verifies_by_sha256_in_the_pinned_environment(benchmark_root, v2_root):
    bench = data.Benchmark(benchmark_root)
    if problems := tables.check_strict_environment(bench):
        pytest.skip(f"needs the pinned environment ({'; '.join(problems)})")
    assert rebuild.verify(bench, v2_root, strict=True)["tables"] == 96


@pytest.mark.parametrize("dataset", _datasets())
def test_rebuild_from_upstream(benchmark_root, raw_root, tmp_path, dataset):
    bench = data.Benchmark(benchmark_root)
    listed = sources.Sources(bench)
    raw = tmp_path / "raw"
    for f in listed.files_for(dataset, "rebuild"):
        target = raw / listed.source_of(f) / f.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(raw_root / listed.source_of(f) / f.name)
    strict = not tables.check_strict_environment(bench)
    out = tmp_path / "out"
    rebuild.rebuild(bench, dataset, raw, out, strict=strict)
    assert rebuild.verify(bench, out, dataset, strict=strict) == {
        "tables": 16, "missing": [],
        "rows": sum(tables.reference(bench).tables[rel]["rows"] for rel in tables.reference(bench).of(dataset))}
    path = rebuild.reviews(bench, dataset, raw, out, strict=strict)
    derived = tables.reference(bench).derived[f"{dataset}/reviews/both"]
    assert identity.table_digest(path) == derived["digest"]

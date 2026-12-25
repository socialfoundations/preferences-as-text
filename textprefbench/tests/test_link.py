"""link/ on a synthetic download and its fake upstream files (the fixtures of link_fixtures.py, whose expected tables
are built independently of link/)."""
import json
import os
import shutil
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import fakes
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from link_fixtures import DATASETS, with_review_reference, write_reference

from textprefbench import data, datasets, fileio, hub, identity
from textprefbench.cli import data as cli_data
from textprefbench.errors import Incomplete, InputError, IntegrityError
from textprefbench.identity import table_digest
from textprefbench.link import keys, rebuild, reviews, tables

# --- fixtures --------------------------------------------------------------------------------------------------


def add_file_sha256(root, out):
    """Record the size and SHA-256 of the files under `out` as the reference of --strict (a pinned build)."""
    write_reference(root, {path.relative_to(out).as_posix(): {"bytes": path.stat().st_size,
                                                              "sha256": fileio.sha256_file(path)}
                           for path in out.glob("data/*/*/*/*.parquet")})


@pytest.fixture
def bench(linking):
    return data.Benchmark(linking.root)


@pytest.fixture(scope="module")
def rebuilt(linking, tmp_path_factory):
    """A full rebuild of both fake datasets (read only)."""
    pytest.importorskip("duckdb")  # the pool needs the [link] extra
    out = tmp_path_factory.mktemp("rebuilt") / "out"
    bench = data.Benchmark(linking.root)
    for ds in DATASETS:
        rebuild.rebuild(bench, ds, linking.raw, out)
    return out


# --- profile reviews ---------------------------------------------------------------------------------------------


def test_profile_reviews_do_not_depend_on_the_key_order(linking, bench, monkeypatch):
    """The output is train first and each row keeps its own public id, whatever order profile_rows has."""
    expected = reviews.profile_reviews(bench, "amazon_x", linking.raw)
    original = keys.profile_rows

    def test_first(bench, dataset, split=None):
        rows = original(bench, dataset, split)
        return pa.concat_tables([rows.filter(pa.compute.equal(rows["split"], part)) for part in ("test", "train")])

    monkeypatch.setattr(keys, "profile_rows", test_first)
    assert reviews.profile_reviews(bench, "amazon_x", linking.raw).equals(expected)


def test_profile_reviews(linking, bench, monkeypatch):
    for ds in DATASETS:
        table = reviews.profile_reviews(bench, ds, linking.raw)
        assert table.column_names == ["split", "user_id", "source_user_id", "position", "item_id", "source_item_id",
                                      "rating", "review_title", "review_text", "source_file", "source_line"]
        frame = table.to_pandas()
        assert list(frame.split.unique()) == ["train", "test"]
        for split in datasets.SPLITS:
            part = frame[frame.split == split]
            assert list(part.user_id.unique()) == list(bench.user_order(ds, split))  # full-benchmark order, public ids
            history = bench.history(ds, split)
            assert sorted(zip(part.user_id, part.item_id)) == sorted(zip(history.user_id, history.item_id))
        assert frame.review_text.str.len().gt(0).all()
        assert frame.review_title.notna().all() == ds.startswith("amazon")
        test = reviews.profile_reviews(bench, ds, linking.raw, "test")
        assert test.equals(table.filter(pa.compute.equal(table.column("split"), "test")).combine_chunks())
    history = bench.history

    def other_history(dataset, split):
        frame = history(dataset, split)
        return frame.assign(item_id=frame.item_id.iloc[::-1].to_numpy())

    monkeypatch.setattr(bench, "history", other_history)
    with pytest.raises(IntegrityError, match="do not match the profile histories"):
        reviews.profile_reviews(bench, "goodreads_x", linking.raw, "train")


# --- tasks -----------------------------------------------------------------------------------------------------


def test_rebuild_and_verify(linking, bench, rebuilt):
    for rel, table in linking.expected.items():
        assert table_digest(rebuilt / rel) == table_digest(table), rel
    counts = rebuild.verify(bench, rebuilt)
    assert counts == {"tables": 32, "rows": sum(t.num_rows for t in linking.expected.values()), "missing": []}
    marker = json.loads((rebuilt / tables.LINKED).read_text())
    assert marker["manifest_in_sha256"] == fileio.sha256_file(linking.root / tables.MANIFEST_IN)
    assert marker["tables"] == sorted(linking.expected)
    assert stat.S_IMODE((rebuilt / tables.LINKED).stat().st_mode) == 0o600
    for path in rebuilt.rglob("*"):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path
    assert not list(rebuilt.rglob("*.partial"))


def test_rerun_checks_and_keeps_files(linking, bench, rebuilt, tmp_path):
    out = shutil.copytree(rebuilt, tmp_path / "out")
    before = {path: path.stat().st_mtime_ns for path in out.rglob("*.parquet")}
    rebuild.rebuild(bench, "amazon_x", linking.raw, out)
    assert before == {path: path.stat().st_mtime_ns for path in out.rglob("*.parquet")}


def test_verify_refuses_a_missing_table(linking, bench, rebuilt, tmp_path):
    """An interrupted rebuild does not verify."""
    out = shutil.copytree(rebuilt, tmp_path / "out")
    rel = datasets.table_path("amazon_x", "interactions", "pool")
    (out / rel).unlink()
    for dataset in ("amazon_x", "all"):
        with pytest.raises(Incomplete, match=f"lacks 1 of the linked tables of {dataset} .first {rel}.: complete"):
            rebuild.verify(bench, out, dataset)
    assert rebuild.verify(bench, out, "amazon_x", partial=True)["missing"] == [rel]
    assert rebuild.verify(bench, out, "goodreads_x")["missing"] == []


def test_reviews_task(linking, bench, tmp_path, monkeypatch, review_digests):
    with_review_reference(monkeypatch, linking, review_digests)
    out = tmp_path / "out"
    path = rebuild.reviews(bench, "amazon_x", linking.raw, out, split="test")
    assert path == out / "amazon_x-test-reviews.parquet"
    table = pq.read_table(path)
    assert table_digest(table) == table_digest(reviews.profile_reviews(bench, "amazon_x", linking.raw, "test"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.name in json.loads((out / tables.LINKED).read_text())["tables"]
    assert rebuild.reviews(bench, "amazon_x", linking.raw, out, split="test") == path  # rerun: checked
    pq.write_table(table.slice(1), path.with_name("x.parquet"))
    os.replace(path.with_name("x.parquet"), path)
    with pytest.raises(IntegrityError, match="holds other reviews"):
        rebuild.reviews(bench, "amazon_x", linking.raw, out, split="test")
    reference = tables.reference(bench)
    wrong = tables.Reference(reference.manifest_in_sha256, None, reference.tables,
                             {"amazon_x/reviews/both": {"rows": 1, "digest": "tpb-table-v1:0"}})
    monkeypatch.setattr(tables, "reference", lambda bench: wrong)
    with pytest.raises(IntegrityError, match="differ from the reference"):
        rebuild.reviews(bench, "amazon_x", linking.raw, out)


def test_reviews_without_a_reference_with_strict(linking, bench, tmp_path, monkeypatch):
    """Without the package reference of this download (refused in content mode), `link reviews` runs with --strict."""
    monkeypatch.setattr(tables, "check_strict_environment", lambda bench: [])
    path = rebuild.reviews(bench, "amazon_x", linking.raw, tmp_path / "out", split="train", strict=True)
    assert table_digest(path) == table_digest(reviews.profile_reviews(bench, "amazon_x", linking.raw, "train"))


def test_files_private_while_written(linking, bench, tmp_path, monkeypatch):
    """A table being written is 0600 from its first byte, and an empty --out becomes 0700."""
    modes = []
    original = pq.write_table

    def write_table(table, where, **kwargs):
        modes.append(stat.S_IMODE(os.fstat(where.fileno()).st_mode))
        return original(table, where, **kwargs)

    monkeypatch.setattr(pq, "write_table", write_table)
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o755)
    previous = os.umask(0o022)
    try:
        rebuild.items(bench, "amazon_x", linking.raw, out)
    finally:
        os.umask(previous)
    assert modes == [0o600, 0o600]
    assert stat.S_IMODE(out.stat().st_mode) == 0o700


def test_tables_never_leave_the_output_through_a_link(linking, bench, tmp_path):
    """A link inside --out that leads out of it is refused before a table is written there."""
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    elsewhere.mkdir()
    rebuild.items(bench, "amazon_x", linking.raw, out)
    folder = out / datasets.table_path("goodreads_x", "item_text", "items")
    folder.parent.parent.mkdir(parents=True, exist_ok=True)
    folder.parent.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(InputError, match="leads out of .* through a symbolic link"):
        rebuild.items(bench, "goodreads_x", linking.raw, out)
    assert not list(elsewhere.iterdir())


# --- content and strict checks ---------------------------------------------------------------------------------


def test_verify_detects_changed_content(linking, bench, rebuilt, tmp_path):
    out = shutil.copytree(rebuilt, tmp_path / "out")
    rel = datasets.table_path("goodreads_x", "item_text", "items")
    frame = pd.read_parquet(out / rel)
    frame.loc[3, "text_full"] += " "
    (out / rel).unlink()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), out / rel)
    with pytest.raises(IntegrityError, match="differs from the reference .content digest.: delete it"):
        rebuild.verify(bench, out)
    with pytest.raises(IntegrityError, match="differs from the reference"):
        rebuild.items(bench, "goodreads_x", linking.raw, out)  # an existing file is checked, never overwritten
    (out / rel).unlink()
    rebuild.items(bench, "goodreads_x", linking.raw, out)
    assert rebuild.verify(bench, out)["tables"] == 32


def test_content_mode_ignores_writer_strict_does_not(linking, rebuilt, tmp_path, monkeypatch):
    root = shutil.copytree(linking.root, tmp_path / "bench")
    add_file_sha256(root, rebuilt)
    bench = data.Benchmark(root)
    out = shutil.copytree(rebuilt, tmp_path / "out")
    tables.record(out, tables.reference(bench))  # MANIFEST.json.in changed: mark the copy as built from it
    monkeypatch.setattr(tables, "check_strict_environment", lambda bench: [])
    assert rebuild.verify(bench, out, strict=True)["tables"] == 32
    rel = datasets.table_path("amazon_x", "item_metadata", "items")
    table = pq.read_table(out / rel)
    (out / rel).unlink()
    pq.write_table(table, out / rel, compression="snappy", row_group_size=7)  # same content, other bytes
    assert rebuild.verify(bench, out)["tables"] == 32
    with pytest.raises(IntegrityError, match="file SHA-256 .--strict."):
        rebuild.verify(bench, out, strict=True)


def test_check_strict_environment(bench, monkeypatch):
    from importlib import metadata

    pins = dict(line.split("==") for line in fakes.LINK_PINS)
    monkeypatch.setattr(tables, "STRICT_PYTHON", tuple(sys.version_info[:2]))
    monkeypatch.setattr(metadata, "version", lambda name: pins[name])
    assert tables.check_strict_environment(bench) == []
    pins["pandas"] = "3.1.2"
    assert tables.check_strict_environment(bench) == ["pandas 3.1.2 (needs 2.3.3)"]

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    monkeypatch.setattr(tables, "STRICT_PYTHON", (3, 0))
    problems = tables.check_strict_environment(bench)
    assert problems[0].startswith("Python 3.") and problems[0].endswith("(needs 3.0)")
    assert problems[1:] == [f"{name} not installed (needs {version})" for name, version in
                            (pin.split("==") for pin in fakes.LINK_PINS)]


def test_content_mode_needs_a_reference(tmp_path):
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x",))
    raw = fakes.make_raw_sources(tmp_path / "raw", root)
    bench = data.Benchmark(root)
    with pytest.raises(InputError, match="has no reference for this benchmark revision: upgrade it, or use --strict"):
        rebuild.items(bench, "amazon_x", raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_package_reference(linking, tmp_path, monkeypatch):
    """Without digests in MANIFEST.json.in, the package reference built for that MANIFEST.json.in is used."""
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=DATASETS)
    bench = data.Benchmark(root)
    sha256 = fileio.sha256_file(root / tables.MANIFEST_IN)
    packaged = {"format": 1, "benchmark_revision": None, "manifest_in_sha256": sha256, "derived": {},
                "tables": {rel: {"rows": t.num_rows, "digest": table_digest(t)} for rel, t in linking.expected.items()}}
    monkeypatch.setattr(identity, "link_reference", lambda value: packaged if value == sha256 else None)
    rebuild.items(bench, "amazon_x", linking.raw, tmp_path / "out")
    assert rebuild.verify(bench, tmp_path / "out", "amazon_x", partial=True)["tables"] == 2


# --- output folders and privacy --------------------------------------------------------------------------------


def places(linking, tmp_path, monkeypatch):
    """The folders of FOLDER_REFUSALS, made when a row asks for them."""
    def clone(git=True, head=True):
        clone = fakes.make_clone(tmp_path / "clone", ["/linked/", "/sources/"])  # whatever the package runs from
        if not git:
            monkeypatch.setenv("PATH", str(tmp_path / "no-git"))
        if not head:
            (clone / ".git" / "HEAD").unlink()  # git cannot tell: no fix in .gitignore
        return clone

    def folder(name, files):
        (tmp_path / name).mkdir()
        for file, text in files.items():
            (tmp_path / name / file).write_text(text)
        return tmp_path / name

    def hf_cache():
        from huggingface_hub import constants

        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hf"))
        return tmp_path / "hf"

    def file(name):
        (tmp_path / name).write_text("x")
        return tmp_path / name

    return SimpleNamespace(tmp=tmp_path, root=linking.root, raw=linking.raw, clone=clone, folder=folder,
                           hf_cache=hf_cache, file=file)


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
FOLDER_REFUSALS = [  # (setup: places -> (--raw, --out), message), refused by every link task before any work
    (lambda p: (p.raw, p.root / "out"), "--out .* is inside the benchmark download"),
    (lambda p: (p.raw, p.root.parent), "--out .* holds the benchmark download"),
    (lambda p: (p.tmp, p.tmp), "--raw and --out are the same folder"),
    (lambda p: (p.root / "raw", p.tmp / "out"), "--raw .* is inside the benchmark download"),
    (lambda p: (Path(tables.__file__).parent / "raw", p.tmp / "out"), "--raw .* is inside the textprefbench package"),
    (lambda p: (p.hf_cache() / "raw", p.tmp / "out"), "--raw .* is inside the Hugging Face cache"),
    pytest.param(lambda p: (p.raw, p.clone() / "other"), "--out .* is inside a clone of the textprefbench repository "
                 ".* not ignored by git: .* list it in .gitignore", marks=needs_git),
    pytest.param(lambda p: (p.clone() / "raw", p.tmp / "out"), "--raw .* is inside a clone of the textprefbench "
                 "repository", marks=needs_git),
    pytest.param(lambda p: (p.raw, p.clone(git=False) / "x"), r"ignored \(git not found\): choose a folder outside "
                 "it$", marks=needs_git),
    pytest.param(lambda p: (p.raw, p.clone(head=False) / "x"), r"git cannot check whether it is ignored \(.*\): "
                 "choose a folder outside it$", marks=needs_git),
    (lambda p: (p.raw, p.folder("busy", {"notes.txt": "x"})), "not empty and holds no LINKED.json"),
    (lambda p: (p.raw, p.folder("other", {tables.LINKED: json.dumps({"manifest_in_sha256": "0" * 64})})),
     "another benchmark revision"),
    (lambda p: (p.raw, p.file("file")), "is a file"),
]


@pytest.mark.parametrize("setup, message", FOLDER_REFUSALS)
def test_output_folder_refusals(linking, bench, tmp_path, monkeypatch, setup, message):
    raw, out = setup(places(linking, tmp_path, monkeypatch))
    existed = out.exists()
    with pytest.raises(InputError, match=message):
        rebuild.items(bench, "amazon_x", raw, out)
    assert out.exists() == existed


def test_output_folders_accepted_and_refused_by_the_other_checks(linking, bench, tmp_path, monkeypatch):
    p = places(linking, tmp_path, monkeypatch)
    tables.check_locations(bench, tmp_path / "out", linking.root.parent)  # a --raw may hold the download
    if shutil.which("git"):  # in a clone, the folders its .gitignore lists may hold outputs
        clone = p.clone()
        tables.check_locations(bench, clone / "linked" / "goodreads", clone / "sources")
    snapshot = tmp_path / "cache" / hub.CACHE_FOLDER / "snapshots" / ("1" * 40)  # a cache that is not HF_HUB_CACHE
    snapshot.mkdir(parents=True)
    for out, linked, where in [(snapshot.parents[1] / "runs", None, "the Hugging Face cache folder of"),
                               (tmp_path / "linked" / "runs", tmp_path / "linked", "the link output")]:
        place = SimpleNamespace(root=snapshot, linked=linked)
        for check in (tables.check_locations, lambda bench, out: cli_data.outside(bench, out, "--out")):
            with pytest.raises(InputError, match=f"--out {out} is inside {where} "):
                check(place, out)
    with pytest.raises(InputError, match="another benchmark revision"):
        rebuild.verify(bench, p.folder("other", {tables.LINKED: json.dumps({"manifest_in_sha256": "0" * 64})}))
    for task in (rebuild.reviews, rebuild.profiler_inputs):
        with pytest.raises(InputError, match="unknown split 'pool'"):
            task(bench, "amazon_x", linking.raw, tmp_path / "new", split="pool")
    with pytest.raises(InputError, match="has no dataset 'amazon_y'"):
        rebuild.items(bench, "amazon_y", linking.raw, tmp_path / "new")
    assert not (tmp_path / "new").exists()
    busy = p.folder("busy", {"notes.txt": "x"})
    with pytest.raises(InputError, match="holds no linked tables"):
        rebuild.verify(bench, busy)
    with pytest.raises(InputError, match="links no dataset"):
        rebuild.verify(bench, busy, "amazon_y")


def test_linked_json_names_the_revision_of_a_plain_copy(linking, tmp_path, monkeypatch):
    """A download copied out of the Hugging Face cache has no snapshot folder or source.json;
    LINKED.json takes its commit from the known MANIFEST.json digests, and stays null for an unknown copy."""
    copy = data.Benchmark(shutil.copytree(linking.root, tmp_path / "copy"))
    assert copy.revision is None
    tables.open_out(copy, tmp_path / "unknown", tables.reference(copy))
    assert json.loads((tmp_path / "unknown" / tables.LINKED).read_text())["benchmark_revision"] is None
    commit = "c0ffee" * 6 + "abcd"
    known = {copy.manifest_sha256(): {"revision": commit, "date": None, "revisions": [commit], "files": {}}}
    monkeypatch.setattr(identity, "known_manifest", lambda sha256: known.get(sha256))
    tables.open_out(copy, tmp_path / "known", tables.reference(copy))
    assert json.loads((tmp_path / "known" / tables.LINKED).read_text())["benchmark_revision"] == commit
    snapshot = tmp_path / "hub" / hub.CACHE_FOLDER / "snapshots" / ("1" * 40)
    cached = data.Benchmark(shutil.copytree(linking.root, snapshot))
    assert tables.reference(cached).revision == "1" * 40  # the snapshot folder comes first


# --- the real download -----------------------------------------------------------------------------------------


@pytest.mark.benchmark
def test_package_reference_matches_the_tested_download(benchmark_root):
    bench = data.Benchmark(benchmark_root)
    reference = tables.reference(bench)
    assert identity.link_reference(reference.manifest_in_sha256) is not None
    assert len(reference.tables) == 96 and all(entry["digest"] for entry in reference.tables.values())
    if bench.revision is None:  # a plain copy (TEXTPREFBENCH_DATA): its MANIFEST.json is a known one
        assert reference.revision == identity.known_manifest(bench.manifest_sha256())["revision"]
    assert sum(entry["rows"] for entry in reference.tables.values()) == 34_421_040
    for ds in bench.datasets:
        assert sorted(reference.of(ds)) == sorted(tables.rels(ds, rebuild.TABLES))

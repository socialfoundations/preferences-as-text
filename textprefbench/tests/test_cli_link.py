"""`link` on a synthetic download and its fake upstream files (the fixtures of link_fixtures.py, whose expected
tables are built independently of link/)."""
import errno
import logging
import os
import re
import shutil
import sys
import urllib.error

import fakes
import pyarrow.parquet as pq
import pytest
from cli_fakes import textprefbench
from link_fixtures import DATASETS, remove_item_only_files, with_review_reference
from test_link import FOLDER_REFUSALS, places

from textprefbench import datasets, fileio, identity, sources
from textprefbench.data import Benchmark
from textprefbench.errors import Incomplete, MissingExtra
from textprefbench.link import rebuild, reviews, tables


def test_sources_lists_the_files_of_a_task(linking, capsys):
    bench = Benchmark(linking.root)
    found = sources.Sources(bench)
    code, out, err = textprefbench(capsys, "link", "sources", "--data", linking.root)
    files = {f.name: f for dataset in DATASETS for f in found.files_for(dataset, "rebuild")}
    assert code == 0 and out.splitlines() == [found.url(files[name]) for name in sorted(files)]
    assert err.startswith(f"{len(files)} files: ") and "to download" in err and "uncompressed" in err
    code, out, err = textprefbench(capsys, "link", "sources", "goodreads_x", "--task", "reviews", "--split", "test",
                                   "--mirror", "hub", "--data", linking.root)
    files = found.files_for("goodreads_x", "reviews", "test")
    assert code == 0 and out.splitlines() == [found.url(f, "hub") for f in files]
    assert len(files) == 1 and err.startswith("1 file: ")
    code, _, err = textprefbench(capsys, "link", "sources", "goodread_x", "--data", linking.root)
    assert code == 2 and "did you mean goodreads_x?" in err
    code, _, err = textprefbench(capsys, "link", "sources", "--task", "items", "--split", "test", "--data",
                                 linking.root)
    assert code == 2 and "--split applies to reviews and profiler-inputs" in err


def test_rebuild_all_then_verify(linking, review_digests, tmp_path, capsys, caplog, monkeypatch):
    """`link rebuild all`, `link verify` and `link reviews all`. Their output names datasets, files and counts, never
    review text, item text or source ids, on stdout, on stderr or in a log record."""
    pytest.importorskip("duckdb")
    with_review_reference(monkeypatch, linking, review_digests)
    monkeypatch.setattr(rebuild, "_said_private", False)  # said once per process: also after other link tests
    caplog.set_level(logging.DEBUG)
    logging.getLogger("textprefbench").debug("log probe")  # the log is captured: its check below is not vacuous
    out, printed = tmp_path / "full", ""
    code, text, err = textprefbench(capsys, "link", "rebuild", "all", "--raw", linking.raw, "--out", out, "--data",
                                    linking.root)
    assert code == 0, err
    printed += text + err
    for rel, table in linking.expected.items():
        assert identity.table_digest(out / rel) == identity.table_digest(table), rel
    code, text, _ = textprefbench(capsys, "link", "verify", "--out", out, "--data", linking.root)
    rows = sum(table.num_rows for table in linking.expected.values())
    assert code == 0 and text == f"Verified 32 tables ({rows:,} rows) by content digest.\n"
    code, text, err = textprefbench(capsys, "link", "reviews", "all", "--raw", linking.raw, "--out", out, "--data",
                                    linking.root)
    assert code == 0, err
    printed += text + err + caplog.text
    assert "log probe" in caplog.text and printed.count(rebuild.PRIVATE) == 1  # once per process
    assert "Fake review" not in printed and "Fake Book" not in printed and "Fake product" not in printed
    bench, secrets = Benchmark(linking.root), set()
    for ds in DATASETS:
        table = reviews.profile_reviews(bench, ds, linking.raw)
        secrets |= {*table.column("source_user_id").to_pylist(), *table.column("review_text").to_pylist()}
    for fake in linking.fakes.values():
        secrets |= {source_id for split in datasets.SPLITS for source_id, _, _, _ in fake.link.users[split]}
        secrets |= set(fake.link.all_items.values())
    secrets -= {"", None}
    assert secrets and not [value for value in secrets if value in printed]
    rel = datasets.table_path("amazon_x", "item_text", "items")
    table = pq.read_table(out / rel)
    (out / rel).unlink()
    pq.write_table(table.slice(1), out / rel)
    code, _, err = textprefbench(capsys, "link", "verify", "amazon_x", "--out", out, "--data", linking.root)
    assert code == 2 and "has 79 rows, the reference 80" in err


def test_rebuild_checks_the_extra_before_any_download(linking, tmp_path, capsys, monkeypatch):
    """Without DuckDB, `link rebuild` stops before it opens the benchmark or touches an upstream file, and
    rebuild.rebuild before it hashes an upstream file, writes a table or prints."""
    monkeypatch.setitem(sys.modules, "duckdb", None)  # as in a core install
    monkeypatch.setattr(rebuild, "_said_private", False)
    for dataset in ("amazon_x", "unknown"):
        with pytest.raises(MissingExtra, match=r"duckdb is not installed: pip install '\./textprefbench\[link\]'"):
            rebuild.rebuild(Benchmark(linking.root), dataset, linking.raw, tmp_path / "out")
    assert capsys.readouterr().err == ""
    with monkeypatch.context() as patch:
        patch.setattr(sources.Sources, "prepare", lambda *args, **kw: pytest.fail("prepared an upstream file"))
        code, _, err = textprefbench(capsys, "link", "rebuild", "all", "--raw", tmp_path / "raw", "--out",
                                     tmp_path / "out", "--data", tmp_path / "no-benchmark", "--download")
    assert code == 2 and "duckdb is not installed: pip install './textprefbench[link]'" in err
    assert not (tmp_path / "out").exists()
    code, _, err = textprefbench(capsys, "link", "items", "goodreads_x", "--raw", linking.raw, "--out",
                                 tmp_path / "items", "--data", linking.root)
    assert code == 0, err  # the other tasks do not need DuckDB


def test_items_then_profiler_inputs_skips_the_item_files(linking, tmp_path, capsys):
    bench = Benchmark(linking.root)
    out, raw = tmp_path / "out", shutil.copytree(linking.raw, tmp_path / "raw")
    argv = ["--raw", raw, "--out", out, "--data", linking.root]
    code, _, err = textprefbench(capsys, "link", "items", "goodreads_x", *argv)
    assert code == 0 and "Verified the catalogue and community reviews for goodreads_x." in err
    code, text, _ = textprefbench(capsys, "link", "verify", "goodreads_x", "--out", out, "--data", linking.root)
    assert code == 0 and text.startswith("Verified 2 tables") and "14 linked tables are not in" in text
    with pytest.raises(Incomplete, match="lacks 14 of the linked tables of goodreads_x"):
        rebuild.verify(bench, out, "goodreads_x")
    remove_item_only_files(bench, raw, "goodreads_x")
    code, _, err = textprefbench(capsys, "link", "profiler-inputs", "goodreads_x", "--split", "train", *argv)
    assert code == 0 and "Verified the profiler inputs for goodreads_x (train)." in err
    counts = rebuild.verify(bench, out, "goodreads_x", partial=True)
    assert counts["tables"] == 5 and len(counts["missing"]) == 11
    linked = Benchmark(linking.root, linked=out)
    assert list(linked.profiler_inputs("goodreads_x", "train").index) == list(linked.user_order("goodreads_x",
                                                                                                "train"))
    code, _, _ = textprefbench(capsys, "link", "profiler-inputs", "amazon_x", "--raw", linking.raw, "--out",
                               tmp_path / "out2", "--data", linking.root)  # items written on the way
    assert code == 0 and rebuild.verify(bench, tmp_path / "out2", "amazon_x", partial=True)["tables"] == 8


def test_tables_left_by_killed_link_tasks_are_removed_or_named(linking, tmp_path, capsys):
    """The next link command on --out removes the temporary table a killed task of this host left, and names one of
    another host once per process (the cases: test_io's test_remove_orphans)."""
    out = tmp_path / "out"
    argv = ["goodreads_x", "--raw", linking.raw, "--out", out, "--data", linking.root]
    assert textprefbench(capsys, "link", "items", *argv)[0] == 0
    table = out / datasets.table_path("goodreads_x", "item_text", "items")
    dead = table.with_name(f"{table.name}.{fileio.host_tag()}-{fakes.dead_pid()}-0123abcd{tables.PARTIAL}")
    other = table.with_name(f"{table.name}.ffffffff-1-0123abcd.partial")
    for path in (dead, other):
        path.write_bytes(b"partial")
    code, _, err = textprefbench(capsys, "link", "items", *argv)
    assert code == 0 and not dead.exists() and other.exists()
    assert f"Removed {dead}, left by a link task that no longer runs" in err
    assert f"warning: {other} is left by a link task of another host" in err
    code, _, err = textprefbench(capsys, "link", "verify", "goodreads_x", "--out", out, "--data", linking.root)
    assert code == 0 and "is left by a link task" not in err  # named once per process


def test_options_reach_the_source_files(linking, tmp_path, capsys, monkeypatch):
    seen = []
    prepare = sources.Sources.prepare

    def recording(self, raw, f, *, download, mirror, recheck=False):
        seen.append((f.name, download, mirror, recheck))
        return prepare(self, raw, f, download=download, mirror=mirror, recheck=recheck)

    monkeypatch.setattr(sources.Sources, "prepare", recording)
    code, _, _ = textprefbench(capsys, "link", "items", "amazon_x", "--raw", linking.raw, "--out", tmp_path / "out",
                               "--download", "--mirror", "hub", "--recheck", "--data", linking.root)
    expected = [f.name for f in sources.Sources(Benchmark(linking.root)).files_for("amazon_x", "items")]
    assert code == 0 and seen[:len(expected)] == [(name, True, "hub", True) for name in expected]
    assert all(not download for _, download, _, _ in seen[len(expected):])  # the task reads them: no download


def test_reviews_need_a_reference_before_any_download(linking, review_digests, tmp_path, capsys,
                                                      monkeypatch):
    monkeypatch.setattr(sources.Sources, "prepare", lambda *args, **kwargs: pytest.fail("prepared a source file"))
    argv = ["link", "reviews", "amazon_x", "--raw", linking.raw, "--out", tmp_path / "out", "--download", "--data",
            linking.root]
    code, _, err = textprefbench(capsys, *argv)
    assert code == 2 and "has no reference for this benchmark revision: upgrade it, or use --strict" in err
    assert not (tmp_path / "out").exists()
    monkeypatch.undo()
    with_review_reference(monkeypatch, linking, review_digests)
    code, _, err = textprefbench(capsys, *argv[:-3], "--split", "test", "--data", linking.root)
    assert code == 0 and (tmp_path / "out" / "amazon_x-test-reviews.parquet").is_file()


def test_strict_is_refused_outside_the_pinned_environment_before_any_work(linking, tmp_path, capsys,
                                                                          monkeypatch):
    monkeypatch.setattr(tables, "check_strict_environment", lambda bench: ["pandas 3.1.2 (needs 2.3.3)"])
    monkeypatch.setattr(rebuild, "require_extra", lambda: None)  # also in a core install (checked first)
    monkeypatch.setattr(sources.Sources, "prepare", lambda *args, **kwargs: pytest.fail("prepared a source file"))
    for task in ("items", "reviews", "profiler-inputs", "rebuild"):
        code, _, err = textprefbench(capsys, "link", task, "amazon_x", "--raw", tmp_path / "raw", "--out",
                                     tmp_path / "out", "--strict", "--download", "--data", linking.root)
        assert code == 2 and "--strict needs the pinned environment (pandas 3.1.2 (needs 2.3.3))" in err, task
        assert "pip install -r" in err, task
    code, _, err = textprefbench(capsys, "link", "verify", "--out", tmp_path / "out", "--strict", "--data",
                                 linking.root)
    assert code == 2 and "--strict needs the pinned environment" in err
    assert not (tmp_path / "out").exists() and not (tmp_path / "raw").exists()


@pytest.fixture(autouse=True)
def online(monkeypatch):
    """The tests of --download start online whatever the caller's environment says."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def test_download_is_refused_offline(linking, tmp_path, capsys, monkeypatch):
    """--download needs the network, so --offline or HF_HUB_OFFLINE=1 stops it before any work."""
    monkeypatch.setattr(sources.Sources, "prepare", lambda *args, **kwargs: pytest.fail("prepared a source file"))
    argv = ["link", "items", "amazon_x", "--raw", tmp_path / "raw", "--out", tmp_path / "out", "--download", "--data",
            linking.root]
    code, _, err = textprefbench(capsys, *argv, "--offline")
    assert code == 2 and err == "textprefbench: error: --download fetches the upstream files over the network: " \
                                "leave out --offline\n"
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    code, _, err = textprefbench(capsys, *argv)
    assert code == 2 and "and HF_HUB_OFFLINE is set: unset it for this command" in err
    assert not (tmp_path / "out").exists() and not (tmp_path / "raw").exists()


@pytest.mark.parametrize("setup, message", FOLDER_REFUSALS)
def test_folder_refusals_come_before_reading_upstream_files(linking, tmp_path, capsys, monkeypatch, setup, message):
    raw, out = setup(places(linking, tmp_path, monkeypatch))
    existed = out.exists()
    monkeypatch.setattr(sources.Sources, "prepare", lambda *args, **kwargs: pytest.fail("prepared a source file"))
    code, _, err = textprefbench(capsys, "link", "items", "amazon_x", "--raw", raw, "--out", out, "--data",
                                 linking.root)
    assert code == 2 and re.search(message, err), err
    assert out.exists() == existed


def failing(error, only=None):
    """A replacement of a call that raises `error` (only for paths that end with `only`, if given)."""
    real = os.open

    def fail(path=None, *args, **kwargs):
        if only is not None and not str(path).endswith(only):
            return real(path, *args, **kwargs)
        raise error

    return fail


def timed_out(request):
    raise urllib.error.URLError(TimeoutError("timed out"))


FULL = "): free some space, then rerun the command to resume"
EIO, ENOSPC, EDQUOT = (OSError(errno.EIO, "Input/output error"), OSError(errno.ENOSPC, "No space left on device"),
                       OSError(errno.EDQUOT, "Disk quota exceeded"))
FAILURES = [  # (patch(monkeypatch, locked folder) -> --out or None, --download, exit code, check(err, out))
    pytest.param(lambda patch, locked: locked / "out", False, 2,  # the user's to fix
                 lambda err, out: f"cannot write {out} (" in err and "choose an --out you can write" in err,
                 marks=pytest.mark.needs_file_modes, id="unwritable"),
    pytest.param(lambda patch, locked: patch.setattr(pq, "write_table", failing(EIO)), False, 74,
                 lambda err, out: f"textprefbench: system error: [Errno 5] cannot write {out}/" in err
                 and "(Input/output error); fix its cause and rerun the command" in err, id="EIO"),
    pytest.param(lambda patch, locked: patch.setattr(sources, "_open", timed_out), True, 3,  # a rerun resumes
                 lambda err, out: err.endswith("timed out>): rerun the command to resume\n"), id="timeout"),
    pytest.param(lambda patch, locked: patch.setattr(pq, "write_table", failing(ENOSPC)), False, 3,
                 lambda err, out: "No space left on device" + FULL in err, id="full table"),
    pytest.param(lambda patch, locked: patch.setattr(fileio, "write_json_atomic", failing(EDQUOT)), True, 3,
                 lambda err, out: "Disk quota exceeded" + FULL in err, id="full LINKED.json"),
    pytest.param(lambda patch, locked: patch.setattr(os, "open", failing(EDQUOT, ".lock")), True, 3,
                 lambda err, out: "Disk quota exceeded" + FULL in err, id="full download lock"),
]


@pytest.mark.parametrize("patch, download, code, said", FAILURES)
def test_failures_of_the_out_and_the_download(linking, tmp_path, readonly_dir, capsys, monkeypatch, patch, download,
                                              code, said):
    out = patch(monkeypatch, readonly_dir[0]) or tmp_path / "out"
    raw = ["--raw", tmp_path / "raw", "--download"] if download else ["--raw", linking.raw]
    found, _, err = textprefbench(capsys, "link", "items", "amazon_x", *raw, "--out", out, "--data", linking.root)
    assert found == code and said(err, out), err


def test_out_on_a_file_system_without_hard_links(linking, tmp_path, capsys, monkeypatch):
    """The tables are moved into place instead, as the extracted upstream files are."""
    def no_link(*args, **kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_link)
    out = tmp_path / "out"
    code, _, err = textprefbench(capsys, "link", "items", "amazon_x", "--raw", linking.raw, "--out", out, "--data",
                                 linking.root)
    assert code == 0, err
    assert list(out.rglob("*.parquet")) and not list(out.rglob("*.partial"))
    code, text, err = textprefbench(capsys, "link", "verify", "amazon_x", "--out", out, "--data", linking.root)
    assert code == 0 and text.startswith("Verified 2 tables"), err


def test_missing_files_of_any_dataset_stop_before_the_first_is_linked(linking, tmp_path, capsys):
    """Without --download, `link <task> all` names every missing upstream file before it reads any, so a file
    missing for a later dataset does not cost the work on the earlier ones."""
    bench = Benchmark(linking.root)
    found = sources.Sources(bench)
    first = {f.name for f in found.files_for(bench.datasets[0], "items")}
    later = [f for f in found.files_for(bench.datasets[1], "items") if f.name not in first]
    raw = shutil.copytree(linking.raw, tmp_path / "raw")
    (raw / found.source_of(later[0]) / later[0].name).unlink()
    out = tmp_path / "out"
    code, _, err = textprefbench(capsys, "link", "items", "all", "--raw", raw, "--out", out, "--data", linking.root)
    assert code == 2 and f"1 upstream file is missing from {raw}: {found.source_of(later[0])}/{later[0].name}; " in err
    assert "or rerun with --download" in err and not list(out.rglob("*.parquet"))


def test_verify_checks_the_outputs_of_link_reviews(linking, review_digests, tmp_path, capsys,
                                                   monkeypatch):
    """A folder of `link reviews` outputs only is checkable, and a changed reviews file is found."""
    with_review_reference(monkeypatch, linking, review_digests)
    out = tmp_path / "out"
    code, _, err = textprefbench(capsys, "link", "reviews", "goodreads_x", "--raw", linking.raw, "--out", out,
                                 "--data", linking.root)
    assert code == 0, err
    path = out / "goodreads_x-both-reviews.parquet"
    rows = pq.ParquetFile(path).metadata.num_rows
    code, text, err = textprefbench(capsys, "link", "verify", "--out", out, "--data", linking.root)
    assert code == 0 and text.startswith(f"Verified 1 table ({rows:,} rows) by content digest."), err
    table = pq.read_table(path)
    pq.write_table(table.slice(1), path)
    code, _, err = textprefbench(capsys, "link", "verify", "--out", out, "--data", linking.root)
    assert code == 2 and f"{path} differs from the reference (rows or content digest)" in err


def test_a_rerun_on_a_damaged_reviews_file_says_to_delete_it(linking, review_digests, tmp_path, capsys,
                                                             monkeypatch):
    """A reviews output cut short (a full disk, a killed copy) is reported by a rerun as by `verify`, before the
    upstream files are read."""
    with_review_reference(monkeypatch, linking, review_digests)
    out = tmp_path / "out"
    args = ["link", "reviews", "goodreads_x", "--raw", linking.raw, "--out", out, "--data", linking.root]
    assert textprefbench(capsys, *args)[0] == 0
    path = out / "goodreads_x-both-reviews.parquet"
    data = path.read_bytes()
    path.chmod(0o600)
    path.write_bytes(data[:len(data) // 2])
    monkeypatch.setattr(rebuild.review_tables, "profile_reviews", lambda *a: pytest.fail("read the upstream files"))
    code, _, err = textprefbench(capsys, *args)
    assert code == 2 and f"{path} is not a readable table (" in err, err
    assert "delete it and rerun `textprefbench link reviews`" in err

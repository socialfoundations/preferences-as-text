"""sources.py on a synthetic download and its fake upstream files (`fakes.make_raw_sources`); no network."""
import errno
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import fakes
import numpy as np
import pytest

from textprefbench import data, datasets, fileio, sources
from textprefbench.errors import InputError, IntegrityError, RunStopped
from textprefbench.link import keys


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    return data.Benchmark(fakes.make_dataset_dir(tmp_path_factory.mktemp("sources") / "bench"))


@pytest.fixture(scope="module")
def raw_files(bench, tmp_path_factory):
    """The fake upstream files and their archives (read only: tests copy them)."""
    return fakes.make_raw_sources(tmp_path_factory.mktemp("upstream") / "raw", bench.root, archives=True)


@pytest.fixture
def raw(raw_files, tmp_path):
    """A writable copy of the fake upstream files without archives."""
    copy = tmp_path / "raw"
    shutil.copytree(raw_files, copy, ignore=shutil.ignore_patterns("*.gz"))
    return copy


@pytest.fixture(autouse=True)
def fresh_memo(monkeypatch):
    monkeypatch.setattr(sources, "_checked", {})


def archive_only(bench, raw_files, raw, source, *, copy=True):
    """(Sources, the first items file of `<source>_x`, its archive name, `raw/<source>`), the folder created with only
    that archive in it (empty if not `copy`)."""
    listed = sources.Sources(bench)
    f = listed.files_for(f"{source}_x", "items")[0]
    archive = f.url.rsplit("/", 1)[1]
    folder = raw / source
    folder.mkdir(parents=True)
    if copy:
        shutil.copy(raw_files / source / archive, folder / archive)
    return listed, f, archive, folder


def counting(monkeypatch):
    """Count the SHA-256 computations of upstream files."""
    calls = []
    original = fileio.sha256_file

    def sha256_file(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(fileio, "sha256_file", sha256_file)
    return calls


# --- the sources list ------------------------------------------------------------------------------------------


def check_source_selection(listed):
    """Ported from the benchmark's tests: every file belongs to one source and is used; reviews are part of a rebuild
    and are the union of the per-split selections; only Amazon files have a Hub mirror."""
    used = set()
    for dataset, spec in listed.datasets.items():
        assert set(spec["reviews"]) <= set(spec["rebuild"])
        per_split = set().union(*({f.name for f in listed.files_for(dataset, "reviews", split)}
                                  for split in datasets.SPLITS))
        assert per_split == set(spec["reviews"]) == {f.name for f in listed.files_for(dataset, "reviews")}
        for f in listed.files_for(dataset, "rebuild"):
            assert (f.hub_path is not None) == dataset.startswith("amazon_")
            assert listed.source_of(f) == datasets.source_of(dataset)
            used.add(f.name)
    assert used == set(listed.files)


def test_source_selection(bench):
    check_source_selection(sources.Sources(bench))


@pytest.mark.benchmark
def test_real_source_selection(benchmark_root):
    listed = sources.Sources(data.Benchmark(benchmark_root))
    check_source_selection(listed)
    test = {f.name for f in listed.files_for("amazon_toys_games", "reviews", "test")}
    train = {f.name for f in listed.files_for("amazon_toys_games", "reviews", "train")}
    assert "Movies_and_TV.jsonl" not in test and "Movies_and_TV.jsonl" in train
    assert len(listed.files) == 24
    assert round(sum(f.bytes for f in listed.files.values()) / 1e9, 1) == 128.5  # GB uncompressed


def test_files_for_tasks(bench):
    listed = sources.Sources(bench)
    for dataset in bench.datasets:
        names = {task: [f.name for f in listed.files_for(dataset, task)] for task in sources.TASKS}
        assert names["items"] == sorted(keys.item_lines(bench, dataset))
        assert set(names["profiler-inputs"]) == set(names["items"]) | set(names["reviews"])
        assert set(names["profiler-inputs"]) <= set(names["rebuild"])
        assert all(names[task] == sorted(names[task]) for task in sources.TASKS)  # deterministic order
        test = {f.name for f in listed.files_for(dataset, "profiler-inputs", "test")}
        assert test == set(names["items"]) | {f.name for f in listed.files_for(dataset, "reviews", "test")}


@pytest.mark.parametrize("args, message", [
    (("amazon_x", "pool"), "unknown link task"),
    (("amazon_x", "items", "test"), "--split applies"),
    (("amazon_x", "rebuild", "train"), "--split applies"),
    (("amazon_x", "reviews", "validation"), "unknown split"),
    (("amazon_y", "items"), "lists no sources for 'amazon_y'"),
])
def test_files_for_refusals(bench, args, message):
    with pytest.raises(InputError, match=message):
        sources.Sources(bench).files_for(*args)


def test_url_mirrors(bench):
    listed = sources.Sources(bench)
    amazon = listed.files_for("amazon_x", "items")[0]
    goodreads = listed.files_for("goodreads_x", "items")[0]
    assert listed.url(amazon) == amazon.url
    assert listed.url(amazon, "hub") == sources.HUB_MIRROR + amazon.hub_path
    assert sources.HUB_MIRROR.endswith(f"/resolve/{sources.HUB_COMMIT}/")  # a commit, not a branch that may move
    assert listed.url(goodreads, "hub") == goodreads.url  # no mirror for Goodreads
    with pytest.raises(InputError, match="unknown mirror"):
        listed.url(amazon, "s3")


def test_sources_json_checked_against_manifest(bench, tmp_path):
    root = shutil.copytree(bench.root, tmp_path / "bench")
    path = root / sources.SOURCES_JSON
    spec = json.loads(path.read_text())
    spec["files"][next(iter(spec["files"]))]["sha256"] = "0" * 64
    path.write_text(json.dumps(spec))
    with pytest.raises(IntegrityError, match="differs from MANIFEST.json"):
        sources.Sources(data.Benchmark(root))
    datasets.register_files(root, [sources.SOURCES_JSON])  # consistent, but an http url is refused
    spec["files"][next(iter(spec["files"]))]["url"] = "http://example.org/x.jsonl.gz"
    path.write_text(json.dumps(spec))
    datasets.register_files(root, [sources.SOURCES_JSON])
    with pytest.raises(IntegrityError, match="not a sources list"):
        sources.Sources(data.Benchmark(root))


# --- checks and the verified cache -----------------------------------------------------------------------------


def test_prepare_checks_once_and_caches(bench, raw, monkeypatch, capsys):
    listed = sources.Sources(bench)
    f = listed.files_for("goodreads_x", "items")[0]
    calls = counting(monkeypatch)
    path = listed.prepare(raw, f, download=False, mirror="ucsd")
    assert path == raw / "goodreads" / f.name and len(calls) == 1
    assert "SHA-256 OK" in capsys.readouterr().err
    listed.prepare(raw, f, download=False, mirror="ucsd")
    listed.path(raw, f.name)
    assert len(calls) == 1 and capsys.readouterr().err == ""  # once per process
    cache = json.loads((raw / sources.VERIFIED).read_text())
    assert cache[f"goodreads/{f.name}"]["sha256"] == f.sha256
    monkeypatch.setattr(sources, "_checked", {})  # a new process reads the cache
    listed.prepare(raw, f, download=False, mirror="ucsd")
    assert len(calls) == 1
    listed.prepare(raw, f, download=False, mirror="ucsd", recheck=True)
    assert len(calls) == 2


def test_changed_source_refused(bench, raw):
    """Ported: a source whose bytes change after a check is refused (same size, new mtime)."""
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    path = listed.prepare(raw, f, download=False, mirror="ucsd")
    body = bytearray(path.read_bytes())
    body[-3] = ord("0") if body[-3] != ord("0") else ord("1")
    path.write_bytes(bytes(body))
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10 ** 9))
    with pytest.raises(IntegrityError, match="differs from sources.json"):
        listed.prepare(raw, f, download=False, mirror="ucsd")
    path.write_bytes(bytes(body[:-1]))
    with pytest.raises(IntegrityError, match="bytes, sources.json says"):
        listed.prepare(raw, f, download=False, mirror="ucsd")


def test_read_only_raw_folder(bench, raw):
    listed = sources.Sources(bench)
    f = listed.files_for("goodreads_x", "items")[0]
    raw.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert listed.prepare(raw, f, download=False, mirror="ucsd").is_file()
        assert not (raw / sources.VERIFIED).exists()
    finally:
        raw.chmod(stat.S_IRWXU)


def test_missing_source(bench, tmp_path):
    f = sources.Sources(bench).files_for("goodreads_x", "items")[0]
    with pytest.raises(InputError, match="is missing: supply it or .*--download"):
        sources.Sources(bench).prepare(tmp_path, f, download=False, mirror="ucsd")
    with pytest.raises(IntegrityError, match="not described"):
        sources.Sources(bench).path(tmp_path, "other.jsonl")


def test_gzip_archive_extracted(bench, raw_files, tmp_path):
    """Ported: an archive next to the missing file is extracted and checked; a wrong archive leaves nothing."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    path = listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    assert path.read_bytes() == (raw_files / "amazon" / f.name).read_bytes()
    path.unlink()
    (folder / archive).write_bytes(gzip.compress(b'{"other": 1}\n'))
    with pytest.raises(IntegrityError, match="does not hold"):
        listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    header = gzip.compress(b"")[:10]
    for damaged in (header, header + b"\x07" + bytes(20)):  # cut short; a damaged deflate stream (zlib.error)
        (folder / archive).write_bytes(damaged)
        with pytest.raises(IntegrityError, match="not a complete gzip archive .*: delete it and rerun with --download"):
            listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
        assert sorted(p.name for p in folder.iterdir()) == [archive]


def test_a_broken_link_to_a_source_is_an_input_error(bench, raw_files, tmp_path, capsys):
    """A raw folder of symbolic links whose target moved: nothing is extracted or downloaded over the link."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")

    def refused(broken):
        broken.symlink_to(tmp_path / "moved")
        message = f"{broken} is a broken symbolic link: point it at the file or remove it"
        with pytest.raises(InputError, match=message):
            listed.missing(tmp_path / "raw", [f])
        with pytest.raises(InputError, match=message):
            listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")

    refused(folder / f.name)  # next to its archive
    (folder / f.name).unlink()
    (folder / archive).rename(tmp_path / archive)
    refused(folder / archive)
    assert "Extracting" not in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_upstream_files_are_written_only_where_private_outputs_may_go(bench, raw_files, tmp_path, monkeypatch):
    """Downloads and extractions (reviews and source user ids) never go through a link out of the raw folder, to a
    folder of a clone that git does not ignore or to a partial file of either; new files are 0600. Files already
    there are read through any link."""
    clone = fakes.make_clone(tmp_path / "clone", ["/sources/"])
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    archive = f.url.rsplit("/", 1)[1]
    visible, raw = clone / "visible", clone / "sources"
    visible.mkdir()
    raw.mkdir()
    (raw / "amazon").symlink_to(visible, target_is_directory=True)
    (visible / archive).symlink_to(raw_files / "amazon" / archive)
    monkeypatch.setattr(sources, "_open", Server((raw_files / "amazon" / archive).read_bytes(), 50))
    for download in (False, True):
        with pytest.raises(InputError, match="leads out of .* through a symbolic link"):
            listed.prepare(raw, f, download=download, mirror="ucsd")
    assert sorted(path.name for path in visible.iterdir()) == [archive]
    (visible / f.name).symlink_to(raw_files / "amazon" / f.name)  # read only: no write needed
    assert listed.prepare(raw, f, download=False, mirror="ucsd").read_bytes() == (
        raw_files / "amazon" / f.name).read_bytes()
    (raw / "amazon").unlink()
    (raw / "amazon").mkdir()
    (raw / "amazon" / f"{archive}.part").symlink_to(visible / "part")
    with pytest.raises(InputError, match="leads out of"):
        listed.prepare(raw, f, download=True, mirror="ucsd")
    assert not (visible / "part").exists()
    (raw / "amazon" / f"{archive}.part").unlink()
    previous = os.umask(0o022)
    try:
        path = listed.prepare(raw, f, download=True, mirror="ucsd")
    finally:
        os.umask(previous)
    assert {stat.S_IMODE(found.stat().st_mode) for found in (path, path.with_name(archive))} == {0o600}


def test_extraction_stops_at_the_listed_size(bench, raw_files, tmp_path, monkeypatch):
    """An archive that decompresses to more than the listed size (a wrong file, a gzip bomb) is refused as soon as
    the output passes that size, before it is written out in full, and leaves nothing."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon", copy=False)
    (folder / archive).write_bytes(gzip.compress(b"\0" * (f.bytes + 8 * sources._BLOCK)))
    monkeypatch.setattr(sources, "_check", lambda *args, **kwargs: pytest.fail("checked a file of the wrong size"))
    written = []
    original = sources._read_archive

    def read(source, path):
        block = original(source, path)
        written.append(len(block))
        return block

    monkeypatch.setattr(sources, "_read_archive", read)
    with pytest.raises(IntegrityError, match=f"holds more than the {f.bytes:,} bytes of {re.escape(f.name)}"):
        listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    assert sum(written) <= f.bytes + sources._BLOCK
    assert sorted(p.name for p in folder.iterdir()) == [archive]


def test_extractions_that_overlap_share_one_file(bench, raw_files, tmp_path, monkeypatch):
    """Two processes extracting one archive never share a temporary file, and the slower one keeps the
    file the faster one placed."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "goodreads")
    shutil.copy(raw_files / "goodreads" / archive, folder / (f.name + ".extracting"))  # another process's old name
    original = sources._check
    temporaries = []

    def check(raw, entry, path, key, **kwargs):
        if path.name.endswith(".extracting"):  # the other process finishes first
            temporaries.append(path.name)
            shutil.copy(raw_files / "goodreads" / f.name, folder / f.name)
        return original(raw, entry, path, key, **kwargs)

    monkeypatch.setattr(sources, "_check", check)
    path = listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    assert path.read_bytes() == (raw_files / "goodreads" / f.name).read_bytes()
    assert temporaries[0] != f.name + ".extracting"
    assert sorted(p.name for p in folder.iterdir()) == sorted([archive, f.name, f.name + ".extracting"])


def test_leftovers_of_interrupted_transfers_are_removed(bench, raw_files, tmp_path, capsys):
    """A killed extraction of this host and the part of either mirror go once the file is in place; a temporary of
    another host is only named."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    dead = folder / f"{f.name}.{fileio.host_tag()}-{dead_pid()}-0123abcd.extracting"
    other_host = folder / f"{f.name}.ffffffff-1-0123abcd.extracting"
    parts = [folder / (f.name + ".part"), folder / (archive + ".part")]
    for path in (dead, other_host, *parts):
        path.write_bytes(b"partial")
    listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
    assert sorted(p.name for p in folder.iterdir()) == sorted([archive, f.name, other_host.name])
    err = capsys.readouterr().err
    assert f"Removed {dead}, left by an extraction that no longer runs" in err
    assert f"warning: {other_host} is left by an extraction of another host" in err


def test_a_temporary_of_another_pid_namespace_is_kept(tmp_path, monkeypatch, capsys):
    """A temporary of this host name but another PID namespace (a container or batch job) is only named: its pid
    means nothing here, even one that is unused here."""
    dest = tmp_path / "X.jsonl"
    monkeypatch.setattr(fileio, "pid_namespace", lambda: "pid:[1]")
    other = tmp_path / f"X.jsonl.{fileio.host_tag()}-{dead_pid()}-deadbeef{sources.EXTRACTING}"
    monkeypatch.undo()
    other.write_bytes(b"partial")
    sources._remove_orphans(dest)
    assert other.exists() and f"warning: {other} is left by an extraction of another host, container" in \
        capsys.readouterr().err


UNSHARED_SCRIPT = """
import sys
from pathlib import Path
from textprefbench import sources
from textprefbench.errors import InputError
folder = Path(sys.argv[1])
sources._remove_orphans(folder / "X.jsonl")
try:
    with sources._claim(folder / "X.jsonl.gz.part"):
        print("took the lock")
except InputError as error:
    print("refused:", error)
"""


def test_another_pid_namespace_of_this_host_leaves_live_files_alone(tmp_path):
    """A process with the same host name in its own PID namespace (`unshare --pid`, as in a container), where this
    process's pid is unused: it neither takes over this process's download lock nor removes its live extraction
    temporary."""
    if subprocess.run(["unshare", "-Urpf", "true"], capture_output=True).returncode != 0:
        pytest.skip("needs unshare with user namespaces")
    temporary = tmp_path / f"X.jsonl.{fileio.host_tag()}-{os.getpid()}-deadbeef{sources.EXTRACTING}"
    temporary.write_bytes(b"partial")
    with sources._claim(tmp_path / "X.jsonl.gz.part"):
        lock = tmp_path / "X.jsonl.gz.part.lock"
        held = lock.read_text()
        env = {**os.environ, "PYTHONPATH": str(Path(sources.__file__).parents[1])}
        result = subprocess.run(["unshare", "-Urpf", sys.executable, "-c", UNSHARED_SCRIPT, str(tmp_path)],
                                capture_output=True, text=True, env=env, timeout=120)
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.startswith("refused: X.jsonl.gz is being downloaded by process"), result.stdout
        assert lock.read_text() == held and temporary.exists()
    assert not lock.exists()


def test_a_temporary_removed_during_extraction_is_an_input_error(bench, raw_files, tmp_path, monkeypatch):
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    check = sources._check

    def removed(raw, f, path, key, **kw):
        if path.name.endswith(sources.EXTRACTING):
            path.unlink()  # as another process would
        return check(raw, f, path, key, **kw)

    monkeypatch.setattr(sources, "_check", removed)
    with pytest.raises(InputError, match="extracting was removed by another process while .* was extracted to it: "
                                         "rerun the command"):
        listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")


def test_concurrent_extractions(bench, raw_files, tmp_path):
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path / "raw", "amazon")
    start, errors = threading.Barrier(4), []

    def extract():
        start.wait()
        try:
            listed.prepare(tmp_path / "raw", f, download=False, mirror="ucsd")
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    workers = [threading.Thread(target=extract) for _ in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    assert (folder / f.name).read_bytes() == (raw_files / "amazon" / f.name).read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == sorted([archive, f.name])


# --- downloads -------------------------------------------------------------------------------------------------


class Server:
    """A fake https server: serves `body` in pieces of `step` bytes and records the Range headers."""

    def __init__(self, body: bytes, step: int, ranges: bool = True):
        self.body, self.step, self.ranges, self.headers, self.urls = body, step, ranges, [], []

    def __call__(self, request):
        self.urls.append(request.full_url)
        header = request.get_header("Range")
        self.headers.append(header)
        start = int(header[6:-1]) if header and self.ranges else 0
        stream = io.BytesIO(self.body[start:start + self.step])
        stream.status = 206 if start else 200
        stream.headers = {"Content-Range": f"bytes {start}-{start + self.step - 1}/{len(self.body)}"}
        return stream


def test_interrupted_download_resumes(monkeypatch, tmp_path, capsys):
    """Ported from the benchmark's tests."""
    server = Server(b"abcdefg", 3)
    monkeypatch.setattr(sources, "_open", server)
    target = tmp_path / "test.gz"
    assert sources._download("https://example.org/test.gz", target, 7) == target
    assert target.read_bytes() == b"abcdefg"
    assert server.headers == [None, "bytes=3-", "bytes=6-"]
    assert capsys.readouterr().err.splitlines() == [f"Downloading https://example.org/test.gz ({saved})" for saved in
                                                    ("7 bytes", "3 of 7 bytes saved", "6 of 7 bytes saved")]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["test.gz"]  # no part, no lock


def test_download_without_ranges_restarts(monkeypatch, tmp_path):
    (tmp_path / "test.gz.part").write_bytes(b"ab")
    monkeypatch.setattr(sources, "_open", Server(b"abcdefg", 7, ranges=False))
    assert sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7).read_bytes() == b"abcdefg"


@pytest.mark.parametrize("ranges", [True, False])
@pytest.mark.parametrize("link", ["symbolic", "hard"])
@pytest.mark.parametrize("complete", [False, True])
def test_a_part_is_never_written_through_a_link_and_ends_0600(monkeypatch, tmp_path, ranges, link, complete):
    """A part file with another name (a link to a file next to it, which git might not ignore) is refused before a
    request or a change to that file, also a complete part that needs no request; a part an earlier version left with
    another mode gives a 0600 file, written by a 200 or 206 response or promoted as it is."""
    body = b"abcdefg"
    saved = body if complete else b"ab"
    other, part = tmp_path / "other", tmp_path / "test.gz.part"
    other.write_bytes(saved)
    mode = stat.S_IMODE(other.stat().st_mode)
    os.link(other, part) if link == "hard" else part.symlink_to(other)
    server = Server(body, 3 if ranges else 7, ranges=ranges)
    monkeypatch.setattr(sources, "_open", server)
    with pytest.raises(InputError, match="test.gz.part (is a symbolic link|has another name)"):
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7)
    assert other.read_bytes() == saved and stat.S_IMODE(other.stat().st_mode) == mode
    assert server.headers == [] and not (tmp_path / "test.gz").exists()
    part.unlink()
    part.write_bytes(saved)
    part.chmod(0o644)
    path = sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7)
    assert path.read_bytes() == body and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert server.headers == ([] if complete else ["bytes=2-", "bytes=5-"] if ranges else ["bytes=2-"])


def test_download_refusals(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_open", Server(b"abcdefg", 3))
    with pytest.raises(InputError, match="https only"):
        sources._download("http://example.org/test.gz", tmp_path / "test.gz", 7)


def test_a_part_larger_than_the_file_is_downloaded_again(monkeypatch, tmp_path, capsys):
    (tmp_path / "test.gz.part").write_bytes(b"abcdefgh")
    monkeypatch.setattr(sources, "_open", Server(b"abcdefg", 3))
    assert sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7).read_bytes() == b"abcdefg"
    assert "test.gz.part, larger than the file it downloads" in capsys.readouterr().err


class Unranged(Server):
    """A server that ignores ranges and may announce the file's length (Content-Length)."""

    def __init__(self, body: bytes, length: int | None = None):
        super().__init__(body, len(body), ranges=False)
        self.length = length

    def __call__(self, request):
        stream = super().__call__(request)
        stream.headers = {} if self.length is None else {"Content-Length": str(self.length)}
        return stream


@pytest.mark.parametrize("server, part, found", [
    (Unranged(b"abcdefgh"), b"", "has more bytes"),  # stops at the recorded length, never writes the rest
    (Unranged(b"abcdefgh", 8), b"", "is 8 bytes"),  # announced: nothing is downloaded
    (Server(b"abcdefgh", 3), b"abc", "is 8 bytes"),  # the total of a Content-Range
])
def test_a_server_file_of_another_size_is_refused_and_removed(monkeypatch, tmp_path, server, part, found):
    if part:
        (tmp_path / "test.gz.part").write_bytes(part)
    monkeypatch.setattr(sources, "_open", server)
    with pytest.raises(IntegrityError, match=f"^https://example.org/test.gz {found}, sources.json records 7: do this$"):
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7, other_size="do this")
    assert list(tmp_path.iterdir()) == []


def test_download_failure_is_one_line(monkeypatch, tmp_path):
    def fail(request):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(sources, "_open", fail)
    with pytest.raises(RunStopped, match="failed .*rerun the command to resume"):
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7)


def test_a_part_that_cannot_be_written_is_no_network_failure(tmp_path):
    """A rerun would meet a failed write of the part again: the error says what to fix, unlike a network failure."""
    url = "https://example.org/test.gz"
    response = Server(b"abcdefg", 7)(urllib.request.Request(url))
    with pytest.raises(OSError, match="cannot write .*No such file or directory") as raised:  # exit 74
        sources._receive(response, url, tmp_path / "gone" / "test.gz.part", 0, 7, "retry later")
    assert raised.value.errno == errno.ENOENT
    response = Server(b"abcdefg", 7)(urllib.request.Request(url))
    (tmp_path / "locked").mkdir(mode=0o500)
    if not os.access(tmp_path / "locked", os.W_OK):  # not as a user who may write anywhere
        with pytest.raises(InputError, match="cannot write .*: choose a --raw folder you can write"):
            sources._receive(response, url, tmp_path / "locked" / "test.gz.part", 0, 7, "retry later")

    class FullDisk(io.RawIOBase):
        def write(self, block):
            raise OSError(errno.ENOSPC, "No space left on device")

    with pytest.raises(RunStopped, match="cannot write .*: free some space, then rerun the command to resume"):
        sources._copy(io.BytesIO(b"abc"), FullDisk(), tmp_path / "test.gz.part", 3)


def http_error(code: int, reason: str):
    def fail(request):
        raise urllib.error.HTTPError(request.full_url, code, reason, {}, None)

    return fail


@pytest.mark.parametrize("code, reason, gone", [(404, "Not Found", True), (403, "Forbidden", True),
                                                (410, "Gone", True), (503, "Service Unavailable", False),
                                                (429, "Too Many Requests", False), (408, "Request Timeout", False)])
def test_http_errors_that_a_rerun_gets_again_say_where_else(monkeypatch, tmp_path, code, reason, gone):
    """A file the server refuses for good (moved, removed, forbidden) is not worth a rerun: the error says what
    else to do. A server error, a timeout or a rate limit still says to rerun."""
    monkeypatch.setattr(sources, "_open", http_error(code, reason))
    advice = f"is not served \\(HTTP {code} {reason}\\): do that$" if gone else \
        f"failed \\(HTTP {code} {reason}\\): rerun the command to resume$"
    with pytest.raises(InputError if gone else RunStopped, match=f"^https://example.org/test.gz {advice}" if gone
                       else f"^downloading https://example.org/test.gz {advice}"):
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7, unavailable="do that")
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_a_part_beyond_the_servers_file_is_another_size(monkeypatch, tmp_path):
    (tmp_path / "test.gz.part").write_bytes(b"abc")
    monkeypatch.setattr(sources, "_open", http_error(416, "Range Not Satisfiable"))
    with pytest.raises(IntegrityError, match="^https://example.org/test.gz has fewer bytes, sources.json records 7: "
                                             "do this$"):
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7, other_size="do this")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mirror", ["ucsd", "hub"])
def test_a_file_the_mirror_no_longer_serves_names_the_other_ways(bench, monkeypatch, tmp_path, mirror):
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    monkeypatch.setattr(sources, "_open", http_error(404, "Not Found"))
    advice = (f"supply the uncompressed {f.name} in {tmp_path / 'amazon'}, or rerun with --mirror hub"
              if mirror == "ucsd" else "rerun with --mirror ucsd, which downloads it from the publisher")
    with pytest.raises(InputError, match=re.escape(f"is not served (HTTP 404 Not Found): {advice}") + "$"):
        listed.prepare(tmp_path, f, download=True, mirror=mirror)


def dead_pid():
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    return process.pid


HERE = {"host": socket.gethostname(), "pid_namespace": fileio.pid_namespace()}


@pytest.mark.parametrize("holder, taken_over", [
    (HERE | {"pid": os.getpid()}, False),  # a download that runs
    ({"host": "other-node", "pid": 1}, False),  # another host: cannot tell
    (HERE | {"pid": "dead", "pid_namespace": "pid:[1]"}, False),  # another PID namespace (container): cannot tell
    (HERE | {"pid": "dead"}, True),  # killed: its lock is taken over
])
def test_one_download_per_part_file(monkeypatch, tmp_path, holder, taken_over):
    """A second process refuses to write a part file that another download holds."""
    if holder["pid"] == "dead":
        holder = holder | {"pid": dead_pid()}
    (tmp_path / "test.gz.part").write_bytes(b"abc")
    lock = tmp_path / "test.gz.part.lock"
    lock.write_text(json.dumps(holder))
    server = Server(b"abcdefg", 3)
    monkeypatch.setattr(sources, "_open", server)
    if taken_over:
        sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7)
        assert (tmp_path / "test.gz").read_bytes() == b"abcdefg" and not lock.exists()
        assert server.headers == ["bytes=3-", "bytes=6-"]
    else:
        with pytest.raises(InputError, match=re.escape(f"test.gz is being downloaded by process {holder['pid']} on "
                                                       f"{holder['host']} (") + ".*delete test.gz.part.lock if"):
            sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7)
        assert server.urls == [] and lock.exists() and (tmp_path / "test.gz.part").read_bytes() == b"abc"


def test_one_download_takes_over_a_dead_lock(tmp_path):
    """Two downloads of this host that find the same dead lock: one takes it over, the other is refused."""
    lock = tmp_path / "test.gz.part.lock"
    lock.write_text(json.dumps(HERE | {"pid": dead_pid()}))
    start, results = threading.Barrier(2), []

    def download():
        start.wait()
        try:
            with sources._claim(tmp_path / "test.gz.part"):
                results.append("in")
                time.sleep(0.5)
        except InputError as error:
            results.append(str(error))

    threads = [threading.Thread(target=download) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert sorted(results, key=len)[0] == "in" and "is being downloaded by process" in sorted(results, key=len)[1]
    assert not lock.exists() and list(tmp_path.iterdir()) == []


def full_disk(path, *args, **kwargs):
    """A write that fails on a full disk once the file was created."""
    Path(path).touch()
    raise OSError(errno.ENOSPC, "No space left on device", str(path))


def test_lock_on_a_full_disk(monkeypatch, tmp_path):
    """A lock that cannot be written stops the run (a rerun resumes once there is room) and is not left behind,
    where it would refuse every later download."""
    monkeypatch.setattr(Path, "write_text", full_disk)
    with pytest.raises(RunStopped, match="cannot write in .*free some space, then rerun"):
        with sources._claim(tmp_path / "test.gz.part"):
            pass
    assert list(tmp_path.iterdir()) == []
    (tmp_path / "test.jsonl").write_bytes(b"{}")
    (tmp_path / "test.jsonl.part").write_bytes(b"{")
    sources._tidy(tmp_path / "test.jsonl", tmp_path / "test.gz")  # cleanup never stops a task whose file is in place
    assert sorted(path.name for path in tmp_path.iterdir()) == ["test.jsonl", "test.jsonl.part"]
    monkeypatch.undo()
    with sources._claim(tmp_path / "test.gz.part"):
        assert (tmp_path / "test.gz.part.lock").exists()


def test_a_download_lock_released_meanwhile_is_claimed(monkeypatch, tmp_path):
    """A lock released between a failed claim and its read is claimed on a second attempt, not refused."""
    lock = tmp_path / "test.gz.part.lock"
    lock.write_text(json.dumps({"host": "elsewhere", "pid": 1}))
    read = fileio.read_holder

    def released(path, fix):
        monkeypatch.setattr(fileio, "read_holder", read)
        path.unlink()

    monkeypatch.setattr(fileio, "read_holder", released)
    with sources._claim(tmp_path / "test.gz.part"):
        assert json.loads(lock.read_text())["pid"] == os.getpid()


def test_a_lock_without_hard_links(monkeypatch, tmp_path):
    """Where the file system has no hard links the lock is created in place, and removed again if its write fails
    on a full disk."""
    def no_link(source, target):
        raise OSError(errno.EPERM, "Operation not permitted", str(source), None, str(target))

    monkeypatch.setattr(os, "link", no_link)
    with sources._claim(tmp_path / "test.gz.part"):
        assert json.loads((tmp_path / "test.gz.part.lock").read_text())["pid"] == os.getpid()
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(os, "fsync", lambda descriptor: full_disk(tmp_path / "test.gz.part.lock"))
    with pytest.raises(RunStopped, match="cannot write in .*free some space, then rerun"):
        with sources._claim(tmp_path / "test.gz.part"):
            pass
    assert list(tmp_path.iterdir()) == []


def test_download_finished_by_another_process(monkeypatch, tmp_path):
    server = Server(b"abcdefg", 3)
    monkeypatch.setattr(sources, "_open", server)
    original = sources._claim

    def claim(part):  # the other process completes the file while this one waits for the lock
        (tmp_path / "test.gz").write_bytes(b"abcdefg")
        return original(part)

    monkeypatch.setattr(sources, "_claim", claim)
    assert sources._download("https://example.org/test.gz", tmp_path / "test.gz", 7) == tmp_path / "test.gz"
    assert server.urls == [] and sorted(p.name for p in tmp_path.iterdir()) == ["test.gz"]


def test_redirects_to_http_refused():
    handler = sources._HTTPSOnly()
    request = urllib.request.Request("https://example.org/a")
    with pytest.raises(urllib.error.URLError, match="https only"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://example.org/b")
    assert handler.redirect_request(request, None, 302, "Found", {}, "https://example.org/b").full_url.endswith("/b")


@pytest.mark.parametrize("mirror", ["ucsd", "hub"])
def test_prepare_downloads(bench, raw_files, monkeypatch, tmp_path, mirror):
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    body = (raw_files / "amazon" / f.name).read_bytes()
    server = Server(body if mirror == "hub" else (raw_files / "amazon" / f.url.rsplit("/", 1)[1]).read_bytes(), 50)
    monkeypatch.setattr(sources, "_open", server)
    path = listed.prepare(tmp_path, f, download=True, mirror=mirror)
    assert path.read_bytes() == body
    assert set(server.urls) == {listed.url(f, mirror)}
    assert not list(path.parent.glob("*.part"))


def test_hub_mirror_uses_an_archive_already_there(bench, raw_files, monkeypatch, tmp_path):
    """With the file's archive in the raw folder, nothing is downloaded, whatever the mirror."""
    listed, f, archive, folder = archive_only(bench, raw_files, tmp_path, "amazon")

    def refuse(request):
        raise AssertionError(f"downloaded {request.full_url}")

    monkeypatch.setattr(sources, "_open", refuse)
    path = listed.prepare(tmp_path, f, download=True, mirror="hub")
    assert path.read_bytes() == (raw_files / "amazon" / f.name).read_bytes()


def test_corrupt_hub_download_never_becomes_the_file(bench, monkeypatch, tmp_path):
    listed = sources.Sources(bench)
    f = listed.files_for("amazon_x", "items")[0]
    monkeypatch.setattr(sources, "_open", Server(b"x" * f.bytes, 10 ** 6))
    with pytest.raises(IntegrityError, match=re.escape(f"the Hugging Face mirror's {f.hub_path} differs from the "
                                                       f"benchmark's record of {f.name} (size or SHA-256): rerun with "
                                                       "--mirror ucsd")):
        listed.prepare(tmp_path, f, download=True, mirror="hub")
    assert list((tmp_path / "amazon").iterdir()) == []  # no file and no part left


# --- line access -----------------------------------------------------------------------------------------------


def test_read_lines_and_selected(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b"".join(json.dumps({"n": n}).encode() + b"\n" for n in range(1, 11)))
    encoded = np.array([2 * 8 + 0, 1 * 8 + 3, 5 * 8 + 1], dtype=np.uint32)  # lines 2, 3 and 8
    assert [(rank, r["n"]) for rank, r in sources.read_lines(path, encoded)] == [(0, 2), (3, 3), (1, 8)]
    assert [(line, r["n"]) for line, r in sources.read_selected(path, [1, 4, 10])] == [(1, 1), (4, 4), (10, 10)]
    with pytest.raises(IntegrityError, match="ends before line 11"):
        list(sources.read_lines(path, np.array([11 * 8], dtype=np.uint32)))
    with pytest.raises(IntegrityError, match="invalid"):
        list(sources.read_lines(path, np.array([3], dtype=np.uint32)))
    with pytest.raises(IntegrityError, match="repeats or goes back"):
        list(sources.read_selected(path, [4, 4]))
    with pytest.raises(IntegrityError, match="ends before line 12"):
        list(sources.read_selected(path, [12]))
    path.write_bytes(b"[1]\n")
    with pytest.raises(IntegrityError, match="not a JSON object"):
        list(sources.read_selected(path, [1]))


def test_keys_select_the_benchmark_lines(bench, raw_files):
    """The fake keys select, for every public item, its metadata line (lookup keys of its source id)."""
    listed = sources.Sources(bench)
    for dataset in bench.datasets:
        lookup = keys.item_lookup(bench, dataset)
        field = "parent_asin" if dataset.startswith("amazon") else "book_id"
        found = set()
        for name, encoded in keys.item_lines(bench, dataset).items():
            for rank, record in sources.read_lines(raw_files / listed.source_of(listed.files[name]) / name, encoded):
                if rank == 0 and field in record and "title" in record:
                    found.add(lookup[hashlib.sha256(record[field].encode()).hexdigest()[:32]])
        assert found == set(bench.items(dataset).item_id)


@pytest.mark.parametrize("reply", [
    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n400\r\n" + b"x" * 100,  # cut inside a chunk
    b"garbage\r\n\r\n",  # not a status line
])
def test_a_broken_http_response_is_resumable(loopback_only, tmp_path, reply):
    """http.client's own errors (IncompleteRead, BadStatusLine) are not OSErrors: they too say to rerun, which
    resumes from the bytes saved."""
    listener = socket.create_server(("127.0.0.1", 0))

    def serve():
        connection, _ = listener.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(reply)

    threading.Thread(target=serve, daemon=True).start()
    try:
        with pytest.raises(RunStopped, match=r"^downloading http://127\.0\.0\.1:\d+/f failed \((IncompleteRead|"
                                             r"BadStatusLine): .*\): rerun the command to resume$"):
            sources._transfer(f"http://127.0.0.1:{listener.getsockname()[1]}/f", tmp_path / "f.part", 1024)
    finally:
        listener.close()

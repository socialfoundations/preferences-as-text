import errno
import hashlib
import json
import os
import shutil
import socket
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fakes
import pytest

from textprefbench import fileio
from textprefbench.errors import InputError, RunStopped


def test_sha256_file_streams_large_files(tmp_path):
    data = bytes(range(256)) * (3 * fileio.BLOCK // 256 + 7)
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    assert fileio.sha256_file(path) == hashlib.sha256(data).hexdigest()


def test_write_json_atomic_format_and_replace(tmp_path):
    path = tmp_path / "sub" / "run.json"
    fileio.write_json_atomic(path, {"b": 1, "a": [1, 2]})
    assert path.read_text() == '{\n "b": 1,\n "a": [\n  1,\n  2\n ]\n}\n'
    fileio.write_json_atomic(path, {"c": "é"})
    assert json.loads(path.read_text()) == {"c": "é"}
    assert [p.name for p in path.parent.iterdir()] == ["run.json"]  # no temporary left


def test_write_json_atomic_keeps_old_content_on_failure(tmp_path):
    path = tmp_path / "run.json"
    fileio.write_json_atomic(path, {"a": 1})
    with pytest.raises(TypeError):
        fileio.write_json_atomic(path, {"a": object()})
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["run.json"]


def test_claim_json_creates_once(tmp_path):
    path = tmp_path / "a" / "claim.json"
    assert fileio.claim_json(path, {"n": 1}) is True
    assert fileio.claim_json(path, {"n": 2}) is False
    assert json.loads(path.read_text()) == {"n": 1}
    assert [p.name for p in path.parent.iterdir()] == ["claim.json"]


def test_claim_json_one_winner_among_concurrent_claims(tmp_path):
    """In a missing folder, round after round: one claim wins, and every claimer reads the winner's whole file."""
    for n in range(20):
        path = tmp_path / str(n) / "claim.json"
        with ThreadPoolExecutor(16) as pool:
            claims = list(pool.map(lambda k: (fileio.claim_json(path, {"n": k}), json.loads(path.read_text())),
                                   range(64)))
        won = [claimed for claimed, _ in claims]
        assert won.count(True) == 1
        assert all(read == {"n": won.index(True)} for _, read in claims)
        assert [p.name for p in path.parent.iterdir()] == ["claim.json"]


def test_iter_jsonl_ignores_partial_last_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    assert list(fileio.iter_jsonl(path)) == []
    path.write_text('{"a": 1}\n{"a": 2}\n{"a": ')
    assert list(fileio.iter_jsonl(path)) == [{"a": 1}, {"a": 2}]
    path.write_text('{"a": 1}\n')
    assert list(fileio.iter_jsonl(path)) == [{"a": 1}]
    path.write_text('{"a": 1}')
    assert list(fileio.iter_jsonl(path)) == []


@pytest.mark.parametrize("content, expected", [
    (b'{"a": 1}\n{"a": 2', b'{"a": 1}\n'),
    (b'{"a": 1}\n', b'{"a": 1}\n'),
    (b'{"a": ', b""),
    (b"", b""),
])
def test_appending_cuts_an_incomplete_line(tmp_path, content, expected):
    path = tmp_path / "answers.jsonl"
    path.write_bytes(content)
    with fileio.append_private([path]) as (file,):
        assert path.read_bytes() == expected
        file.write("{}\n")
    assert path.read_bytes() == expected + b"{}\n"


def test_appending_cuts_an_incomplete_line_spanning_blocks(tmp_path):
    path = tmp_path / "answers.jsonl"
    complete = b'{"a": 1}\n' * 1000
    path.write_bytes(complete + b"x" * (2 * fileio.BLOCK + 5))
    with fileio.append_private([path]):
        pass
    assert path.read_bytes() == complete


def test_appending_creates_missing_files_only_after_every_check(tmp_path):
    """A refused second file leaves the first, missing one uncreated, and a folder in its place unchanged."""
    first, second = tmp_path / "answers.jsonl", tmp_path / "reasoning.jsonl"
    second.mkdir()
    with pytest.raises(InputError, match="reasoning.jsonl is a folder"), fileio.append_private([first, second]):
        pass
    assert not first.exists() and second.is_dir()
    second.rmdir()
    with fileio.append_private([first, second]) as files:
        assert len(files) == 2
    assert first.read_bytes() == second.read_bytes() == b""


def test_appending_refuses_a_special_file_before_opening_it(tmp_path, monkeypatch):
    """A FIFO (or a device, which an open may act on) is refused without being opened."""
    first, second = tmp_path / "answers.jsonl", tmp_path / "reasoning.jsonl"
    os.mkfifo(second)
    opened, real_open = [], os.open
    monkeypatch.setattr(os, "open", lambda path, *args: opened.append(path) or real_open(path, *args))
    with pytest.raises(InputError, match="reasoning.jsonl is not a file"), fileio.append_private([first, second]):
        pass
    assert second not in opened and not first.exists()


def test_appending_refuses_a_file_of_another_user_before_any_change(tmp_path, monkeypatch):
    """Its mode could not be set: neither file is cut or made 0600."""
    first, second = tmp_path / "answers.jsonl", tmp_path / "reasoning.jsonl"
    for path in (first, second):
        path.write_bytes(b'{}\n{"a"')
        path.chmod(0o644)
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(first).st_uid + 1)
    with pytest.raises(InputError, match="answers.jsonl belongs to another user"), \
            fileio.append_private([first, second]):
        pass
    assert all(path.read_bytes() == b'{}\n{"a"' and path.stat().st_mode & 0o777 == 0o644 for path in (first, second))


def test_take_over_replaces_a_stale_lock_once(tmp_path):
    """Of processes that found the same stale lock, one replaces it; the others leave the new lock alone, also one
    that read the stale lock before the winner replaced it."""
    lock = tmp_path / "LOCK"
    stale = {"host": "h", "pid": 1, "token": "dead"}
    fileio.claim_json(lock, stale)
    start = threading.Barrier(8)

    def take(n):
        start.wait()
        return fileio.take_over(lock, stale, {"host": "h", "pid": 2, "token": f"t{n}"})

    with ThreadPoolExecutor(8) as pool:
        won = list(pool.map(take, range(8)))
    assert won.count(True) == 1
    assert json.loads(lock.read_text())["token"] == f"t{won.index(True)}"
    assert not fileio.take_over(lock, stale, {"token": "late"})  # read the stale holder before the takeover
    assert json.loads(lock.read_text())["token"] == f"t{won.index(True)}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["LOCK"]  # no marker left
    lock.unlink()
    assert not fileio.take_over(lock, stale, {"token": "gone"}) and not lock.exists()  # released: nothing to replace


def marker_of(lock, held):
    """The first takeover marker of the lock file `lock` read as `held` (the name is a protocol between processes)."""
    digest = hashlib.sha256(json.dumps(held, sort_keys=True).encode()).hexdigest()[:16]
    return lock.with_name(f"{lock.name}.taken-{digest}")


def test_take_over_passes_a_marker_left_by_a_killed_takeover(tmp_path):
    """A process killed during its takeover leaves its marker. Once that marker is old and its process gone, the
    next process takes the lock over (with the next marker) instead of waiting for the lock's timeout; a marker of a
    running process, or a recent one, still stops it."""
    lock = tmp_path / "LOCK"
    stale = {"host": "h", "pid": 1, "token": "dead"}
    fileio.claim_json(lock, stale)
    marker = marker_of(lock, stale)
    old = time.time() - 2 * fileio.MARKER_STALE_S
    for content, mtime in ((str(os.getpid()), old), (str(fakes.dead_pid()), time.time())):
        marker.write_text(content)
        os.utime(marker, (mtime, mtime))
        assert not fileio.take_over(lock, stale, {"token": "mine"})
    os.utime(marker, (old, old))
    (tmp_path / f"{marker.name}.1").write_text("")  # a second takeover killed before it wrote its process id
    os.utime(tmp_path / f"{marker.name}.1", (old, old))
    assert fileio.take_over(lock, stale, {"token": "mine"})
    assert json.loads(lock.read_text()) == {"token": "mine"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["LOCK"]  # the markers left behind are removed too


def _lock(kind, folder, timeout=0.5):
    """(the file name, a context manager that takes it) of the shard, download or manifest lock in `folder`."""
    from textprefbench import datasets, sources
    from textprefbench.llm import store

    return {"shard": (store.LOCK, lambda: store.ShardLock(folder)),
            "download": ("x.gz.part.lock", lambda: sources._claim(folder / "x.gz.part")),
            "manifest": (datasets.LOCK, lambda: datasets.manifest_lock(folder, timeout=timeout))}[kind]


def dead_holder(path):
    """A lock at `path` of a process of this host and PID namespace that has exited; returns its content."""
    held = {"host": socket.gethostname(), "pid": fakes.dead_pid(), "token": "dead",
            "pid_namespace": fileio.pid_namespace()}
    fileio.claim_json(path, held)
    return held


@pytest.mark.parametrize("killed_takeover", [False, True])
@pytest.mark.parametrize("kind", ["shard", "download", "manifest"])
def test_the_lock_of_a_dead_holder_is_taken_over_at_once(tmp_path, kind, killed_takeover):
    """Also past the marker of a writer killed while it took the lock over: at once, not at the lock's timeout."""
    name, lock = _lock(kind, tmp_path, timeout=5)
    held = dead_holder(tmp_path / name)
    if killed_takeover:
        marker = marker_of(tmp_path / name, held)
        marker.write_text(str(held["pid"]))
        old = time.time() - 2 * fileio.MARKER_STALE_S
        os.utime(marker, (old, old))
    start = time.monotonic()
    with lock():
        assert json.loads((tmp_path / name).read_text())["pid"] == os.getpid()
    assert time.monotonic() - start < 2 and os.listdir(tmp_path) == []


@pytest.mark.parametrize("kind", ["download", "manifest"])
def test_one_claimer_at_a_time_takes_over_a_dead_lock(tmp_path, kind):
    """Claimers that find the same dead lock at once: one is inside at a time (no MANIFEST entry is lost to two
    read-modify-writes at a time). The MANIFEST lock makes the others wait; the download lock refuses them."""
    name, lock = _lock(kind, tmp_path, timeout=60)
    dead_holder(tmp_path / name)
    start, guard, inside, most, entered, refused = threading.Barrier(12), threading.Lock(), [0], [0], [], []

    def enter(_):
        start.wait()
        try:
            with lock():
                with guard:
                    inside[0] += 1
                    most[0] = max(most[0], inside[0])
                time.sleep(0.05 if kind == "manifest" else 0.5)
                with guard:
                    inside[0] -= 1
                    entered.append(True)
        except InputError as error:
            refused.append(str(error))

    with fakes.bounded(60), ThreadPoolExecutor(12) as pool:
        list(pool.map(enter, range(12)))
    assert most == [1] and os.listdir(tmp_path) == []
    if kind == "manifest":
        assert len(entered) == 12 and refused == []
    else:
        assert entered and refused and all("x.gz is being downloaded by process" in error for error in refused)


@pytest.mark.parametrize("kind", ["download", "manifest"])
def test_a_lock_released_meanwhile_is_claimed(tmp_path, monkeypatch, kind):
    """A lock released between a failed claim and its read is claimed on a second attempt, not refused."""
    name, lock = _lock(kind, tmp_path)
    fileio.claim_json(tmp_path / name, {"host": "elsewhere", "pid": 1})
    read = fileio.read_holder

    def released(path, fix):
        monkeypatch.setattr(fileio, "read_holder", read)
        path.unlink()

    monkeypatch.setattr(fileio, "read_holder", released)
    with lock():
        assert json.loads((tmp_path / name).read_text())["pid"] == os.getpid()


@pytest.mark.parametrize("kind, error, match", [
    ("download", RunStopped, "cannot write in .*free some space, then rerun"), ("manifest", OSError, "No space left")])
def test_a_lock_on_a_full_disk_is_not_left_behind(tmp_path, monkeypatch, kind, error, match):
    """A lock that cannot be written stops the run (a rerun resumes once there is room) and is not left behind,
    where it would refuse every later claim. Without hard links the lock is created in place, and removed again if
    its write fails."""
    name, lock = _lock(kind, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fakes.full_disk)
        with pytest.raises(error, match=match), lock():
            pass
    assert os.listdir(tmp_path) == []

    def no_link(source, target):
        raise OSError(errno.EPERM, "Operation not permitted", str(source), None, str(target))

    monkeypatch.setattr(os, "link", no_link)
    with lock():
        assert json.loads((tmp_path / name).read_text())["pid"] == os.getpid()
    assert os.listdir(tmp_path) == []
    monkeypatch.setattr(os, "fsync", lambda descriptor: fakes.full_disk(tmp_path / name))
    with pytest.raises(error, match=match), lock():
        pass
    assert os.listdir(tmp_path) == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("kind", ["shard", "download", "manifest"])
def test_a_named_pipe_in_place_of_a_lock_is_refused_without_blocking(tmp_path, kind):
    """Reading a pipe would wait for a writer forever (bounded here by an alarm): each lock refuses it at once."""
    name, lock = _lock(kind, tmp_path)
    os.mkfifo(tmp_path / name)
    with fakes.bounded(), pytest.raises(InputError, match=f"{name} is not a file"), lock():
        pass


@pytest.mark.parametrize("kind", ["shard", "download", "manifest"])
def test_a_link_to_nothing_in_place_of_a_lock_is_refused_at_once(tmp_path, kind):
    """No writer can claim a lock name that a dangling symbolic link takes, nor would one remove it: each lock
    refuses it at once (bounded here by an alarm), where reading it as just released would try again forever."""
    name, lock = _lock(kind, tmp_path)
    (tmp_path / name).symlink_to(tmp_path / "missing")
    with fakes.bounded(), pytest.raises(InputError, match="is a symbolic link to a missing file"), lock():
        pass


@pytest.mark.parametrize("kind", ["shard", "download", "manifest"])
def test_a_lock_that_cannot_be_read_is_a_read_error_not_a_holder(tmp_path, monkeypatch, kind):
    """A failed read of a lock of another writer (EIO here) names no holder: each lock passes the OSError on (exit
    74), where reading it as a live holder would report another writer and suggest taking the lock over."""
    name, lock = _lock(kind, tmp_path)
    fileio.claim_json(tmp_path / name, {"host": "elsewhere", "pid": 1, "token": "other"})
    real = os.open

    def failing(path, flags, *args, **kwargs):
        if os.fspath(path) == str(tmp_path / name) and not flags & os.O_CREAT:
            raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", failing)
    with fakes.bounded(), pytest.raises(OSError) as raised, lock():
        pass
    assert raised.value.errno == errno.EIO and not isinstance(raised.value, InputError)


def test_the_manifest_lock_times_out_while_its_holder_keeps_vanishing(tmp_path, monkeypatch):
    """A lock taken again by other writers each time this one finds it released still ends at the timeout."""
    from textprefbench import datasets

    monkeypatch.setattr(fileio, "claim_json", lambda *args: False)
    monkeypatch.setattr(fileio, "read_holder", lambda *args: None)
    with fakes.bounded(), pytest.raises(InputError, match="was taken by other writers each time"):
        with datasets.manifest_lock(tmp_path, timeout=0.05):
            pass


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("kind", ["benchmark", "dataset", "json"])
def test_a_named_pipe_in_place_of_a_json_file_is_refused_without_blocking(tmp_path, kind):
    """A pipe at a MANIFEST.json (of a benchmark, or of a dataset directory to write) or at a JSON file of a run
    (item tags' provenance, say) is refused at once (bounded here by an alarm)."""
    from textprefbench import datasets
    from textprefbench.data import Benchmark

    name, read = {"benchmark": ("MANIFEST.json", lambda: Benchmark(tmp_path)),
                  "dataset": ("MANIFEST.json", lambda: datasets.check_destination(tmp_path, "goodreads_x", [])),
                  "json": ("item_tags-test.json", lambda: fileio.read_json(tmp_path / "item_tags-test.json"))}[kind]
    os.mkfifo(tmp_path / name)
    with fakes.bounded(), pytest.raises(InputError, match=f"{name} is not a file"):
        read()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_private_write_refuses_a_named_pipe_and_keeps_it(tmp_path):
    """A writer checks its file again as it writes: a pipe made there since is refused, not replaced."""
    pipe = tmp_path / "item_tags-test.parquet"
    os.mkfifo(pipe)
    with pytest.raises(InputError, match="item_tags-test.parquet is not a file"):
        fileio.write_private(pipe, lambda temporary: temporary.write_bytes(b"table"))
    assert stat.S_ISFIFO(os.lstat(pipe).st_mode) and os.listdir(tmp_path) == [pipe.name]


def test_holder_gone_only_in_this_host_and_pid_namespace():
    """A dead pid means a gone holder only on this host and PID namespace: in a container or batch job of the same host
    name, another namespace's pids mean nothing here. A live pid a later process took (another start time) is gone."""
    here = {"host": socket.gethostname(), "pid_namespace": fileio.pid_namespace()}
    assert fileio.holder_gone(here | {"pid": fakes.dead_pid()})
    assert not fileio.holder_gone(here | {"pid": os.getpid()})
    assert not fileio.holder_gone(fileio.lock_owner())
    assert not fileio.holder_gone(here | {"pid": fakes.dead_pid(), "host": "elsewhere"})
    for pid in ("1", True, 0, -5, None):
        assert not fileio.holder_gone(here | {"pid": pid})
    if fileio.pid_namespace() is not None:
        assert not fileio.holder_gone(here | {"pid": fakes.dead_pid(), "pid_namespace": "pid:[1]"})
        assert not fileio.holder_gone({"host": socket.gethostname(), "pid": fakes.dead_pid()})  # names no namespace
    if fileio.process_start(os.getpid()) is not None:
        assert fileio.holder_gone(here | {"pid": os.getpid(), "process_start": fileio.process_start(os.getpid()) + 1})


def test_content_key_waits_until_a_file_is_settled(tmp_path):
    """No key while the timestamp of a just-written file may still be shared by its next version; afterwards one
    that changes with the size, mtime, inode or ctime."""
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    assert fileio.content_key(path, path.stat()) is None
    os.utime(path, (time.time() - 60,) * 2)
    key = fileio.content_key(path, path.stat())
    assert key == fileio.content_key(path, path.stat()) and key[:2] == (str(path), 3)
    replacement = tmp_path / "g"
    replacement.write_bytes(b"abd")
    os.utime(replacement, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns))
    os.replace(replacement, path)  # an atomic replace with the same size and mtime: another inode
    assert fileio.content_key(path, path.stat()) != key


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_private_writes_check_the_file_itself(tmp_path):
    """In a clone, a private file goes only where git ignores the file itself: not to a file named as an ignored
    folder (`/scores/`), not through a final link into an ignored folder (an atomic replace writes the link's own
    name), and not through a link inside the folder `within` that leads out of it."""
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    write = lambda path: path.write_text("u1,0.5\n")  # noqa: E731
    with pytest.raises(InputError, match="not ignored by git"):
        fileio.write_private(clone / "scores", write)
    (clone / "scores").mkdir()
    (clone / "alias.csv").symlink_to(clone / "scores" / "inside.csv")
    with pytest.raises(InputError, match="alias.csv is inside a clone .* not ignored by git"):
        fileio.write_private(clone / "alias.csv", write)
    (clone / "visible").mkdir()
    (clone / "scores" / "d").symlink_to(clone / "visible", target_is_directory=True)
    for path in (clone / "scores" / "d" / "x.csv", clone / "scores" / "d"):
        with pytest.raises(InputError, match="leads out of .* through a symbolic link"):
            fileio.check_private(path, file=path.name == "x.csv", within=clone / "scores")
    with pytest.raises(InputError, match="leads out of"), fileio.append_private([clone / "scores" / "d" / "x.jsonl"],
                                                                                within=clone / "scores"):
        pass
    assert sorted(os.listdir(clone / "visible")) == [] and not (clone / "scores" / "inside.csv").exists()
    fileio.write_private(clone / "scores" / "users.csv", write, within=clone / "scores")
    assert (clone / "scores" / "users.csv").read_text() == "u1,0.5\n"


def test_private_files_are_0600_also_in_folders_that_exist(tmp_path):
    previous = os.umask(0o022)
    try:
        (tmp_path / "shared").mkdir(mode=0o755)
        fileio.write_private(tmp_path / "shared" / "a.csv", lambda path: path.write_text("x"))
        fileio.write_private(tmp_path / "new" / "b.csv", lambda path: path.write_text("x"))
        with fileio.append_private([tmp_path / "shared" / "c.jsonl"]) as (file,):
            file.write("{}\n")
    finally:
        os.umask(previous)
    for path in (tmp_path / "shared" / "a.csv", tmp_path / "new" / "b.csv", tmp_path / "shared" / "c.jsonl"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path
    assert stat.S_IMODE((tmp_path / "new").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "shared").stat().st_mode) == 0o755  # a folder that existed keeps its mode


def test_private_write_errors_name_the_destination(tmp_path):
    """A library that names no file (PyArrow: PermissionError 13 without a filename) still gives an input error for the
    destination; a full disk stops (3), other system errors stay OSErrors (74). A loop of links is not a valid path."""
    def failing(number):
        def write(path):
            raise OSError(number, os.strerror(number))
        return write

    target = tmp_path / "out" / "x.parquet"
    with pytest.raises(InputError, match=f"cannot write {target} .*Permission denied"):
        fileio.write_private(target, failing(errno.EACCES))
    with pytest.raises(RunStopped, match="free some space"):
        fileio.write_private(target, failing(errno.ENOSPC))
    with pytest.raises(OSError) as raised:
        fileio.write_private(target, failing(errno.EIO))
    assert raised.value.errno == errno.EIO and not isinstance(raised.value, InputError)
    assert os.listdir(tmp_path / "out") == []
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    with pytest.raises(InputError, match="is not a valid path"):
        fileio.write_private(tmp_path / "loop" / "x.csv", failing(errno.EIO))


def test_atomic_write_errors_name_the_destination(tmp_path):
    """A failed write of the temporary file, or its replace onto a folder, names the file asked for, with the same
    errno; an error of another file is kept as it is."""
    def denied(temporary):
        raise PermissionError(errno.EACCES, "Permission denied", str(temporary))

    (tmp_path / "folder").mkdir()
    for path, write, number in [(tmp_path / "a.json", denied, errno.EACCES),
                                (tmp_path / "folder", lambda temporary: temporary.write_text("x"), errno.EISDIR)]:
        with pytest.raises(OSError) as raised:
            fileio.write_atomic(path, write)
        assert (raised.value.errno, raised.value.filename) == (number, str(path))
    with pytest.raises(FileNotFoundError) as raised:
        fileio.write_atomic(tmp_path / "b.json", lambda temporary: open(tmp_path / "missing"))
    assert raised.value.filename == str(tmp_path / "missing")
    assert sorted(os.listdir(tmp_path)) == ["folder"]


def other_namespace(patch):
    with patch.context() as inner:
        inner.setattr(fileio, "pid_namespace", lambda: "pid:[1]")
        return f"{fileio.host_tag()}-{fakes.dead_pid()}-deadbeef"


@pytest.mark.parametrize("name, removed, named", [
    (lambda patch: f"{fileio.host_tag()}-{fakes.dead_pid()}-0123abcd", True, False),  # a dead process of this host
    (lambda patch: f"{fileio.host_tag()}-{os.getpid()}-0123abcd", False, False),  # a running one
    (lambda patch: "ffffffff-1-0123abcd", False, True),  # another host
    (other_namespace, False, True),  # a container or batch job of this host name: its pid means nothing here
    (lambda patch: "ede138cf3df1", False, True),  # an earlier version's name, without host and pid
])
def test_remove_orphans(tmp_path, monkeypatch, capsys, name, removed, named):
    path = tmp_path / f"x.parquet.{name(monkeypatch)}.partial"
    path.write_bytes(b"partial")
    for _ in range(2):  # named once per process
        fileio.remove_orphans(tmp_path.glob("*.partial"), ".partial", "a link task")
    err = capsys.readouterr().err
    assert path.exists() is not removed
    assert err.count(f"Removed {path}, left by a link task that no longer runs") == removed
    assert err.count(f"warning: {path} is left by a link task of another host, container or an earlier version: "
                     "delete it if no such process runs") == named


def test_source_clone_is_the_clone_that_holds_the_path(tmp_path):
    """A folder in a clone of the repository (with textprefbench/pyproject.toml) is in that clone, at any depth; a
    folder of another git work tree, or of none, is in no clone."""
    clone = tmp_path / "clone"
    (clone / "textprefbench").mkdir(parents=True)
    (clone / "textprefbench" / "pyproject.toml").write_text("")
    (clone / ".git").mkdir()
    assert fileio.source_clone(clone / "runs" / "new") == fileio.source_clone(clone) == clone
    (clone / "other" / ".git").mkdir(parents=True)
    assert fileio.source_clone(clone / "other" / "runs") is None
    assert fileio.source_clone(tmp_path / "elsewhere") is None

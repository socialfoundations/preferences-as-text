"""The run store: one run per --out, claims, attempts, answer files and shard locks. The cases of the vLLM
runner prefs-bench are ported with its messages."""
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import fakes
import llm_fakes
import pytest
from llm_fakes import new_run, part, planned_run

from textprefbench import fileio
from textprefbench.data import Benchmark
from textprefbench.errors import InputError
from textprefbench.llm import runner, settings, store

SRC = Path(__file__).resolve().parents[1] / "src"


def write_rows(folder, rows, reasoning=None):
    with folder.writer() as write:
        for row in rows:
            write(row, reasoning)


def row(user="u1", item="a", attempt=1, score=0.5, **extra):
    return {"user_id": user, "item_id": item, "attempt": attempt, "score": score, "answer": "[[5]]", **extra}


# --- answer files ----------------------------------------------------------------------------------------------


def test_reading_never_changes_a_file_in_use(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n{"a": 2')
    assert list(store.iter_jsonl(path)) == [{"a": 1}] and path.read_text().endswith('{"a": 2')
    assert list(store.iter_jsonl(tmp_path / "absent.jsonl")) == []


def test_a_damaged_complete_line_is_one_input_error(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n{"a": \n')
    with pytest.raises(InputError, match=r"answers.jsonl:2 is not a JSON row: restore the file, or start again"):
        list(store.iter_jsonl(path))


def test_cut_partial_line(tmp_path):
    folder = new_run(tmp_path)
    write_rows(folder, [row()])
    with (folder.folder / store.ANSWERS).open("a") as file:
        file.write('{"user_id": "u1", "it')
    write_rows(new_run(tmp_path), [row(item="b")])
    rows = list(fileio.iter_jsonl(folder.folder / store.ANSWERS))
    assert [found["item_id"] for found in rows] == ["a", "b"]


@pytest.mark.parametrize("unsafe", [store.ANSWERS, store.REASONING])
@pytest.mark.parametrize("kind, message", [
    ("link out", "leads out of .* through a symbolic link"),
    ("link in", "is a symbolic link"),
    ("hard link", "has another name"),
])
def test_unsafe_reply_files_are_refused_before_any_change(tmp_path, unsafe, kind, message):
    """A reply file that is a symbolic link (out of the run folder or within it) or has a second name is refused before
    either file is cut, made 0600, created or written: its target and the other file keep their bytes and modes."""
    folder = new_run(tmp_path / "out")
    folder.folder.mkdir(parents=True, exist_ok=True)
    target = (tmp_path / "out" if kind == "link in" else tmp_path) / "unrelated.log"
    target.write_bytes(b"unrelated bytes")
    target.chmod(0o644)
    other = folder.folder / ({store.ANSWERS, store.REASONING} - {unsafe}).pop()
    other.write_bytes(b'{"partial')
    other.chmod(0o640)
    if kind == "hard link":
        (folder.folder / unsafe).hardlink_to(target)
    else:
        (folder.folder / unsafe).symlink_to(target)
    with pytest.raises(InputError, match=message), folder.writer() as write:
        write(row(), "thought")
    for path, content, mode in ((target, b"unrelated bytes", 0o644), (other, b'{"partial', 0o640)):
        assert (path.read_bytes(), path.stat().st_mode & 0o777) == (content, mode), path


def test_reasoning_before_answer(tmp_path):
    """Each request's reasoning row is on disk before its answer row, with the same key and attempt."""
    folder = new_run(tmp_path)
    seen = []
    with folder.writer() as write:
        write(row(), "thought", "provider/model-1")
        seen.append([len(list(fileio.iter_jsonl(folder.folder / name))) for name in (store.REASONING, store.ANSWERS)])
        write(row(item="b", score=None), "more")
    assert seen == [[1, 1]]
    assert list(fileio.iter_jsonl(folder.folder / store.REASONING)) == [
        {"user_id": "u1", "item_id": "a", "attempt": 1, "reasoning": "thought", "model": "provider/model-1"},
        {"user_id": "u1", "item_id": "b", "attempt": 1, "reasoning": "more"}]


def test_a_refused_row_is_not_written(tmp_path):
    folder = new_run(tmp_path)
    with pytest.raises(InputError, match="score 1.5"), folder.writer() as write:
        write(row(score=1.5), "x")
    assert not (folder.folder / store.ANSWERS).read_text()


# --- attempts --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rows, message", [
    ([row(), row(attempt=2)], "attempt 2 for item a of a user is repeated, out of order, after a score"),
    ([row(score=None), row(score=None)], "attempt 1"),  # twice
    ([row(attempt=2)], "attempt 2"),  # the first is missing
    ([row(score=None), row(attempt=2, score=None), row(attempt=3, score=None), row(attempt=4)], "the 3 allowed"),
    ([row(score=1.7)], "score 1.7"),
    ([row(score=float("nan"))], "score nan"),
    ([row(score="0.5")], "score 0.5"),
    ([row(attempt=True)], "attempt True"),
    ([{"user_id": "u1", "attempt": 1, "score": 0.5}], "lacks item_id"),
])
def test_attempts_refusals(rows, message):
    attempts = store.Attempts(3)
    with pytest.raises(InputError, match=message) as raised:
        for found in rows:
            attempts.add(found)
    assert "u1" not in str(raised.value)  # user ids may be a source's


def test_attempts_of_profiles():
    attempts = store.Attempts(2, ("user_id",), "tags")
    attempts.add({"user_id": "u1", "attempt": 1, "tags": None})
    assert attempts.open(("u1",))
    attempts.add({"user_id": "u1", "attempt": 2, "tags": ["cozy mysteries", "dogs"]})
    assert not attempts.open(("u1",)) and attempts.tries[("u1",)] == 2
    for bad in ([], ["ok", ""], "cozy", [1]):
        with pytest.raises(InputError, match="tags"):
            store.Attempts(2, ("user_id",), "tags").add({"user_id": "u2", "attempt": 1, "tags": bad})
    with pytest.raises(InputError, match="after a profile"):
        attempts.add({"user_id": "u1", "attempt": 3, "tags": ["x"]})


# --- one run per --out -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, changes", [
    ("model", {"model": "other"}),
    ("template", {"template": {"effort": "low"}}),
    ("attempts", {"attempts": 4}),
    ("max_users", {"max_users": 5}),
    ("backend", {"backend": "api"}),
    ("request", {"request": {"seed": 1}}),
    ("model_path", {"session": {"model_path": "other/m"}}),
    ("seed", {"session": {"seed": 1}}),
    ("model_commit", {"session": {"engine": {"revision": "2" * 40}}}),  # pinned to other weights: refused unloaded
    ("effective sampling", {"session": {"sampling": "T=2"}}),
    ("model_commit", {"session": {"model_commit": "2"}}),
])
def test_one_run_per_out(tmp_path, name, changes):
    """Other settings cannot resume a run; the datasets of a run share their settings, too."""
    new_run(tmp_path, {"model_commit": "1"})
    for dataset in ("d", "another"):
        with pytest.raises(InputError, match=f"different {name}"):
            new_run(tmp_path, **{"dataset": dataset, **changes})


def test_other_inputs_cannot_resume_a_dataset(tmp_path):
    inputs = {"candidates": "sha256:1", "user_order": None, "prompt": "sha256:p"}
    new_run(tmp_path, inputs=inputs, benchmark_revision="r1")
    new_run(tmp_path, inputs=inputs, benchmark_revision="r2")  # informational only
    new_run(tmp_path, dataset="another", inputs={**inputs, "candidates": "sha256:2"})  # another dataset
    with pytest.raises(InputError, match="this run used other candidates, prompt for d"):
        new_run(tmp_path, inputs={**inputs, "candidates": "sha256:2", "prompt": "sha256:q"})


@pytest.mark.parametrize("name, values", [("model_commit", ("A", "B")), ("effective sampling", ("T=1", "T=2"))])
def test_an_unknown_value_does_not_hide_a_difference(tmp_path, name, values):
    key = "sampling" if name == "effective sampling" else name
    for value in (None, values[0]):
        new_run(tmp_path, {key: value})
    with pytest.raises(InputError, match=f"different {name}"):
        new_run(tmp_path, {key: values[1]})


def test_pinning_the_loaded_commit_resumes_a_run():
    """A Hub-id run whose branch moved is finished by pinning engine.revision to the commit it loaded."""
    first = {"engine": {"max_model_len": 32768}, "model_commit": "a" * 40}
    run = {"model": "org/m", "dataset": "d", "split": "test", "shard": "0/1", "attempts": 5, "scoring": 2}
    for pinned in ({"model_commit": None}, {"model_commit": "a" * 40}):
        session = {"engine": {"max_model_len": 32768, "revision": "a" * 40}, **pinned}
        store.check_one_run(Path("/x"), [{**run, "sessions": [first, session]}])
    moved = {"engine": {"max_model_len": 32768}, "model_commit": "b" * 40}
    with pytest.raises(InputError, match="different model_commit"):
        store.check_one_run(Path("/x"), [{**run, "sessions": [first, moved]}])


def test_a_run_scored_by_the_old_rule_is_not_continued(tmp_path):
    new_run(tmp_path)
    for file in tmp_path.rglob("run*.json"):  # as written before the rule was recorded
        file.write_text(json.dumps({key: value for key, value in json.loads(file.read_text()).items()
                                    if key != "scoring"}))
    with pytest.raises(InputError, match=r"scoring.*prefs-bench 0.1 or 0.2\) does not resume"):
        new_run(tmp_path)


def test_a_resumed_shard_keeps_its_description(tmp_path):
    new_run(tmp_path, benchmark_revision="r1", inputs={"candidates": "sha256:1"})
    folder = new_run(tmp_path, benchmark_revision="r2", inputs={"candidates": "sha256:1"})
    run = json.loads((folder.folder / "run.json").read_text())
    assert run["benchmark_revision"] == "r1" and len(run["sessions"]) == 2


@pytest.mark.parametrize("changes", [{"dataset": "another", "session": {"seed": 1}}, {"shard": "0/2"}])
def test_two_jobs_with_other_settings_cannot_start_together(tmp_path, changes):
    """The second job passes its checks before the first has saved anything, and saves while the first is checking."""
    (first, session), (second, other) = planned_run(tmp_path), planned_run(tmp_path, **changes)
    check = first.check

    def slow_check(session):
        first.check = check
        check(session)
        second.add_session(other)
    first.check = slow_check
    with pytest.raises(InputError):
        first.add_session(session)
        first.add_session(session)
    assert len(list(tmp_path.glob("*/test/part-*/run.json"))) <= 1


@pytest.mark.parametrize("session, changes", [({}, {"request": {"stop": ("END",)}}),
                                              ({"engine": {"hf_overrides": {"a": float("nan")}}}, {}),
                                              ({"gpus": object()}, {})])
def test_a_run_that_run_json_cannot_store_claims_nothing(tmp_path, session, changes):
    """A description or session made outside `runner` with a value run.json would not read back as it is (a tuple,
    nan, an object) is refused before any claim or run.json is written."""
    folder, full = planned_run(tmp_path, session, **changes)
    with pytest.raises(InputError, match="run.json cannot store"):
        folder.add_session(full)
    assert [path for path in tmp_path.rglob("*") if path.is_file()] == []


CLAIMING = """
import sys
from pathlib import Path
sys.path[:0] = [sys.argv[3], sys.argv[4]]
from llm_fakes import new_run
from textprefbench.errors import InputError
try:
    new_run(Path(sys.argv[1]), {"seed": int(sys.argv[2])})
except InputError:
    print("refused")
else:
    print("saved")
"""


def test_claims_concurrent_processes(tmp_path):
    """Of several processes that start one run with different seeds at once, exactly one saves its session."""
    script = tmp_path / "claim.py"
    script.write_text(CLAIMING)
    jobs = [subprocess.Popen([sys.executable, str(script), str(tmp_path / "out"), str(seed), str(SRC),
                              str(Path(__file__).parent)], stdout=subprocess.PIPE, text=True) for seed in range(6)]
    outcomes = sorted(job.communicate(timeout=120)[0].strip() for job in jobs)
    assert outcomes == ["refused"] * 5 + ["saved"]
    run = json.loads((tmp_path / "out" / "run-test.json").read_text())
    assert json.loads((part(tmp_path / "out") / "run.json").read_text())["sessions"] == run["sessions"]


def test_a_dataset_that_starts_during_the_check_is_accepted(tmp_path, monkeypatch):
    """Another job saves its run.json and first answer between two looks at its folder."""
    run, session = planned_run(tmp_path)
    part(tmp_path).mkdir(parents=True)
    exists = store.Path.exists

    def slow_exists(path):
        found = exists(path)
        if path == part(tmp_path) / "run.json" and not found:
            monkeypatch.undo()
            score_one(run, session)
        return found
    monkeypatch.setattr(store.Path, "exists", slow_exists)
    new_run(tmp_path, dataset="another")


def score_one(run, session):
    run.add_session(session)
    (run.folder / store.ANSWERS).write_text(json.dumps(row()) + "\n")


def test_rows_of_another_shard_cannot_be_resumed(tmp_path):
    run, session = planned_run(tmp_path)
    score_one(run, session)
    file = run.folder / store.ANSWERS
    file.write_text(file.read_text().replace('"u1"', '"u9"'))
    with pytest.raises(InputError, match="outside"):
        new_run(tmp_path)


def test_another_number_of_shards_cannot_resume_a_dataset(tmp_path):
    new_run(tmp_path)
    with pytest.raises(InputError, match="shards"):
        new_run(tmp_path, shard="0/2")
    new_run(tmp_path, dataset="another", shard="0/2")


def test_other_hardware_can_resume_a_run(tmp_path):
    new_run(tmp_path, {"gpus": "2 x A", "engine": {"max_model_len": 9, "max_num_seqs": 256}})
    new_run(tmp_path, {"gpus": "8 x B", "engine": {"max_model_len": 9, "max_num_seqs": 64}})
    assert len(json.loads((part(tmp_path) / "run.json").read_text())["sessions"]) == 2


@pytest.mark.parametrize("damage, message", [
    (lambda folder: (folder / "run.json").rename(folder / "moved.json"), "holds answers but no run.json"),
    (lambda folder: (folder / "run.json").write_text("{"), "not valid JSON"),
    (lambda folder: (folder / "run.json").write_text('{"dataset": "d"}'), "lacks split, shard"),
])
def test_damaged_run_files_are_refused(tmp_path, damage, message):
    folder = new_run(tmp_path)
    write_rows(folder, [row()])
    damage(folder.folder)
    with pytest.raises(InputError, match=message):
        store.load_runs(tmp_path, "test")


def test_legacy_runs_are_compared_by_their_inputs(tmp_path):
    """With the benchmark, a prefs-bench run (no inputs, a MANIFEST digest) and a new run of the same dataset are
    compared by the inputs the manifest stands for."""
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x",), n_users=3, baselines=False,
                                  linking=False)
    bench, out, options = Benchmark(root), tmp_path / "out", settings.load("", "stub")
    task = llm_fakes.task(bench, "amazon_x", "test", max_users=None, shard=(0, 2))
    found = runner.description(bench, "amazon_x", "test", model="m", backend="stub", settings=options,
                               max_users=None, shard=(0, 2), attempts=5)
    legacy = {key: value for key, value in found.items() if key not in store.PER_DATASET}
    legacy["benchmark_manifest_sha256"] = bench.manifest_sha256()
    store.RunFolder(out, legacy, {"model_path": "m"}, task.keys(), task, bench=bench).add_session({"model_path": "m"})
    other = llm_fakes.task(bench, "amazon_x", "test", max_users=None, shard=(1, 2))
    second = {**found, "shard": "1/2"}
    store.RunFolder(out, second, {"model_path": "m"}, other.keys(), other, bench=bench)
    changed = {**second, "inputs": {**second["inputs"], "prompt": "sha256:0"}}
    with pytest.raises(InputError, match="this run used other prompt for amazon_x"):
        store.RunFolder(out, changed, {"model_path": "m"}, other.keys(), other, bench=bench)
    # Without the benchmark, the inputs of the prefs-bench shard are unknown: its manifest must be the same.
    store.RunFolder(out, changed, {"model_path": "m"}, other.keys(), other)
    with pytest.raises(InputError, match="different benchmark_manifest_sha256 .amazon_x, shard 1/2.; use one run "
                                         "folder"):
        store.RunFolder(out, {**second, "benchmark_manifest_sha256": "1" * 64}, {"model_path": "m"}, other.keys(),
                        other)
    legacy["benchmark_manifest_sha256"] = "0" * 64
    with pytest.raises(InputError, match="unknown to textprefbench"):
        store.check_one_run(out, [{**legacy, "sessions": [{}]}], bench)


def test_legacy_runs_without_the_benchmark_need_one_manifest():
    """The prefs-bench rule: without the benchmark, shards of one dataset of a prefs-bench run, or a new shard
    joining one, must name the same benchmark manifest; datasets may differ."""
    base = {"model": "m", "split": "test", "attempts": 5, "scoring": 2, "sessions": [{"model_path": "m"}]}
    first = {**base, "dataset": "d", "shard": "0/2", "benchmark_manifest_sha256": "a"}
    new = {**base, "dataset": "d", "shard": "1/2", "benchmark_manifest_sha256": "c", "inputs": {"prompt": "sha256:1"}}
    for second in ({**first, "shard": "1/2", "benchmark_manifest_sha256": "b"}, new):
        with pytest.raises(InputError, match="different benchmark_manifest_sha256 .d, shard 1/2.; use one run folder"):
            store.check_one_run(Path("/x"), [first, second])
    other_dataset = {**first, "dataset": "e", "shard": "0/1", "benchmark_manifest_sha256": "b"}
    store.check_one_run(Path("/x"), [first, {**first, "shard": "1/2"}, other_dataset])
    store.check_one_run(Path("/x"), [new, {**new, "shard": "0/2", "benchmark_manifest_sha256": "d"}])  # inputs agree


def test_identity_defaults_of_old_runs():
    old = {"model": "m", "dataset": "d", "split": "test", "shard": "0/1", "attempts": 5, "scoring": 2,
           "benchmark_manifest_sha256": "x", "sessions": []}
    new = {**old, "inputs": {}, "inputs_sha256": "y", "benchmark_revision": "z", "dataset": "e", "shard": "1/4"}
    session = {"engine": {"max_num_seqs": 1, "revision": "v"}, "model_path": "p", "seed": 0, "sampling": "S"}
    assert store.identity(old, session) == store.identity(new, {**session, "engine": {"revision": "v"}})
    assert "engine.revision" not in store.identity(old, session) and store.identity({"x": 1}, {})["scoring"] == 1
    assert store.identity(old, {"engine": {"revision": "a" * 40}})["model_commit"] == "a" * 40
    assert store.identity({}, {})["task"] == "score" and store.identity({}, {})["backend"] == "vllm"


# --- shard locks -----------------------------------------------------------------------------------------------


def lock_file(folder, **content):
    """A lock as ShardLock writes it, in this process's PID namespace unless `content` names another."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / store.LOCK).write_text(json.dumps({"started": "2026-01-01T00:00:00Z",
                                                 "pid_namespace": fileio.pid_namespace(), **content}))


def test_lock_refuses_live_writer(tmp_path):
    lock_file(tmp_path / "d" / "test" / "part-1-of-4", host=socket.gethostname(), pid=os.getppid())
    with pytest.raises(InputError, match=r"shard 1/4 of d is written by .* pid \d+ since 2026-01-01T00:00:00Z; if "
                                         "that job is gone, rerun with --steal-lock"):
        store.ShardLock(tmp_path / "d" / "test" / "part-1-of-4").__enter__()
    lock_file(tmp_path / "x", host="elsewhere", pid=1)
    with pytest.raises(InputError, match="--steal-lock"):
        store.ShardLock(tmp_path / "x").__enter__()


def test_lock_takes_over_dead_pid(tmp_path, capsys):
    lock_file(tmp_path, host=socket.gethostname(), pid=fakes.dead_pid())
    with store.ShardLock(tmp_path):
        held = json.loads((tmp_path / store.LOCK).read_text())
        assert held["pid"] == os.getpid() and held["host"] == socket.gethostname()
    assert "warning: taking over" in capsys.readouterr().err and not (tmp_path / store.LOCK).exists()


@pytest.mark.skipif(fileio.pid_namespace() is None, reason="needs /proc")
def test_a_lock_of_another_pid_namespace_is_never_stale(tmp_path):
    """A container with the same host name but its own PID namespace: its pid means nothing here."""
    for namespace in ("pid:[1]", None):  # another namespace, or a lock that does not name one
        lock_file(tmp_path, host=socket.gethostname(), pid=fakes.dead_pid(), pid_namespace=namespace)
        with pytest.raises(InputError, match="--steal-lock"):
            store.ShardLock(tmp_path).__enter__()


@pytest.mark.skipif(fileio.process_start(os.getpid()) is None, reason="needs /proc")
def test_a_reused_pid_does_not_keep_a_lock(tmp_path, capsys):
    """The pid of the lock runs, but it is a process that started at another time: the writer is gone."""
    parent = os.getppid()
    lock_file(tmp_path, host=socket.gethostname(), pid=parent, process_start=fileio.process_start(parent) + 1)
    with store.ShardLock(tmp_path):
        held = json.loads((tmp_path / store.LOCK).read_text())
        assert held["pid"] == os.getpid() and held["process_start"] == fileio.process_start(os.getpid())
        assert held["pid_namespace"] == fileio.pid_namespace()
    assert "that process is gone" in capsys.readouterr().err
    lock_file(tmp_path, host=socket.gethostname(), pid=parent, process_start=fileio.process_start(parent))
    with pytest.raises(InputError, match="--steal-lock"):
        store.ShardLock(tmp_path).__enter__()


TAKING_OVER = """
import sys, time
sys.path.insert(0, sys.argv[3])
from textprefbench.errors import InputError
from textprefbench.llm import store
gone = store.ShardLock._gone
def slow(held):
    found = gone(held)
    time.sleep(float(sys.argv[2]))  # between finding the lock stale and taking it over
    return found
store.ShardLock._gone = staticmethod(slow)
try:
    with store.ShardLock(sys.argv[1]):
        print("holding", flush=True)
        time.sleep(2.5)
except InputError as error:
    print(error, flush=True)
"""


def test_one_of_two_jobs_takes_over_a_stale_lock(tmp_path):
    """Two jobs that find the same stale lock: one takes it over, the other stops."""
    lock_file(tmp_path, host=socket.gethostname(), pid=fakes.dead_pid(), token="stale")
    jobs = []
    for delay in ("1", "0"):
        jobs.append(subprocess.Popen([sys.executable, "-c", textwrap.dedent(TAKING_OVER), str(tmp_path), delay,
                                      str(SRC)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True))
        time.sleep(0.3)
    said = sorted(job.communicate(timeout=60)[0].strip() for job in jobs)
    assert said[1] == "holding" and "another job is taking over the lock of" in said[0], said
    assert not list(tmp_path.glob(".lock*"))


def test_a_takeover_killed_midway_does_not_block_the_shard(tmp_path, capsys):
    """A job killed while it took over a dead writer's lock leaves its marker (`fileio.take_over`): once that marker is
    old and its process gone, the next run takes the lock over instead of asking for --steal-lock."""
    lock_file(tmp_path, host=socket.gethostname(), pid=fakes.dead_pid(), token="stale")
    stale = json.loads((tmp_path / store.LOCK).read_text())
    digest = hashlib.sha256(json.dumps(stale, sort_keys=True).encode()).hexdigest()[:16]
    marker = tmp_path / f"{store.LOCK}.taken-{digest}"
    marker.write_text(str(stale["pid"]))
    os.utime(marker, (0, 0))
    with store.ShardLock(tmp_path):
        assert json.loads((tmp_path / store.LOCK).read_text())["pid"] == os.getpid()
    assert "that process is gone" in capsys.readouterr().err and not list(tmp_path.iterdir())


def test_a_lock_without_a_valid_pid_is_never_stale(tmp_path):
    """A damaged lock (pid 0 or negative, which os.kill reads as a process group) is not taken over."""
    for pid in (0, -5, True):
        lock_file(tmp_path, host=socket.gethostname(), pid=pid)
        with pytest.raises(InputError, match="--steal-lock"):
            store.ShardLock(tmp_path).__enter__()


def test_steal_lock(tmp_path, capsys):
    lock_file(tmp_path, host="elsewhere", pid=1)
    with store.ShardLock(tmp_path, steal=True):
        assert json.loads((tmp_path / store.LOCK).read_text())["pid"] == os.getpid()
    assert "--steal-lock" in capsys.readouterr().err and not (tmp_path / store.LOCK).exists()


def test_lock_refuses_another_thread(tmp_path):
    """Re-entry is for the thread that holds the lock: another thread of the process would write the same shard."""
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.ShardLock(tmp_path):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(10)
        with pytest.raises(InputError, match="written by another thread of this process"):
            store.ShardLock(tmp_path).__enter__()
    finally:
        release.set()
        holder.join()
    assert not (tmp_path / store.LOCK).exists()
    with store.ShardLock(tmp_path):  # free again once released
        pass


def test_a_lock_left_by_a_thread_that_died_refuses_new_threads(tmp_path):
    """The holder is the thread itself, not its id: a new thread may get the id of the one that died holding it."""
    lock = store.ShardLock(tmp_path)
    first = threading.Thread(target=lock.__enter__)
    first.start()
    first.join()
    outcomes = []

    def enter():
        try:
            store.ShardLock(tmp_path).__enter__()
            outcomes.append("entered")
        except InputError:
            outcomes.append("refused")

    for _ in range(5):
        thread = threading.Thread(target=enter)
        thread.start()
        thread.join()
    lock.__exit__(None, None, None)
    assert outcomes == ["refused"] * 5 and not (tmp_path / store.LOCK).exists()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_a_forked_child_gets_a_free_registry_and_none_of_the_parents_locks(tmp_path, monkeypatch):
    """A fork while another thread takes a lock (and so holds the registry) must not leave the child blocked; the
    locks the parent holds stay the parent's: the child neither writes their shards nor removes their lock files."""
    entered, go = threading.Event(), threading.Event()
    claim = store.claim_json

    def pause(path, obj):
        if path.parent == tmp_path / "busy":
            entered.set()
            go.wait(10)
        return claim(path, obj)

    def take():
        with store.ShardLock(tmp_path / "busy"):
            pass

    monkeypatch.setattr(store, "claim_json", pause)
    with store.ShardLock(tmp_path / "held") as held:
        taker = threading.Thread(target=take)
        taker.start()
        assert entered.wait(10)
        child = os.fork()
        if child == 0:
            code = 1
            try:
                signal.alarm(10)
                with store.ShardLock(tmp_path / "free"):
                    pass
                try:
                    store.ShardLock(tmp_path / "held").__enter__()
                except InputError as error:
                    held.__exit__(None, None, None)  # the child leaves the block it inherited
                    code = 0 if f"pid {os.getppid()}" in str(error) else 2
            finally:
                os._exit(code)
        go.set()
        taker.join()
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        assert json.loads((tmp_path / "held" / store.LOCK).read_text())["pid"] == os.getpid()
    assert not list(tmp_path.glob("*/.lock"))


def test_lock_is_reentrant_and_kept_if_stolen(tmp_path):
    with store.ShardLock(tmp_path):
        with store.ShardLock(tmp_path):
            pass
        assert (tmp_path / store.LOCK).exists()
        lock_file(tmp_path, host="elsewhere", pid=1)  # another job stole it meanwhile
    assert json.loads((tmp_path / store.LOCK).read_text())["host"] == "elsewhere"


HOLDING = """
import signal, sys, time
sys.path.insert(0, sys.argv[2])
from textprefbench.llm.store import ShardLock
def stop(*_):
    raise SystemExit(3)
signal.signal(signal.SIGTERM, stop)  # as the command line does
with ShardLock(sys.argv[1]):
    print("locked", flush=True)
    time.sleep(60)
"""


def test_lock_released_on_sigterm(tmp_path):
    job = subprocess.Popen([sys.executable, "-c", textwrap.dedent(HOLDING), str(tmp_path), str(SRC)],
                           stdout=subprocess.PIPE, text=True)
    try:
        assert job.stdout.readline().strip() == "locked"
        assert (tmp_path / store.LOCK).exists()
        with pytest.raises(InputError, match="is written by"):
            store.ShardLock(tmp_path).__enter__()
        job.send_signal(signal.SIGTERM)
        assert job.wait(timeout=30) == 3
    finally:
        job.kill()
    assert not (tmp_path / store.LOCK).exists()


def test_writer_holds_the_lock(tmp_path):
    folder = new_run(tmp_path)
    with folder.writer():
        assert json.loads((folder.folder / store.LOCK).read_text())["pid"] == os.getpid()
    assert not (folder.folder / store.LOCK).exists()
    lock_file(folder.folder, host="elsewhere", pid=1)
    with pytest.raises(InputError, match="--steal-lock"), folder.writer():
        pass

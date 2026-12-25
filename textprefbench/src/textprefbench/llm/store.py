"""The saved files of a run, and the checks that resuming and evaluating share (the prefs-bench format, kept).

One output folder holds one run: the same model, settings and benchmark inputs in all its datasets, shards and
sessions. Layout: `<out>/run-<split>.json` (claim of the run), `<out>/<ds>/<split>/run.json` (claim of the dataset),
`<out>/<ds>/<split>/part-<i>-of-<n>/{run.json, answers.jsonl, reasoning.jsonl, .lock}`. Claims are created once by
hard link; answer files are append-only JSON Lines, written by one process at a time (the shard's `.lock`), the
reasoning row of a request before its answer row.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
import re
import socket
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench import identity as inputs_identity
from textprefbench.errors import InputError, counted
from textprefbench.fileio import (
    append_private,
    check_private,
    claim_json,
    holder_gone,
    iter_jsonl,
    lock_owner,
    make_private_dirs,
    pid_namespace,
    take_over,
    write_json_atomic,
)
from textprefbench.llm.settings import COMMIT
from textprefbench.llm.tasks import NOUNS

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.llm.tasks import Task

# Engine options that fit a model to its GPUs. Sessions of one run may differ in these, but in no other option.
HARDWARE = {"max_num_seqs", "max_num_batched_tokens", "gpu_memory_utilization", "kv_cache_memory_bytes",
            "cpu_offload_gb", "pipeline_parallel_size"}
# Known once the backend has started: a planned session lacks them, and matches any value.
LOADED = {"effective sampling", "model_commit", "endpoint", "api_base", "api_version"}
UNRECORDED = "(not recorded)"  # the API root of a saved API session that lacks it, which no started session matches
PER_DATASET = {"inputs", "inputs_sha256", "benchmark_manifest_sha256", "benchmark_revision"}  # compared as inputs
LEGACY_DEFAULTS = {"scoring": 1, "task": "score", "backend": "vllm", "profiles": "benchmark"}  # keys runs may lack
REQUIRED = ("dataset", "split", "shard", "attempts", "sessions")  # keys of every saved run.json
ANSWERS, REASONING, LOCK = "answers.jsonl", "reasoning.jsonl", ".lock"
_PART = re.compile(r"part-[0-9]+-of-[0-9]+")  # the name of a shard folder (`part_name`)
_NOUN = {"score": "a score", "tags": "a profile"}  # what ends the requests of a key, by done field
_held: dict[Path, list] = {}  # lock files this process holds -> [token, depth, thread]
_registry = threading.Lock()  # guards _held, and the taking of a lock file, between the threads of this process


def _after_fork() -> None:
    """In a forked child: a new registry (another thread may have held it at the fork) and no held locks (they stay
    the parent's, whose process still runs)."""
    global _registry
    _registry = threading.Lock()
    _held.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def part_name(shard: str) -> str:
    """The folder of shard "i/n": "part-i-of-n"."""
    return "part-" + shard.replace("/", "-of-")


def _read_run(file: Path) -> dict:
    with fileio.open_file(file) as opened:
        try:
            run = json.loads(opened.read().decode("utf-8"))
        except ValueError as error:
            raise InputError(f"{file} is not valid JSON ({error}): restore it, or start again in another run folder"
                             ) from None
    if not isinstance(run, dict):
        raise InputError(f"{file} is not a run description: restore it, or start again in another run folder")
    return run


def part_folders(out: Path, split: str | None = None, datasets: Iterable[str] = ()) -> list[Path]:
    """The shard folders <out>/<dataset>/<split>/part-i-of-n (folders only, i and n numbers), sorted (of every split
    if `split` is None). `out` and the folders of `datasets` that cannot be read are an OSError, not a run that looks
    not started (Path.glob and, from Python 3.14, Path.exists skip them); another folder of `out` that cannot be read
    (logs, say) is left out."""
    out, datasets = Path(out), set(datasets)

    def listed(folder: Path, parts: bool = False) -> list[Path]:
        try:
            found = fileio.entries(folder)
            return [path for path in found if _PART.fullmatch(path.name) and fileio.is_dir(path)] if parts else found
        except OSError:
            if folder == out or folder.relative_to(out).parts[0] in datasets:
                raise
            return []  # holds no part of the run

    folders = sorted({*listed(out), *(out / name for name in datasets)})
    places = [place for folder in folders for place in (listed(folder) if split is None else [folder / split])]
    return [part for place in places for part in listed(place, parts=True)]


def load_runs(out: Path, split: str, *, bench: Benchmark | None = None) -> dict[Path, dict]:
    """{shard folder: its run.json} of every started shard of one split, refused unless all belong to one run
    (`check_one_run`: with `bench`, prefs-bench runs are compared by their inputs, without it by their manifest)."""
    out = Path(out)
    runs = {}
    for folder in part_folders(out, split, bench.datasets if bench is not None else ()):
        file, answers = folder / "run.json", folder / ANSWERS
        # In this order, because another job may be starting: it saves run.json before its first answer.
        answered = fileio.exists(answers) and answers.stat().st_size > 0
        if not fileio.exists(file):
            if answered:
                raise InputError(f"{folder} holds answers but no run.json")
            continue  # its job has not loaded the model yet
        run = _read_run(file)
        if missing := [key for key in REQUIRED if not run.get(key)]:
            raise InputError(f"{file} lacks {', '.join(missing)}")
        place = Path(run["dataset"], run["split"], part_name(run["shard"]))
        if folder != out / place:
            raise InputError(f"{file} belongs in {place}")
        runs[folder] = run
    check_one_run(out, runs.values(), bench)
    return runs


def check_one_run(out: Path, runs: Iterable[dict], bench: Benchmark | None = None) -> None:
    """Refuse settings that differ between any sessions, datasets split into different numbers of shards, and
    shards of one dataset and split with different inputs.

    Inputs are compared for runs that record them, and with `bench` also for prefs-bench runs, whose inputs
    `identity.resolve_inputs` derives from their benchmark manifest. Without `bench`, a dataset with a prefs-bench
    shard keeps the prefs-bench rule: all its shards must name the same benchmark manifest.
    """
    runs = list(runs)
    known: dict = {}
    shards: dict[str, str] = {}
    for run in runs:
        dataset, count = run["dataset"], run["shard"].partition("/")[2]
        if shards.setdefault(dataset, count) != count:
            raise InputError(f"{out}: {dataset} is split into {counted(int(shards[dataset]), 'shard')} and into "
                             f"{count}")
        for session in run["sessions"]:
            this = identity(run, session)
            known = known or this
            changed = [key for key in known | this if known.get(key) != this.get(key)
                       and not (key in LOADED and None in (known.get(key), this.get(key)))]
            if changed:
                if "scoring" in changed:
                    advice = ("a run of the first scoring rule (prefs-bench 0.1 or 0.2) does not resume: start again "
                              "in another run folder")
                elif UNRECORDED in (known.get("api_base"), this.get("api_base")):
                    advice = ("its sessions do not record the API root, so no endpoint can be shown to be theirs: "
                              "start again in another run folder")
                else:
                    advice = "use one run folder per run"
                raise InputError(f"{out} holds a run with a different {', '.join(changed)} ({dataset}, shard "
                                 f"{run['shard']}); {advice}")
            known |= {key: this[key] for key in LOADED if known[key] is None}
    _check_inputs(out, runs, bench)


def _check_inputs(out: Path, runs: list[dict], bench: Benchmark | None) -> None:
    """Refuse shards of one dataset and split with different inputs (`check_one_run`)."""
    first: dict[tuple[str, str], dict] = {}
    manifests: dict[tuple[str, str], dict[object, str]] = {}  # {group: {manifest: a shard that names it}}
    unresolved = set()  # groups with a prefs-bench shard whose inputs are unknown without `bench`
    for run in runs:
        group = (run["dataset"], run["split"])
        manifests.setdefault(group, {}).setdefault(run.get("benchmark_manifest_sha256"), run["shard"])
        found = run.get("inputs")
        if found is None:
            if bench is None:
                unresolved.add(group)
                continue
            found = inputs_identity.resolve_inputs(run, bench)
        if names := inputs_identity.differing(first.setdefault(group, found), found):
            raise InputError(f"{out}: this run used other {', '.join(names)} for {group[0]} ({group[1]}); use "
                             "another run folder")
    for group in sorted(unresolved):
        if len(manifests[group]) > 1:
            shard = list(manifests[group].values())[-1]
            raise InputError(f"{out} holds a run with a different benchmark_manifest_sha256 ({group[0]}, shard "
                             f"{shard}); use one run folder per run")


def identity(run: dict, session: dict) -> dict:
    """What all datasets, shards and sessions of one run have in common. Runs that lack a key of LEGACY_DEFAULTS
    have its default (a run.json without a scoring rule has the first).

    engine.revision only selects the weights, whose commit is model_commit: a session pinned to the commit the
    earlier sessions loaded is the same run (the way to finish one after the Hub branch moved). A pinned commit
    counts as model_commit before the model is loaded, so another commit is refused without loading it. An API run
    keeps its endpoint, API root and (Azure) version: a model or deployment name means a model at that root only.
    A saved session with an endpoint but no API root (written by an earlier textprefbench) has UNRECORDED as its
    root, so that no started session continues it."""
    engine = session.get("engine") or {}
    pinned = engine.get("revision")
    commit = session.get("model_commit") or (pinned if isinstance(pinned, str) and COMMIT.fullmatch(pinned)
                                             else None)
    return {**LEGACY_DEFAULTS,
            **{key: value for key, value in run.items() if key not in {"dataset", "shard", "sessions"} | PER_DATASET},
            **{f"engine.{key}": value for key, value in engine.items() if key not in HARDWARE | {"revision"}},
            **{key: session.get(key) for key in ("model_path", "seed", "endpoint", "api_base", "api_version")},
            **({"api_base": UNRECORDED} if "endpoint" in session and "api_base" not in session else {}),
            "model_commit": commit, "effective sampling": session.get("sampling")}


class Attempts:
    """Counts the requests per key, and refuses rows that one run cannot have written."""

    def __init__(self, allowed: int, key_fields: tuple[str, ...] = ("user_id", "item_id"),
                 done_field: str = "score") -> None:
        self.allowed, self.key_fields, self.done_field = allowed, tuple(key_fields), done_field
        self.tries: Counter[tuple] = Counter()
        self.done: set[tuple] = set()

    def key(self, row: dict) -> tuple:
        if missing := [name for name in (*self.key_fields, "attempt", self.done_field) if name not in row]:
            raise InputError(f"an answer row lacks {', '.join(missing)}: the file was not written by textprefbench")
        return tuple(row[name] for name in self.key_fields)

    def add(self, row: dict) -> None:
        """Count one saved request; InputError for a repeated, out-of-order or surplus attempt, or a bad value."""
        key, attempt, value = self.key(row), row["attempt"], row[self.done_field]
        if (key in self.done or isinstance(attempt, bool) or attempt != self.tries[key] + 1
                or attempt > self.allowed):
            raise InputError(f"attempt {attempt} for {_name(self.key_fields, key)} is repeated, out of order, after "
                             f"{_NOUN.get(self.done_field, 'an answer')}, or more than the {self.allowed} allowed")
        if value is not None:
            self._check(key, value)
        self.tries[key] += 1
        if value is not None:
            self.done.add(key)

    def _check(self, key: tuple, value) -> None:
        name = _name(self.key_fields, key)
        if self.done_field == "tags":
            if not (isinstance(value, list) and value and all(isinstance(tag, str) and tag for tag in value)):
                raise InputError(f"the tags for {name} are not a list of non-empty strings")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise InputError(f"{self.done_field} {value} for {name} is not between 0 and 1")

    def open(self, key: tuple) -> bool:
        """Whether a key still needs a request: no valid answer yet, and attempts left."""
        return key not in self.done and self.tries[key] < self.allowed


def _name(fields: Sequence[str], key: tuple) -> str:
    """"item a of a user" for the key ("u1", "a") of ("user_id", "item_id"), "a user" for ("u1",) of ("user_id",):
    without the user id, which may be a source's (a dataset directory)."""
    named = [f"{field.removesuffix('_id')} {value}" for field, value in zip(fields, key) if field != "user_id"]
    return f"{', '.join(named)} of a user" if named else "a user"


class ShardLock:
    """One writer per shard: `<folder>/.lock` names the host and process that writes the shard.

    A lock of a process that is gone (same host and PID namespace; pid not running, or running a process started
    at another time) is taken over with a warning; any other lock is refused unless `steal`. The lock is removed on
    exit, also when SystemExit ends the process (the command line turns SIGTERM into one). The lock is re-entrant
    in the thread that holds it; other threads of the process are refused, and a forked child holds none of the
    locks of its parent.
    """

    def __init__(self, folder: Path, *, steal: bool = False) -> None:
        self.folder, self.steal = Path(folder), steal
        self.path = self.folder / LOCK
        self._key = self.path.resolve()

    def __enter__(self) -> ShardLock:
        with _registry:
            return self._enter()

    def _enter(self) -> ShardLock:
        thread = threading.get_ident()
        if entry := _held.get(self._key):
            if entry[2] != thread:
                raise InputError(f"{self._shard()} is written by another thread of this process")
            entry[1] += 1
            return self
        mine = {**lock_owner(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        token = mine["token"]
        if not claim_json(self.path, mine):
            held = self._read()
            if not (self.steal or self._gone(held)):
                raise InputError(f"{self._shard()} is written by {held.get('host', '?')} pid {held.get('pid', '?')} "
                                 f"since {held.get('started', '?')}; if that job is gone, rerun with --steal-lock")
            reason = "--steal-lock" if self.steal else "that process is gone"
            print(f"textprefbench: warning: taking over {self._shard()} from {held.get('host', '?')} pid "
                  f"{held.get('pid', '?')} ({reason})", file=sys.stderr, flush=True)
            if self.steal:
                write_json_atomic(self.path, mine)
                for marker in self.folder.glob(f"{LOCK}.taken-*"):  # left by jobs killed while taking over
                    marker.unlink(missing_ok=True)
            elif not (take_over(self.path, held, mine) or claim_json(self.path, mine)):  # or released meanwhile
                raise InputError(f"another job is taking over the lock of {self._shard()}: rerun later, or with "
                                 "--steal-lock if no other job writes this shard")
        if self._read().get("token") != token:
            raise InputError(f"another job took the lock of {self._shard()} at the same time: rerun later")
        _held[self._key] = [token, 1, thread]
        return self

    def __exit__(self, *exc) -> None:
        with _registry:
            if (entry := _held.get(self._key)) is None:  # taken by the parent of this forked process
                return
            entry[1] -= 1
            if entry[1]:
                return
            del _held[self._key]
            if self._read().get("token") == entry[0]:  # not taken over by --steal-lock meanwhile
                self.path.unlink(missing_ok=True)

    def _read(self) -> dict:
        return fileio.read_holder(self.path) or {}

    @staticmethod
    def _gone(held: dict) -> bool:
        """Whether the lock names a process that is gone (`fileio.holder_gone`), or this process, none of whose threads
        holds it (`_held`, checked under `_registry`): then an earlier process of this host and PID namespace with the
        same pid left it."""
        pid = held.get("pid")
        mine = type(pid) is int and pid == os.getpid() and held.get("host") == socket.gethostname()
        return holder_gone(held) or (mine and held.get("pid_namespace") == pid_namespace())

    def _shard(self) -> str:
        index, _, count = self.folder.name.removeprefix("part-").partition("-of-")
        if index.isdecimal() and count.isdecimal():
            return f"shard {index}/{count} of {self.folder.parent.parent.name}"
        return str(self.folder)


class RunFolder:
    """The saved state of one dataset, split and shard: its description, sessions and attempts.

    `description` and `planned_session`: the content of run.json as far as it is known before the model is
    loaded. A resumed shard keeps its saved description; only its sessions grow. `bench` lets prefs-bench runs be
    compared by their inputs; without it, a prefs-bench run is continued only on its own benchmark manifest. `keys`:
    the keys of this shard, in order.
    """

    folder: Path
    attempts: Attempts
    sessions: list[dict]

    def __init__(self, out: Path, description: dict, planned_session: dict, keys: Sequence[tuple], task: Task,
                 *, bench: Benchmark | None = None) -> None:
        if missing := [key for key in REQUIRED[:-1] if not description.get(key)]:
            raise InputError(f"a run description needs {', '.join(missing)}")
        self.out, self.task, self.bench = Path(out), task, bench
        # copies: a later change of the caller's dicts changes neither the checks nor what run.json saves
        self.requested = copy.deepcopy({key: value for key, value in description.items() if key != "sessions"})
        self.description = copy.deepcopy(self.requested)
        self.planned = copy.deepcopy(dict(planned_session))
        split = self.out / description["dataset"] / description["split"]
        self.folder = split / part_name(description["shard"])
        self.claims = [self.out / f"run-{description['split']}.json", split / "run.json"]
        self.sessions = []
        self._keys = set(keys)
        self.reload()

    def _adopt(self, saved: dict | None) -> None:
        """Take the description and sessions of the shard's saved run.json, if there is one."""
        if saved is not None:
            self.description = {key: value for key, value in saved.items() if key != "sessions"}
            self.sessions = list(saved["sessions"])

    def reload(self) -> None:
        """Read the saved runs and the shard's answers; settings of other runs are refused. `__init__` makes the first
        read; read again, under the shard's lock, before writing: another job may have written the shard since."""
        self._adopt(self.check(self.planned).get(self.folder))
        self._read_answers()

    def check(self, session: dict) -> dict[Path, dict]:
        """The saved runs under `out`, refused if this command's description and `session` do not belong to them."""
        claimed = [_read_run(file) for file in self.claims if file.exists()]
        saved = load_runs(self.out, self.description["split"], bench=self.bench)
        check_one_run(self.out, [*claimed, *saved.values(), {**self.requested, "sessions": [session]}], self.bench)
        return saved

    def open(self, key: tuple) -> bool:
        return self.attempts.open(key)

    def add_session(self, session: dict) -> None:
        """Save the session. Jobs may start together: the first one claims the settings of the whole run, then of its
        dataset, and the others compare theirs before they ask for anything. InputError, before any file is written,
        if run.json would not read back as the description and the session are (a tuple, nan, an object), since the
        run would then differ from its own run.json."""
        record = {**self.description, "sessions": [session]}
        try:
            stored = json.loads(json.dumps(record, allow_nan=False)) == record
        except (TypeError, ValueError):
            stored = False
        if not stored:
            raise InputError("the description or the session of this run holds a value run.json cannot store as it "
                             "is (such as a tuple, nan or an object): make them with runner.description and "
                             "runner.planned_session from settings of llm.settings.load")
        for file in self.claims:
            claim_json(file, record)
            saved = self.check(session)
        self._adopt(saved.get(self.folder))  # sessions another job saved since this folder was made are kept
        self.sessions.append(session)
        write_json_atomic(self.folder / "run.json", {**self.description, "sessions": self.sessions})

    def check_location(self) -> None:
        """InputError unless the run folder may hold replies, which may quote private text: outside the benchmark
        download, its link output, a cache and the package (if `bench` is given), also the shard folder, which a link
        or a protected folder inside the run folder could place there, in a clone of the repository only where git
        ignores it, and with no link from the shard folder out of it (`fileio.check_private`)."""
        if self.bench is not None:
            from textprefbench.link.tables import check_locations, check_outside

            check_locations(self.bench, self.out, flag="the run folder")
            check_outside(self.bench, self.folder, "", "write the run to another folder")
        else:
            check_private(self.out, "the run folder")
        check_private(self.folder, "the run folder", within=self.out)

    @contextlib.contextmanager
    def writer(self) -> Iterator[Callable[..., None]]:
        """Hold the shard's lock and yield `write(row, reasoning, model=None)`, which checks a reply row with
        `attempts` and appends its reasoning row, then the row itself, each as one line (`check_location` first;
        the files are 0600 and checked as `fileio.append_private` checks them before either is changed).

        On entry, the partial last lines a killed writer left are cut and the saved rows are read again, so rows
        written before this process held the lock are counted.
        """
        self.check_location()
        make_private_dirs(self.folder)  # before the lock, which creates the folder as the umask says
        with (ShardLock(self.folder),
              append_private([self.folder / ANSWERS, self.folder / REASONING], within=self.out) as files):
            answer_file, reasoning_file = files
            self._read_answers()
            fields = self.attempts.key_fields

            def write(row: dict, reasoning_text: str | None, model: str | None = None) -> None:
                self._count(row)
                request = {**{name: row[name] for name in fields}, "attempt": row["attempt"]}
                extra = {"model": model} if model is not None else {}
                reasoning_file.write(json.dumps({**request, "reasoning": reasoning_text, **extra}) + "\n")
                answer_file.write(json.dumps(row) + "\n")

            yield write

    def _read_answers(self) -> None:
        self.attempts = Attempts(self.description["attempts"], self.task.key_fields, self.task.done_field)
        self.answered = False  # whether some saved reply has an answer (the end-of-reasoning marker was found)
        for row in iter_jsonl(self.folder / ANSWERS):
            self._count(row)
        if foreign := len(self.attempts.tries.keys() - self._keys):
            raise InputError(f"{self.folder} has answers for {counted(foreign, NOUNS[self.task.name])} outside its "
                             "shard or user limit")

    def _count(self, row: dict) -> None:
        self.attempts.add(row)
        self.answered |= row.get("answer") is not None

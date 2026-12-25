"""The runner loop, shared by both tasks (score, profile) and every backend (vllm, api, stub).

Each reply is saved as soon as it arrives, and a key without a valid answer is asked again at once, so long replies
never hold up the others. At most `backend.queue_limit` requests are submitted at a time, topped up in key order (a
user's requests share the profile, the longest part of the prompt). Running the same command again resumes.
"""
from __future__ import annotations

import contextlib
import time
from collections import Counter
from collections.abc import Callable, Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from textprefbench import fileio
from textprefbench._version import __version__
from textprefbench.errors import InputError, RunStopped, check_int, counted
from textprefbench.identity import inputs_sha256
from textprefbench.llm import settings as llm_settings
from textprefbench.llm.backends import TOKEN_ESTIMATE, ContextTooShort, Request
from textprefbench.llm.store import ShardLock
from textprefbench.llm.tasks import NOUNS

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.llm.backends import Backend
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.llm.settings import Settings
    from textprefbench.llm.store import RunFolder
    from textprefbench.llm.tasks import Task

MARKER_CHECK = 200  # stop if none of the first replies (as many as the open keys, if fewer) reaches an answer
PROGRESS_S = 60  # seconds between progress lines
VERSIONS = {"vllm": ("vllm", "torch", "transformers"), "api": ("llm_api_client", "litellm"), "stub": ()}
ITEMS = {False: "public descriptions", True: "linked text and reviews"}  # run.json "items"
PLANNED = {"model_path": "model", "engine": "engine options", "seed": "engine seed"}  # planned_session fields


def description(bench: Benchmark, dataset: str, split: str, *, model: str, backend: str, settings: Settings,
                max_users: int | None, shard: tuple[int, int], attempts: int, task: str = "score",
                linked: bool = False, own_profiles: ProfileSet | None = None, users: str = "sample") -> dict:
    """The run.json of a new shard, as far as it is known before the backend starts.

    Keys that have their default (task score, backend vllm, published profiles, empty request sections, no prompt
    limit) are left out, so that a run of prefs-bench and a run of this package with the same settings have the same
    identity. The settings pass the checks of `llm.settings.checked` first.
    `users`: how a profile task chose its users (`llm.profiles.profile_task`); recorded through the inputs.
    """
    attempts = check_int(attempts, "attempts", minimum=1)  # Python numbers: run.json is JSON
    max_users = None if max_users is None else check_int(max_users, "max_users", minimum=1)
    inputs = bench.inputs(dataset, split, task=task, max_users=max_users, linked_items=linked,
                          own_profiles=own_profiles, users=users)
    index, count = shard
    found = {"model": llm_settings.model_name(model) if backend == "vllm" else model, "dataset": dataset,
             "split": split, "max_users": max_users, "shard": f"{index}/{count}", "attempts": attempts}
    if task == "score":
        found["items"] = ITEMS[bool(linked)]
    else:
        found["task"] = task
    if backend != "vllm":
        found["backend"] = backend
    if own_profiles is not None:
        found["profiles"] = "own"
    if settings.max_prompt_tokens and backend != "vllm":  # the vllm backend counts with the model's tokenizer
        found["token_estimate"] = TOKEN_ESTIMATE
    return {**found, **llm_settings.describe(llm_settings.checked(settings, backend)), "inputs": inputs,
            "inputs_sha256": inputs_sha256(inputs),
            "benchmark_revision": bench.revision, "benchmark_manifest_sha256": bench.manifest_sha256()}


def planned_session(backend: str, model: str, settings: Settings, *, seed: int = 0,
                    trust_remote_code: bool = False) -> dict:
    """The session fields known before the backend starts: model_path, and for vllm the engine seed and options, of
    the checked copy of `settings` that the backend starts with (`settings.checked`: tuples become lists)."""
    if backend != "vllm":
        return {"model_path": model}
    from textprefbench.llm.vllm import engine_options

    return {"model_path": model, "seed": seed,
            "engine": engine_options(llm_settings.checked(settings, backend), trust_remote_code)}


def preflight(task: Task, folder: RunFolder, backend: Backend, todo: list[tuple] | None = None) -> None:
    """The backend's check of the prompts of the shard's open keys `todo` (default: all of them), then the task's
    preparation of them; InputError if one cannot be sent."""
    if todo is None:
        todo = [key for key in task.keys() if folder.open(key)]
    if not todo:
        return
    try:
        backend.preflight(task.chat(key) for key in todo)
    except ContextTooShort as error:
        if not folder.sessions:  # nothing saved: the same run folder takes other settings
            raise
        earlier = sorted({s["max_model_len"] for s in folder.sessions if isinstance(s.get("max_model_len"), int)})
        limit = ", max_prompt_tokens" if "max_prompt_tokens" in folder.description else ""
        raise InputError(
            f"{error.summary}: this shard has saved sessions, so engine.max_model_len, sampling.max_tokens{limit} and "
            f"the users are fixed for it; resume on GPUs that give a context of at least {error.needed} tokens "
            f"(earlier sessions: {', '.join(map(str, earlier)) or 'not recorded'}; with engine.max_model_len = -1 "
            "the context is what fits in GPU memory), or start again in a new run folder") from None
    task.prepare(todo)


def execute(task: Task, folder: RunFolder, backend: Backend, settings: Settings, *, checked: bool = False) -> None:
    """Ask the backend for every open key of one shard and save each reply as it arrives. The backend has started;
    `checked`: `preflight` has passed for this shard's open keys."""
    label = folder.description["dataset"]
    with folder.writer() as write:
        todo = [key for key in task.keys() if folder.open(key)]
        if not todo:
            return
        if not checked:
            preflight(task, folder, backend, todo)
        progress = Progress(label, len(todo), task.name)
        waiting = iter(todo)

        def ask(keys: list[tuple]) -> None:
            backend.submit([Request(key, task.chat(key), folder.attempts.tries[key] + 1) for key in keys])

        def top_up() -> None:
            room = backend.queue_limit - backend.pending()
            ask([key for _, key in zip(range(max(room, 0)), waiting)])

        top_up()
        finished: Counter[str | None] = Counter()  # finish reasons of this session's replies, for the marker check
        while backend.pending():
            replies = backend.poll()
            if not replies:
                raise RunStopped(f"the {backend.name} backend stopped without answering {backend.pending()} "
                                 "requests; repeat the command")
            again = []
            for reply in replies:
                row, reasoning = task.read(reply, settings, backend)
                row = {**dict(zip(task.key_fields, reply.key)), "attempt": reply.attempt, **row}
                write(row, reasoning, reply.model)
                if folder.open(reply.key):
                    again.append(reply.key)
                progress.add(row, task.done_field, settled=not folder.open(reply.key))
                finished[reply.finish_reason] += 1
                if settings.answer_after and not folder.answered:
                    _check_marker(settings.answer_after, finished, min(MARKER_CHECK, len(todo)))
            ask(again)
            top_up()
        progress.report()


def _check_marker(marker: str, finished: Counter[str | None], needed: int = MARKER_CHECK) -> None:
    """InputError once `needed` replies without an answer stopped on their own (the marker is wrong), or most of the
    first `needed` were cut at the token limit before reaching it. `needed` is MARKER_CHECK, or the number of open
    keys if fewer, so that a small run (e.g. a profile run of 20 users) is checked before its attempts are spent."""
    replies, cut = sum(finished.values()), finished["length"]
    if replies >= needed and 2 * cut > replies:
        raise InputError(f"{cut} of the first {replies} replies were cut at the token limit before {marker!r}: raise "
                         "sampling.max_tokens (and engine.max_model_len if needed), in a new run folder")
    if finished["stop"] >= needed:
        raise InputError(f"none of the first {needed} finished replies contains {marker!r}: set answer_after for "
                         "this model, in a new run folder")


def run(work: Sequence[tuple[Task, RunFolder]], backend_factory: Callable[[], Backend], settings: Settings, *,
        steal_lock: bool = False) -> None:
    """Run every (task, shard folder) of one command with one backend session.

    The backend starts only if some key is open; the shards with open keys are locked first, so that a second job
    on the same shard stops before it loads a model, and read again once locked, so that a shard another job
    finished meanwhile is left out. The prompts of every shard pass the backend's preflight before any session is
    saved, so that a refused command claims no run and can be repeated with other settings in the same output folder.
    Each shard's lock is released once its keys are done. InputError if a task's prompt limit is not that of
    `settings` (the run would record a limit it did not apply), if the settings the backend sends (its checked copy,
    `llm.settings.checked`) are not those a shard folder records (`settings` changed after either was made), or if a
    run folder is not a place for replies (`RunFolder.check_location`). Shard folders are created 0700 and their reply
    files 0600: replies may quote private text.
    """
    for task, _ in work:
        if (limit := getattr(task, "max_prompt_tokens", 0)) != settings.max_prompt_tokens:
            raise InputError(f"the {task.name} task has the prompt limit {limit} and the settings max_prompt_tokens "
                             f"{settings.max_prompt_tokens}: make the task with the settings' max_prompt_tokens")
    for _, folder in work:
        folder.check_location()
    open_work = [(task, folder) for task, folder in work if not _complete(task, folder)]
    if not open_work:
        return
    with contextlib.ExitStack() as stack:
        locked: list[tuple[Task, RunFolder, contextlib.ExitStack]] = []
        for task, folder in open_work:
            fileio.make_private_dirs(folder.folder)
            lock = stack.enter_context(contextlib.ExitStack())  # closed early once the shard is done
            lock.enter_context(ShardLock(folder.folder, steal=steal_lock))
            folder.reload()  # another job may have written the shard before this one held its lock
            if _complete(task, folder):
                lock.close()
                continue
            locked.append((task, folder, lock))
        if not locked:
            return
        started = time.time()
        backend = backend_factory()
        stack.callback(backend.close)
        settings = _sent_settings(backend, settings, [folder for _, folder, _ in locked])
        loaded = backend.start()
        session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)), "backend": backend.name,
                   **locked[0][1].planned, **loaded, "load_s": round(time.time() - started),
                   "versions": versions(backend.name)}
        print(_started(session), flush=True)
        for task, folder, _ in locked:
            preflight(task, folder, backend)
        for task, folder, lock in locked:
            folder.add_session(session)
            execute(task, folder, backend, settings, checked=True)
            lock.close()


def _sent_settings(backend: Backend, settings: Settings, folders: Sequence[RunFolder]) -> Settings:
    """The settings `backend` sends (its checked copy, else `settings`); InputError unless every folder records them
    and plans what the backend starts with (`planned`, if it has one: its model, and vLLM's engine seed and options),
    which the session saves."""
    sent = getattr(backend, "settings", settings)
    if not all(llm_settings.same(sent, folder.requested) for folder in folders):
        raise InputError("the settings of the backend are not those of the run folder: make both with the same "
                         "settings, unchanged after llm.settings.load")
    if (plan := getattr(backend, "planned", None)) is None:
        return sent
    for folder in folders:
        if differ := sorted(name for name in {*plan, *folder.planned} if plan.get(name) != folder.planned.get(name)):
            raise InputError(f"the {' and '.join(PLANNED.get(name, name) for name in differ)} of the backend and of "
                             "the run folder differ: make both with the same model, settings, seed and "
                             "trust_remote_code, unchanged after llm.settings.load")
    return sent


def _complete(task: Task, folder: RunFolder) -> bool:
    """Whether every key of the shard is settled; says so if it is."""
    keys = task.keys()
    if any(folder.open(key) for key in keys):
        return False
    print(f"{folder.description['dataset']}: already complete ({counted(len(keys), NOUNS[task.name])})", flush=True)
    return True


def versions(backend: str) -> dict:
    """{package: installed version or None} of textprefbench and the backend's libraries."""
    return {"textprefbench": __version__, **{name: _installed(name) for name in VERSIONS.get(backend, ())}}


def _installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _started(session: dict) -> str:
    if session["backend"] == "vllm":  # the message of prefs-bench
        return f"Model loaded in {session['load_s']} s on {session.get('gpus')}\n{session.get('sampling')}"
    return f"{session['backend']} backend ready in {session['load_s']} s"


class Progress:
    """Counts of one shard's replies, printed every PROGRESS_S seconds and at the end."""

    def __init__(self, label: str, total: int, task_name: str = "score") -> None:
        self.label, self.total, self.task_name = label, total, task_name
        self.settled = self.replies = self.failed = self.tokens = 0
        self.start = self.last = time.monotonic()

    def add(self, row: dict, done_field: str, settled: bool) -> None:
        """Count one reply; `settled` if its key needs no further request."""
        self.replies += 1
        self.settled += settled
        self.failed += row[done_field] is None
        self.tokens += row.get("output_tokens") or 0
        if time.monotonic() - self.last >= PROGRESS_S:
            self.report()

    def report(self) -> None:
        self.last = time.monotonic()
        seconds = max(self.last - self.start, 1e-9)
        left = (self.total - self.settled) * seconds / self.settled / 3600 if self.settled else float("nan")
        # "replies without score" / "without profile": the task name says what a failed reply lacks
        print(f"[{self.label}] {self.settled}/{self.total} {NOUNS[self.task_name]}s, {self.settled / seconds:.2f}/s, "
              f"{self.tokens / seconds:.0f} output tokens/s, {self.failed} of {self.replies} replies without "
              f"{self.task_name}, {left:.1f} h left", flush=True)

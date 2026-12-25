"""Stand-ins shared by the tests of the LLM layer: a fake `vllm` and `torch` module around `fakes.FakeEngine`, and
small run folders."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import fakes

from textprefbench.llm import runner, store, tasks
from textprefbench.llm.settings import Settings, describe

PAIRS = [("u1", "a"), ("u1", "b"), ("u2", "a")]
SETTINGS = Settings(answer_after="</think>")


def task(bench, dataset, split, *, shard=(0, 1), linked=False, own_profiles=None, **kw) -> tasks.Task:
    """tasks.score_task over one shard of the published profiles and item texts, unless told otherwise."""
    return tasks.score_task(bench, dataset, split, shard=shard, linked=linked, own_profiles=own_profiles, **kw)


def chat_of(key: tuple) -> list[dict]:
    return [{"role": "user", "content": " ".join(key)}]


def content(chat: list[dict]) -> str:
    return chat[-1]["content"]


def pair_task(pairs=PAIRS) -> tasks.Task:
    """A score task over `pairs` whose chat is one user message "<user> <item>"."""
    return tasks.Task("score", tasks.PAIR, "score", list(pairs), chat_of, tasks.read_score)


class SamplingParams:
    """Keeps its arguments; repr like vLLM's."""

    def __init__(self, **values) -> None:
        self.values = values
        self.max_tokens = values.get("max_tokens")

    def __repr__(self) -> str:
        return "SamplingParams(" + ", ".join(f"{key}={value}" for key, value in self.values.items()) + ")"


def install_vllm(monkeypatch, replies, *, max_model_len: int = 32768, max_num_seqs: int = 2,
                 commit: str | None = None, device_count: int = 1) -> SimpleNamespace:
    """Put fake `vllm` and `torch` modules in sys.modules. `replies(content, n)` gives the n-th reply text to a user
    message (finish "stop"), or a (text, finish_reason) pair. Returns a record whose `engines` lists every engine
    made, with the LLM(...) arguments in `engine.options`."""
    record = SimpleNamespace(engines=[])

    def adapt(chat, n):
        found = replies(content(chat), n)
        if isinstance(found, Exception):
            raise found
        return found if isinstance(found, tuple) else (found, "stop")

    class LLM(fakes.FakeEngine):
        def __init__(self, model, **options) -> None:
            super().__init__(adapt, max_model_len=max_model_len, max_num_seqs=max_num_seqs)
            self.model_config.hf_config._commit_hash = commit
            self.options = {"model": model, **options}
            record.engines.append(self)

    vllm = ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams, vllm.__version__ = LLM, SamplingParams, "0.99.0"
    cuda = SimpleNamespace(device_count=lambda: device_count, is_available=lambda: device_count > 0,
                           get_device_name=lambda index: "Fake GPU")
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return record


def planned(session=()) -> dict:
    return {"model_path": "org/m", "seed": 0, "engine": {}, "sampling": "T=1", **dict(session)}


def description(**changes) -> dict:
    """A run.json description of SETTINGS (inputs: none, so that runs are compared without a benchmark)."""
    return {"model": "m", "dataset": "d", "split": "test", "max_users": None, "shard": "0/1", "attempts": 3,
            "inputs": {}, **describe(SETTINGS), **changes}


def planned_run(out, session=(), pairs=PAIRS, **changes):
    """(a run folder in `part(out)`, its full session). `session` and `changes` replace values of its run.json."""
    session = planned(session)
    known = {key: session[key] for key in ("model_path", "seed", "engine")}
    folder = store.RunFolder(out, description(**changes), known, pairs, pair_task(pairs))
    return folder, session


def new_run(out, session=(), **changes) -> store.RunFolder:
    folder, session = planned_run(out, session, **changes)
    folder.add_session(session)
    return folder


def shard_folder(bench, out, dataset, split, task, *, backend, model, options, max_users, shard=(0, 1), attempts=5,
                 own_profiles=None, users="sample") -> store.RunFolder:
    """The RunFolder of one shard of a task (score or profile) with the run.json `runner.description` gives."""
    description = runner.description(bench, dataset, split, model=model, backend=backend, settings=options,
                                     max_users=max_users, shard=shard, attempts=attempts, task=task.name,
                                     own_profiles=own_profiles, users=users)
    return store.RunFolder(out, description, runner.planned_session(backend, model, options), task.keys(), task,
                           bench=bench)


def part(out, dataset="d", split="test", shard="0/1"):
    return out / dataset / split / store.part_name(shard)

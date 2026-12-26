"""The vLLM backend around a stand-in engine (fakes.FakeEngine), and the stub backend."""
import hashlib
import re
import sys
from types import ModuleType, SimpleNamespace

import fakes
import pytest
from llm_fakes import install_vllm

from textprefbench.errors import InputError, MissingExtra, RunStopped
from textprefbench.llm import settings
from textprefbench.llm import vllm as vllm_module
from textprefbench.llm.backends import (
    ContextTooShort,
    Request,
    StubBackend,
    estimate_tokens,
    stub_answer,
)
from textprefbench.llm.vllm import VLLMBackend


def chat(words: int, role_words: int = 1) -> list[dict]:
    return [{"role": "system", "content": " ".join(["s"] * role_words)},
            {"role": "user", "content": " ".join(["w"] * words)}]


def test_start_passes_the_settings_to_the_engine(monkeypatch):
    record = install_vllm(monkeypatch, lambda text, n: "[[5]]", commit="c0ffee", device_count=4)
    options = settings.Settings(template={"enable_thinking": True}, sampling={"max_tokens": 9},
                                engine={"max_model_len": 99, "max_num_seqs": 8})
    backend = VLLMBackend("org/m", options, seed=3)
    assert backend.queue_limit == 128
    session = backend.start()
    engine = record.engines[0]
    assert engine.options == {"model": "org/m", "tensor_parallel_size": 4, "seed": 3, "max_model_len": 99,
                              "max_num_seqs": 8}
    assert session == {"gpus": "4 x Fake GPU", "max_model_len": 32768,  # what the (fake) engine reports
                       "sampling": "SamplingParams(max_tokens=9, skip_special_tokens=False)", "model_commit": "c0ffee"}
    backend.submit([Request(("u", "i"), chat(2), 1)])
    assert engine.submitted[0]["chat_template_kwargs"] == {"enable_thinking": True}


def test_the_engine_options_saved_are_those_the_engine_gets(monkeypatch, tmp_path, capsys):
    """Settings changed between the run folder and the backend are refused; later changes, or changes of its copies
    (`backend.settings`, `backend.engine`), change nothing."""
    import json

    import llm_fakes

    from textprefbench.llm import runner, store

    record = install_vllm(monkeypatch, lambda text, n: "done</think>[[5]]")
    task = llm_fakes.pair_task()

    def run(case):
        options = settings.load("org/m", "vllm", overrides=["engine.dtype=half", "engine.hf_overrides={a=1}"])
        folder = store.RunFolder(tmp_path / case, llm_fakes.description(**settings.describe(options)),
                                 runner.planned_session("vllm", "org/m", options), task.keys(), task)
        if case == "changed before":
            options.update({"engine": {"dtype": "bfloat16"}})
        backend = VLLMBackend("org/m", options)
        options.update({"engine": {"hf_overrides": {"api_key": "MARKER"}}})
        backend.settings.engine["hf_overrides"]["a"] = backend.engine["hf_overrides"]["a"] = 2
        runner.run([(task, folder)], lambda: backend, options)
        return json.loads((folder.folder / "run.json").read_text())["sessions"][0]["engine"]

    with pytest.raises(InputError, match="the engine options of the backend and of the run folder differ"):
        run("changed before")
    assert record.engines == []
    saved = run("changed after")
    sent = {key: value for key, value in record.engines[0].options.items()
            if key not in ("model", "tensor_parallel_size", "seed")}
    assert saved == sent and (saved["dtype"], saved["hf_overrides"]) == ("half", {"a": 1})


def test_generation_config_comes_first(monkeypatch):
    install_vllm(monkeypatch, lambda text, n: "[[5]]")
    import vllm

    class Engine(vllm.LLM):
        def __init__(self, model, **options):
            super().__init__(model, **options)
            self.model_config.sampling_defaults = {"temperature": 0.6, "max_tokens": 1}

    monkeypatch.setattr(vllm, "LLM", Engine)
    session = VLLMBackend("m", settings.Settings(sampling={"max_tokens": 7})).start()
    assert session["sampling"] == "SamplingParams(temperature=0.6, max_tokens=7, skip_special_tokens=False)"


class ValidationError(ValueError):
    """pydantic's ValidationError is a ValueError, with a message over several lines."""


def engine(**attributes):
    """A patch of the fake vllm whose LLM class has (only) `attributes`."""
    return lambda monkeypatch, vllm: monkeypatch.setattr(vllm, "LLM", type("LLM", (), attributes))


def engine_raising(raised):
    """A patch of the fake vllm whose LLM constructor raises `raised`."""
    def fail(self, model, **options):
        raise raised
    return engine(__init__=fail, enqueue_chat=None)


def sampling_raising(raised):
    def fail(**options):
        raise raised
    return lambda monkeypatch, vllm: monkeypatch.setattr(vllm, "SamplingParams", fail)


def failure(patch, message, *, model="m", options=None, phase="start", error=InputError, raised=None, kept=None,
            id):
    """A row of test_engine_start_failures; `kept`: the error passed through ("itself") or as the cause."""
    return pytest.param(patch, model, options or settings.Settings(), phase, error, message, raised, kept, id=id)


SETTINGS_REFUSED = [
    ValidationError("1 validation error for ModelConfig\n  Value error, User-specified max_model_len (65536) is "
                    "greater than the derived max_model_len (max_position_embeddings=40960.0)"),
    TypeError("EngineArgs.__init__() got an unexpected keyword argument 'max_modle_len'")]


@pytest.mark.parametrize("patch, model, options, phase, error, message, raised, kept", [
    # a setting vLLM refuses while it builds the engine is the user's to change (exit 2), not a bug
    *(failure(engine_raising(raised), rf"^vLLM cannot start org/m with these settings \({type(raised).__name__}: .*"
              + re.escape(" ".join(str(raised).split())) + r".*\(--set engine\.<name>=<value>\)$", model="org/m",
              options=settings.Settings(engine={"max_model_len": 65536}), raised=raised, kept="cause",
              id=type(raised).__name__) for raised in SETTINGS_REFUSED),
    # vLLM's engine runs in its own process: a setting it refuses there (such as a context larger than the KV cache
    # holds) reaches the caller as this RuntimeError, after the engine's log
    *(failure(engine_raising(RuntimeError(text)), r"vLLM could not start org/m with these settings: its engine "
              r"failed while loading \(see the engine log above\); check engine.max_model_len", model="org/m",
              id=text[:20]) for text in [
        "Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore_DP0': 1}",
        "Frontend process failed during engine core initialization. See root cause above."]),
    # errors not about a setting (a TypeError raised inside vLLM is a bug) keep their type and traceback
    *(failure(engine_raising(raised), None, model="org/m", error=type(raised), raised=raised, kept="itself",
              id=type(raised).__name__ + " in vLLM") for raised in [
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        TypeError("'NoneType' object is not subscriptable")]),
    failure(engine(), "needs vllm>=0.22", id="old vLLM"),
    failure(lambda monkeypatch, vllm: monkeypatch.setitem(sys.modules, "vllm", None), r"textprefbench\[vllm\]",
            error=MissingExtra, id="no vLLM"),
    # before the model loads
    *(failure(None, f"^engine.max_num_seqs must be a positive integer, not {value!r}$", phase="init",
              options=settings.Settings(engine={"max_num_seqs": value}), id=f"max_num_seqs {value!r}")
      for value in ["abc", 0, -2, True, 2.5]),
    *(failure(sampling_raising(raised), f"^sampling: {re.escape(str(raised))}$", id=f"sampling {type(raised).__name__}")
      for raised in [TypeError("unexpected keyword argument 'max_token'"),
                     ValueError("temperature must be non-negative")]),
])
def test_engine_start_failures(monkeypatch, patch, model, options, phase, error, message, raised, kept):
    record = install_vllm(monkeypatch, lambda text, n: "[[5]]")
    if patch is not None:
        patch(monkeypatch, sys.modules["vllm"])
    if phase == "init":
        with pytest.raises(error, match=message) as failed:
            VLLMBackend(model, options)
    else:
        backend = VLLMBackend(model, options)
        with pytest.raises(error, match=message) as failed:
            backend.start()
    assert record.engines == []
    if error is InputError:
        assert "\n" not in str(failed.value)
    if kept == "cause":
        assert failed.value.__cause__ is raised  # kept for a traceback in Python
    elif kept == "itself":
        assert failed.value is raised


class EngineDeadError(Exception):
    """vLLM's error once its engine process has died."""


class OutOfMemoryError(RuntimeError):
    """torch's CUDA out of memory error."""


@pytest.mark.parametrize("where", ["step", "enqueue_chat"])
@pytest.mark.parametrize("raised", [EngineDeadError("EngineCore encountered an issue."),
                                    OutOfMemoryError("CUDA out of memory.\nTried to allocate 2.00 GiB")])
def test_an_engine_that_dies_while_running_stops_the_run(monkeypatch, where, raised):
    """The run stops (exit 3, a rerun resumes), it is not reported as a bug."""
    record = install_vllm(monkeypatch, lambda text, n: "[[5]]")
    backend = VLLMBackend("org/m", settings.Settings())
    backend.start()
    if where == "step":
        backend.submit([Request(("u", "i"), chat(2), 1)])

    def die(*args, **kwargs):
        raise raised

    monkeypatch.setattr(record.engines[0], where, die)
    with pytest.raises(RunStopped, match=rf"the vLLM engine stopped \({type(raised).__name__}: .*\); the saved "
                                         "replies are kept") as error:
        backend.poll() if where == "step" else backend.submit([Request(("u", "i"), chat(2), 1)])
    assert "\n" not in str(error.value) and error.value.__cause__ is raised


def hub_cache(root, repo, commit, ref="main", name="config.json"):
    """A Hugging Face cache folder holding `name` of model `repo` at `commit`, with refs/<ref> pointing to it."""
    folder = root / f"models--{repo.replace('/', '--')}"
    (folder / "snapshots" / commit).mkdir(parents=True)
    (folder / "snapshots" / commit / name).write_text("{}")
    (folder / "refs").mkdir()
    (folder / "refs" / ref).write_text(commit)
    return root


COMMIT = "0123456789abcdef0123456789abcdef01234567"


def test_model_commit_of_a_hub_id_comes_from_the_cache(monkeypatch, tmp_path):
    """New transformers no longer put _commit_hash on the config: the commit is the snapshot the cache resolves."""
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import constants

    monkeypatch.chdir(tmp_path)
    cache = hub_cache(tmp_path / "hub", "org/m", COMMIT)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    record = install_vllm(monkeypatch, lambda text, n: "[[5]]")
    assert VLLMBackend("org/m", settings.Settings()).start()["model_commit"] == COMMIT
    assert record.engines[0].model_config.hf_config._commit_hash is None
    assert vllm_module.model_commit("org/m", {}) == COMMIT
    assert vllm_module.model_commit("org/m", {"revision": "dev"}) is None  # no such ref in the cache
    assert vllm_module.model_commit("org/other", {}) is None
    other = "f" * 40
    assert vllm_module.model_commit("org/m", {"revision": other}) == other  # a full commit is the commit
    hub_cache(tmp_path / "weights", "org/w", other, ref="v1", name="params.json")
    assert vllm_module.model_commit("org/w", {"revision": "v1", "download_dir": str(tmp_path / "weights")}) == other
    assert vllm_module.model_commit("org/m", {}, SimpleNamespace(_commit_hash="abc")) == "abc"  # older transformers
    (tmp_path / "org" / "m").mkdir(parents=True)  # a folder of the same name wins, as in vLLM
    assert vllm_module.model_commit("org/m", {}) is None
    assert vllm_module.model_commit(str(tmp_path / "org" / "m"), {}) is None
    assert vllm_module.model_commit("./org/m", {}) is None


def started(monkeypatch, *, max_model_len, max_tokens):
    install_vllm(monkeypatch, lambda text, n: "[[5]]", max_model_len=max_model_len)
    backend = VLLMBackend("m", settings.Settings(sampling={"max_tokens": max_tokens}))
    backend.start()
    return backend


def test_preflight_refuses_long_prompts(monkeypatch):
    # The fake template: one token per message and per word, plus 2; chat(n) has n + 5 tokens.
    backend = started(monkeypatch, max_model_len=40, max_tokens=10)
    backend.preflight([chat(25), chat(3)])
    with pytest.raises(InputError) as error:
        backend.preflight([chat(26), chat(3), chat(41)])
    assert str(error.value) == ("2 prompts exceed 30 tokens (engine.max_model_len 40 - sampling.max_tokens 10; "
                                "longest prompt 46): set --set engine.max_model_len=56 if the model and the GPUs allow "
                                "it, lower sampling.max_tokens, or ask fewer users (--max-users)")
    with pytest.raises(InputError, match=r"^1 prompt exceeds 30 tokens .*longest prompt 31\): set --set "
                                         r"engine.max_model_len=41 "):
        backend.preflight([chat(26), chat(3)])


def test_preflight_tokenizes_only_what_the_byte_bound_cannot_clear(monkeypatch):
    backend = started(monkeypatch, max_model_len=70, max_tokens=10)
    tokenizer, counted = backend._tokenizer, []
    template = tokenizer.apply_chat_template

    def counting(conversation, **options):
        counted.append(sum(len(message["content"]) for message in conversation))
        return template(conversation, **options)

    monkeypatch.setattr(tokenizer, "apply_chat_template", counting)
    # bytes + 2 messages + the template measured on one-character messages (6) + the margin (16): chat(13) has
    # 1 + 25 bytes, 50 in all, under 60; chat(20) has 1 + 39 bytes, 64 in all, over
    backend.preflight([chat(8), chat(13), chat(20), chat(8)])
    assert counted == [2, 40]  # the one-character messages once, then the prompt over the bound (25 tokens: cleared)


def test_preflight_measures_the_template_on_messages_with_content(monkeypatch):
    """A template that leaves out an empty system message must not make the screen too low."""
    backend = started(monkeypatch, max_model_len=70, max_tokens=10)
    template = backend._tokenizer.apply_chat_template

    def skipping_empty(conversation, **options):
        return template([message for message in conversation if message["content"]], **options)

    monkeypatch.setattr(backend._tokenizer, "apply_chat_template", skipping_empty)
    assert backend._overhead(("system", "user")) == 16 + 6


@pytest.mark.parametrize("raised", [ValueError("reasoning_effort must be low, high, xhigh, max, or none"),
                                    TypeError("unexpected keyword argument 'effort'")])
def test_preflight_reports_template_arguments_the_template_refuses(monkeypatch, raised):
    """As DeepSeek V4.1's tokenizer in vLLM does for an unknown reasoning_effort: InputError naming template.*,
    before any request, also when every prompt passes the byte bound."""
    backend = started(monkeypatch, max_model_len=1000, max_tokens=10)
    backend._settings.template["reasoning_effort"] = "extreme"  # as if set before the backend was made
    template = backend._tokenizer.apply_chat_template

    def refusing(conversation, **options):
        if options.get("reasoning_effort") == "extreme":
            raise raised
        return template(conversation, **options)

    monkeypatch.setattr(backend._tokenizer, "apply_chat_template", refusing)
    with pytest.raises(InputError, match=rf"^the chat template refuses these settings \({type(raised).__name__}: "
                                         r".*\): check template\.\* \(--set template.<name>=<value>; now "
                                         r"\{'reasoning_effort': 'extreme'\}\)$"):
        backend.preflight([chat(3)])
    monkeypatch.setattr(backend._tokenizer, "apply_chat_template", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("a bug")))
    with pytest.raises(RuntimeError, match="a bug"):  # other errors stay what they are
        backend.preflight([chat(3)])


def test_open_tokenizer_loads_hugging_face_tokenizers_only(monkeypatch):
    """preview --profiler: one that cannot load is refused; one only the engine loads (another tokenizer_mode) None."""
    loaded = []

    def from_pretrained(name, **options):
        if name == "missing":
            raise OSError("Repo id must be in the form 'repo_name' or 'namespace/repo_name'")
        loaded.append((name, options))
        return "tokenizer"

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    assert vllm_module.open_tokenizer("org/m", settings.Settings(engine={"revision": "v1"})) == "tokenizer"
    assert loaded == [("org/m", {"revision": "v1", "trust_remote_code": False})]
    assert vllm_module.open_tokenizer("org/m", settings.Settings(engine={"tokenizer_mode": "mistral"})) is None
    with pytest.raises(InputError, match=r"^cannot load the tokenizer of missing \(OSError: Repo id .*\): check "
                                         r"--model, whether it needs --trust-remote-code"):
        vllm_module.open_tokenizer("missing", settings.Settings())


def test_preflight_without_room(monkeypatch):
    backend = started(monkeypatch, max_model_len=40, max_tokens=40)
    with pytest.raises(InputError, match="leaves no room"):
        backend.preflight([chat(1)])


def test_prompt_tokens_exact_or_with_the_byte_bound(monkeypatch):
    backend = started(monkeypatch, max_model_len=1000, max_tokens=10)
    assert backend.prompt_tokens(chat(20)) == 25  # exact: one per message and per word, plus 2
    assert backend.prompt_tokens(chat(20), limit=64) == 2 + 40 + 6 + 16  # the bound (test above), when within
    assert backend.prompt_tokens(chat(20), limit=63) == 25


def test_chat_tokens_of_either_tokenizer_output():
    """transformers 5 returns a BatchEncoding (a mapping), transformers 4 a plain list of ids: the same count."""
    tokenizer = fakes.FakeTokenizer()

    def ids(*args, **kwargs) -> list[int]:
        return tokenizer.apply_chat_template(*args, **kwargs)["input_ids"]

    older = SimpleNamespace(apply_chat_template=ids)
    assert vllm_module.chat_tokens(older, chat(20), {}) == vllm_module.chat_tokens(tokenizer, chat(20), {}) == 25


def test_a_prompt_limit_that_fits_the_context_skips_the_prompts(monkeypatch):
    """With max_prompt_tokens (a profile run, whose prompts are fitted to it), a context that holds the limit plus
    max_tokens needs no prompt tokenized; a shorter one refuses only prompts over it, and names the limit."""
    backend = started(monkeypatch, max_model_len=100, max_tokens=10)
    backend._settings.max_prompt_tokens = 91
    backend.preflight([chat(3), chat(80)])
    with pytest.raises(ContextTooShort) as error:
        backend.preflight([chat(3), chat(100)])
    assert str(error.value) == ("1 prompt exceeds 90 tokens (engine.max_model_len 100 - sampling.max_tokens 10; "
                                "longest prompt 105): lower max_prompt_tokens (--set max_prompt_tokens=90), set --set "
                                "engine.max_model_len=115 if the model and the GPUs allow it, lower "
                                "sampling.max_tokens, or ask fewer users (--max-users)") and error.value.needed == 115
    backend._settings.max_prompt_tokens = 90
    monkeypatch.setattr(backend, "prompt_tokens", lambda *args: pytest.fail("tokenized a prompt"))
    backend.preflight([chat(500)])


def test_ids_and_replies(monkeypatch):
    install_vllm(monkeypatch, lambda text, n: ("x</think>[[3]]", "length") if "w w" in text else "[[4]]")
    backend = VLLMBackend("m", settings.Settings())
    backend.start()
    backend.submit([Request(("u", "a"), chat(1), 1), Request(("u", "b"), chat(2), 2)])
    assert backend.pending() == 2
    replies = []
    while backend.pending():
        replies += backend.poll()
    by_key = {reply.key: reply for reply in replies}
    second = by_key["u", "b"]
    assert (second.attempt, second.finish_reason, second.output_tokens) == (2, "length", 1)
    assert by_key["u", "a"].text == "[[4]]" and by_key["u", "a"].prompt_tokens == 6
    assert backend.poll() == [] and backend.count_tokens("a b c") == 3 and backend.count_tokens(None) == 0
    backend.close()
    with pytest.raises(RuntimeError, match="start"):
        backend.submit([Request(("u", "a"), chat(1), 1)])


def test_stub_backend_is_the_benchmark_stub():
    backend = StubBackend()
    requests = [Request(("u", str(n)), [{"role": "system", "content": "s"}, {"role": "user", "content": f"m{n}"}], 1)
                for n in range(3)]
    backend.submit(requests)
    replies = backend.poll()
    assert [reply.key for reply in replies] == [request.key for request in requests] and backend.pending() == 0
    for request, reply in zip(requests, replies):
        number = hashlib.sha256(request.chat[-1]["content"].encode()).digest()[0] % 11
        assert reply.text == stub_answer(request.chat) == f"[[{number}]]" and reply.finish_reason == "stop"
    assert backend.poll() == []


def test_the_api_and_stub_backends_estimate_prompt_tokens():
    """UTF-8 bytes of the contents / 4.4, rounded up: the same for every model, recorded as token_estimate."""
    messages = [{"role": "system", "content": "abcd"}, {"role": "user", "content": "\u00e9t\u00e9"}]  # 4 + 6 bytes
    from textprefbench.llm.api import ChatAPIBackend

    api = ChatAPIBackend("openai/m", settings.Settings())
    assert estimate_tokens(messages) == 3
    assert [estimate_tokens([{"role": "user", "content": "a" * n}]) for n in (22, 23)] == [5, 6]
    assert StubBackend().prompt_tokens(messages, limit=1) == api.prompt_tokens(messages) == 3

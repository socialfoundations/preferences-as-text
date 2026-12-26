"""The Chat Completions backend around a stand-in client: payloads, replies, transport failures, stops, the key."""
import collections
import contextlib
import json
import logging
import re
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from unittest.mock import ANY
from urllib.parse import urlsplit

import fakes
import llm_fakes
import numpy as np
import pytest
from api_fakes import CLIENT, KEY, URL, install_api, run_script, run_task, script_env, user_text
from loopback_server import serve

from textprefbench import fileio, testing
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, MissingExtra, RunStopped
from textprefbench.llm import api, profiles, redaction, results, runner, settings, store, tasks
from textprefbench.llm.api import ChatAPIBackend
from textprefbench.llm.backends import Request

MODEL = "openai/test-model"
DS = "amazon_x"
PROXY_ENV = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
             "NO_PROXY")


def options(*overrides):
    return settings.load(MODEL, "api", overrides=overrides)


class Backends:
    """The backends a test makes, closed when it ends."""

    def __init__(self, monkeypatch):
        self.monkeypatch, self.made = monkeypatch, []

    def keep(self, backend):
        self.made.append(backend)
        return backend

    def start(self, replies, **kw):
        """(backend, record, session) of a started backend around a fake client answering `replies(kwargs)`."""
        record = install_api(self.monkeypatch, replies)
        backend = self.keep(ChatAPIBackend(kw.pop("model", MODEL), kw.pop("settings", None) or options(),
                                           **{"base_url": URL, "workers": 2, **kw}))
        return backend, record, backend.start()

    def ask(self, replies, requests, **kw):
        """(every reply, the record) of a `start`ed backend sent `requests`; a stop passes as it is."""
        backend, record, _ = self.start(replies, **kw)
        backend.submit(requests)
        return drain(backend), record

    def real(self, model=MODEL, **kw):
        """A started backend around the real (or the test's) llm_api_client."""
        backend = self.keep(ChatAPIBackend(model, settings.load(model, "api"), **{"workers": 1, "timeout_s": 5, **kw}))
        backend.start()
        return backend


@pytest.fixture
def backends(monkeypatch):
    made = Backends(monkeypatch)
    yield made
    for backend in made.made:  # before monkeypatch undoes the fake modules
        backend.close()


def drain(backend):
    """Every reply until nothing is pending."""
    found = []
    while backend.pending():
        found += backend.poll()
    return found


def score_task(bench, max_users):
    return llm_fakes.task(bench, DS, "test", max_users=max_users)


def score_run(bench, tmp_path, task, max_users, *, model=MODEL, found=None, factory=None, attempts=5, **backend_kw):
    """Run `task` (DS, test) with the api backend: ChatAPIBackend(model, found or its settings, base_url=URL, **kw)."""
    found = found or settings.load(model, "api")
    factory = factory or (lambda: ChatAPIBackend(model, found, **{"base_url": URL, **backend_kw}))
    return run_task(bench, tmp_path, DS, "test", task, factory, backend="api", model=model, options=found,
                    max_users=max_users, attempts=attempts)


def request(name, attempt=1):
    return Request((name, "item"), [{"role": "system", "content": "s"}, {"role": "user", "content": name}], attempt)


def ok(text="[[7]]", **kw):
    return lambda kwargs: testing.fake_completion(text, **kw)


def requests_sent(record):
    return sum(len(client.requests) for client in record.clients)


@pytest.fixture(scope="module")
def bench(fake_benchmark):
    return Benchmark(fake_benchmark)


@pytest.fixture
def real_litellm(monkeypatch):
    """The real llm_api_client and LiteLLM (skipped without them), with LiteLLM's local cost map."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("llm_api_client")


def test_client_limits_and_session(backends):
    backend, record, session = backends.start(ok(), max_rpm=60, max_tpm=1000, workers=3, timeout_s=30)
    assert record.clients[0].options == {"max_requests_per_minute": 60, "max_tokens_per_minute": 1000,
                                         "max_workers": 1, "max_delay_seconds": 30}
    assert session == {"endpoint": "http://localhost:8000", "api_base": "http://localhost:8000/v1",
                       "client": {"max_rpm": 60, "max_tpm": 1000, "workers": 3, "timeout_s": 30}}
    assert backend.queue_limit == 12 + 2 * 20 and backend.count_tokens("text") is None  # room for held refusals


def test_the_settings_sent_are_a_copy(backends):
    backend, record, _ = backends.start(ok(), workers=1)
    backend.settings.update({"request": {"extra_body": {"messages": [{"role": "user", "content": "other"}]},
                                         "num_retries": 3}})
    backend.settings.request["temperature"] = 0.0
    backend.submit([request("a")])
    drain(backend)
    assert record.clients[0].requests[0] == {"model": MODEL, "messages": request("a").chat, "temperature": 1.0}
    assert backend.settings == options()


def test_payload_and_retry_request(backends):
    found = options("request.max_completion_tokens=1024", "retry_request.max_completion_tokens=4096")
    _, record = backends.ask(ok(), [request("a"), request("b", attempt=2)], settings=found)
    client = record.clients[0]
    sent = {user_text(kwargs): kwargs for kwargs in client.requests}
    assert sent["a"] == {"model": MODEL, "messages": request("a").chat, "temperature": 1.0,
                         "max_completion_tokens": 1024}
    assert sent["b"]["max_completion_tokens"] == 4096
    assert [call["n"] for call in client.calls] == [1, 1]
    assert {call["sanitize"] for call in client.calls} == {False}
    assert client.history == []


@pytest.mark.parametrize("reply, fields, scored", [
    (ok("[[3]]", reasoning="thought", finish_reason="length", prompt_tokens=11, cached_tokens=4, completion_tokens=8,
        reasoning_tokens=5, model="provider/model-2026"),
     ("[[3]]", "thought", "length", 11, 4, 8, 5, "provider/model-2026"), (ANY, ANY, ANY)),
    (ok(None), (None, None, ANY, ANY, None, ANY, None, ANY), (None, None, ""))])  # no usage details
def test_reply_fields(backends, reply, fields, scored):
    (found,), _ = backends.ask(reply, [request("a", attempt=3)])
    assert (found.key, found.attempt) == (("a", "item"), 3)
    assert (found.text, found.reasoning, found.finish_reason, found.prompt_tokens, found.cached_tokens,
            found.output_tokens, found.reasoning_tokens, found.model) == fields
    row, reasoning = tasks.read_score(found, options(), backends.made[0])
    assert (row["score"], row["reasoning_tokens"], reasoning) == scored


@pytest.mark.parametrize("key_env, key, sent", [("MY_KEY", KEY, KEY), (None, None, "EMPTY")])
def test_endpoint_and_key_are_bound_to_the_call(backends, monkeypatch, key_env, key, sent):
    """An unset key is sent as a placeholder when api_key_env is left out (test_backend_refusals: given)."""
    seen = []
    if key is None:
        monkeypatch.delenv(api.API_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(key_env, key)
    _, record = backends.ask(lambda kwargs: seen.append(kwargs) or testing.fake_completion("[[1]]"),
                             [request("a")], api_key_env=key_env, timeout_s=7)
    assert {name: seen[0][name] for name in ("api_base", "api_key", "timeout")} == {"api_base": URL, "api_key": sent,
                                                                                    "timeout": 7}
    assert "api_key" not in record.clients[0].requests[0]


@pytest.mark.parametrize("model, endpoint, key_env", [
    ("openai/gpt-x", "https://api.openai.com", "OPENAI_API_KEY"),
    ("azure/my-deployment", "https://resource.example.org", "AZURE_API_KEY")])
def test_provider_endpoints(backends, monkeypatch, model, endpoint, key_env):
    """Without --base-url: the provider's endpoint, key variable and client are bound; the session records it."""
    seen = []
    monkeypatch.setenv(key_env, KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org/")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01")
    backend, _, session = backends.start(lambda kwargs: seen.append(kwargs) or testing.fake_completion("[[1]]"),
                                         model=model, base_url=None, timeout_s=9, settings=settings.load(model, "api"))
    backend.submit([request("a")])
    drain(backend)
    assert backend.model == model and session["endpoint"] == backend.endpoint == endpoint
    assert seen[0]["api_base"].startswith(endpoint) and seen[0]["api_key"] == KEY and seen[0]["client"] is CLIENT
    assert set(seen[0]) == {"model", "messages", "temperature", "api_base", "api_key", "client", "timeout",
                            "max_retries", "num_retries", "logger_fn", *(("api_version",) if "azure" in model else ())}
    assert (seen[0]["max_retries"], seen[0]["num_retries"], seen[0]["timeout"]) == (0, 0, 9)  # one call, one request


def refusal(name, message, model=MODEL, phase="init", error=InputError, env=(), modules=(), **kw):
    """Row `name` of test_backend_refusals: ChatAPIBackend(model, options(), **kw) refuses in `phase` (init/start)."""
    return pytest.param(model, kw, dict(env), dict(modules), phase, error, message, id=name)


LITELLM_VERBOSE = {"litellm": SimpleNamespace(set_verbose=True)}


@pytest.mark.parametrize("model, kw, env, modules, phase, error, message", [
    # LiteLLM would send their calls through a client of its own
    *(refusal(f"own-client-{model}",
              re.escape(f"--model {model}: use an OpenAI-compatible endpoint (most providers offer one) as "
                        "openai/<model> --base-url URL"), model, base_url=URL)
      for model in ("my-model", "gpt-4o", "hosted_vllm/m", "bedrock/m", "openrouter/m", "cohere/m")),
    refusal("no-model", "needs --model", " "),
    *(refusal(f"base-url-{name}", message, base_url=url) for name, url, message in [
        ("http", "http://api.example.org/v1", "use HTTPS"), ("ftp", "ftp://localhost/v1", "use HTTPS"),
        ("credentials", "https://user:pw@api.example.org/v1", "without credentials"),
        ("query", "https://api.example.org/v1?key=1", "query"),
        ("fragment", "https://api.example.org/v1#x", "fragment"), ("no-host", "/v1", "without credentials"),
        ("bad-port", "https://api.example.org:99999/v1", "give the API root")]),
    refusal("workers", "--workers must be a positive integer", workers=0),
    refusal("max-rpm", "--max-rpm", max_rpm=True),
    refusal("timeout", "--timeout must be a positive number", timeout_s=-1),
    refusal("max-requests", "--max-requests", max_requests=0),
    *(refusal(f"key-env-name-{n}", r"^--api-key-env must name an environment variable \(letters, digits and _\), "
              r"not hold the key$", base_url=URL, api_key_env=name) for n, name in enumerate(("1KEY", "sk-MARKER"))),
    refusal("max-consecutive-failures", "max_consecutive", max_consecutive_failures=0),
    *(refusal(f"key-env-without-base-url-{name}", "--api-key-env applies with --base-url", api_key_env=name)
      for name in ("MY_KEY", api.API_KEY_ENV)),  # never read
    refusal("key-env-unset", r"^the variable that --api-key-env names is not set: ", phase="start", base_url=URL,
            api_key_env=api.API_KEY_ENV, env={api.API_KEY_ENV: None}),  # not sent as "EMPTY"
    # a misspelt parameter in `flags`, rather than left to the package's option name
    refusal("unknown-flag", "unknown parameters max_tpms", error=ValueError, base_url=URL,
            flags={"max_tpms": "--param max_api_tpm"}),
    refusal("openai-key-unset", r"reads its key from \$OPENAI_API_KEY, which is not set", "openai/gpt-x", "start",
            env={"OPENAI_API_KEY": None}),
    refusal("azure-base-unset", r"set \$AZURE_API_BASE", "azure/x", env={"AZURE_API_BASE": None}),
    refusal("azure-base-credentials", r"^\$AZURE_API_BASE: provide the API base URL without credentials", "azure/x",
            env={"AZURE_API_BASE": "https://resource.example.org/?api-key=x"}),
    refusal("azure-version-unset", r"set \$AZURE_API_VERSION", "azure/x", "start", env={
        "AZURE_API_BASE": "https://resource.example.org", "AZURE_API_KEY": KEY, "AZURE_API_VERSION": None}),
    # LiteLLM may log such a key escaped (api_key='...\\r'), which the redaction cannot match
    *(refusal(f"{name}-{where}", re.escape(f"${name} holds white space or control characters"), phase="start",
              env={name: key}, **kw)
      for name, kw in [("TEXTPREFBENCH_API_KEY", {"base_url": URL}), ("OPENAI_API_KEY", {})]
      for where, key in [("cr", KEY + "\r"), ("lf", KEY + "\n"), ("leading-space", " " + KEY),
                         ("tab", KEY[:4] + "\t" + KEY[4:])]),
    # also with the placeholder key and on the provider's endpoint
    *(refusal(f"verbose-litellm-{name}", "litellm.set_verbose prints every call, API key included", phase="start",
              env=env, modules=LITELLM_VERBOSE, **kw)
      for name, env, kw in [("own-key", {"TEXTPREFBENCH_API_KEY": KEY}, {"base_url": URL}),
                            ("placeholder-key", {"TEXTPREFBENCH_API_KEY": None}, {"base_url": URL}),
                            ("provider-endpoint", {}, {})]),
    refusal("missing-extra", r"pip install '\./textprefbench\[api\]'", phase="start", error=MissingExtra,
            modules={"llm_api_client": None}),
])
def test_backend_refusals(monkeypatch, model, kw, env, modules, phase, error, message):
    install_api(monkeypatch, ok())
    for name, value in env.items():
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    if phase == "init":
        with pytest.raises(error, match=message):
            ChatAPIBackend(model, options(), **kw)
    else:
        backend = ChatAPIBackend(model, options(), **kw)
        with pytest.raises(error, match=message):
            backend.start()


@pytest.mark.parametrize("url", ["https://api.example.org/v1", "http://localhost:8000/v1", "http://127.0.0.1/v1",
                                 "http://[::1]:9000/v1"])
def test_base_urls(url):
    """HTTPS, or HTTP to this host (refused otherwise: test_backend_refusals)."""
    assert ChatAPIBackend(MODEL, options(), base_url=url).endpoint == url.rsplit("/", 1)[0]


@pytest.mark.parametrize("change, message", [
    ({"request": {"extra_body": {"messages": [{"role": "user", "content": "MARKER"}]}}},
     "request.extra_body.messages is set by the benchmark's prompts"),
    ({"request": {"max_retries": 2, "num_retries": 2}}, "the backend sends each request once"),
    ({"retry_request": {"extra_body": {"routes": [{"headers": {"X-Auth": "MARKER"}}]}}},
     r"retry_request.extra_body.routes\[0\].headers: settings are saved in run.json"),
    ({"request": {"deployment_id": "alternate"}}, "request.deployment_id is set by --model")])
def test_settings_are_checked_and_copied_where_the_backend_sends_them(backends, change, message):
    """Checked as `settings.load` checks them when the backend is made; later changes are not sent."""
    changed = options()
    changed.update(change)
    with pytest.raises(InputError, match=message) as raised:
        ChatAPIBackend(MODEL, changed, base_url=URL)
    assert "MARKER" not in str(raised.value)
    later = options()
    backend, record, _ = backends.start(ok(), settings=later, workers=1)
    later.update(change)
    backend.submit([request("a", attempt=2)])
    drain(backend)
    assert record.clients[0].requests[0].keys() == {"model", "messages", "temperature"}


@pytest.mark.parametrize("model, spellings, changes", [
    ("azure/deployment", [None], {"AZURE_API_BASE": "https://other-resource.example.org"}),
    ("azure/deployment", [None], {"AZURE_API_VERSION": "2025-04-01-preview"}),
    (MODEL, [URL, "HTTP://LOCALHOST:8000/v1/"], {"base_url": "http://localhost:8000/other/"}),
    (MODEL, ["https://api.example.org/v1", "https://API.example.org:443/v1/"],
     {"base_url": "https://api.example.org:8443/v1"})])
def test_a_run_resumes_only_on_its_endpoint(monkeypatch, bench, tmp_path, model, spellings, changes):
    """An Azure deployment belongs to its resource, the model behind an API root to that root: a run resumes only on
    the same root and version, in any spelling of the URL."""
    monkeypatch.setenv("AZURE_API_KEY", KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    record = install_api(monkeypatch, ok())
    task = score_task(bench, 2)

    def run(base_url, **kw):
        return score_run(bench, tmp_path, task, 2, model=model, base_url=base_url, workers=1, **kw)

    for base_url in spellings:  # the same root, spelled otherwise
        with pytest.raises(RunStopped, match="--max-requests reached"):
            run(base_url, max_requests=1)
    for name, value in changes.items():
        if name.isupper():
            monkeypatch.setenv(name, value)
    before = requests_sent(record)
    with pytest.raises(InputError, match="holds a run with a different api_(base|version) "):
        run(changes.get("base_url"))
    assert requests_sent(record) == before


@pytest.mark.parametrize("resource", ["https://resource.example.org", "https://other-resource.example.org"])
def test_a_run_without_its_api_root_does_not_resume(monkeypatch, bench, tmp_path, resource):
    """Sessions without the API root (as an earlier textprefbench wrote them) resume on no endpoint."""
    monkeypatch.setenv("AZURE_API_KEY", KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    record = install_api(monkeypatch, ok())
    task = score_task(bench, 2)

    def run(**kw):
        return score_run(bench, tmp_path, task, 2, model="azure/deployment", base_url=None, workers=1, **kw)

    with pytest.raises(RunStopped, match="--max-requests reached"):
        run(max_requests=1)
    for file in tmp_path.rglob("*.json"):
        if "sessions" in (saved := json.loads(file.read_text())):
            for session in saved["sessions"]:
                del session["api_base"], session["api_version"]
            file.write_text(json.dumps(saved))
    monkeypatch.setenv("AZURE_API_BASE", resource)
    before = requests_sent(record)
    with pytest.raises(InputError, match="do not record the API root.*start again in another run folder"):
        run()
    assert requests_sent(record) == before


def test_python_sequences_are_checked_and_saved_as_lists(monkeypatch, bench, tmp_path):
    """A credential in a tuple is refused before any file is written; tuples are saved as lists."""
    secret = options()
    secret.update({"request": {"extra_body": {"routes": ({"api_key": "MARKER"},)}}})
    task = score_task(bench, 1)
    with pytest.raises(InputError, match=re.escape("request.extra_body.routes[0].api_key: settings are saved")):
        runner.description(bench, DS, "test", model=MODEL, backend="api", settings=secret, max_users=1,
                           shard=(0, 1), attempts=1)
    with pytest.raises(InputError, match="settings are saved in run.json"):
        ChatAPIBackend(MODEL, secret, base_url=URL)
    stops = options()
    stops.update({"request": {"stop": ("END", "STOP")}})
    install_api(monkeypatch, ok())
    for _ in range(2):  # the second run finds the shard complete
        folder = score_run(bench, tmp_path, task, 1, found=stops)
    assert json.loads((folder.folder / "run.json").read_text())["request"]["stop"] == ["END", "STOP"]
    assert not any("MARKER" in path.read_text() for path in tmp_path.rglob("*.json"))


def test_numpy_options_are_recorded_as_python_numbers(backends):
    """The session goes to run.json, which takes no NumPy numbers."""
    _, _, session = backends.start([], max_rpm=np.int64(5), max_tpm=np.int32(9), workers=np.int64(1),
                                   timeout_s=np.float32(2.5), max_requests=np.int64(4))
    assert json.loads(json.dumps(session["client"])) == {"max_rpm": 5, "max_tpm": 9, "workers": 1, "timeout_s": 2.5}


def test_transport_failure_writes_no_row(monkeypatch, bench, tmp_path):
    """A failed call is sent again (no row, no attempt); a reply without a choice is a failure too."""
    failed: list[str] = []
    lock = threading.Lock()

    def reply(kwargs):
        """The first call of each request fails: no response, or one without a choice, in turns."""
        with lock:
            if user_text(kwargs) in failed:
                return testing.fake_completion("[[6]]")
            failed.append(user_text(kwargs))
            empty = len(failed) % 2
        return testing.fake_completion("[[1]]").__class__(choices=[]) if empty else None

    install_api(monkeypatch, reply)
    task = score_task(bench, 3)
    folder = score_run(bench, tmp_path, task, 3, max_consecutive_failures=1000)
    rows = list(fileio.iter_jsonl(folder.folder / store.ANSWERS))
    assert sorted((row["user_id"], row["item_id"]) for row in rows) == sorted(task.keys())
    assert {row["attempt"] for row in rows} == {1} and {row["score"] for row in rows} == {0.6}
    found = results.evaluate(bench, tmp_path, "test", [DS])
    assert found[DS]["requests"] == len(task.keys()) and found[DS]["unscored_pairs"] == 0


def test_a_backend_for_another_model_is_refused(monkeypatch, bench, tmp_path):
    """The session saves the model the run folder plans: a backend made for another model sends nothing."""
    task = score_task(bench, 1)
    record = install_api(monkeypatch, ok())
    with pytest.raises(InputError, match="^the model of the backend and of the run folder differ"):
        score_run(bench, tmp_path, task, 1, factory=lambda: ChatAPIBackend("openai/other", options(), base_url=URL))
    assert record.clients == [] and not (tmp_path / DS / "test" / "part-0-of-1" / "run.json").exists()


def test_stop_after_second_failure(monkeypatch, bench, tmp_path):
    """A request that fails twice stops the run; the replies in hand are saved, and a rerun resumes."""
    for name in PROXY_ENV:  # a proxy would add its advice to the message
        monkeypatch.delenv(name, raising=False)
    task = score_task(bench, 2)
    bad = task.chat(task.keys()[3])[1]["content"]
    install_api(monkeypatch, lambda kwargs: None if user_text(kwargs) == bad else testing.fake_completion("[[4]]"))

    def run():
        return score_run(bench, tmp_path, task, 2)

    with pytest.raises(RunStopped, match=r"^1 request failed \(no response\): check --base-url, --model and "
                                         r"\$TEXTPREFBENCH_API_KEY; rerun to resume$"):
        run()
    rows = list(fileio.iter_jsonl(tmp_path / DS / "test" / "part-0-of-1" / store.ANSWERS))
    assert 0 < len(rows) < len(task.keys()) and task.keys()[3] not in {(r["user_id"], r["item_id"]) for r in rows}
    assert not (tmp_path / DS / "test" / "part-0-of-1" / store.LOCK).exists()
    install_api(monkeypatch, lambda kwargs: testing.fake_completion("[[4]]"))
    run()
    rows = list(fileio.iter_jsonl(tmp_path / DS / "test" / "part-0-of-1" / store.ANSWERS))
    assert sorted((row["user_id"], row["item_id"]) for row in rows) == sorted(task.keys())
    assert len(json.loads((tmp_path / DS / "test" / "part-0-of-1" / "run.json").read_text())["sessions"]) == 2


class ContextWindowExceededError(Exception):
    """Named as LiteLLM's: the prompt exceeds the model's context."""
    status_code = 400


class BadRequestError(Exception):
    """Named as LiteLLM's: a 400 that may come from the request's text or from its settings."""
    status_code = 400


class AuthenticationError(Exception):
    status_code = 401


class RateLimitError(Exception):
    status_code = 429


def raising(errors: dict, text="[[7]]"):
    """Replies: raise errors[user text] (an exception class) for the requests named there, else answer `text`."""
    def reply(kwargs):
        if (error := errors.get(user_text(kwargs))) is not None:
            raise error(f"refused, key {kwargs.get('api_key')}")
        return testing.fake_completion(text)
    return reply


class Unreadable:
    """A choice whose finish reason raises when read."""
    message = SimpleNamespace(role="assistant", content="[[7]]")

    @property
    def finish_reason(self):
        raise RuntimeError("broken")


def sent_elsewhere(raised):
    """Replies of calls that return (raised None) or fail without a request through the backend's HTTP client."""
    def reply(kwargs):
        api._CALL.sent = False  # as a call that the client sent past the backend's HTTP client
        if raised is not None:
            raise raised("unreachable")
        return testing.fake_completion("[[6]]")
    return reply


def exactly(text):
    return f"^{re.escape(text)}\\Z"


def stop(replies, message, posts, *, id, names="a", once=False, returned=0, **kw):
    """A row of test_stops: `names` asked stop the run with `message` after `posts` requests and `returned` replies."""
    return pytest.param(replies, kw, names, once, message, posts, returned, id=id)


@pytest.mark.parametrize("replies, kw, names, once, message, posts, returned", [
    stop(lambda kwargs: None, "^3 requests failed", 3, names="abcdef", once=True, max_consecutive_failures=3,
         workers=1, id="failures in a row"),
    # a parameter the endpoint refuses gives a 400 for every request: no attempt is used
    stop(lambda kwargs: raising({user_text(kwargs): BadRequestError})(kwargs),
         r"^the endpoint refused 3 requests and answered none \(BadRequestError, HTTP 400\): check the request "
         r"settings \(--set request\.\*\), --base-url, --model and \$TEXTPREFBENCH_API_KEY; rerun to resume$", 3,
         names="abcdef", once=True, max_consecutive_failures=3, workers=1, id="every request refused"),
    # the error's message holds the key: the stop names its class and status, the rate options for a rate limit,
    # and the key variable (and --base-url) of the endpoint; a transport failure is sent once more
    stop(raising({"a": AuthenticationError}), exactly(
        "1 request failed (AuthenticationError, HTTP 401): check --base-url, --model and $TEXTPREFBENCH_API_KEY; "
        "rerun to resume"), 2, id="401"),
    stop(raising({"a": RateLimitError}), exactly(
        "1 request failed (RateLimitError, HTTP 429): lower --max-rpm, --max-tpm or --workers to the endpoint's rate "
        "limit, or check --base-url, --model and $TEXTPREFBENCH_API_KEY; rerun to resume"), 2, id="429"),
    stop(lambda kwargs: None, exactly("1 request failed (no response): check --model and $OPENAI_API_KEY; rerun to "
                                      "resume"), 2, base_url=None, id="provider"),
    stop(lambda kwargs: None, exactly("1 request failed (no response): check --base-url, --model and $MY_KEY; rerun "
                                      "to resume"), 2, api_key_env="MY_KEY", id="key variable"),
    # sent once more, then the run stops instead of hanging
    stop(lambda kwargs: SimpleNamespace(choices=[Unreadable()], model="m", usage=None,
                                        model_dump=lambda: {"created": 1}),
         re.escape("1 request failed (a response that cannot be read: RuntimeError)"), 2, workers=1,
         id="unreadable response"),
    stop(ok(), exactly("--max-requests reached (2 requests sent); rerun to resume"), 2, names="abc", returned=2,
         max_requests=2, workers=1, id="max requests"),
    # requests that fail until --max-requests: the stop names the last failure, never its message
    stop(raising({"a": AuthenticationError}), exactly(
        "--max-requests reached (1 request sent, the last one failed (AuthenticationError, HTTP 401): check "
        "--base-url, --model and $TEXTPREFBENCH_API_KEY); rerun to resume"), 1, max_requests=1, workers=1,
         id="max requests after a 401"),
    # LiteLLM may have sent it some other way: no reply
    *(stop(sent_elsewhere(raised), re.escape(f"a call {what} without sending its request through the backend's HTTP "
                                             "client"), None, workers=1, id=what)
      for raised, what in [(None, "returned"), (RuntimeError, "failed (RuntimeError)")]),
])
def test_stops(backends, monkeypatch, replies, kw, names, once, message, posts, returned):
    for name in PROXY_ENV:  # a proxy would add its advice to the messages (test_a_proxied_local_server_...)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    monkeypatch.setenv("MY_KEY", KEY)
    backend, record, _ = backends.start(replies, **kw)
    backend.submit([request(name) for name in names])
    found = []
    with pytest.raises(RunStopped) as stopped:
        found += backend.poll()
        while not once and backend.pending():
            found += backend.poll()
    assert re.search(message, str(stopped.value)) and KEY not in str(stopped.value)
    assert posts is None or len(record.clients[0].requests) == posts
    assert len(found) == returned


class PermissionDeniedError(Exception):
    status_code = 403  # as a proxy answers a request it does not forward


@pytest.mark.parametrize("no_proxy, advised", [("", True), ("localhost,127.0.0.1", False)])
def test_a_proxied_local_server_is_named_in_the_advice(backends, monkeypatch, no_proxy, advised):
    """Behind http_proxy, requests to a local server reach the proxy (HTTP 403) unless no_proxy lists it."""
    for name in PROXY_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", "http://proxy.example:3128")
    monkeypatch.setenv("no_proxy", no_proxy)
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    backend, _, _ = backends.start(raising({"a": PermissionDeniedError}))
    backend.submit([request("a")])
    with pytest.raises(RunStopped) as stopped:
        while backend.pending():
            backend.poll()
    assert "(PermissionDeniedError, HTTP 403): check --base-url, --model and $TEXTPREFBENCH_API_KEY" in str(
        stopped.value)
    assert ("or set no_proxy=localhost,127.0.0.1" in str(stopped.value)) == advised


def test_replies_in_flight_are_delivered_before_the_stop(backends):
    release = threading.Event()

    def reply(kwargs):
        if user_text(kwargs) == "slow":
            release.wait(10)
            return testing.fake_completion("[[9]]")
        release.set()
        return None

    backend, _, _ = backends.start(reply)
    backend.submit([request("slow"), request("bad")])
    found = backend.poll()
    assert [reply.key for reply in found] == [("slow", "item")]
    with pytest.raises(RunStopped, match="1 request failed"):
        backend.poll()


def test_key_never_in_payload_history_logs_runjson(monkeypatch, bench, tmp_path, caplog):
    """The key reaches the call only; not request dicts, the client history, log lines or the run files."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    seen, histories = [], []

    def reply(kwargs):
        """The first call fails, the others succeed; each is logged with its arguments, as older LiteLLM does."""
        seen.append(kwargs.get("api_key"))
        logging.getLogger("LiteLLM").debug("litellm.completion(%s)", kwargs)
        return testing.fake_completion("[[5]]") if len(seen) > 1 else None

    record = install_api(monkeypatch, reply)
    task = score_task(bench, 2)

    class Watching(ChatAPIBackend):
        def _send(self, request):
            response = super()._send(request)
            histories.append(list(self._client.history))
            return response

    caplog.set_level(logging.DEBUG)
    score_run(bench, tmp_path, task, 2, factory=lambda: Watching(MODEL, options(), base_url=URL))
    assert set(seen) == {KEY}
    assert KEY not in repr(record.clients[0].requests) and histories and not any(histories)
    assert redaction.WITHHELD in caplog.messages and KEY not in caplog.text  # LiteLLM's records of the calls
    assert "litellm.completion(" not in caplog.text and "API Request" not in caplog.text  # the client logs nothing
    assert logging.getLogRecordFactory() == redaction._REDACT._make  # kept
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8"), path
    assert results.leaderboard_entry(bench, tmp_path, "test")["settings"]["model"] == MODEL


@pytest.mark.parametrize("model", ["openai/o1-pro", "openai/responses/gpt-4o", "azure/responses/gpt-4o"])
def test_a_responses_model_is_refused_at_start(monkeypatch, loopback_only, real_litellm, model):
    """LiteLLM would send a model of its Responses API through a client of its own."""
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    backend = ChatAPIBackend(model, options(), base_url="http://127.0.0.1:9/v1", workers=2, timeout_s=5)
    threads = threading.active_count()
    with pytest.raises(InputError, match=f"^LiteLLM sends --model {model} through the Responses API"):
        backend.start()
    assert backend._client is None and threading.active_count() == threads


@pytest.mark.parametrize("model", ["openai/gpt-4o-mini", "openai/Qwen/Qwen3-0.6B"])  # priced, unpriced
def test_real_client_tracker_keeps_and_logs_nothing(backends, caplog, model, loopback_only, real_litellm):
    """The usage tracker keeps no response and logs no reply; a model without a price logs no error either."""
    caplog.set_level(logging.INFO)
    text = "PROFILE-TEXT-MARKER [[7]]"
    with chat_server(lambda user: (200, completion(text), 0)) as (root, _):
        backend = backends.real(model, base_url=root, workers=2)
        client = backend._client
        backend.submit([request(f"u{n}") for n in range(5)])
        assert [reply.text for reply in drain(backend)] == [text] * 5
        time.sleep(0.5)  # LiteLLM's success callbacks may run after the reply
        backend.close()
    assert client.tracker.num_api_calls == 0 and not client.history
    assert "PROFILE-TEXT-MARKER" not in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


def test_refused_prompt_settles_without_stopping(monkeypatch, bench, tmp_path):
    """A prompt always refused (over the context) uses its attempts and counts as unscored; the run ends."""
    task = score_task(bench, 2)
    long = task.chat(task.keys()[0])[1]["content"]
    install_api(monkeypatch, raising({long: ContextWindowExceededError}, "[[4]]"))

    def run():
        return score_run(bench, tmp_path, task, 2, attempts=2)

    folder = run()
    rows = list(fileio.iter_jsonl(folder.folder / store.ANSWERS))
    refused = [row for row in rows if (row["user_id"], row["item_id"]) == task.keys()[0]]
    assert [(row["attempt"], row["finish_reason"], row["score"], row["answer"]) for row in refused] == [
        (1, "error", None, None), (2, "error", None, None)]
    assert len(rows) == len(task.keys()) + 1
    run()
    assert len(list(fileio.iter_jsonl(folder.folder / store.ANSWERS))) == len(rows)
    assert results.evaluate(bench, tmp_path, "test", [DS])[DS]["unscored_pairs"] == 1


def test_refusal_that_may_come_from_the_settings_waits_for_a_reply(backends):
    """A 400 before any reply is held back; a reply with the same settings releases it as a refusal."""
    backend, _, _ = backends.start(raising({"bad": BadRequestError}), workers=1)
    backend.submit([request("bad"), request("good")])
    found = backend.poll()  # one poll: the refusal comes back with the reply that released it
    assert [(reply.key[0], reply.finish_reason, reply.text) for reply in found] == [
        ("bad", "error", None), ("good", "stop", "[[7]]")]
    assert not backend.pending()


def test_refusals_alone_settle_once_nothing_else_is_left(backends):
    found, _ = backends.ask(raising({"a": BadRequestError, "b": BadRequestError}), [request("a"), request("b")],
                            workers=1)
    assert sorted((reply.key[0], reply.finish_reason) for reply in found) == [("a", "error"), ("b", "error")]


def test_refusals_of_retries_wait_for_a_retry_reply(backends):
    """With retry_request, a reply to a first attempt does not release a 400 of a later attempt."""
    found = options("retry_request.max_completion_tokens=4096")
    reply = raising({"r1": BadRequestError, "r2": BadRequestError})
    backend, _, _ = backends.start(reply, settings=found, workers=1, max_consecutive_failures=2)
    backend.submit([request("ok"), request("r1", attempt=2), request("r2", attempt=2)])
    assert backend.poll()[0].key == ("ok", "item")
    with pytest.raises(RunStopped, match=re.escape("refused 2 retry_request attempts and answered none (BadRequestError"
                                                   ", HTTP 400): check the request settings (--set retry_request.*)")):
        backend.poll()


def test_endpoint_refusing_everything_after_a_reply_stops(monkeypatch, bench, tmp_path):
    """A reply, then a 400 for every request (a proxy's budget, a restarted server): no refused pair is written."""
    calls = []

    def reply(kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise BadRequestError("refused")
        return testing.fake_completion("[[7]]")

    install_api(monkeypatch, reply)
    task = score_task(bench, 2)
    assert len(task.keys()) > 4
    with pytest.raises(RunStopped, match=r"^the endpoint refused 3 requests and answered none"):
        score_run(bench, tmp_path, task, 2, workers=1, max_consecutive_failures=3)
    rows = list(fileio.iter_jsonl(next(tmp_path.rglob(store.ANSWERS))))
    assert [row["finish_reason"] for row in rows] == ["stop"]


def refusing_retries(text: str):
    """Replies that refuse the retry_request attempts (max_completion_tokens 999999) and answer `text` otherwise."""

    def reply(kwargs):
        if kwargs.get("max_completion_tokens") == 999999:
            raise BadRequestError("refused")
        return testing.fake_completion(text)

    return reply


def test_refused_retries_stop_while_first_attempts_are_answered(backends):
    """Every retry_request attempt refused: the run stops naming the retry settings, returning no refused retry."""
    found = options("retry_request.max_completion_tokens=999999")
    backend, _, _ = backends.start(refusing_retries("[[7]]"), settings=found, workers=1, max_consecutive_failures=3)
    backend.submit([request(f"{kind}{n}", attempt=1 if kind == "a" else 2) for n in range(6) for kind in "ar"])
    replies = []
    with pytest.raises(RunStopped, match=re.escape("refused 3 retry_request attempts and answered none")):
        while backend.pending():
            replies += backend.poll()
    assert replies and all(reply.attempt == 1 and reply.finish_reason == "stop" for reply in replies)


def test_held_refusals_never_fill_the_queue(monkeypatch, bench, tmp_path):
    """With one worker, held refusals leave room in the queue: the stop comes before a refused retry is written."""
    found = options("retry_request.max_completion_tokens=999999")
    install_api(monkeypatch, refusing_retries("no score"))  # every first attempt needs a retry
    task = score_task(bench, 2)
    failures = 6  # held refusals would fill a queue of 4 x workers
    assert len(task.keys()) >= failures
    with pytest.raises(RunStopped, match="retry_request attempts and answered none"):
        score_run(bench, tmp_path, task, 2, found=found, workers=1, max_consecutive_failures=failures)
    rows = list(fileio.iter_jsonl(next(tmp_path.rglob(store.ANSWERS))))
    assert rows and all(row["attempt"] == 1 for row in rows)


def test_a_reply_releases_the_refusals_of_its_kind_only(backends):
    found = options("retry_request.max_completion_tokens=4096")
    backend, _, _ = backends.start(raising({"r": BadRequestError, "a": BadRequestError}), settings=found, workers=1)
    backend.submit([request("r", attempt=2), request("a"), request("ok")])
    assert [(reply.key[0], reply.finish_reason) for reply in backend.poll()] == [("a", "error"), ("ok", "stop")]
    assert [(reply.key[0], reply.finish_reason) for reply in backend.poll()] == [("r", "error")]  # nothing left
    assert not backend.pending()


def test_an_error_after_the_call_stops_instead_of_hanging(backends, monkeypatch):
    backend, _, _ = backends.start(ok(), workers=1)

    def broken(*args):
        raise RuntimeError("bug")

    monkeypatch.setattr(backend, "_settle", broken)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("the api backend failed on a call (RuntimeError)")):
        drain(backend)
    assert all(thread.is_alive() for thread in threading.enumerate() if thread.name.startswith("textprefbench-api"))


def test_client_refusal_without_a_call(backends):
    """The client returns None without calling (a request above --max-tpm, or a rate-limit wait above --timeout)."""
    backend, record, _ = backends.start(ok())
    record.clients[0].make_requests = lambda requests, **kw: [None]
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=r"\(not sent: a request above --max-tpm, or a rate-limit wait above "
                                         r"--timeout\)"):
        drain(backend)


def test_resend_waits_for_the_retry_delay(backends, monkeypatch):
    times = []

    def reply(kwargs):
        times.append(time.monotonic())
        return None if len(times) == 1 else testing.fake_completion("[[7]]")

    backend, _, _ = backends.start(reply, workers=1)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.3)
    backend.submit([request("a")])
    assert [reply.text for reply in drain(backend)] == ["[[7]]"]
    assert len(times) == 2 and times[1] - times[0] >= 0.3


def test_a_reply_resets_the_failures_in_a_row(backends):
    """Failures and replies alternate: with max_consecutive_failures=2 the run never stops."""
    seen: set[str] = set()

    def reply(kwargs):
        name = user_text(kwargs)
        if name in "ace" and name not in seen:
            seen.add(name)
            return None
        return testing.fake_completion("[[7]]")

    found, _ = backends.ask(reply, [request(name) for name in "abcdef"], workers=1, max_consecutive_failures=2)
    assert sorted(reply.key[0] for reply in found) == list("abcdef")


def test_redaction_covers_child_loggers_tracebacks_and_stacks(caplog):
    secret = "sk-SECRET-redaction-test"
    redaction.redact(secret)
    caplog.set_level(logging.DEBUG)
    logging.getLogger("httpcore.http11").debug("child logger %s", secret)
    logging.getLogger("openai.lib.parsing").warning(f"child logger {secret}")
    try:
        raise RuntimeError(f"upstream said: bad key {secret}")
    except RuntimeError:
        logging.getLogger("LiteLLM").exception("call failed")
    record = logging.getLogger("LiteLLM").makeRecord("LiteLLM", logging.ERROR, __file__, 1, "x", None, None,
                                                     sinfo=f"Stack (most recent call last):\n  {secret}")
    logging.getLogger("LiteLLM").handle(record)
    logging.getLogger("elsewhere").warning("untouched %s", "sk-other")
    assert secret not in caplog.text and caplog.text.count("***") == 4
    assert "RuntimeError: upstream said: bad key ***" in caplog.text and "untouched sk-other" in caplog.text


def test_redaction_covers_records_that_cannot_be_formatted(capsys):
    """More arguments than placeholders: redacted as one line, not passed raw to logging's handleError."""
    secret = "sk-SECRET-malformed-test"
    redaction.redact(secret)
    logger = logging.getLogger("LiteLLM.malformed")
    handler = logging.StreamHandler(sys.stderr)
    logger.addHandler(handler)
    try:
        logger.warning("Logging Details: ", {"api_key": secret}, "extra")
        logger.warning("call %s %s", {"api_key": secret})
    finally:
        logger.removeHandler(handler)
    err = capsys.readouterr().err
    assert secret not in err and err.count("***") == 2 and "Logging error" not in err


def test_redaction_hides_a_key_that_holds_another_secret(caplog):
    """Secrets are replaced longest first: a shorter one inside the key never leaves the rest of the key."""
    key = "redaction-prefix-test-0123456789abcdef"
    redaction.redact(*(key[:n] for n in range(16, len(key))), key)
    caplog.set_level(logging.DEBUG)
    logging.getLogger("LiteLLM").debug("calling with api_key=%s", key)
    assert caplog.records[-1].getMessage() == "calling with api_key=***"


def test_close_during_a_slow_failing_call_keeps_the_key_out_of_logs(backends, monkeypatch, caplog, capsys):
    """A call out at close that later logs the key logs nothing; the main thread's records stay redacted."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    finished = threading.Event()

    def reply(kwargs):
        time.sleep(0.5)
        logging.getLogger("LiteLLM").error("refused: Authorization: Bearer %s", kwargs["api_key"])
        finished.set()
        raise AuthenticationError(f"bad key {kwargs['api_key']}")

    caplog.set_level(logging.INFO)
    backend, _, _ = backends.start(reply, workers=1)
    backend.submit([request("a")])
    time.sleep(0.1)
    backend.close()
    assert "1 request in flight or answered was dropped unsaved (the endpoint may charge for it)" in \
        capsys.readouterr().err
    assert finished.wait(5)
    time.sleep(0.1)
    logging.getLogger("LiteLLM").error("main: Bearer %s", KEY)
    assert "refused: Authorization" not in caplog.text and "main: Bearer ***" in caplog.text
    assert KEY not in caplog.text


def test_a_new_thread_is_not_taken_for_a_call_thread_that_never_came_back():
    """A call thread that never comes back stays counted; a new thread, which may get its id, logs as usual."""
    class Stuck:
        _closed, _in_flight, _threads = True, 1, collections.Counter()

    gone = threading.Thread(target=lambda: None)
    gone.start()
    gone.join()
    stuck = Stuck()
    stuck._threads[gone] += 1
    api._LIVE.add(stuck)
    try:
        seen = []

        def check():
            record = logging.LogRecord("llm_api_client.api_client", logging.ERROR, __file__, 1, "x", None, None)
            seen.append((api._private(threading.current_thread()), api._silenced(record)))

        for _ in range(5):
            thread = threading.Thread(target=check)
            thread.start()
            thread.join()
        assert seen == [(False, True)] * 5 and api._private(gone)
    finally:
        api._LIVE.discard(stuck)


def test_calls_failing_after_close_log_nothing(backends, caplog, capsys):
    """Calls out after a stop fail at shutdown: their threads' records are withheld before the close and dropped
    after it, until they are back; the main thread's and other threads' records are kept."""
    release, finished = threading.Event(), threading.Event()
    client_log = logging.getLogger("llm_api_client.api_client")

    def reply(kwargs):
        if user_text(kwargs) == "early":
            client_log.error("a record before the close")
            return testing.fake_completion("[[5]]")
        release.wait(5)
        client_log.error("API Request Failed - Error: cannot schedule new futures after shutdown")
        finished.set()
        raise RuntimeError("cannot schedule new futures after shutdown")

    caplog.set_level(logging.INFO)
    logging.getLogger().info("an unrelated record")  # as a client's finalizer may log at any time
    backend, _, _ = backends.start(reply, workers=2)
    backend.submit([request("early")])
    assert [reply.key for reply in drain(backend)] == [("early", "item")]
    backend.submit([request("late"), request("later")])
    time.sleep(0.1)
    backend.close()
    assert backend._closed and backend._in_flight
    client_log.error("from the main thread")
    bystander = threading.Thread(target=client_log.error, args=("from another thread",))  # e.g. another backend's
    bystander.start()
    bystander.join()
    no_thread = logging.LogRecord("llm_api_client.api_client", logging.ERROR, __file__, 1, "x", None, None)
    no_thread.thread = None  # logging.logThreads = False
    assert api._silenced(no_thread)
    release.set()
    assert finished.wait(5)
    deadline = time.monotonic() + 5
    while backend._in_flight and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not backend._in_flight
    client_records = [record.getMessage() for record in caplog.records if record.name == client_log.name]
    assert "a record before the close" not in caplog.text and client_records[0] == redaction.WITHHELD
    assert "from the main thread" in caplog.text
    assert "from another thread" in caplog.text
    assert "cannot schedule new futures" not in caplog.text
    assert "2 requests in flight or answered were dropped unsaved (the endpoint may charge for them)" in \
        capsys.readouterr().err
    other = threading.Thread(target=client_log.error, args=("a later record",))
    other.start()
    other.join()
    assert "a later record" in caplog.text  # once the calls are back, nothing is dropped


def test_real_client_is_quiet_after_close(tmp_path):
    """A process that exits with calls out prints the dropped-requests warning, not their failures."""
    pytest.importorskip("llm_api_client")
    done = run_script(tmp_path, '''
        import sys, time
        from loopback_server import serve
        from textprefbench.llm import settings
        from textprefbench.llm.api import ChatAPIBackend
        from textprefbench.llm.backends import Request

        url, _ = serve(lambda body: time.sleep(3))  # answers nothing
        backend = ChatAPIBackend("openai/m", settings.load("openai/m", "api"), workers=4, timeout_s=30, base_url=url)
        backend.start()
        backend.submit([Request((str(n), "i"), [{"role": "user", "content": str(n)}], 1) for n in range(8)])
        time.sleep(1)
        backend.close()
        sys.exit(3)
    ''', drop=("http_proxy", "https_proxy", "all_proxy", "no_proxy"), NO_PROXY="127.0.0.1,localhost",
                      no_proxy="127.0.0.1,localhost")
    assert done.returncode == 3, done.stderr
    assert "4 requests in flight or answered were dropped unsaved" in done.stderr
    assert "API Request Failed" not in done.stderr and "generated an exception" not in done.stderr, done.stderr
    assert "Give Feedback" not in done.stdout and "LiteLLM.Info" not in done.stdout, done.stdout  # LiteLLM's print()


def test_a_call_outcome_never_shows_the_reply():
    """The client formats each call's response into a debug line: what the backend passes back as one shows nothing."""
    outcome = api._Outcome(testing.fake_completion("PRIVATE"), None, api._UNREAD, True, 0)
    assert "PRIVATE" not in f"{outcome} {outcome!r} " + "%s" % (outcome,)


def test_odd_fields_are_named_by_path_and_type():
    """By JSON type, never by value, also where lax validation would convert; a dict key from the body is ?."""
    pytest.importorskip("openai")
    from openai.types.chat import ChatCompletion

    def body(fields=(), **message):
        return json.dumps({"choices": [{"index": 0, "finish_reason": "eos",
                                        "message": {"role": "assistant", **message}}], **dict(fields)}).encode()

    assert api.odd_fields(body(content="[[6]]", reasoning_content=[{"text": "b"}])) is None
    assert api.odd_fields(b"not JSON") is None
    assert api.odd_fields(body(content=[{"type": "text", "text": "Q7R2"}])) == ["choices[0].message.content (array)"]
    assert api.odd_fields(body({"created": "1700000000"}, content="a")) == ["created (string)"]
    assert api.odd_fields(body({"created": 1700000000.0}, content="a")) == ["created (number)"]
    names = api._field_names(ChatCompletion)
    assert api._path(("choices", 0, "message", "qzsecretword", 1), names) == "choices[0].message.?[1]"
    assert api._path(("qzsecretword", "content"), names) == "?.content"
    if "metadata" in ChatCompletion.model_fields:  # Dict[str, str] in newer versions of the OpenAI client
        assert api.odd_fields(body({"metadata": {"qzsecretword": {}}}, content="a")) == ["metadata.? (object)"]


# The assistant message of a reply (MARK: where the reply's text is), and the field the backend refuses or how the
# run stops (None: it takes the reply). An OpenAI-compatible server may send fields of other types than the OpenAI
# client declares, which it keeps, and LiteLLM serializes the response within the call.
SHAPES = {
    "text": ({"content": "MARK [[6]]"}, None),
    "parts": ({"content": [{"type": "text", "text": "MARK [[6]]"}]}, "choices[0].message.content (array)"),
    "segments": ({"content": ["MARK [[6]]"]}, "choices[0].message.content (array)"),
    "object": ({"content": {"text": "MARK [[6]]"}}, "choices[0].message.content (object)"),
    # LiteLLM's conversion fails on reasoning given as parts (an error it reports as HTTP 500): sent once more
    "reasoning": ({"content": "[[6]]", "reasoning_content": [{"type": "text", "text": "MARK"}]},
                  "1 request failed (InternalServerError, HTTP 500)"),
    "refusal": ({"content": "[[6]]", "refusal": {"text": "MARK"}}, "choices[0].message.refusal (object)"),
    "tool": ({"content": None, "tool_calls": [{"id": "t", "type": "function", "function": {
        "name": "f", "arguments": {"text": "MARK"}}}]}, "choices[0].message.tool_calls[0].function.arguments (object)"),
}


@pytest.mark.parametrize("filters, shape", [("default", "text"), ("restored", "text"), ("reset", "text"),
                                            *(("default", shape) for shape in SHAPES if shape != "text")])
def test_real_client_prints_no_reply_in_a_warning(tmp_path, real_litellm, loopback_only, filters, shape):
    """Some pydantic versions quote the start of the reply in serializer warnings: none shows, whatever the filters
    when LiteLLM's logging thread runs after the call (kept busy until then): the default ones, those a
    `catch_warnings` block restores, or none (`resetwarnings`). A field of another type (SHAPES) stops the run."""
    message, refused = SHAPES[shape]
    marker = "Q7R2 " + "x" * 400
    reply = json.loads(json.dumps(message).replace("MARK", marker))
    done = run_script(tmp_path, f"FILTERS, MESSAGE = {filters!r}, {reply!r}\n" + textwrap.dedent('''
        import contextlib, sys, threading, warnings
        from loopback_server import serve
        from textprefbench.errors import RunStopped
        from textprefbench.llm import api, settings
        from textprefbench.llm.api import ChatAPIBackend
        from textprefbench.llm.backends import Request

        url, _ = serve(lambda body: (200, {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", **MESSAGE}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}))
        api.RETRY_DELAY_S = 0.0
        backend = ChatAPIBackend("openai/m", settings.load("openai/m", "api"), workers=1, timeout_s=30, base_url=url)
        gate = threading.Event()
        with warnings.catch_warnings() if FILTERS == "restored" else contextlib.nullcontext():
            backend.start()
            executor = sys.modules["litellm.utils"].executor
            for _ in range(executor._max_workers):
                executor.submit(gate.wait)  # LiteLLM's logging of the call waits behind these
            backend.submit([Request(("u", "i"), [{"role": "user", "content": "hi"}], 1)])
            try:
                replies = backend.poll()
                print(len(replies), replies[0].text.startswith("Q7R2"))
            except RunStopped as stop:
                print("stopped:", stop)
            backend.close()
        if FILTERS == "reset":
            warnings.resetwarnings()
        gate.set()
        executor.shutdown(wait=True)  # LiteLLM's logging of the call is done
    '''), drop=("PYTHONWARNINGS",))
    assert done.returncode == 0, done.stderr[-2000:].replace("Q7R2", "<reply>")
    assert done.stdout.startswith("stopped:" if refused else "1 True"), done.stdout.replace("Q7R2", "<reply>")
    assert refused is None or refused in done.stdout
    for output in (done.stdout, done.stderr):
        assert "Q7R2" not in output and "Pydantic serializer warnings" not in output


def test_run_stopped_with_calls_out_exits_at_once(tmp_path, real_litellm, loopback_only):
    """SIGTERM with calls out: exit 3 at once, not after the calls return, and no shard lock left."""
    received, release = threading.Semaphore(0), threading.Event()

    def slow(body):  # answers nothing
        received.release()
        release.wait(120)

    url, server = serve(slow, daemon_threads=True)
    root = fakes.make_dataset_dir(tmp_path / "bench", baselines=False, linking=False)
    command = [sys.executable, "-m", "textprefbench", "run", "--data", str(root), "--backend", "api", "--model",
               "openai/test", "--base-url", url, "--out", str(tmp_path / "out"), "--dataset", DS, "--max-users",
               "2", "--workers", "2", "--timeout", "120", "--yes"]
    process = subprocess.Popen(command, env=script_env(drop=("HF_HUB_OFFLINE",)),  # api runs refuse offline
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert received.acquire(timeout=60) and received.acquire(timeout=10), "the calls never reached the server"
        stopped = time.monotonic()
        process.terminate()
        _, err = process.communicate(timeout=30)
        assert time.monotonic() - stopped < 15
    finally:
        process.kill()
        release.set()
        server.shutdown()
        server.server_close()
    assert process.returncode == 3, err
    assert "stopped by SIGTERM" in err and "dropped unsaved" in err
    assert not list((tmp_path / "out").rglob(".lock"))


def test_reasoning_split_at_the_first_marker_is_joined_back(backends):
    """LiteLLM splits `<think>` content at the first marker; with answer_after the last one counts."""
    split = ("Close the thought with ", " and write [[2]]? No, think more. Done.</think>[[8]]")
    found = options('answer_after="</think>"')
    backend, _, _ = backends.start(ok(split[1], reasoning=split[0]), settings=found)
    backend.submit([request("a")])
    (reply,) = drain(backend)
    assert (reply.text, reply.reasoning) == ("</think>".join(split), None)
    row, reasoning = tasks.read_score(reply, found, backend)
    assert (row["score"], row["answer"]) == (0.8, "[[8]]")
    assert reasoning == "Close the thought with </think> and write [[2]]? No, think more. Done."
    response = testing.fake_completion(None, reasoning="cut while thinking", finish_reason="length")
    reply = api.to_reply(request("b"), response, "</think>")
    assert (reply.text, reply.reasoning) == ("cut while thinking", None)


def test_no_cost_map_from_the_network(backends, monkeypatch):
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    backend, _, _ = backends.start(ok())
    assert api.os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    backend.close()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "False")
    backends.start(ok())
    assert api.os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "False"


def test_keys_are_redacted_on_the_provider_path(monkeypatch, caplog):
    """The provider's key variable, and other secret variables LiteLLM may read."""
    provider, other = "sk-provider-secret-123", "sk-other-secret-456"
    install_api(monkeypatch, ok())
    monkeypatch.setenv("OPENAI_API_KEY", provider)
    monkeypatch.setenv("AZURE_API_KEY", other)
    monkeypatch.setenv("SHORT_TOKEN", "1")  # too short to redact: logs keep such values
    backend = ChatAPIBackend(MODEL, options())
    backend.start()
    backend.close()
    caplog.set_level(logging.DEBUG, logger="httpx")  # LiteLLM may have raised the level of this logger
    logging.getLogger("httpx").debug("key=%s other=%s flag=%s", provider, other, "1")
    assert provider not in caplog.text and other not in caplog.text and "flag=1" in caplog.text


@contextlib.contextmanager
def chat_server(respond):
    """A local server: `respond(user message)` gives (status, body, seconds to wait); yields (API root, POSTs)."""
    posts = []

    def answer(body):
        posts.append(text := json.loads(body)["messages"][-1]["content"])
        code, reply, wait = respond(text)
        time.sleep(wait)
        return code, reply

    url, server = serve(answer)
    try:
        yield url, posts
    finally:
        server.shutdown()
        server.server_close()


def completion(content="[[6]]", finish="stop"):
    """A Chat Completions body; finish "absent" leaves finish_reason out."""
    choice = {"index": 0, "message": {"role": "assistant", "content": content}}
    if finish != "absent":
        choice["finish_reason"] = finish
    return {"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [choice],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}


def failure(text):
    return {"error": {"message": f"the endpoint is busy with {text}", "type": "server_error"}}


@pytest.mark.parametrize("status, wait", [(503, 0), (429, 0), (500, 0), (200, 3)])  # the last: a timeout
def test_real_client_sends_one_request_per_call(backends, monkeypatch, capsys, loopback_only, real_litellm, status,
                                                wait):
    """Counted at the server: neither LiteLLM nor the OpenAI client resends, so the backend's one resend is within
    --max-requests, and announced only if --max-requests leaves one."""
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    respond = lambda text: (status, completion() if status == 200 else failure(text), wait)  # noqa: E731
    with chat_server(respond) as (url, posts):
        for limit, sent, stop in [(1, 1, "--max-requests reached (1 request sent, the last one failed ("),
                                  (None, 2, "1 request failed")]:
            posts.clear()
            backend = backends.real(base_url=url, timeout_s=1, max_requests=limit)
            backend.submit([request("a")])
            with pytest.raises(RunStopped, match=re.escape(stop)):
                drain(backend)
            backend.close()
            assert posts == ["a"] * sent and backend._sent == sent
            assert ("sending it again" in capsys.readouterr().err) == (limit is None)  # no resend left at limit 1


def test_real_client_resend_counts_against_max_requests(backends, monkeypatch, loopback_only, real_litellm):
    """With 2 requests allowed, a failed request and another one use them up, and the resend is not sent."""
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    with chat_server(lambda text: (503, failure(text), 0) if text == "a" else (200, completion(), 0)) as (url, posts):
        backend = backends.real(base_url=url, max_requests=2)
        backend.submit([request("a"), request("b")])
        found = []
        with pytest.raises(RunStopped, match=re.escape("--max-requests reached (2 requests sent)")):
            while True:
                found += backend.poll()
        backend.close()
    assert posts == ["a", "b"] and [reply.key[0] for reply in found] == ["b"]


@pytest.fixture
def sends(backends, monkeypatch, real_litellm):
    """httpx's (and httpx2's) send, patched: `respond(request)` answers; `made` keeps (sent by a backend of the test,
    host, path), `credentials` the headers that may hold one."""
    import httpx

    record = SimpleNamespace(made=[], respond=None, credentials=[])

    def send(client, request, *args, **kwargs):
        owned = any(backend._send_hook in client.event_hooks["request"] for backend in backends.made)
        record.made.append((owned, request.url.host, request.url.path))
        record.credentials.append({name.lower(): value for name, value in request.headers.items()
                                   if re.search("auth|key|token", name, re.IGNORECASE)})
        if record.respond is not None:
            return record.respond(request)
        return _response(request, 200, completion("[[6]]"))

    monkeypatch.setattr(httpx.Client, "_send_single_request", send)
    with contextlib.suppress(ImportError):  # the HTTP library of newer OpenAI clients
        import httpx2

        monkeypatch.setattr(httpx2.Client, "_send_single_request", send)
    for name in ("OPENAI_API_KEY", "AZURE_API_KEY"):
        monkeypatch.setenv(name, KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    return record


def _response(request, status, body=None, headers=None):
    """An httpx (or httpx2) response to `request`."""
    return sys.modules[type(request).__module__.partition(".")[0]].Response(
        status, request=request, json=body, headers=headers)


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
def test_every_provider_sends_through_the_backend_client(backends, sends, model):
    """LiteLLM sends each provider's calls through the client the backend gives it, to the endpoint shown."""
    backend = backends.real(model, max_requests=1)
    backend.submit([request("a")])
    reply, = drain(backend)
    assert sends.made == [(True, urlsplit(backend.endpoint).hostname, sends.made[0][2])]
    assert reply.finish_reason == "stop" and tasks.read_score(reply, backend.settings, backend)[0]["score"] == 0.6


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
@pytest.mark.parametrize("base_url", [None, "https://api.example.org/v1"])
def test_the_chosen_key_is_the_only_credential_sent(backends, sends, monkeypatch, model, base_url):
    """Whatever the OpenAI client finds in the environment: OpenAI 2.x sends $AZURE_OPENAI_AD_TOKEN, if set, in
    place of an Azure key."""
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "ambient-token")
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    backend = backends.real(model, base_url=base_url, max_requests=1)
    backend.submit([request("a")])
    drain(backend)
    assert sends.credentials == [{"api-key": KEY} if model.startswith("azure") else {"authorization": f"Bearer {KEY}"}]


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
@pytest.mark.parametrize("base_url, root", [
    ("https://API.example.org:443/v1//", "https://api.example.org/v1"),
    ("https://api.example.org:0/v1", "https://api.example.org:0/v1")])
def test_the_recorded_api_root_is_the_one_requests_go_to(backends, sends, model, base_url, root):
    """Spellings the client sends to other paths (a doubled final /) or ports (port 0) are other roots."""
    backend = backends.keep(ChatAPIBackend(model, settings.load(model, "api"), base_url=base_url, workers=1,
                                           timeout_s=5, max_requests=1))
    session = backend.start()
    backend.submit([request("a")])
    drain(backend)
    assert session["api_base"] == root
    assert [path.startswith(urlsplit(root).path + "/") and "//" not in path for _, _, path in sends.made] == [True]


def test_a_resend_within_a_call_is_not_sent(backends, sends):
    """LiteLLM's OpenAI provider resends a chat within one call after a 400 saying the roles must alternate."""
    sends.respond = lambda request: _response(request, 400, {"error": {
        "message": "Conversation roles must alternate user/assistant", "type": "invalid_request_error"}})
    backend = backends.real("openai/gpt-4o")
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("the endpoint answered HTTP 400, and LiteLLM would send the call "
                                                   "again, changed")):
        drain(backend)
    assert [owned for owned, *_ in sends.made] == [True]


def test_a_call_through_another_http_client_is_not_sent(backends, sends, monkeypatch):
    """LiteLLM's Responses API has an HTTP client of its own (here: a responses/ model past the start check). Which
    check stops the run depends on the LiteLLM version: no match."""
    import httpx

    monkeypatch.setattr(ChatAPIBackend, "_check_model", lambda backend: None)
    backend = backends.real("openai/responses/gpt-4o")
    backend.submit([request("a")])
    with pytest.raises(RunStopped):
        drain(backend)
    assert sends.made == []
    with httpx.Client() as client:
        assert client.post("https://api.example.org/v1").status_code == 200
    assert sends.made == [(False, "api.example.org", "/v1")]


def test_another_http_client_does_not_send_within_a_call(backends, monkeypatch):
    """Another HTTP client's request on the thread of a call is not sent: the run stops, naming it."""
    httpx = pytest.importorskip("httpx")

    sent = []
    monkeypatch.setattr(httpx.Client, "_send_single_request", lambda client, request, *args, **kwargs: (
        sent.append(request.url.host), httpx.Response(200, request=request))[1])

    def elsewhere(kwargs):
        with httpx.Client() as client:
            client.post("https://elsewhere.example.org/v1/responses")
        return testing.fake_completion("[[6]]")

    with pytest.raises(RunStopped, match="^LiteLLM would send the call through an HTTP client of its own"):
        backends.ask(elsewhere, [request("a")], workers=1)
    assert sent == []


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
def test_a_redirect_is_not_followed(backends, sends, model, status):
    """A redirect, to another host or the same, is not followed: the prompt is sent once, to the endpoint shown."""
    sends.respond = lambda request: _response(request, status, headers={
        "Location": "https://elsewhere.example.org/v1/chat/completions"})
    backend = backends.real(model)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape(f"refused a redirect of the endpoint, HTTP {status}")):
        drain(backend)
    assert [host for _, host, _ in sends.made] == [urlsplit(backend.endpoint).hostname]


def test_a_request_the_client_does_not_send_is_not_counted(backends, sends):
    """A prompt above --max-tpm, sent anyway, is never sent by the client and uses none of --max-requests."""
    backend = backends.real(base_url="https://api.example.org/v1", max_requests=1, max_tpm=10, timeout_s=1)
    chat = [{"role": "user", "content": "a" * 100}]
    with pytest.raises(InputError, match=re.escape("1 prompt exceeds --max-tpm (10 tokens; longest prompt about 23)")):
        backend.preflight([chat, [{"role": "user", "content": "a"}]])
    backend.submit([Request(("u", "i"), chat, 1)])
    with pytest.raises(RunStopped, match=re.escape("1 request failed (not sent: a request above --max-tpm")):
        drain(backend)
    assert sends.made == [] and backend._sent == 0
    named = ChatAPIBackend(MODEL, options(), base_url=URL, max_tpm=10, flags={"max_tpm": "--param max_api_tpm"})
    with pytest.raises(InputError, match=r"exceeds --param max_api_tpm .*: raise --param max_api_tpm$"):
        named.preflight([chat])  # the option of the calling command (flags)


def test_close_closes_the_http_client_once_no_call_is_out(backends, sends):
    """At once with no call out, or once the last call is back."""
    backend = backends.real(base_url="https://api.example.org/v1")
    backend.submit([request("a")])
    drain(backend)
    backend.close()
    assert backend._http.is_closed
    arrived, release = threading.Event(), threading.Event()

    def slow(request_):
        arrived.set()
        release.wait(10)
        return _response(request_, 200, completion("[[6]]"))

    sends.respond = slow
    backend = backends.real(base_url="https://api.example.org/v1")
    backend.submit([request("b")])
    assert arrived.wait(10)
    backend.close()
    assert not backend._http.is_closed  # a call is still out on it
    release.set()
    for _ in range(100):
        if backend._http.is_closed:
            break
        time.sleep(0.05)
    assert backend._http.is_closed


def test_a_request_to_another_endpoint_is_not_sent(backends, sends):
    """The backend's HTTP client sends a call's request to the endpoint only, and nothing outside a call."""
    import httpx

    backend = backends.real(base_url="https://api.example.org/v1")
    elsewhere = httpx.Request("POST", "https://api.example.org:8443/v1/chat/completions")
    for setup, refused in [(dict(backend=None), "a request outside the calls of the backend"),
                           (dict(backend=backend, sent=False), "a request to another endpoint than "
                                                               "https://api.example.org")]:
        vars(api._CALL).update(setup, refused=None)
        with pytest.raises(api._Refused, match=refused):
            backend._send_hook(elsewhere)
        assert refused in api._CALL.refused
    vars(api._CALL).update(backend=backend, sent=False)
    backend._send_hook(httpx.Request("POST", "https://API.example.org:443/v1/chat/completions"))  # the endpoint
    api._CALL.backend = None


def test_finish_reasons_of_response_bodies():
    """The reason in the body decides LiteLLM's "stop"; without a body of a known shape it is unknown."""
    def finish(body, mapped="stop"):
        choice = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[[6]]"),
                                                          finish_reason=mapped)])
        return api.to_reply(request("a"), choice, raw_finish=api._native_finish(body)).finish_reason

    assert [finish(completion(finish=reason)) for reason in ("stop", "end_turn", "error", None, "absent")] == \
        ["stop", "stop", "error", None, None]
    assert [finish(body) for body in ({"choices": []}, {"choices": [{}]}, {"other": 1}, {"choices": {}}, "text",
                                      None)] == [None] * 6
    assert finish(completion(finish="length"), mapped="length") == "length"
    # LiteLLM keeps some reasons as the endpoint wrote them (versions differ): a natural end is "stop" all the same
    assert [finish(completion(finish=reason), mapped=reason) for reason in api.NATURAL_FINISH] == \
        ["stop"] * len(api.NATURAL_FINISH)
    assert [finish(None, mapped=reason) for reason in ("eos", "STOP_SEQUENCE", "length", "stop")] == \
        ["stop", "stop", "length", None]  # the body was not read
    assert finish(completion(finish="max_tokens"), mapped="length") == "length"


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
@pytest.mark.parametrize("reason, natural", [("stop", True), ("eos", True), ("STOP_SEQUENCE", True), (None, False),
                                             ("absent", False), ("error", False), ("length", False),
                                             ("max_tokens", False)])
def test_only_a_natural_end_of_a_reply_is_scored(backends, sends, model, reason, natural):
    """LiteLLM makes "stop" of "error", null or a missing reason: only the body's own natural end is scored."""
    sends.respond = lambda request: _response(request, 200, completion("[[6]]\n[noir, x]", reason))
    backend = backends.real(model)
    backend.submit([request("a")])
    reply, = drain(backend)
    score = tasks.read_score(reply, backend.settings, backend)[0]["score"]
    tags = profiles.read_profile(reply, backend.settings, backend)[0]["tags"]
    assert (score, tags) == ((0.6, ["noir", "x"]) if natural else (None, None))


@pytest.mark.parametrize("level", [logging.WARNING, logging.DEBUG])
def test_real_client_logs_no_key_prompt_or_reply(backends, monkeypatch, caplog, capsys, loopback_only, real_litellm,
                                                 level):
    """A reply, a 503 quoting the prompt and a refused connection, with the key set: none reaches logs or output."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    caplog.set_level(level)
    mark = "PRIVATE-REVIEW-MARKER"
    respond = lambda text: (503, failure(text), 0) if "fail" in text else (200, completion(f"[[6]] {mark}"), 0)  # noqa
    with chat_server(respond) as (url, posts):
        backend = backends.real(base_url=url)
        backend.submit([request(f"ok {mark}")])
        (reply,) = drain(backend)
        backend.submit([request(f"fail {mark}")])
        with pytest.raises(RunStopped, match=re.escape("(ServiceUnavailableError, HTTP 503)")):
            drain(backend)
        backend.close()
    refused = backends.real(base_url="http://127.0.0.1:9/v1")
    refused.submit([request("b")])
    with pytest.raises(RunStopped, match="1 request failed"):
        drain(refused)
    refused.close()
    out, err = capsys.readouterr()
    assert mark in reply.text and len(posts) == 3
    assert "a request failed (ServiceUnavailableError, HTTP 503); sending it again" in err
    for text in (caplog.text, out + err):
        assert mark not in text and KEY not in text
    assert caplog.text or level != logging.DEBUG


@pytest.mark.parametrize("threads", [True, False])  # logging.logThreads: off, records have no thread
def test_records_during_a_call_are_withheld(backends, monkeypatch, caplog, threads):
    """Records on a call's thread (children, tracebacks, stacks) are withheld, with or without their thread; not
    elsewhere."""
    mark = "PRIVATE-PROMPT-MARKER"
    calling, release = threading.Event(), threading.Event()

    def reply(kwargs):
        logging.getLogger("openai._base_client").debug("Request options: %s", kwargs["messages"])
        try:
            raise RuntimeError(f"the endpoint said: {mark}")
        except RuntimeError:
            logging.getLogger("LiteLLM").exception("call failed", stack_info=True)
        calling.set()
        release.wait(5)
        return testing.fake_completion(f"{mark} [[5]]")

    monkeypatch.setattr(logging, "logThreads", threads)
    caplog.set_level(logging.DEBUG)
    backend, _, _ = backends.start(reply, workers=1)
    backend.submit([request(mark)])
    assert calling.wait(5)
    bystander = threading.Thread(target=logging.getLogger("httpx").error, args=("another thread %s", "kept"))
    bystander.start()
    bystander.join()
    release.set()
    drain(backend)
    backend.close()
    logging.getLogger("LiteLLM").warning("elsewhere %s", "kept")
    assert mark not in caplog.text and caplog.messages.count(redaction.WITHHELD) == 2
    assert "another thread kept" in caplog.text and "elsewhere kept" in caplog.text


def test_the_client_counts_tokens_by_the_estimate(backends, monkeypatch, caplog):
    """Not LiteLLM's token counter, which logs the messages on a thread of the client's own."""
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(token_counter=lambda **kwargs: pytest.fail("used")))
    caplog.set_level(logging.DEBUG)
    backend, _, _ = backends.start(ok(), workers=1)
    assert backend._client.count_messages_tokens([{"role": "user", "content": "x" * 44}], model=MODEL) == 10
    backend.close()
    assert not caplog.records


def test_real_client_refusals_and_think_tags(backends, loopback_only, real_litellm):
    """vLLM's over-the-context 400 and another 400 settle as refusals; `<think>` is split at the last marker."""
    content = "<think>Close the thought with </think> and write [[2]]? No, think more. Done.</think>[[8]]"

    def respond(text):
        if text == "long":
            return 400, {"object": "error", "type": "BadRequestError", "code": 400, "message": (
                "This model's maximum context length is 32768 tokens. However, you requested 40000 tokens.")}, 0
        if text == "bad":
            return 400, {"error": {"message": "this request is not allowed", "type": "invalid_request"}}, 0
        return 200, completion(content), 0

    with chat_server(respond) as (url, _):
        found = options('answer_after="</think>"')
        backend = backends.keep(ChatAPIBackend(MODEL, found, base_url=url, workers=1, timeout_s=10))
        backend.start()
        backend.submit([request("bad"), request("long"), request("ok")])
        replies = {reply.key[0]: reply for reply in drain(backend)}
        backend.close()
    assert {name: reply.finish_reason for name, reply in replies.items()} == {
        "bad": "error", "long": "error", "ok": "stop"}
    assert tasks.read_score(replies["ok"], found, backend)[0]["score"] == 0.8

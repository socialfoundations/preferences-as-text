"""The Chat Completions backend around a stand-in client: payloads, replies, transport failures, stops, the key."""
import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import fakes
import numpy as np
import pytest
from api_fakes import CLIENT, KEY, URL, install_api, run_task, user_text

from textprefbench import fileio, testing
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, MissingExtra, RunStopped
from textprefbench.llm import api, profiles, redaction, results, runner, settings, store, tasks
from textprefbench.llm.api import ChatAPIBackend
from textprefbench.llm.backends import Request

MODEL = "openai/test-model"
DS = "amazon_x"


def options(*overrides):
    return settings.load(MODEL, "api", overrides=overrides)


def started(monkeypatch, replies, **kw):
    record = install_api(monkeypatch, replies)
    backend = ChatAPIBackend(kw.pop("model", MODEL), kw.pop("settings", None) or options(),
                             **{"base_url": URL, "workers": 2, **kw})
    session = backend.start()
    return backend, record, session


def drain(backend):
    """Every reply until nothing is pending."""
    found = []
    while backend.pending():
        found += backend.poll()
    return found


def request(name, attempt=1):
    return Request((name, "item"), [{"role": "system", "content": "s"}, {"role": "user", "content": name}], attempt)


def ok(text="[[7]]", **kw):
    return lambda kwargs: testing.fake_completion(text, **kw)


@pytest.fixture(scope="module")
def bench(fake_benchmark):
    return Benchmark(fake_benchmark)


@pytest.fixture
def real_litellm(monkeypatch):
    """The real llm_api_client and LiteLLM (skipped without them), with LiteLLM's local cost map."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    pytest.importorskip("llm_api_client")


def test_client_limits_and_session(monkeypatch):
    backend, record, session = started(monkeypatch, ok(), max_rpm=60, max_tpm=1000, workers=3, timeout_s=30)
    assert record.clients[0].options == {"max_requests_per_minute": 60, "max_tokens_per_minute": 1000,
                                         "max_workers": 1, "max_delay_seconds": 30}
    assert session == {"endpoint": "http://localhost:8000", "api_base": "http://localhost:8000/v1",
                       "client": {"max_rpm": 60, "max_tpm": 1000, "workers": 3, "timeout_s": 30}}
    assert backend.queue_limit == 12 + 2 * 20 and backend.count_tokens("text") is None  # room for held refusals
    backend.close()


def test_the_settings_sent_are_a_copy(monkeypatch):
    """The backend sends the settings it was made with, checked: changing `backend.settings` changes nothing."""
    backend, record, _ = started(monkeypatch, ok(), workers=1)
    backend.settings.update({"request": {"extra_body": {"messages": [{"role": "user", "content": "other"}]},
                                         "num_retries": 3}})
    backend.settings.request["temperature"] = 0.0
    backend.submit([request("a")])
    drain(backend)
    backend.close()
    assert record.clients[0].requests[0] == {"model": MODEL, "messages": request("a").chat, "temperature": 1.0}
    assert backend.settings == options()


def test_payload_and_retry_request(monkeypatch):
    found = options("request.max_completion_tokens=1024", "retry_request.max_completion_tokens=4096")
    backend, record, _ = started(monkeypatch, ok(), settings=found)
    backend.submit([request("a"), request("b", attempt=2)])
    drain(backend)
    client = record.clients[0]
    sent = {user_text(kwargs): kwargs for kwargs in client.requests}
    assert sent["a"] == {"model": MODEL, "messages": request("a").chat, "temperature": 1.0,
                         "max_completion_tokens": 1024}
    assert sent["b"]["max_completion_tokens"] == 4096
    assert [call["n"] for call in client.calls] == [1, 1]
    assert {call["sanitize"] for call in client.calls} == {False}
    assert client.history == []
    backend.close()


def test_reply_fields(monkeypatch):
    reply = ok("[[3]]", reasoning="thought", finish_reason="length", prompt_tokens=11, cached_tokens=4,
               completion_tokens=8, reasoning_tokens=5, model="provider/model-2026")
    backend, _, _ = started(monkeypatch, reply)
    backend.submit([request("a", attempt=3)])
    (found,) = drain(backend)
    assert (found.key, found.attempt, found.text, found.reasoning, found.finish_reason) == (
        ("a", "item"), 3, "[[3]]", "thought", "length")
    assert (found.prompt_tokens, found.cached_tokens, found.output_tokens, found.reasoning_tokens, found.model) == (
        11, 4, 8, 5, "provider/model-2026")
    backend.close()


def test_missing_usage_details_are_none(monkeypatch):
    backend, _, _ = started(monkeypatch, ok(None))
    backend.submit([request("a")])
    (found,) = drain(backend)
    assert (found.text, found.reasoning, found.cached_tokens, found.reasoning_tokens) == (None, None, None, None)
    row, reasoning = tasks.read_score(found, options(), backend)
    assert row["score"] is None and row["reasoning_tokens"] is None and reasoning == ""
    backend.close()


def test_reasoning_apart_is_not_split(monkeypatch):
    backend, _, _ = started(monkeypatch, ok("[[8]]", reasoning="maybe [[2]]", reasoning_tokens=3))
    backend.submit([request("a")])
    (found,) = drain(backend)
    row, reasoning = tasks.read_score(found, settings.Settings(answer_after="</think>"), backend)
    assert (row["score"], row["answer"], row["reasoning_tokens"], reasoning) == (0.8, "[[8]]", 3, "maybe [[2]]")
    backend.close()


def test_endpoint_and_key_are_bound_to_the_call(monkeypatch):
    seen = []
    monkeypatch.setenv("MY_KEY", KEY)
    backend, record, _ = started(monkeypatch, lambda kwargs: seen.append(kwargs) or testing.fake_completion("[[1]]"),
                                 api_key_env="MY_KEY", timeout_s=7)
    backend.submit([request("a")])
    drain(backend)
    assert {key: seen[0][key] for key in ("api_base", "api_key", "timeout")} == {"api_base": URL, "api_key": KEY,
                                                                                 "timeout": 7}
    assert "api_key" not in record.clients[0].requests[0]
    backend.close()


def test_unset_key_is_a_placeholder(monkeypatch):
    seen = []
    monkeypatch.delenv("TEXTPREFBENCH_API_KEY", raising=False)
    backend, _, _ = started(monkeypatch, lambda kwargs: seen.append(kwargs) or testing.fake_completion("[[1]]"))
    backend.submit([request("a")])
    drain(backend)
    assert seen[0]["api_key"] == "EMPTY"
    backend.close()


@pytest.mark.parametrize("model, endpoint, key_env", [
    ("openai/gpt-x", "https://api.openai.com", "OPENAI_API_KEY"),
    ("azure/my-deployment", "https://resource.example.org", "AZURE_API_KEY")])
def test_provider_endpoints(monkeypatch, model, endpoint, key_env):
    """Without --base-url: the provider's endpoint, bound with its key variable and the provider client; the session
    records the endpoint."""
    seen = []

    def reply(kwargs):
        seen.append(kwargs)
        return testing.fake_completion("[[1]]")

    monkeypatch.setenv(key_env, KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org/")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01")
    backend, _, session = started(monkeypatch, reply, model=model, base_url=None, timeout_s=9,
                                  settings=settings.load(model, "api"))
    backend.submit([request("a")])
    drain(backend)
    assert backend.model == model and session["endpoint"] == backend.endpoint == endpoint
    assert seen[0]["api_base"].startswith(endpoint) and seen[0]["api_key"] == KEY and seen[0]["client"] is CLIENT
    assert set(seen[0]) == {"model", "messages", "temperature", "api_base", "api_key", "client", "timeout",
                            "max_retries", "num_retries", "logger_fn", *(("api_version",) if "azure" in model else ())}
    assert (seen[0]["max_retries"], seen[0]["num_retries"], seen[0]["timeout"]) == (0, 0, 9)  # one call, one request
    backend.close()


def test_provider_settings_that_are_missing_are_refused(monkeypatch):
    install_api(monkeypatch, ok())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(InputError, match=r"reads its key from \$OPENAI_API_KEY, which is not set"):
        ChatAPIBackend("openai/gpt-x", options()).start()
    monkeypatch.delenv("AZURE_API_BASE", raising=False)
    with pytest.raises(InputError, match=r"set \$AZURE_API_BASE"):
        ChatAPIBackend("azure/x", options())
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org/?api-key=x")
    with pytest.raises(InputError, match=r"^\$AZURE_API_BASE: provide the API base URL without credentials"):
        ChatAPIBackend("azure/x", options())
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_KEY", KEY)
    monkeypatch.delenv("AZURE_API_VERSION", raising=False)
    with pytest.raises(InputError, match=r"set \$AZURE_API_VERSION"):
        ChatAPIBackend("azure/x", options()).start()


@pytest.mark.parametrize("model", ["my-model", "gpt-4o", "hosted_vllm/m", "bedrock/m", "openrouter/m", "cohere/m"])
def test_other_providers_are_refused(model):
    """LiteLLM would send their calls through a client of its own."""
    with pytest.raises(InputError, match=re.escape(f"--model {model}: use an OpenAI-compatible endpoint (most "
                                                   "providers offer one) as openai/<model> --base-url URL")):
        ChatAPIBackend(model, options(), base_url=URL)


@pytest.mark.parametrize("change, message", [
    ({"request": {"extra_body": {"messages": [{"role": "user", "content": "MARKER"}]}}},
     "request.extra_body.messages is set by the benchmark's prompts"),
    ({"request": {"max_retries": 2, "num_retries": 2}}, "the backend sends each request once"),
    ({"retry_request": {"extra_body": {"routes": [{"headers": {"X-Auth": "MARKER"}}]}}},
     r"retry_request.extra_body.routes\[0\].headers: settings are saved in run.json"),
    ({"request": {"deployment_id": "alternate"}}, "request.deployment_id is set by --model")])
def test_settings_are_checked_and_copied_where_the_backend_sends_them(monkeypatch, change, message):
    """Settings changed in Python (Settings.update) pass the checks of `settings.load` when the backend is made, and
    a change after that sends nothing else."""
    changed = options()
    changed.update(change)
    with pytest.raises(InputError, match=message) as raised:
        ChatAPIBackend(MODEL, changed, base_url=URL)
    assert "MARKER" not in str(raised.value)
    later = options()
    backend, record, _ = started(monkeypatch, ok(), settings=later, workers=1)
    later.update(change)
    backend.submit([request("a", attempt=2)])
    drain(backend)
    backend.close()
    assert record.clients[0].requests[0].keys() == {"model", "messages", "temperature"}


@pytest.mark.parametrize("model, spellings, changes", [
    ("azure/deployment", [None], {"AZURE_API_BASE": "https://other-resource.example.org"}),
    ("azure/deployment", [None], {"AZURE_API_VERSION": "2025-04-01-preview"}),
    (MODEL, [URL, "HTTP://LOCALHOST:8000/v1/"], {"base_url": "http://localhost:8000/other/"}),
    (MODEL, ["https://api.example.org/v1", "https://API.example.org:443/v1/"],
     {"base_url": "https://api.example.org:8443/v1"})])
def test_a_run_resumes_only_on_its_endpoint(monkeypatch, bench, tmp_path, model, spellings, changes):
    """An Azure deployment name belongs to its resource, and the model behind an API root to that root: a run resumes
    only on the same API root and version (in any spelling of the same URL), and another one is refused before a
    request."""
    monkeypatch.setenv("AZURE_API_KEY", KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    record = install_api(monkeypatch, ok())
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)

    def run(base_url, **kw):
        options = settings.load(model, "api")
        return run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend(
            model, options, base_url=base_url, workers=1, **kw), backend="api", model=model, options=options,
            max_users=2)

    for base_url in spellings:  # the same root, spelled otherwise
        with pytest.raises(RunStopped, match="--max-requests reached"):
            run(base_url, max_requests=1)
    for name, value in changes.items():
        if name.isupper():
            monkeypatch.setenv(name, value)
    sent = sum(len(client.requests) for client in record.clients)
    with pytest.raises(InputError, match="holds a run with a different api_(base|version) "):
        run(changes.get("base_url"))
    assert sum(len(client.requests) for client in record.clients) == sent


@pytest.mark.parametrize("resource", ["https://resource.example.org", "https://other-resource.example.org"])
def test_a_run_without_its_api_root_does_not_resume(monkeypatch, bench, tmp_path, resource):
    """A run whose sessions record the endpoint but not the API root (as an earlier textprefbench wrote them) cannot
    be shown to belong to an endpoint: it resumes on none, its own resource included, and is refused before a
    request."""
    monkeypatch.setenv("AZURE_API_KEY", KEY)
    monkeypatch.setenv("AZURE_API_BASE", "https://resource.example.org")
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    record = install_api(monkeypatch, ok())
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)

    def run(**kw):
        options = settings.load("azure/deployment", "api")
        return run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend(
            "azure/deployment", options, workers=1, **kw), backend="api", model="azure/deployment", options=options,
            max_users=2)

    with pytest.raises(RunStopped, match="--max-requests reached"):
        run(max_requests=1)
    for file in tmp_path.rglob("*.json"):
        if "sessions" in (saved := json.loads(file.read_text())):
            for session in saved["sessions"]:
                del session["api_base"], session["api_version"]
            file.write_text(json.dumps(saved))
    monkeypatch.setenv("AZURE_API_BASE", resource)
    sent = sum(len(client.requests) for client in record.clients)
    with pytest.raises(InputError, match="do not record the API root.*start again in another run folder"):
        run()
    assert sum(len(client.requests) for client in record.clients) == sent


def test_python_sequences_are_checked_and_saved_as_lists(monkeypatch, bench, tmp_path):
    """Settings changed in Python may hold tuples: a credential in one is refused before any file is written, and a
    run with a tuple of stop strings is saved with a list, and resumes."""
    secret = options()
    secret.update({"request": {"extra_body": {"routes": ({"api_key": "MARKER"},)}}})
    task = tasks.score_task(bench, DS, "test", max_users=1, shard=(0, 1), linked=False, own_profiles=None)
    with pytest.raises(InputError, match=re.escape("request.extra_body.routes[0].api_key: settings are saved")):
        runner.description(bench, DS, "test", model=MODEL, backend="api", settings=secret, max_users=1,
                           shard=(0, 1), attempts=1)
    with pytest.raises(InputError, match="settings are saved in run.json"):
        ChatAPIBackend(MODEL, secret, base_url=URL)
    stops = options()
    stops.update({"request": {"stop": ("END", "STOP")}})
    install_api(monkeypatch, ok())
    for _ in range(2):  # the second run finds the shard complete
        folder = run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend(MODEL, stops, base_url=URL),
                          backend="api", model=MODEL, options=stops, max_users=1)
    assert json.loads((folder.folder / "run.json").read_text())["request"]["stop"] == ["END", "STOP"]
    assert not any("MARKER" in path.read_text() for path in tmp_path.rglob("*.json"))


@pytest.mark.parametrize("url", ["https://api.example.org/v1", "http://localhost:8000/v1", "http://127.0.0.1/v1",
                                 "http://[::1]:9000/v1"])
def test_base_urls_allowed(url):
    assert ChatAPIBackend(MODEL, options(), base_url=url).endpoint == url.rsplit("/", 1)[0]


@pytest.mark.parametrize("url, message", [
    ("http://api.example.org/v1", "use HTTPS"), ("ftp://localhost/v1", "use HTTPS"),
    ("https://user:pw@api.example.org/v1", "without credentials"), ("https://api.example.org/v1?key=1", "query"),
    ("https://api.example.org/v1#x", "fragment"), ("/v1", "without credentials"),
    ("https://api.example.org:99999/v1", "give the API root")])
def test_base_urls_refused(url, message):
    with pytest.raises(InputError, match=message):
        ChatAPIBackend(MODEL, options(), base_url=url)


@pytest.mark.parametrize("change, message", [
    ({"workers": 0}, "--workers must be a positive integer"), ({"max_rpm": True}, "--max-rpm"),
    ({"timeout_s": -1}, "--timeout must be a positive number"), ({"max_requests": 0}, "--max-requests"),
    ({"api_key_env": "1KEY"}, "--api-key-env must name"), ({"max_consecutive_failures": 0}, "max_consecutive"),
    ({"api_key_env": "MY_KEY"}, "--api-key-env applies with --base-url")])  # it would never be read
def test_bad_options(change, message):
    with pytest.raises(InputError, match=message):
        ChatAPIBackend(MODEL, options(), **change)


def test_numpy_options_are_recorded_as_python_numbers(monkeypatch):
    """The session goes to run.json, which takes no NumPy numbers."""
    _, _, session = started(monkeypatch, [], max_rpm=np.int64(5), max_tpm=np.int32(9), workers=np.int64(1),
                            timeout_s=np.float32(2.5), max_requests=np.int64(4))
    assert json.loads(json.dumps(session["client"])) == {"max_rpm": 5, "max_tpm": 9, "workers": 1, "timeout_s": 2.5}


def test_a_blank_model_is_refused():
    with pytest.raises(InputError, match="needs --model"):
        ChatAPIBackend(" ", options())


def test_missing_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "llm_api_client", None)
    with pytest.raises(MissingExtra, match=r"pip install '\./textprefbench\[api\]'"):
        ChatAPIBackend(MODEL, options()).start()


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
    task = tasks.score_task(bench, DS, "test", max_users=3, shard=(0, 1), linked=False, own_profiles=None)
    folder = run_task(bench, tmp_path, DS, "test", task,
                      lambda: ChatAPIBackend(MODEL, options(), base_url=URL, max_consecutive_failures=1000),
                      backend="api", model=MODEL, options=options(), max_users=3)
    rows = list(fileio.iter_jsonl(folder.folder / store.ANSWERS))
    assert sorted((row["user_id"], row["item_id"]) for row in rows) == sorted(task.keys())
    assert {row["attempt"] for row in rows} == {1} and {row["score"] for row in rows} == {0.6}
    found = results.evaluate(bench, tmp_path, "test", [DS])
    assert found[DS]["requests"] == len(task.keys()) and found[DS]["unscored_pairs"] == 0


def test_a_backend_for_another_model_is_refused(monkeypatch, bench, tmp_path):
    """The session saves the model the run folder plans: a backend made for another model sends nothing."""
    task = tasks.score_task(bench, DS, "test", max_users=1, shard=(0, 1), linked=False, own_profiles=None)
    record = install_api(monkeypatch, ok())
    with pytest.raises(InputError, match="^the model of the backend and of the run folder differ"):
        run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend("openai/other", options(), base_url=URL),
                 backend="api", model=MODEL, options=options(), max_users=1)
    assert record.clients == [] and not (tmp_path / DS / "test" / "part-0-of-1" / "run.json").exists()


def test_stop_after_second_failure(monkeypatch, bench, tmp_path):
    """A request that fails twice stops the run; the replies in hand are saved, and a rerun resumes."""
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    bad = task.chat(task.keys()[3])[1]["content"]
    install_api(monkeypatch, lambda kwargs: None if user_text(kwargs) == bad else testing.fake_completion("[[4]]"))

    def run():
        return run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend(MODEL, options(), base_url=URL),
                        backend="api", model=MODEL, options=options(), max_users=2)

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


def test_stop_after_failures_in_a_row(monkeypatch):
    backend, record, _ = started(monkeypatch, lambda kwargs: None, max_consecutive_failures=3, workers=1)
    backend.submit([request(name) for name in "abcdef"])
    with pytest.raises(RunStopped, match="^3 requests failed"):
        backend.poll()
    assert len(record.clients[0].requests) == 3
    backend.close()


def test_replies_in_flight_are_delivered_before_the_stop(monkeypatch):
    release = threading.Event()

    def reply(kwargs):
        if user_text(kwargs) == "slow":
            release.wait(10)
            return testing.fake_completion("[[9]]")
        release.set()
        return None

    backend, _, _ = started(monkeypatch, reply)
    backend.submit([request("slow"), request("bad")])
    found = backend.poll()
    assert [reply.key for reply in found] == [("slow", "item")]
    with pytest.raises(RunStopped, match="1 request failed"):
        backend.poll()
    backend.close()


def test_max_requests(monkeypatch):
    backend, record, _ = started(monkeypatch, ok(), max_requests=2, workers=1)
    backend.submit([request(name) for name in "abc"])
    found = []
    with pytest.raises(RunStopped, match=r"^--max-requests reached \(2 requests sent\); rerun to resume$"):
        while True:
            found += backend.poll()
    assert len(found) == 2
    assert len(record.clients[0].requests) == 2
    backend.close()


def test_key_never_in_payload_history_logs_runjson(monkeypatch, bench, tmp_path, caplog):
    """The key reaches the call only; not request dicts, the client history, log lines or the run files."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    seen, histories = [], []

    def reply(kwargs):
        """The first call fails, the others succeed. Each call is logged with its arguments, as older LiteLLM
        releases do at DEBUG."""
        seen.append(kwargs.get("api_key"))
        logging.getLogger("LiteLLM").debug("litellm.completion(%s)", kwargs)
        return testing.fake_completion("[[5]]") if len(seen) > 1 else None

    record = install_api(monkeypatch, reply)
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)

    class Watching(ChatAPIBackend):
        def _send(self, request):
            response = super()._send(request)
            histories.append(list(self._client.history))
            return response

    caplog.set_level(logging.DEBUG)
    run_task(bench, tmp_path, DS, "test", task, lambda: Watching(MODEL, options(), base_url=URL), backend="api",
             model=MODEL, options=options(), max_users=2)
    assert set(seen) == {KEY}
    assert KEY not in repr(record.clients[0].requests) and histories and not any(histories)
    assert redaction.WITHHELD in caplog.messages and KEY not in caplog.text  # LiteLLM's records of the calls
    assert "litellm.completion(" not in caplog.text and "API Request" not in caplog.text  # the client logs nothing
    assert logging.getLogRecordFactory() == redaction._REDACT._make  # kept
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8"), path
    assert results.leaderboard_entry(bench, tmp_path, "test")["settings"]["model"] == MODEL


def test_real_client_keeps_the_key_out_of_logs_and_history(monkeypatch, caplog, loopback_only, real_litellm):
    """With the real llm_api_client and LiteLLM (a reply of a local server, then a refused local connection): the key
    is in no log line and no history entry."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    caplog.set_level(logging.DEBUG)
    with chat_server(lambda text: (200, completion("[[7]]"), 0)) as (url, _):
        backend = ChatAPIBackend("openai/test-model", options(), base_url=url, workers=1, timeout_s=5)
        backend.start()
        backend.submit([request("a")])
        (found,) = drain(backend)
    assert (found.text, found.finish_reason) == ("[[7]]", "stop")
    backend.close()
    backend = ChatAPIBackend("openai/test-model", options(), base_url="http://127.0.0.1:9/v1", workers=1, timeout_s=5)
    backend.start()
    backend.submit([request("b")])
    with pytest.raises(RunStopped, match="1 request failed"):
        drain(backend)
    backend.close()
    assert caplog.text and KEY not in caplog.text


@pytest.mark.parametrize("model", ["openai/o1-pro", "openai/responses/gpt-4o", "azure/responses/gpt-4o"])
def test_a_responses_model_is_refused_at_start(monkeypatch, loopback_only, real_litellm, model):
    """With the real LiteLLM, a model of its Responses API (o1-pro, or a responses/ model) would be sent through a
    client of LiteLLM's own: refused at start, with no worker started."""
    monkeypatch.setenv("AZURE_API_VERSION", "2025-01-01-preview")
    backend = ChatAPIBackend(model, options(), base_url="http://127.0.0.1:9/v1", workers=2, timeout_s=5)
    threads = threading.active_count()
    with pytest.raises(InputError, match=f"^LiteLLM sends --model {model} through the Responses API"):
        backend.start()
    assert backend._client is None and threading.active_count() == threads


@pytest.mark.parametrize("model", ["openai/gpt-4o-mini", "openai/Qwen/Qwen3-0.6B"])  # priced, unpriced
def test_real_client_tracker_keeps_and_logs_nothing(monkeypatch, caplog, model, loopback_only, real_litellm):
    """No key in logs, and bounded memory: the client's usage tracker keeps no response and logs no reply text on the
    root logger; for a model without a price no error is logged per call either."""
    caplog.set_level(logging.INFO)
    text = "PROFILE-TEXT-MARKER [[7]]"
    with chat_server(lambda user: (200, completion(text), 0)) as (root, _):
        backend = ChatAPIBackend(model, settings.load(model, "api"), base_url=root, workers=2, timeout_s=5)
        backend.start()
        client = backend._client
        backend.submit([request(f"u{n}") for n in range(5)])
        assert [reply.text for reply in drain(backend)] == [text] * 5
        time.sleep(0.5)  # LiteLLM's success callbacks may run after the reply
        backend.close()
    assert client.tracker.num_api_calls == 0 and not client.history
    assert "PROFILE-TEXT-MARKER" not in caplog.text
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


class ContextWindowExceededError(Exception):
    """Named as LiteLLM's: the prompt exceeds the model's context."""
    status_code = 400


class BadRequestError(Exception):
    """Named as LiteLLM's: a 400 that may come from the request's text or from its settings."""
    status_code = 400


class AuthenticationError(Exception):
    status_code = 401


def raising(errors: dict, text="[[7]]"):
    """Replies: raise errors[user text] (an exception class) for the requests named there, else answer `text`."""
    def reply(kwargs):
        if (error := errors.get(user_text(kwargs))) is not None:
            raise error(f"refused, key {kwargs.get('api_key')}")
        return testing.fake_completion(text)
    return reply


def test_refused_prompt_settles_without_stopping(monkeypatch, bench, tmp_path):
    """A prompt the endpoint always refuses (over the context) uses its attempts and gets no score; the run ends,
    a rerun has nothing left to ask, and evaluation counts the pair as unscored."""
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    long = task.chat(task.keys()[0])[1]["content"]
    install_api(monkeypatch, raising({long: ContextWindowExceededError}, "[[4]]"))

    def run():
        return run_task(bench, tmp_path, DS, "test", task, lambda: ChatAPIBackend(MODEL, options(), base_url=URL),
                        backend="api", model=MODEL, options=options(), max_users=2, attempts=2)

    folder = run()
    rows = list(fileio.iter_jsonl(folder.folder / store.ANSWERS))
    refused = [row for row in rows if (row["user_id"], row["item_id"]) == task.keys()[0]]
    assert [(row["attempt"], row["finish_reason"], row["score"], row["answer"]) for row in refused] == [
        (1, "error", None, None), (2, "error", None, None)]
    assert len(rows) == len(task.keys()) + 1
    run()
    assert len(list(fileio.iter_jsonl(folder.folder / store.ANSWERS))) == len(rows)
    assert results.evaluate(bench, tmp_path, "test", [DS])[DS]["unscored_pairs"] == 1


def test_refusal_that_may_come_from_the_settings_waits_for_a_reply(monkeypatch):
    """A 400 before any reply is held back; a reply with the same settings releases it as a refusal."""
    backend, _, _ = started(monkeypatch, raising({"bad": BadRequestError}), workers=1)
    backend.submit([request("bad"), request("good")])
    found = backend.poll()  # one poll: the refusal comes back with the reply that released it
    assert [(reply.key[0], reply.finish_reason, reply.text) for reply in found] == [
        ("bad", "error", None), ("good", "stop", "[[7]]")]
    assert not backend.pending()
    backend.close()


def test_refusals_alone_settle_once_nothing_else_is_left(monkeypatch):
    backend, _, _ = started(monkeypatch, raising({"a": BadRequestError, "b": BadRequestError}), workers=1)
    backend.submit([request("a"), request("b")])
    assert sorted((reply.key[0], reply.finish_reason) for reply in drain(backend)) == [("a", "error"),
                                                                                       ("b", "error")]
    backend.close()


def test_refusals_of_every_request_stop_and_return_nothing(monkeypatch):
    """A parameter the endpoint refuses gives a 400 for every request: the run stops and no attempt is used."""
    backend, record, _ = started(monkeypatch, lambda kwargs: raising({user_text(kwargs): BadRequestError})(kwargs),
                                 max_consecutive_failures=3, workers=1)
    backend.submit([request(name) for name in "abcdef"])
    with pytest.raises(RunStopped, match=r"^the endpoint refused 3 requests and answered none \(BadRequestError, "
                                         r"HTTP 400\): check the request settings \(--set request\.\*\), "
                                         r"--base-url, --model and \$TEXTPREFBENCH_API_KEY; rerun to resume$"):
        backend.poll()
    assert len(record.clients[0].requests) == 3
    backend.close()


def test_refusals_of_retries_wait_for_a_retry_reply(monkeypatch):
    """With retry_request, a reply to a first attempt does not release a 400 of a later attempt."""
    found = options("retry_request.max_completion_tokens=4096")
    reply = raising({"r1": BadRequestError, "r2": BadRequestError})
    backend, _, _ = started(monkeypatch, reply, settings=found, workers=1, max_consecutive_failures=2)
    backend.submit([request("ok"), request("r1", attempt=2), request("r2", attempt=2)])
    assert backend.poll()[0].key == ("ok", "item")
    with pytest.raises(RunStopped, match=re.escape("refused 2 retry_request attempts and answered none (BadRequestError"
                                                   ", HTTP 400): check the request settings (--set retry_request.*)")):
        backend.poll()
    backend.close()


def test_endpoint_refusing_everything_after_a_reply_stops(monkeypatch, bench, tmp_path):
    """A reply, then a 400 for every request (a proxy's budget, a restarted server): the run stops, and the refused
    pairs are written nowhere, so a rerun asks them again."""
    calls = []

    def reply(kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise BadRequestError("refused")
        return testing.fake_completion("[[7]]")

    install_api(monkeypatch, reply)
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    assert len(task.keys()) > 4
    with pytest.raises(RunStopped, match=r"^the endpoint refused 3 requests and answered none"):
        run_task(bench, tmp_path, DS, "test", task,
                 lambda: ChatAPIBackend(MODEL, options(), base_url=URL, workers=1, max_consecutive_failures=3),
                 backend="api", model=MODEL, options=options(), max_users=2)
    rows = list(fileio.iter_jsonl(next(tmp_path.rglob(store.ANSWERS))))
    assert [row["finish_reason"] for row in rows] == ["stop"]


def refusing_retries(text: str):
    """Replies that refuse the retry_request attempts (max_completion_tokens 999999) and answer `text` otherwise."""

    def reply(kwargs):
        if kwargs.get("max_completion_tokens") == 999999:
            raise BadRequestError("refused")
        return testing.fake_completion(text)

    return reply


def test_refused_retries_stop_while_first_attempts_are_answered(monkeypatch):
    """Replies to first attempts keep coming while every retry_request attempt is refused: the run stops naming
    the retry settings, and no refused retry is returned."""
    found = options("retry_request.max_completion_tokens=999999")
    backend, _, _ = started(monkeypatch, refusing_retries("[[7]]"), settings=found, workers=1,
                            max_consecutive_failures=3)
    backend.submit([request(f"{kind}{n}", attempt=1 if kind == "a" else 2) for n in range(6) for kind in "ar"])
    replies = []
    with pytest.raises(RunStopped, match=re.escape("refused 3 retry_request attempts and answered none")):
        while backend.pending():
            replies += backend.poll()
    assert replies and all(reply.attempt == 1 and reply.finish_reason == "stop" for reply in replies)
    backend.close()


def test_held_refusals_never_fill_the_queue(monkeypatch, bench, tmp_path):
    """One worker and retries refused: the held refusals leave room in the queue for the runner's other requests,
    so the stop comes before any refused retry is written."""
    found = options("retry_request.max_completion_tokens=999999")
    install_api(monkeypatch, refusing_retries("no score"))  # every first attempt needs a retry
    task = tasks.score_task(bench, DS, "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    failures = 6  # held refusals would fill a queue of 4 x workers
    assert len(task.keys()) >= failures
    with pytest.raises(RunStopped, match="retry_request attempts and answered none"):
        run_task(bench, tmp_path, DS, "test", task,
                 lambda: ChatAPIBackend(MODEL, found, base_url=URL, workers=1, max_consecutive_failures=failures),
                 backend="api", model=MODEL, options=found, max_users=2)
    rows = list(fileio.iter_jsonl(next(tmp_path.rglob(store.ANSWERS))))
    assert rows and all(row["attempt"] == 1 for row in rows)


def test_a_reply_releases_the_refusals_of_its_kind_only(monkeypatch):
    found = options("retry_request.max_completion_tokens=4096")
    backend, _, _ = started(monkeypatch, raising({"r": BadRequestError, "a": BadRequestError}), settings=found,
                            workers=1)
    backend.submit([request("r", attempt=2), request("a"), request("ok")])
    assert [(reply.key[0], reply.finish_reason) for reply in backend.poll()] == [("a", "error"), ("ok", "stop")]
    assert [(reply.key[0], reply.finish_reason) for reply in backend.poll()] == [("r", "error")]  # nothing left
    assert not backend.pending()
    backend.close()


def test_a_response_that_cannot_be_read_stops_instead_of_hanging(monkeypatch):
    """A response whose fields raise is a failure of the call: sent once more, then the run stops; poll never
    blocks with a request lost."""
    class Choice:
        message = SimpleNamespace(role="assistant", content="[[7]]")

        @property
        def finish_reason(self):
            raise RuntimeError("broken")

    def broken(kwargs):
        return SimpleNamespace(choices=[Choice()], model="m", usage=None, model_dump=lambda: {"created": 1})

    backend, record, _ = started(monkeypatch, broken, workers=1)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("1 request failed (a response that cannot be read: RuntimeError)")):
        drain(backend)
    assert len(record.clients[0].requests) == 2
    backend.close()


def test_an_error_after_the_call_stops_instead_of_hanging(monkeypatch):
    backend, _, _ = started(monkeypatch, ok(), workers=1)

    def broken(*args):
        raise RuntimeError("bug")

    monkeypatch.setattr(backend, "_settle", broken)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("the api backend failed on a call (RuntimeError)")):
        drain(backend)
    assert all(thread.is_alive() for thread in threading.enumerate() if thread.name.startswith("textprefbench-api"))
    backend.close()


@pytest.mark.parametrize("key", [KEY + "\r", KEY + "\n", " " + KEY, KEY[:4] + "\t" + KEY[4:]])
def test_key_with_white_space_or_control_characters_is_refused(monkeypatch, key):
    """LiteLLM may log such a key escaped (api_key='...\\r'), which the redaction cannot match."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", key)
    with pytest.raises(InputError, match=re.escape("$TEXTPREFBENCH_API_KEY holds white space or control characters")):
        started(monkeypatch, ok())
    monkeypatch.setenv("OPENAI_API_KEY", key)
    with pytest.raises(InputError, match=re.escape("$OPENAI_API_KEY holds white space")):
        ChatAPIBackend(MODEL, options()).start()


def test_stop_names_the_error_class_and_status_but_not_its_message(monkeypatch):
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    backend, record, _ = started(monkeypatch, raising({"a": AuthenticationError}))
    backend.submit([request("a")])
    with pytest.raises(RunStopped) as stopped:
        drain(backend)
    assert str(stopped.value) == ("1 request failed (AuthenticationError, HTTP 401): check --base-url, --model and "
                                  "$TEXTPREFBENCH_API_KEY; rerun to resume")
    assert len(record.clients[0].requests) == 2  # a transport failure: sent once more, no attempt used
    backend.close()


class RateLimitError(Exception):
    status_code = 429


def test_a_rate_limit_stop_names_the_rate_options(monkeypatch):
    backend, _, _ = started(monkeypatch, raising({"a": RateLimitError}))
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("1 request failed (RateLimitError, HTTP 429): lower --max-rpm, "
                                                   "--max-tpm or --workers to the endpoint's rate limit, or check "
                                                   "--base-url, --model and $TEXTPREFBENCH_API_KEY; rerun to resume")):
        drain(backend)
    backend.close()


@pytest.mark.parametrize("change, hint", [
    ({"base_url": None}, "check --model and $OPENAI_API_KEY; rerun"),
    ({"api_key_env": "MY_KEY"}, "check --base-url, --model and $MY_KEY;")])
def test_stop_hint_by_endpoint(monkeypatch, change, hint):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    backend, _, _ = started(monkeypatch, lambda kwargs: None, **change)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape(hint)):
        drain(backend)
    backend.close()


def test_client_refusal_without_a_call(monkeypatch):
    """The client returns None without calling (a request above --max-tpm, or a rate-limit wait above --timeout)."""
    backend, record, _ = started(monkeypatch, ok())
    record.clients[0].make_requests = lambda requests, **kw: [None]
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=r"\(not sent: a request above --max-tpm, or a rate-limit wait above "
                                         r"--timeout\)"):
        drain(backend)
    backend.close()


def test_resend_waits_for_the_retry_delay(monkeypatch):
    times = []

    def reply(kwargs):
        times.append(time.monotonic())
        return None if len(times) == 1 else testing.fake_completion("[[7]]")

    backend, _, _ = started(monkeypatch, reply, workers=1)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.3)
    backend.submit([request("a")])
    assert [reply.text for reply in drain(backend)] == ["[[7]]"]
    assert len(times) == 2 and times[1] - times[0] >= 0.3
    backend.close()


def test_a_reply_resets_the_failures_in_a_row(monkeypatch):
    """Failures and replies alternate: with max_consecutive_failures=2 the run never stops."""
    seen: set[str] = set()

    def reply(kwargs):
        name = user_text(kwargs)
        if name in "ace" and name not in seen:
            seen.add(name)
            return None
        return testing.fake_completion("[[7]]")

    backend, _, _ = started(monkeypatch, reply, workers=1, max_consecutive_failures=2)
    backend.submit([request(name) for name in "abcdef"])
    assert sorted(reply.key[0] for reply in drain(backend)) == list("abcdef")
    backend.close()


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
    """A malformed call (more arguments than placeholders) is redacted as one line, not sent with its raw arguments
    to logging's handleError."""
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
    """Secrets are replaced longest first, so a shorter one inside the key (such as a token that is its start) never
    leaves the rest of the key in the record."""
    key = "redaction-prefix-test-0123456789abcdef"
    redaction.redact(*(key[:n] for n in range(16, len(key))), key)
    caplog.set_level(logging.DEBUG)
    logging.getLogger("LiteLLM").debug("calling with api_key=%s", key)
    assert caplog.records[-1].getMessage() == "calling with api_key=***"


def test_close_during_a_slow_failing_call_keeps_the_key_out_of_logs(monkeypatch, caplog, capsys):
    """After close, a call still in flight that fails later and logs the key logs nothing (the record is dropped
    while the closed backend has calls out), and the key stays redacted in what the main thread logs."""
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    finished = threading.Event()

    def reply(kwargs):
        time.sleep(0.5)
        logging.getLogger("LiteLLM").error("refused: Authorization: Bearer %s", kwargs["api_key"])
        finished.set()
        raise AuthenticationError(f"bad key {kwargs['api_key']}")

    caplog.set_level(logging.INFO)
    backend, _, _ = started(monkeypatch, reply, workers=1)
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


def test_calls_failing_after_close_log_nothing(monkeypatch, caplog, capsys):
    """After a stop the calls still in flight fail as the process shuts down; what is logged about them from their
    threads is dropped until they are back (before the close it is withheld). Records of the main thread and of
    other threads are kept."""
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
    backend, _, _ = started(monkeypatch, reply, workers=2)
    backend.submit([request("early")])
    assert [reply.key for reply in drain(backend)] == [("early", "item")]
    backend.submit([request("late"), request("later")])
    time.sleep(0.1)
    backend.close()
    assert backend.in_flight_after_close()
    client_log.error("from the main thread")
    bystander = threading.Thread(target=client_log.error, args=("from another thread",))  # e.g. another backend's
    bystander.start()
    bystander.join()
    no_thread = logging.LogRecord("llm_api_client.api_client", logging.ERROR, __file__, 1, "x", None, None)
    no_thread.thread = None  # logging.logThreads = False
    assert api._QUIET.filter(no_thread)
    release.set()
    assert finished.wait(5)
    deadline = time.monotonic() + 5
    while backend.in_flight_after_close() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not backend.in_flight_after_close()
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
    """With the real llm_api_client and LiteLLM: a process that closes the backend while calls are out and exits
    prints the dropped-requests warning, not the failures of those calls at shutdown."""
    pytest.importorskip("llm_api_client")
    script = tmp_path / "close_and_exit.py"
    script.write_text(textwrap.dedent('''
        import json, sys, threading, time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from textprefbench.llm import settings
        from textprefbench.llm.api import ChatAPIBackend
        from textprefbench.llm.backends import Request

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                time.sleep(3)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        backend = ChatAPIBackend("openai/m", settings.load("openai/m", "api"), workers=4, timeout_s=30,
                                 base_url=f"http://127.0.0.1:{server.server_address[1]}/v1")
        backend.start()
        backend.submit([Request((str(n), "i"), [{"role": "user", "content": str(n)}], 1) for n in range(8)])
        time.sleep(1)
        backend.close()
        sys.exit(3)
    '''))
    proxies = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
    env = {key: value for key, value in os.environ.items() if key.lower() not in proxies}
    env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
               PYTHONPATH=os.pathsep.join(sys.path))
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 3, done.stderr
    assert "4 requests in flight or answered were dropped unsaved" in done.stderr
    assert "API Request Failed" not in done.stderr and "generated an exception" not in done.stderr, done.stderr
    assert "Give Feedback" not in done.stdout and "LiteLLM.Info" not in done.stdout, done.stdout  # LiteLLM's print()


def test_odd_fields_are_named_by_path_and_type():
    """A response body field of another type than the OpenAI client declares is named with its JSON type, never its
    value, also where lax validation would convert it; missing fields, other finish reasons and extra fields are not
    odd. A key of a dict field, which comes from the body, shows as ?."""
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
    """With the real llm_api_client and LiteLLM: the pydantic warnings that serializing a response would give, which
    quote the start of the reply (with some versions of pydantic), are not shown, whatever the warning filters are
    when LiteLLM's logging thread runs: the default ones, the ones a `catch_warnings` block around the backend
    restores when it exits, or none at all (`resetwarnings` after the close). LiteLLM's logging thread is kept busy
    until then. A reply with a field of another type than the OpenAI client declares (SHAPES), which LiteLLM's
    conversion within the call would quote in a warning, stops the run with a message naming the field, or naming
    the failed call where LiteLLM's conversion fails."""
    message, refused = SHAPES[shape]
    marker = "Q7R2 " + "x" * 400
    reply = json.loads(json.dumps(message).replace("MARK", marker))
    script = tmp_path / "one_reply.py"
    script.write_text(f"FILTERS, MESSAGE = {filters!r}, {reply!r}\n" + textwrap.dedent('''
        import contextlib, json, sys, threading, warnings
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from textprefbench.errors import RunStopped
        from textprefbench.llm import api, settings
        from textprefbench.llm.api import ChatAPIBackend
        from textprefbench.llm.backends import Request

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                data = json.dumps({"id": "x", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                    {"index": 0, "message": {"role": "assistant", **MESSAGE}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        api.RETRY_DELAY_S = 0.0
        backend = ChatAPIBackend("openai/m", settings.load("openai/m", "api"), workers=1, timeout_s=30,
                                 base_url=f"http://127.0.0.1:{server.server_address[1]}/v1")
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
    '''))
    env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
    env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONPATH=os.pathsep.join(sys.path))
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:].replace("Q7R2", "<reply>")
    assert done.stdout.startswith("stopped:" if refused else "1 True"), done.stdout.replace("Q7R2", "<reply>")
    assert refused is None or refused in done.stdout
    for output in (done.stdout, done.stderr):
        assert "Q7R2" not in output and "Pydantic serializer warnings" not in output


def test_run_stopped_with_calls_out_exits_at_once(tmp_path, real_litellm, loopback_only):
    """With the real llm_api_client and LiteLLM: `textprefbench run` stopped by SIGTERM while calls are out exits
    with 3 right away, not after those calls return, and leaves no shard lock."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received, release = threading.Semaphore(0), threading.Event()

    class Slow(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            received.release()
            release.wait(120)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = fakes.make_dataset_dir(tmp_path / "bench", baselines=False, linking=False)
    command = [sys.executable, "-m", "textprefbench", "run", "--data", str(root), "--backend", "api", "--model",
               "openai/test", "--base-url", f"http://127.0.0.1:{server.server_address[1]}/v1", "--out",
               str(tmp_path / "out"), "--dataset", DS, "--max-users", "2", "--workers", "2", "--timeout", "120",
               "--yes"]
    env = {key: value for key, value in os.environ.items() if key != "HF_HUB_OFFLINE"}  # api runs refuse offline
    env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", PYTHONPATH=os.pathsep.join(sys.path))
    process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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


def test_reasoning_split_at_the_first_marker_is_joined_back(monkeypatch):
    """LiteLLM splits `<think>` content at the first marker; with answer_after the last one counts."""
    split = ("Close the thought with ", " and write [[2]]? No, think more. Done.</think>[[8]]")
    found = options('answer_after="</think>"')
    backend, _, _ = started(monkeypatch, ok(split[1], reasoning=split[0]), settings=found)
    backend.submit([request("a")])
    (reply,) = drain(backend)
    assert (reply.text, reply.reasoning) == ("</think>".join(split), None)
    row, reasoning = tasks.read_score(reply, found, backend)
    assert (row["score"], row["answer"]) == (0.8, "[[8]]")
    assert reasoning == "Close the thought with </think> and write [[2]]? No, think more. Done."
    backend.close()
    response = testing.fake_completion(None, reasoning="cut while thinking", finish_reason="length")
    reply = api.to_reply(request("b"), response, "</think>")
    assert (reply.text, reply.reasoning) == ("cut while thinking", None)


def test_no_cost_map_from_the_network(monkeypatch):
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    backend, _, _ = started(monkeypatch, ok())
    assert api.os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    backend.close()
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "False")
    backend, _, _ = started(monkeypatch, ok())
    assert api.os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "False"
    backend.close()


def test_verbose_litellm_is_refused(monkeypatch):
    """Also with the placeholder key and on the provider's endpoint."""
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(set_verbose=True))
    monkeypatch.setenv("TEXTPREFBENCH_API_KEY", KEY)
    with pytest.raises(InputError, match="litellm.set_verbose prints every call, API key included"):
        started(monkeypatch, ok())
    monkeypatch.delenv("TEXTPREFBENCH_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    for kw in ({}, {"base_url": None}):
        with pytest.raises(InputError, match="litellm.set_verbose prints every call"):
            started(monkeypatch, ok(), **kw)


def test_keys_are_redacted_on_the_provider_path(monkeypatch, caplog):
    """Without --base-url the key comes from the provider's variable, and other secret variables LiteLLM may read
    are redacted too, as a bound key is."""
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
    """A local Chat Completions server: `respond(user message)` gives (HTTP status, JSON body, seconds to wait
    first). Yields (its API root, the user message of each POST it received)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
            posts.append(text)
            code, body, wait = respond(text)
            time.sleep(wait)
            data = json.dumps(body).encode()
            with contextlib.suppress(OSError):  # the client gave up (its timeout)
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", posts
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
def test_real_client_sends_one_request_per_call(monkeypatch, capsys, loopback_only, real_litellm, status, wait):
    """Counted at the server: neither LiteLLM nor the OpenAI client sends a failed request again, so a request that
    fails is sent once more by the backend only, within --max-requests, and the stop counts every POST. A resend is
    announced only if --max-requests leaves one."""
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    respond = lambda text: (status, completion() if status == 200 else failure(text), wait)  # noqa: E731
    with chat_server(respond) as (url, posts):
        for limit, sent, stop in [(1, 1, "--max-requests reached (1 request sent)"), (None, 2, "1 request failed")]:
            posts.clear()
            backend = ChatAPIBackend(MODEL, options(), base_url=url, workers=1, timeout_s=1, max_requests=limit)
            backend.start()
            backend.submit([request("a")])
            with pytest.raises(RunStopped, match=re.escape(stop)):
                drain(backend)
            backend.close()
            assert posts == ["a"] * sent and backend._sent == sent
            assert ("sending it again" in capsys.readouterr().err) == (limit is None)  # no resend left at limit 1


def test_real_client_resend_counts_against_max_requests(monkeypatch, loopback_only, real_litellm):
    """The one resend of a failed request is a request of --max-requests: with 2 allowed, a failed request and
    another one use them up, and the resend is not sent."""
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    with chat_server(lambda text: (503, failure(text), 0) if text == "a" else (200, completion(), 0)) as (url, posts):
        backend = ChatAPIBackend(MODEL, options(), base_url=url, workers=1, timeout_s=5, max_requests=2)
        backend.start()
        backend.submit([request("a"), request("b")])
        found = []
        with pytest.raises(RunStopped, match=re.escape("--max-requests reached (2 requests sent)")):
            while True:
                found += backend.poll()
        backend.close()
    assert posts == ["a", "b"] and [reply.key[0] for reply in found] == ["b"]


@pytest.fixture
def sends(monkeypatch, real_litellm):
    """httpx's (and httpx2's) send of one request, patched: `sends.respond(request)` gives the response (default: a
    natural end); `sends.made` keeps (whether the HTTP client of
    `sends.backend` sent it, host, path) of each request. Nothing leaves the process."""
    import httpx

    record = SimpleNamespace(made=[], respond=None, backend=None)

    def send(client, request, *args, **kwargs):
        owned = record.backend is not None and record.backend._send_hook in client.event_hooks["request"]
        record.made.append((owned, request.url.host, request.url.path))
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


def _start(sends, model, **kw):
    backend = ChatAPIBackend(model, settings.load(model, "api"), **{"workers": 1, "timeout_s": 5, **kw})
    sends.backend = backend
    backend.start()
    return backend


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
def test_every_provider_sends_through_the_backend_client(sends, model):
    """LiteLLM sends each provider's calls through the client the backend gives it, to the endpoint shown."""
    backend = _start(sends, model, max_requests=1)
    backend.submit([request("a")])
    reply, = drain(backend)
    backend.close()
    assert sends.made == [(True, urlsplit(backend.endpoint).hostname, sends.made[0][2])]
    assert reply.finish_reason == "stop" and tasks.read_score(reply, backend.settings, backend)[0]["score"] == 0.6


@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
@pytest.mark.parametrize("base_url, root", [
    ("https://API.example.org:443/v1//", "https://api.example.org/v1"),
    ("https://api.example.org:0/v1", "https://api.example.org:0/v1")])
def test_the_recorded_api_root_is_the_one_requests_go_to(sends, model, base_url, root):
    """The session records the API root the client sends to: spellings of one root that the client would send to
    different paths (a doubled final /) or ports (port 0) are not recorded as one."""
    backend = ChatAPIBackend(model, settings.load(model, "api"), base_url=base_url, workers=1, timeout_s=5,
                             max_requests=1)
    sends.backend = backend
    session = backend.start()
    backend.submit([request("a")])
    drain(backend)
    backend.close()
    assert session["api_base"] == root
    assert [path.startswith(urlsplit(root).path + "/") and "//" not in path for _, _, path in sends.made] == [True]


def test_a_resend_within_a_call_is_not_sent(sends):
    """LiteLLM's OpenAI provider sends a chat again, within one call, after an HTTP 400 that says the roles must
    alternate: the second request is not sent, and the run stops, also without --max-requests, naming the
    endpoint's answer."""
    sends.respond = lambda request: _response(request, 400, {"error": {
        "message": "Conversation roles must alternate user/assistant", "type": "invalid_request_error"}})
    backend = _start(sends, "openai/gpt-4o")
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape("the endpoint answered HTTP 400, and LiteLLM would send the call "
                                                   "again, changed")):
        drain(backend)
    backend.close()
    assert [owned for owned, *_ in sends.made] == [True]


def test_a_call_through_another_http_client_is_not_sent(sends, monkeypatch):
    """LiteLLM sends some calls through its Responses API, with an HTTP client of its own, by the model or the
    request (here a responses/ model, past the check at start): nothing is sent, and the run stops (which check
    stops it depends on the LiteLLM version); other threads send as before."""
    import httpx

    monkeypatch.setattr(ChatAPIBackend, "_check_model", lambda backend: None)
    backend = _start(sends, "openai/responses/gpt-4o")
    backend.submit([request("a")])
    with pytest.raises(RunStopped):
        drain(backend)
    backend.close()
    assert sends.made == []
    with httpx.Client() as client:
        assert client.post("https://api.example.org/v1").status_code == 200
    assert sends.made == [(False, "api.example.org", "/v1")]


def test_another_http_client_does_not_send_within_a_call(monkeypatch):
    """A request of another HTTP client than the backend's, on the thread of a call, is not sent: the run stops,
    naming it."""
    httpx = pytest.importorskip("httpx")

    sent = []
    monkeypatch.setattr(httpx.Client, "_send_single_request", lambda client, request, *args, **kwargs: (
        sent.append(request.url.host), httpx.Response(200, request=request))[1])

    def elsewhere(kwargs):
        with httpx.Client() as client:
            client.post("https://elsewhere.example.org/v1/responses")
        return testing.fake_completion("[[6]]")

    backend, _, _ = started(monkeypatch, elsewhere, workers=1)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match="^LiteLLM would send the call through an HTTP client of its own"):
        drain(backend)
    backend.close()
    assert sent == []


@pytest.mark.parametrize("raised", [None, RuntimeError])
def test_a_call_that_sent_nothing_through_the_backend_client_stops(monkeypatch, raised):
    """A call that returns or fails without a request through the backend's HTTP client (LiteLLM may have sent it
    some other way) gives no reply: the run stops."""
    def elsewhere(kwargs):
        api._CALL.sent = False  # as a call that the client sent past the backend's HTTP client
        if raised is not None:
            raise raised("unreachable")
        return testing.fake_completion("[[6]]")

    backend, _, _ = started(monkeypatch, elsewhere, workers=1)
    backend.submit([request("a")])
    what = "returned" if raised is None else "failed (RuntimeError)"
    with pytest.raises(RunStopped, match=re.escape(f"a call {what} without sending its request through the "
                                                   "backend's HTTP client")):
        drain(backend)
    backend.close()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("model", ["openai/gpt-4o", "azure/gpt-5"])
def test_a_redirect_is_not_followed(sends, model, status):
    """A redirect, to another host or the same, is not followed: the prompt is sent once, to the endpoint shown."""
    sends.respond = lambda request: _response(request, status, headers={
        "Location": "https://elsewhere.example.org/v1/chat/completions"})
    backend = _start(sends, model)
    backend.submit([request("a")])
    with pytest.raises(RunStopped, match=re.escape(f"refused a redirect of the endpoint, HTTP {status}")):
        drain(backend)
    backend.close()
    assert [host for _, host, _ in sends.made] == [urlsplit(backend.endpoint).hostname]


def test_a_request_the_client_does_not_send_is_not_counted(sends):
    """A prompt above --max-tpm is refused by the preflight; sent anyway, the client never sends it: it uses none of
    --max-requests, and the run stops naming the token limit."""
    backend = _start(sends, MODEL, base_url="https://api.example.org/v1", max_requests=1, max_tpm=10, timeout_s=1)
    chat = [{"role": "user", "content": "a" * 100}]
    with pytest.raises(InputError, match=re.escape("1 prompt exceeds --max-tpm (10 tokens; longest prompt about 23)")):
        backend.preflight([chat, [{"role": "user", "content": "a"}]])
    backend.submit([Request(("u", "i"), chat, 1)])
    with pytest.raises(RunStopped, match=re.escape("1 request failed (not sent: a request above --max-tpm")):
        drain(backend)
    backend.close()
    assert sends.made == [] and backend._sent == 0
    named = ChatAPIBackend(MODEL, options(), base_url=URL, max_tpm=10, flags={"max_tpm": "--param max_api_tpm"})
    with pytest.raises(InputError, match=r"exceeds --param max_api_tpm .*: raise --param max_api_tpm$"):
        named.preflight([chat])  # the option of the calling command (flags)


def test_flags_name_only_the_options_of_the_backend():
    """A misspelt parameter in `flags` is refused rather than left to the package's option name."""
    with pytest.raises(ValueError, match="unknown parameters max_tpms"):
        ChatAPIBackend(MODEL, options(), base_url=URL, flags={"max_tpms": "--param max_api_tpm"})


def test_close_closes_the_http_client_once_no_call_is_out(sends):
    """close() closes the backend's HTTP client, at once with no call out, or once the last call is back."""
    backend = _start(sends, MODEL, base_url="https://api.example.org/v1")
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
    backend = _start(sends, MODEL, base_url="https://api.example.org/v1")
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


def test_a_request_to_another_endpoint_is_not_sent(sends):
    """The backend's HTTP client sends a call's request to the endpoint only, and nothing outside a call."""
    import httpx

    backend = _start(sends, MODEL, base_url="https://api.example.org/v1")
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
    backend.close()


@pytest.mark.parametrize("finish, expected", [("stop", "stop"), ("length", "length"), ("error", "error"),
                                              (None, None), ("absent", None)])
def test_real_client_scores_only_a_natural_finish(monkeypatch, loopback_only, real_litellm, finish, expected):
    """LiteLLM makes "stop" of a finish_reason that is "error", null or missing: such a reply, read through the real
    client, gets no score and no profile tags."""
    with chat_server(lambda text: (200, completion("[[6]] [tag]", finish), 0)) as (url, _):
        backend = ChatAPIBackend(MODEL, options(), base_url=url, workers=1, timeout_s=5)
        backend.start()
        backend.submit([request("a")])
        (reply,) = drain(backend)
        backend.close()
    assert reply.finish_reason == expected
    natural = expected == "stop"
    assert tasks.read_score(reply, options(), backend)[0]["score"] == (0.6 if natural else None)
    assert profiles.read_profile(reply, options(), backend)[0]["tags"] == (["tag"] if natural else None)


def test_finish_reasons_of_response_bodies():
    """The endpoint's own reason, from the body of the response, decides LiteLLM's "stop"; without a body of a known
    shape the reason is unknown (None), and no reply is scored."""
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
def test_only_a_natural_end_of_a_reply_is_scored(sends, model, reason, natural):
    """Through LiteLLM's deserializer: a reply gets a score and tags only if the body says it ended on its own."""
    sends.respond = lambda request: _response(request, 200, completion("[[6]]\n[noir, x]", reason))
    backend = _start(sends, model)
    backend.submit([request("a")])
    reply, = drain(backend)
    backend.close()
    score = tasks.read_score(reply, backend.settings, backend)[0]["score"]
    tags = profiles.read_profile(reply, backend.settings, backend)[0]["tags"]
    assert (score, tags) == ((0.6, ["noir", "x"]) if natural else (None, None))


@pytest.mark.parametrize("level", [logging.WARNING, logging.DEBUG])
def test_real_client_logs_no_prompt_or_reply(monkeypatch, caplog, capsys, loopback_only, real_litellm, level):
    """An endpoint error that quotes the prompt, and a reply: neither reaches a log record (message or traceback) or
    the output, at any level; the failure is reported by class and status."""
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    caplog.set_level(level)
    mark = "PRIVATE-REVIEW-MARKER"
    respond = lambda text: (503, failure(text), 0) if "fail" in text else (200, completion(f"[[6]] {mark}"), 0)  # noqa
    with chat_server(respond) as (url, posts):
        backend = ChatAPIBackend(MODEL, options(), base_url=url, workers=1, timeout_s=5)
        backend.start()
        backend.submit([request(f"ok {mark}")])
        (reply,) = drain(backend)
        backend.submit([request(f"fail {mark}")])
        with pytest.raises(RunStopped, match=re.escape("(ServiceUnavailableError, HTTP 503)")):
            drain(backend)
        backend.close()
    out, err = capsys.readouterr()
    assert mark in reply.text and len(posts) == 3
    assert mark not in caplog.text and mark not in out + err
    assert "a request failed (ServiceUnavailableError, HTTP 503); sending it again" in err


@pytest.mark.parametrize("threads", [True, False])  # logging.logThreads: off, records have no thread
def test_records_during_a_call_are_withheld(monkeypatch, caplog, threads):
    """What LiteLLM and the HTTP libraries log on the thread of a call (child loggers, tracebacks and stacks too)
    is withheld, whether or not records carry their thread; the same loggers elsewhere are not, also while a call is
    out."""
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
    backend, _, _ = started(monkeypatch, reply, workers=1)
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


def test_the_client_counts_tokens_by_the_estimate(monkeypatch, caplog):
    """The client's token counts for --max-tpm are the backend's estimate, made without LiteLLM's token counter
    (which logs the messages, on a thread of the client's own)."""
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(token_counter=lambda **kwargs: pytest.fail("used")))
    caplog.set_level(logging.DEBUG)
    backend, _, _ = started(monkeypatch, ok(), workers=1)
    assert backend._client.count_messages_tokens([{"role": "user", "content": "x" * 44}], model=MODEL) == 10
    backend.close()
    assert not caplog.records


def test_real_client_refusals_and_think_tags(monkeypatch, loopback_only, real_litellm):
    """With the real llm_api_client and LiteLLM against a local server: a prompt over the context (vLLM's 400) and
    another 400 settle as refusals after a reply; `<think>` content is split at the last marker."""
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
        backend = ChatAPIBackend(MODEL, found, base_url=url, workers=1, timeout_s=10)
        backend.start()
        backend.submit([request("bad"), request("long"), request("ok")])
        replies = {reply.key[0]: reply for reply in drain(backend)}
        backend.close()
    assert {name: reply.finish_reason for name, reply in replies.items()} == {
        "bad": "error", "long": "error", "ok": "stop"}
    assert tasks.read_score(replies["ok"], found, backend)[0]["score"] == 0.8

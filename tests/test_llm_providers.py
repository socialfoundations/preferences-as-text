"""Tests for API provider routing (Bifrost AI Gateway). The wiring into the package's API backend is tested in
test_experiments.py (test_run_llm_default_backend_wires_the_gateway)."""
import contextlib
import importlib
import json
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from textprefbench.errors import InputError, RunStopped
from textprefbench.llm import api, settings
from textprefbench.llm.backends import Request

from llms_for_md import experiments, llm_providers


@pytest.fixture
def bifrost_env(monkeypatch):
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", "https://gateway.example/openai")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt",))


def set_env(monkeypatch, env: dict) -> None:
    """Set the variables of `env`; None unsets one."""
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


@pytest.mark.parametrize("model, expected", [("bifrost/example-model", "openai/example-model"),
                                             ("azure/gpt-5", "azure/gpt-5"), ("openai/gpt-5", "openai/gpt-5")])
def test_to_litellm_model_name(model, expected):
    assert llm_providers.to_litellm_model_name(model) == expected


# The name of the key's variable, not the key: the backend reads it and makes the client that sends requests.
@pytest.mark.parametrize("model, env, expected", [
    pytest.param("azure/gpt-5", {"BIFROST_KEY": None}, {}, id="non_bifrost_is_empty"),
    pytest.param("bifrost/example-chat", {},
                 {"base_url": "https://gateway.example/openai", "api_key_env": "BIFROST_KEY", "ca_bundle": None},
                 id="bifrost"),
    pytest.param("bifrost/example-chat", {"BIFROST_API_BASE": "https://example.org/v1"},
                 {"base_url": "https://example.org/v1", "api_key_env": "BIFROST_KEY", "ca_bundle": None},
                 id="bifrost_api_base_override"),
])
def test_backend_options(bifrost_env, monkeypatch, model, env, expected):
    set_env(monkeypatch, env)
    assert llm_providers.get_backend_options(model) == expected


@pytest.mark.parametrize("missing", ["BIFROST_API_BASE", "BIFROST_KEY"])
def test_backend_options_bifrost_missing_variable(bifrost_env, monkeypatch, missing):
    monkeypatch.delenv(missing)
    with pytest.raises(InputError, match=missing):
        llm_providers.get_backend_options("bifrost/example-chat")


@pytest.mark.parametrize("ssl_cert_file", [None, "/some/ca-bundle.crt"], ids=["system_store", "env"])
def test_ca_bundle(monkeypatch, tmp_path, ssl_cert_file):
    """SSL_CERT_FILE, else the first system store path that exists."""
    bundle = tmp_path / "ca.crt"
    bundle.write_text("")
    set_env(monkeypatch, {"SSL_CERT_FILE": ssl_cert_file})
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt", str(bundle)))
    assert llm_providers.get_ca_bundle_path() == (ssl_cert_file or str(bundle))


def test_ca_bundle_is_given_to_the_backend(bifrost_env, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    assert llm_providers.get_backend_options("bifrost/example-model")["ca_bundle"] == "/some/ca-bundle.crt"


@pytest.mark.parametrize("api_base, refused", [
    ("http://gateway.example/openai", True),  # plain HTTP to a host that is not local
    ("https://gateway.example/openai?mark=QUERY-MARKER", True),
    ("https://gateway.example/openai", False)])
def test_backend_options_send_nothing_before_the_backend_checks_the_gateway(monkeypatch, caplog, api_base, refused):
    """Making the paper's backend for a model LiteLLM does not know sends no request (no model listing, no key) to
    the gateway, valid or not: only the backend sends, to the URL it has checked, through its own HTTP client."""
    pytest.importorskip("openai")
    sent = []

    def handle(transport, request):
        sent.append(request.url.host)
        return sys.modules[type(request).__module__.partition(".")[0]].Response(
            307, headers={"Location": "https://elsewhere.example/v1/models"}, request=request)

    for name in ("httpx", "httpx2"):  # the HTTP library of older and of newer OpenAI clients
        with contextlib.suppress(ImportError):
            monkeypatch.setattr(importlib.import_module(name).HTTPTransport, "handle_request", handle)
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", api_base)
    caplog.set_level(logging.DEBUG)
    model = "bifrost/model-unknown-to-litellm"
    with pytest.raises(InputError) if refused else contextlib.nullcontext():
        experiments.api_backend(model, settings.load(model, "api"), max_rpm=10, max_tpm=10_000, workers=1,
                                timeout_s=2, max_requests=1)
    assert sent == [] and "QUERY-MARKER" not in caplog.text


def test_gateway_requests_are_sent_once(monkeypatch):
    """Counted at a local gateway: with max_requests=1 the paper's backend sends one POST on a 503, and without a
    limit one resend; a resend of LiteLLM's own (after a 400 on alternating roles) and a redirect are not sent."""
    pytest.importorskip("openai")
    pytest.importorskip("llm_api_client")
    posts, answer = [], {}

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            posts.append((self.server.server_address[1], self.path))
            data = json.dumps({"error": {"message": answer["message"], "type": "server_error"}}).encode()
            self.send_response(answer["status"])
            for name, value in {"Content-Type": "application/json", "Content-Length": str(len(data)),
                                **answer.get("headers", {})}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), Gateway) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    gateway, other = (server.server_address[1] for server in servers)
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", f"http://127.0.0.1:{gateway}/openai")
    moved = {"Location": f"http://127.0.0.1:{other}/openai/chat/completions"}
    try:
        for status, message, headers, limit, sent in [
                (503, "busy", {}, 1, 1), (503, "busy", {}, None, 2),
                (400, "Conversation roles must alternate user/assistant", {}, None, 1),
                (307, "moved", moved, None, 1), (308, "moved", moved, None, 1)]:
            posts.clear()
            answer.update(status=status, message=message, headers=headers)
            backend = experiments.api_backend("bifrost/example-chat", settings.load("openai/example-chat", "api"),
                                              workers=1, max_rpm=500, max_tpm=2_000_000, timeout_s=5,
                                              max_requests=limit)
            backend.start()
            backend.submit([Request(("u", "i"), [{"role": "user", "content": "x"}], 1)])
            with pytest.raises(RunStopped):
                while True:
                    backend.poll()
            backend.close()
            assert posts == [(gateway, "/openai/chat/completions")] * sent
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()

"""Tests for API provider routing (Bifrost AI Gateway). The wiring into the package's API backend is tested in
test_experiments.py (test_run_llm_default_backend_wires_the_gateway)."""
import sys
from unittest.mock import patch, MagicMock

import pytest

from llms_for_md import llm_providers


@pytest.fixture
def mock_openai(monkeypatch):
    """Stub the `openai` module (not installed in CI)."""
    openai_module = MagicMock(name="openai")
    monkeypatch.setitem(sys.modules, "openai", openai_module)
    return openai_module


@pytest.fixture
def bifrost_env(monkeypatch, mock_openai):
    monkeypatch.setenv("BIFROST_KEY", "fake-test-key")
    monkeypatch.setenv("BIFROST_API_BASE", "https://gateway.example/openai")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt",))
    monkeypatch.setattr(llm_providers, "register_model_info_if_unknown", MagicMock())
    return mock_openai


def test_to_litellm_model_name():
    assert llm_providers.to_litellm_model_name("bifrost/example-model") == "openai/example-model"
    assert llm_providers.to_litellm_model_name("azure/gpt-5") == "azure/gpt-5"
    assert llm_providers.to_litellm_model_name("openai/gpt-5") == "openai/gpt-5"


def test_backend_options_non_bifrost_is_empty(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    assert llm_providers.get_backend_options("azure/gpt-5") == {}


def test_backend_options_bifrost(bifrost_env):
    options = llm_providers.get_backend_options("bifrost/example-chat")

    # The name of the key's variable, not the key: the backend reads it and makes the client that sends requests
    assert options == {"base_url": "https://gateway.example/openai", "api_key_env": "BIFROST_KEY", "ca_bundle": None}
    client_kwargs = bifrost_env.OpenAI.call_args.kwargs  # the client that reads the model listing
    assert client_kwargs["base_url"] == "https://gateway.example/openai"
    assert client_kwargs["api_key"] == "fake-test-key"
    assert client_kwargs["max_retries"] == 0
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=True)  # no CA bundle found
    llm_providers.register_model_info_if_unknown.assert_called_once_with(bifrost_env.OpenAI.return_value,
                                                                         "bifrost/example-chat")


def test_backend_options_bifrost_api_base_override(bifrost_env, monkeypatch):
    monkeypatch.setenv("BIFROST_API_BASE", "https://example.org/v1")
    assert llm_providers.get_backend_options("bifrost/example-chat")["base_url"] == "https://example.org/v1"


def test_backend_options_bifrost_missing_api_base(bifrost_env, monkeypatch):
    monkeypatch.delenv("BIFROST_API_BASE", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_API_BASE"):
        llm_providers.get_backend_options("bifrost/example-chat")
    bifrost_env.OpenAI.assert_not_called()


def test_backend_options_bifrost_missing_key(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_KEY"):
        llm_providers.get_backend_options("bifrost/example-model")


def test_ca_bundle_from_system_store(monkeypatch, tmp_path):
    bundle = tmp_path / "ca.crt"
    bundle.write_text("")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(llm_providers, "SYSTEM_CA_BUNDLE_PATHS", ("/nonexistent/ca.crt", str(bundle)))
    assert llm_providers.get_ca_bundle_path() == str(bundle)


def test_ca_bundle_from_env(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    assert llm_providers.get_ca_bundle_path() == "/some/ca-bundle.crt"


def test_ca_bundle_used_for_ssl_verification(bifrost_env, monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", "/some/ca-bundle.crt")
    with patch.object(llm_providers.ssl, "create_default_context") as mock_ssl_context:
        options = llm_providers.get_backend_options("bifrost/example-model")
    mock_ssl_context.assert_called_once_with(cafile="/some/ca-bundle.crt")
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=mock_ssl_context.return_value)
    assert options["ca_bundle"] == "/some/ca-bundle.crt"  # the backend verifies the gateway with it too


@pytest.fixture
def mock_litellm(monkeypatch):
    litellm_module = MagicMock(name="litellm")
    monkeypatch.setitem(sys.modules, "litellm", litellm_module)
    return litellm_module


def _gateway_model(model_id, **info):
    model = MagicMock()
    model.id = model_id
    model.model_extra = info
    return model


def test_register_model_info_skipped_if_known(mock_litellm):
    client = MagicMock()
    llm_providers.register_model_info_if_unknown(client, "bifrost/example-chat")
    mock_litellm.get_model_info.assert_called_once_with("openai/example-chat")
    mock_litellm.register_model.assert_not_called()
    client.with_options.assert_not_called()


def test_register_model_info_from_gateway(mock_litellm):
    mock_litellm.get_model_info.side_effect = Exception("This model isn't mapped yet")
    client = MagicMock()
    client.base_url = "https://bifrost.example/openai/"
    client.with_options.return_value.models.list.return_value = [
        _gateway_model("azure/other-model", max_input_tokens=1, max_output_tokens=1, pricing={}),
        _gateway_model(
            "azure/example-chat", max_input_tokens=10000, max_output_tokens=1000,
            pricing={"prompt": "0.0000020000", "completion": "0.0000100000", "input_cache_read": "0.0000002000"}),
    ]

    llm_providers.register_model_info_if_unknown(client, "bifrost/example-chat")

    client.with_options.assert_called_once_with(base_url="https://bifrost.example/v1")
    mock_litellm.register_model.assert_called_once_with({
        "openai/example-chat": {
            "litellm_provider": "openai",
            "mode": "chat",
            "max_input_tokens": 10000,
            "max_output_tokens": 1000,
            "input_cost_per_token": 2e-06,
            "output_cost_per_token": 1e-05,
            "cache_read_input_token_cost": 2e-07,
        },
    })


def test_register_model_info_failure_only_warns(mock_litellm, caplog):
    mock_litellm.get_model_info.side_effect = Exception("This model isn't mapped yet")
    client = MagicMock()
    client.base_url = "https://bifrost.example/openai"
    client.with_options.return_value.models.list.return_value = []   # model not listed

    llm_providers.register_model_info_if_unknown(client, "bifrost/example-model")

    mock_litellm.register_model.assert_not_called()
    assert "cost tracking will report $0" in caplog.text


def test_gateway_requests_are_sent_once(monkeypatch):
    """Counted at a local gateway: with max_requests=1 the paper's backend sends one POST on a 503, and without a
    limit one resend; a resend of LiteLLM's own (after a 400 on alternating roles) and a redirect are not sent."""
    pytest.importorskip("openai")
    pytest.importorskip("llm_api_client")
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from textprefbench.errors import RunStopped
    from textprefbench.llm import api, settings
    from textprefbench.llm.backends import Request

    from llms_for_md import experiments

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
    monkeypatch.setattr(llm_providers, "register_model_info_if_unknown", MagicMock())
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

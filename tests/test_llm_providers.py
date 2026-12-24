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


def test_provider_call_kwargs_non_bifrost_is_empty(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    assert llm_providers.get_provider_call_kwargs("azure/gpt-5") == {}


def test_provider_call_kwargs_bifrost(bifrost_env):
    kwargs = llm_providers.get_provider_call_kwargs("bifrost/example-chat")

    # Only an OpenAI client is passed: the key must not be a LiteLLM call kwarg (logged at DEBUG)
    assert set(kwargs) == {"client"}
    assert kwargs["client"] is bifrost_env.OpenAI.return_value
    client_kwargs = bifrost_env.OpenAI.call_args.kwargs
    assert client_kwargs["base_url"] == "https://gateway.example/openai"
    assert client_kwargs["api_key"] == "fake-test-key"
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=True)  # no CA bundle found


def test_provider_call_kwargs_bifrost_api_base_override(bifrost_env, monkeypatch):
    monkeypatch.setenv("BIFROST_API_BASE", "https://example.org/v1")
    llm_providers.get_provider_call_kwargs("bifrost/example-chat")
    assert bifrost_env.OpenAI.call_args.kwargs["base_url"] == "https://example.org/v1"


def test_provider_call_kwargs_bifrost_missing_api_base(bifrost_env, monkeypatch):
    monkeypatch.delenv("BIFROST_API_BASE", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_API_BASE"):
        llm_providers.get_provider_call_kwargs("bifrost/example-chat")
    bifrost_env.OpenAI.assert_not_called()


def test_provider_call_kwargs_bifrost_missing_key(monkeypatch):
    monkeypatch.delenv("BIFROST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BIFROST_KEY"):
        llm_providers.get_provider_call_kwargs("bifrost/example-model")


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
        llm_providers.get_provider_call_kwargs("bifrost/example-model")
    mock_ssl_context.assert_called_once_with(cafile="/some/ca-bundle.crt")
    bifrost_env.DefaultHttpxClient.assert_called_once_with(verify=mock_ssl_context.return_value)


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

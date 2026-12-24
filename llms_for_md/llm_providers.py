"""API provider routing for LLM model names.

Model names are passed to LiteLLM as-is, except for the ``bifrost/`` prefix,
which routes requests through a Bifrost AI gateway (an OpenAI-compatible
proxy in front of several providers).

Usage: set ``model_name="bifrost/<model>"`` (or any model listed by the
gateway's ``/v1/models`` endpoint, without its ``azure/`` prefix). Requests are
sent to LiteLLM as ``openai/<model>``, with the gateway as the base URL of the
package's API backend, which makes the HTTP client that sends them.

Environment variables:
- ``BIFROST_KEY`` (required): the gateway's virtual key.
- ``BIFROST_API_BASE`` (required): URL of the gateway's OpenAI-compatible
  endpoint, e.g. ``https://gateway.example/openai``.
- ``SSL_CERT_FILE`` (optional): CA bundle to verify the gateway with. By
  default the first existing OS CA bundle in ``SYSTEM_CA_BUNDLE_PATHS`` is
  used.
"""
import logging
import os
import ssl

BIFROST_PREFIX = "bifrost/"
BIFROST_KEY_ENV_VAR = "BIFROST_KEY"
BIFROST_API_BASE_ENV_VAR = "BIFROST_API_BASE"

SYSTEM_CA_BUNDLE_PATHS = (
    "/etc/ssl/certs/ca-certificates.crt",       # Debian/Ubuntu
    "/etc/pki/tls/certs/ca-bundle.crt",         # RedHat/Fedora
    "/var/lib/ca-certificates/ca-bundle.pem",   # SUSE
)


def is_bifrost_model(model_name: str) -> bool:
    """Whether the model should be served through the Bifrost AI Gateway."""
    return model_name.startswith(BIFROST_PREFIX)


def to_litellm_model_name(model_name: str) -> str:
    """Map a model name to the name LiteLLM should receive.

    ``bifrost/<model>`` -> ``openai/<model>`` (OpenAI-compatible endpoint);
    any other name is returned unchanged.
    """
    if is_bifrost_model(model_name):
        return "openai/" + model_name[len(BIFROST_PREFIX):]
    return model_name


def get_ca_bundle_path() -> str | None:
    """CA bundle to verify the gateway with: ``SSL_CERT_FILE``, else the OS CA store."""
    if os.environ.get("SSL_CERT_FILE"):
        return os.environ["SSL_CERT_FILE"]
    for path in SYSTEM_CA_BUNDLE_PATHS:
        if os.path.exists(path):
            return path
    logging.getLogger(__name__).warning(
        "No system CA bundle found and SSL_CERT_FILE is unset; Bifrost requests may fail SSL verification.")
    return None


def get_backend_options(model_name: str) -> dict:
    """Extra options of the package's ChatAPIBackend for this model.

    For Bifrost models: the gateway as ``base_url``, the variable that holds its
    key as ``api_key_env`` (the key itself never enters a call argument, the API
    client's history or a result file) and the CA bundle that verifies it as
    ``ca_bundle``. The backend makes the HTTP client, which sends each request
    once and only to the gateway; a failed request is resent by the backend,
    within ``max_requests``.
    """
    if not is_bifrost_model(model_name):
        return {}

    api_key = os.environ.get(BIFROST_KEY_ENV_VAR)
    if not api_key:
        raise RuntimeError(
            f"Model '{model_name}' requires the '{BIFROST_KEY_ENV_VAR}' environment variable "
            f"(set it in the repo's .env file).")
    api_base = os.environ.get(BIFROST_API_BASE_ENV_VAR)
    if not api_base:
        raise RuntimeError(
            f"Model '{model_name}' requires the '{BIFROST_API_BASE_ENV_VAR}' environment variable: the URL of "
            f"the gateway's OpenAI-compatible endpoint.")

    import openai  # heavy optional dependency; only needed for Bifrost models

    ca_bundle_path = get_ca_bundle_path()
    verify = ssl.create_default_context(cafile=ca_bundle_path) if ca_bundle_path else True
    metadata = openai.OpenAI(base_url=api_base, api_key=api_key,  # reads the model listing only, no prompt
                             http_client=openai.DefaultHttpxClient(verify=verify), max_retries=0)
    register_model_info_if_unknown(metadata, model_name)
    return {"base_url": api_base, "api_key_env": BIFROST_KEY_ENV_VAR, "ca_bundle": ca_bundle_path}


def register_model_info_if_unknown(client, model_name: str) -> None:
    """Register the model's context size and pricing with LiteLLM, if LiteLLM lacks them.

    Newer models may only be in LiteLLM's *remote* model-cost map,
    fetched at import time. Without it, cost tracking silently reports $0 and
    prompts are truncated to a 100k-token fallback context. In that case, the
    metadata is fetched from the gateway's ``/v1/models`` endpoint instead.
    """
    import litellm

    litellm_model_name = to_litellm_model_name(model_name)
    try:
        litellm.get_model_info(litellm_model_name)
        return
    except Exception:
        pass

    logger = logging.getLogger(__name__)
    model = model_name[len(BIFROST_PREFIX):]
    try:
        # The model listing with metadata lives at <gateway>/v1/models, not under /openai
        gateway_root = str(client.base_url).rstrip("/").removesuffix("/openai").removesuffix("/v1")
        listed_models = client.with_options(base_url=f"{gateway_root}/v1").models.list()
        info = next(m.model_extra for m in listed_models if m.id.split("/")[-1] == model)
        pricing = info["pricing"]
        litellm.register_model({
            litellm_model_name: {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_input_tokens": int(info["max_input_tokens"]),
                "max_output_tokens": int(info["max_output_tokens"]),
                "input_cost_per_token": float(pricing["prompt"]),
                "output_cost_per_token": float(pricing["completion"]),
                **({"cache_read_input_token_cost": float(pricing["input_cache_read"])}
                   if "input_cache_read" in pricing else {}),
            },
        })
        logger.info(f"Registered model info for '{litellm_model_name}' from the Bifrost gateway.")
    except Exception as e:
        logger.warning(
            f"LiteLLM has no model info for '{litellm_model_name}' and fetching it from the Bifrost gateway "
            f"failed ({type(e).__name__}). API cost tracking will report $0 and prompts will be "
            f"truncated to the fallback context size.")

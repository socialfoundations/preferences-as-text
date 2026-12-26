"""Route `bifrost/<model>` names through the Bifrost AI gateway; other names go to LiteLLM unchanged.

| Variable | Needed | Meaning |
|---|---|---|
| `BIFROST_KEY` | required | the gateway's virtual key |
| `BIFROST_API_BASE` | required | URL of its OpenAI-compatible endpoint, e.g. `https://gateway.example/openai` |
| `SSL_CERT_FILE` | optional | CA bundle that verifies it (default: the first of `SYSTEM_CA_BUNDLE_PATHS`) |

This module sends nothing itself: the package's API backend checks the URL and makes the HTTP client.
"""
import logging
import os

from textprefbench.errors import InputError

BIFROST_PREFIX = "bifrost/"
BIFROST_KEY_ENV_VAR = "BIFROST_KEY"
BIFROST_API_BASE_ENV_VAR = "BIFROST_API_BASE"

SYSTEM_CA_BUNDLE_PATHS = (
    "/etc/ssl/certs/ca-certificates.crt",       # Debian/Ubuntu
    "/etc/pki/tls/certs/ca-bundle.crt",         # RedHat/Fedora
    "/var/lib/ca-certificates/ca-bundle.pem",   # SUSE
)


def to_litellm_model_name(model_name: str) -> str:
    """`bifrost/<model>` -> `openai/<model>` (the gateway's OpenAI-compatible endpoint); other names unchanged."""
    if model_name.startswith(BIFROST_PREFIX):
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
    """Extra ChatAPIBackend options of a Bifrost model: `base_url`, `ca_bundle` and the key's variable name as
    `api_key_env` (the key itself never enters a call argument, the client's history or a result file)."""
    if not model_name.startswith(BIFROST_PREFIX):
        return {}

    api_key = os.environ.get(BIFROST_KEY_ENV_VAR)
    if not api_key:
        raise InputError(
            f"Model '{model_name}' requires the '{BIFROST_KEY_ENV_VAR}' environment variable "
            f"(set it in the repo's .env file).")
    api_base = os.environ.get(BIFROST_API_BASE_ENV_VAR)
    if not api_base:
        raise InputError(
            f"Model '{model_name}' requires the '{BIFROST_API_BASE_ENV_VAR}' environment variable: the URL of "
            f"the gateway's OpenAI-compatible endpoint.")

    return {"base_url": api_base, "api_key_env": BIFROST_KEY_ENV_VAR, "ca_bundle": get_ca_bundle_path()}

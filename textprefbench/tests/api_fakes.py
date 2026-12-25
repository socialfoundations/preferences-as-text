"""Stand-ins shared by the tests of the API backend and of own profiles: a fake `llm_api_client` module around
`testing.FakeAPIClient`, and runs of one task through the runner."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from types import ModuleType, SimpleNamespace

from llm_fakes import shard_folder

from textprefbench import testing
from textprefbench.llm import api, runner

KEY = "sk-test-0123456789abcdef"  # a fake API key: must appear nowhere but in the call arguments
URL = "http://localhost:8000/v1"
CLIENT = SimpleNamespace(name="the provider client")  # what a stand-in backend binds as `client` (it sends nothing)


def install_api(monkeypatch, replies) -> SimpleNamespace:
    """Put a fake `llm_api_client` in sys.modules whose APIClient is a FakeAPIClient answering with
    `replies(kwargs)` (a response, None or an exception = a failed call). Failed requests are sent again at once.
    Returns a record: `clients` (each made client, with its constructor arguments in `client.options`). The
    backend binds CLIENT as the provider client, so that no HTTP client or provider library is needed, and KEY is
    the key of OpenAI's own endpoint."""
    record = SimpleNamespace(clients=[])

    def make(**options):
        client = testing.FakeAPIClient(replies)
        client.options = options
        record.clients.append(client)
        return client

    module = ModuleType("llm_api_client")
    module.APIClient = make
    monkeypatch.setitem(sys.modules, "llm_api_client", module)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(api.ChatAPIBackend, "_provider_client", lambda backend, bound: CLIENT)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    return record


def user_text(kwargs: dict) -> str:
    """The user message of a request."""
    return kwargs["messages"][-1]["content"]


def run_task(bench, out, dataset, split, task, factory, *, backend, model, options, max_users, shard=(0, 1),
             attempts=5, own_profiles=None):
    """Run one shard of a task (score or profile) through runner.run with the backend `factory()`; returns its
    RunFolder (`shard_folder`)."""
    folder = shard_folder(bench, out, dataset, split, task, backend=backend, model=model, options=options,
                          max_users=max_users, shard=shard, attempts=attempts, own_profiles=own_profiles)
    runner.run([(task, folder)], factory, options)
    return folder


def script_env(drop=(), **values) -> dict:
    """The environment of a subprocess of a test: this one without the variables `drop` names (in any case), with
    LiteLLM's local cost map, this process's sys.path (the package and the test modules) and `values`."""
    dropped = {name.lower() for name in drop}
    env = {key: value for key, value in os.environ.items() if key.lower() not in dropped}
    return {**env, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONPATH": os.pathsep.join(sys.path), **values}


def run_script(tmp_path, code: str, drop=(), **values) -> subprocess.CompletedProcess:
    """Run `code` (dedented) as a script in the environment `script_env(drop, **values)`; its output as text."""
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(code))
    return subprocess.run([sys.executable, str(script)], env=script_env(drop, **values), capture_output=True,
                          text=True, timeout=120)

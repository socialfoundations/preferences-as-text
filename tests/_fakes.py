"""Stand-ins and checks shared by the paper's tests: a fake `llm_api_client`, a selection's SUMMARY.md, a clone of
the repository and operating-system errors."""
from __future__ import annotations

import errno
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from textprefbench import testing
from textprefbench.llm import api

from llms_for_md import llm_providers

# The endpoint of azure/ models: the requests of the fake clients go nowhere.
AZURE = {"AZURE_API_BASE": "https://resource.example.org", "AZURE_API_VERSION": "2025-01-01",
         "AZURE_API_KEY": "fake-azure-key"}
GATEWAY = {"base_url": "https://gateway.example.org/openai", "api_key_env": "BIFROST_KEY"}


def install_api(monkeypatch, reply, *, provider_client=None, options: dict | None = None,
                asked: list | None = None) -> SimpleNamespace:
    """Install a fake `llm_api_client` whose clients answer with `reply(kwargs)` (a completion) and keep their
    options, with an Azure endpoint and no retry delay; the backend binds `provider_client` (None: nothing is sent).
    With `options`, `llm_providers.get_backend_options` returns them for bifrost/ models ({} for others) and appends
    each model name to `asked`. Returns `clients` (each with `.options` and `.requests`) and `called` (the kwargs
    that reached `reply`, after the backend bound them)."""
    fake = SimpleNamespace(clients=[], called=[])

    def answer(kwargs: dict):
        fake.called.append(kwargs)
        return reply(kwargs)

    def make(**client_options):
        fake.clients.append(testing.FakeAPIClient(answer))
        fake.clients[-1].options = client_options
        return fake.clients[-1]

    def backend_options(name: str) -> dict:
        if asked is not None:
            asked.append(name)
        return dict(options) if name.startswith("bifrost/") else {}

    module = ModuleType("llm_api_client")
    module.APIClient = make
    monkeypatch.setitem(sys.modules, "llm_api_client", module)
    monkeypatch.setattr(api, "RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(api.ChatAPIBackend, "_provider_client", lambda backend, bound: provider_client)
    if options is not None:
        monkeypatch.setattr(llm_providers, "get_backend_options", backend_options)
    for name, value in AZURE.items():
        monkeypatch.setenv(name, value)
    return fake


def selection(rows) -> str:
    """The '## Run Directories' table of a selection's SUMMARY.md: `(model, validation run, test run)` rows, None
    for no run."""
    cells = ["## Run Directories", "", "| Model | Validation | Test |", "| --- | --- | --- |"]
    cells += [f"| {model} | " + " | ".join("-" if run is None else f"`{run}`" for run in runs) + " |"
              for model, *runs in rows]
    return "\n".join(cells) + "\n"


def write_selection(folder: Path, rows) -> None:
    (folder / "SUMMARY.md").write_text(selection(rows))


def make_clone(root: Path) -> Path:
    """A git work tree that passes for a clone of the repository, ignoring data/ and results/ as its .gitignore."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "textprefbench").mkdir(parents=True)
    (root / "textprefbench" / "pyproject.toml").write_text("")
    (root / ".gitignore").write_text("/data/\n/results/\n")
    return root


def os_error(code: str, path) -> OSError:
    """The OSError of errno name `code` (ENOSPC, EACCES, EIO) at `path`."""
    return OSError(getattr(errno, code), os.strerror(getattr(errno, code)), str(path))


def assert_one_error_line(err: str) -> None:
    """An operating-system error is one 'error: ' line, without a traceback."""
    assert [line[:7] for line in err.splitlines() if "Errno" in line] == ["error: "] and "Traceback" not in err, err

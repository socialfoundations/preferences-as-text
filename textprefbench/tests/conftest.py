"""Shared fixtures, and the markers of tests that need resources outside the repository.

A marked test is skipped when its resource is missing. TEXTPREFBENCH_REQUIRE names the resources a CI job must
have, comma-separated (e.g. `benchmark` or `benchmark,equivalence`): a missing one fails its tests instead of
skipping them. `1` stands for `benchmark,equivalence`, the resources CI provides; `private` and `gpu` are never in CI.

Tests marked `benchmark` run offline (HF_HUB_OFFLINE=1): they never fetch a missing file into the user's cache.

The markers are registered here (`RESOURCES`), so they are known also when pytest runs from the repository root with
another configuration file.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import sys
from pathlib import Path

import fakes
import pytest
from link_fixtures import linking, review_digests  # noqa: F401 (fixtures)

from textprefbench import hub


def _directory(variable: str, needs: str | None = None) -> Path | None:
    value = os.environ.get(variable)
    if not value or not Path(value).is_dir() or (needs and not (Path(value) / needs).exists()):
        return None
    return Path(value)


def _benchmark_data() -> Path | None:
    if root := os.environ.get("TEXTPREFBENCH_DATA"):
        return _complete(Path(root).resolve())
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    cached = try_to_load_from_cache(hub.REPO_ID, "MANIFEST.json", revision=hub.TESTED_REVISION, repo_type="dataset")
    return _complete(Path(cached).parent) if isinstance(cached, str) else None


@functools.cache
def _complete(root: Path) -> Path | None:
    """`root` if it holds every file of every part (core, baselines, linking) that its MANIFEST.json lists: the
    marked tests read the core tables, the weights, the predictions and the linking code."""
    try:
        files = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if any(hub.part_of(rel) is not None and not (root / rel).is_file() for rel in files):
        return None
    return root


CI_RESOURCES = ("benchmark", "equivalence")  # what TEXTPREFBENCH_REQUIRE=1 stands for

# marker: (finder of its resource, what the marked tests need, how to provide it)
RESOURCES = {
    "benchmark": (_benchmark_data, "every part of the benchmark download ($TEXTPREFBENCH_DATA or the Hugging Face "
                                   "cache at the tested revision)",
                  "set TEXTPREFBENCH_DATA to a download of every part (`textprefbench download --include all "
                  "--local-dir DIR`)"),
    "equivalence": (lambda: _directory("TEXTPREFBENCH_OLD_CODE", "llms_for_md"),
                    "a checkout of the tag paper-reproduction ($TEXTPREFBENCH_OLD_CODE)",
                    "set TEXTPREFBENCH_OLD_CODE to a checkout of the tag paper-reproduction"),
    "private": (lambda: _directory("TEXTPREFBENCH_V2", "MANIFEST.json"),
                "the private full rebuild ($TEXTPREFBENCH_V2); digests and counts only",
                "set TEXTPREFBENCH_V2 to the private full rebuild"),
    "gpu": (lambda: Path("/") if os.environ.get("TEXTPREFBENCH_GPU") == "1" else None,
            "a GPU and vLLM ($TEXTPREFBENCH_GPU=1); never in CI", "set TEXTPREFBENCH_GPU=1"),
}


def required() -> set[str]:
    """The resources named by TEXTPREFBENCH_REQUIRE."""
    names = {name.strip() for name in os.environ.get("TEXTPREFBENCH_REQUIRE", "").split(",")} - {"", "0"}
    if "1" in names:
        names = names - {"1"} | set(CI_RESOURCES)
    if unknown := sorted(names - set(RESOURCES)):
        raise pytest.UsageError(f"TEXTPREFBENCH_REQUIRE: unknown resource {', '.join(unknown)}; "
                                f"use names of {', '.join(RESOURCES)}")
    return names


def pytest_configure(config: pytest.Config) -> None:
    for name, (_, needs, _) in RESOURCES.items():
        config.addinivalue_line("markers", f"{name}: needs {needs}")
    config.addinivalue_line("markers", "needs_file_modes: needs POSIX file modes that bind this user (not root)")
    required()  # a typo in TEXTPREFBENCH_REQUIRE stops the run at once


def _resource(name: str) -> Path:
    found, _, how = RESOURCES[name]
    path = found()
    if path is None:
        message = f"needs the {name} resource: {how}"
        if name in required():
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    return path


_PATCH = pytest.StashKey[pytest.MonkeyPatch]()


def pytest_runtest_setup(item: pytest.Item) -> None:
    for name in RESOURCES:
        if item.get_closest_marker(name):
            _resource(name)
    # before the fixtures, so never with a geteuid a test patches
    if item.get_closest_marker("needs_file_modes") and (sys.platform == "win32" or os.geteuid() == 0):
        pytest.skip("needs POSIX file modes that bind this user (not root)")
    if item.get_closest_marker("benchmark"):  # before the fixtures: a Benchmark reads HF_HUB_OFFLINE when made
        item.stash[_PATCH] = patch = pytest.MonkeyPatch()
        patch.setenv("HF_HUB_OFFLINE", "1")


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item: pytest.Item) -> None:
    if _PATCH in item.stash:
        item.stash[_PATCH].undo()


@pytest.fixture(scope="session")
def benchmark_root() -> Path:
    """The real benchmark download (read only)."""
    return _resource("benchmark")


@pytest.fixture(scope="session")
def old_code() -> Path:
    """A checkout of the tag paper-reproduction (read only)."""
    return _resource("equivalence")


@pytest.fixture(scope="session")
def v2_root() -> Path:
    """The private full rebuild (read only; print digests and counts only)."""
    return _resource("private")


@pytest.fixture(scope="session")
def raw_root() -> Path:
    """The upstream JSON Lines files ($TEXTPREFBENCH_RAW, with amazon/ and goodreads/; read only)."""
    value = os.environ.get("TEXTPREFBENCH_RAW")
    if not value or not Path(value).is_dir():
        message = "needs TEXTPREFBENCH_RAW: a folder with the upstream JSON Lines files in amazon/ and goodreads/"
        if "private" in required():
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    return Path(value)


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The download of the command-line tests: a fake one whose link output (`fakes.linked_dir`) has reference
    digests (`cli_fakes.make_download`), one per test module. Read only: a module that writes into it overrides it."""
    from cli_fakes import make_download

    return make_download(tmp_path_factory.mktemp("cli") / "bench")


@pytest.fixture(scope="session")
def fake_benchmark(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A synthetic download with baselines files, and a link output next to it (`fake_linked`). Read only: tests
    that write use `fake_benchmark_copy`."""
    return fakes.make_dataset_dir(tmp_path_factory.mktemp("fake") / "bench", linked=True)


@pytest.fixture(scope="session")
def fake_linked(fake_benchmark: Path) -> Path:
    """The link output of `fake_benchmark` (`fakes.linked_dir`, outside the download). Read only."""
    return fakes.linked_dir(fake_benchmark)


@pytest.fixture
def fake_benchmark_copy(fake_benchmark: Path, fake_linked: Path, tmp_path: Path) -> Path:
    """A private copy of `fake_benchmark`, free to modify; its link output is copied to `fakes.linked_dir` of it."""
    copy = Path(shutil.copytree(fake_benchmark, tmp_path / "bench"))
    shutil.copytree(fake_linked, fakes.linked_dir(copy))
    return copy


@pytest.fixture(scope="session")
def source_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A dataset directory as one built from source data (`fakes.make_source_dir`, one Amazon and one Goodreads
    dataset), made from a download of its own. Read only."""
    root = tmp_path_factory.mktemp("source")
    bench = fakes.make_dataset_dir(root / "bench", linked=True)
    return fakes.make_source_dir(root / "source", bench, datasets=("amazon_x", "goodreads_x"))


@pytest.fixture
def fresh_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fits are memoised per process: a test that uses this starts without them."""
    import collections

    from textprefbench import baselines
    from textprefbench.models import als

    monkeypatch.setattr(baselines, "_memo", collections.OrderedDict())
    monkeypatch.setattr(als, "_pool_models", {})


@pytest.fixture
def readonly_dir(tmp_path: Path):
    """(a folder of mode 0555, whether the mode binds this user: not root); writable again after the test."""
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        yield folder, not os.access(folder, os.W_OK)
    finally:
        folder.chmod(0o755)


@pytest.fixture
def linked_bench(fake_benchmark_copy: Path):
    """`fake_benchmark_copy` with its link output, whose tables get reference digests (fakes.reference_link_output)."""
    from textprefbench import data

    return data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))


PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
LOOPBACK = "127.0.0.1,localhost,::1"


def _forget_http_clients() -> None:
    """Drop the HTTP clients that urllib and LiteLLM keep between calls: each read the proxy variables when built."""
    import urllib.request

    urllib.request.install_opener(None)
    litellm = sys.modules.get("litellm")
    cache = getattr(litellm, "in_memory_llm_clients_cache", None)
    if cache is not None and hasattr(cache, "flush_cache"):
        cache.flush_cache()


@pytest.fixture(params=["direct", "behind a proxy"])
def proxied(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """The test runs twice: as the environment is, and behind an HTTP proxy that answers 403 to everything and whose
    no_proxy does not cover 127.0.0.1 (as on compute nodes where no_proxy=localnet). A request that reaches that proxy
    fails the test: it would have left the machine (with its headers) on such a node."""
    if request.param == "direct":
        yield None
        return
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    reached = []

    class Refuse(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _refuse(self):
            reached.append(f"{self.command} {self.path}")
            self.send_response(403)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_HEAD = do_CONNECT = _refuse

    proxy = ThreadingHTTPServer(("127.0.0.1", 0), Refuse)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{proxy.server_address[1]}"
    for name in PROXY_VARIABLES:
        monkeypatch.setenv(name, url)
    monkeypatch.setenv("no_proxy", "localnet")
    monkeypatch.setenv("NO_PROXY", "localnet")
    _forget_http_clients()
    yield url
    _forget_http_clients()
    proxy.shutdown()
    proxy.server_close()
    if reached:
        pytest.fail(f"{len(reached)} requests went to the HTTP proxy instead of the local test server (use the "
                    f"loopback_only fixture): {reached[:3]}")


@pytest.fixture
def loopback_only(proxied, monkeypatch: pytest.MonkeyPatch) -> None:
    """Requests to a test server on this machine go to it directly, whatever proxy the environment names (also in
    subprocesses started with os.environ): no proxy variables, NO_PROXY for the loopback addresses."""
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", LOOPBACK)
    monkeypatch.setenv("no_proxy", LOOPBACK)

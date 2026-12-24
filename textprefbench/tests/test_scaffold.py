"""The package skeleton: imports, the command registry, exit codes, optional dependencies, argument types."""
import argparse
import ast
import errno
import importlib
import json
import os
import pkgutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import textprefbench
from textprefbench import cli, errors, hub
from textprefbench.cli import _common

SRC = Path(textprefbench.__file__).parent


def run_python(code: str) -> str:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(SRC.parent), os.environ.get("PYTHONPATH", "")])}
    return subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env).stdout


def test_every_module_imports():
    names = [info.name for info in pkgutil.walk_packages([str(SRC)], "textprefbench.")
             if info.name != "textprefbench.__main__"]
    assert len(names) > 40
    for name in names:
        importlib.import_module(name)


def test_imports_never_depend_on_sys_path_order():
    """The scripts the package replaces were imported through sys.path (`from evaluate import evaluate` loaded the
    benchmark's evaluate.py, or the Hugging Face `evaluate` library when that came first). The package imports no
    top-level module of the benchmark's scripts, nor a `utils`, and never changes sys.path."""
    script_modules = {"evaluate", "baselines", "linking", "link", "common", "text_llm", "reproduce", "utils"}
    for path in sorted(SRC.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                tops = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                tops = {node.module.split(".")[0]}
            else:
                tops = set()
            assert not tops & script_modules, f"{path.relative_to(SRC)}:{node.lineno} imports {tops}"
            if isinstance(node, ast.Attribute) and node.attr == "path":
                assert not (isinstance(node.value, ast.Name) and node.value.id == "sys"), \
                    f"{path.relative_to(SRC)}:{node.lineno} uses sys.path"


def test_import_is_light():
    loaded = json.loads(run_python("import sys, textprefbench; import json; print(json.dumps(sorted(sys.modules)))"))
    heavy = {"numpy", "pandas", "pyarrow", "huggingface_hub", "scipy", "sklearn", "torch", "vllm", "duckdb"}
    assert not heavy & set(loaded)


def test_lazy_names():
    from textprefbench import data, metrics

    assert textprefbench.Benchmark is data.Benchmark and textprefbench.load is data.load
    assert textprefbench.evaluate is metrics.evaluate and textprefbench.summarise is metrics.summarise
    assert textprefbench.DATASETS[0] == "amazon_movies_tv" and textprefbench.SPLITS == ("test", "train")
    assert {"Benchmark", "load", "evaluate", "summarise", "__version__"} <= set(dir(textprefbench))
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        textprefbench.nothing


def test_package_data_is_present():
    for name in ("known_manifests.json", "link_reference.json"):
        assert json.loads((SRC / "resources" / name).read_text())["format"] == 1


# --- command line --------------------------------------------------------------------------------------------------


def test_version_and_help(capsys):
    assert cli.main(["--version"]) == 0
    out = capsys.readouterr().out
    assert textprefbench.__version__ in out and hub.TESTED_REVISION in out
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert all(command in out for command in cli.COMMANDS)
    assert cli.main([]) == 2 and cli.main(["unknown"]) == 2


def test_help_imports_no_command_module():
    loaded = run_python("import sys, contextlib, io\nfrom textprefbench import cli\n"
                        "with contextlib.redirect_stdout(io.StringIO()): cli.main(['--help'])\n"
                        "print(sorted(m for m in sys.modules if m.startswith('textprefbench.cli.')))")
    assert loaded.strip() == "[]"


@pytest.mark.parametrize("command", list(cli.COMMANDS))
def test_every_command_has_help(command, capsys):
    assert cli.main([command, "--help"]) == 0
    assert f"usage: textprefbench {command}" in capsys.readouterr().out


def test_python_m():
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    result = subprocess.run([sys.executable, "-m", "textprefbench", "--version"], capture_output=True, text=True,
                            env=env)
    assert result.returncode == 0 and textprefbench.__version__ in result.stdout


@pytest.fixture
def command(monkeypatch):
    """Let `textprefbench download` run `behaviour(args)`."""
    from textprefbench.cli import data

    def install(behaviour):
        monkeypatch.setattr(data, "configure", lambda name, parser: parser.set_defaults(handler=behaviour))

    return install


@pytest.mark.parametrize("raised, code, message", [
    (errors.InputError("use --data"), 2, "textprefbench: error: use --data\n"),
    (errors.IntegrityError("x differs"), 2, "textprefbench: error: x differs\n"),
    (errors.MissingExtra("pip install x"), 2, "textprefbench: error: pip install x\n"),
    (errors.Incomplete("2 shards missing"), 2, "textprefbench: error: 2 shards missing\n"),
    (errors.RunStopped("endpoint failed"), 3, "textprefbench: stopped: endpoint failed\n"),
    (KeyboardInterrupt(), 3, "textprefbench: stopped; saved work is kept: rerun the command to resume\n"),
    (OSError(errno.EIO, "Input/output error", "/x/a.jsonl"), 74,
     "textprefbench: system error: [Errno 5] Input/output error: '/x/a.jsonl'; fix its cause and rerun the command\n"),
])
def test_exit_codes_of_errors(command, capsys, raised, code, message):
    def handler(args):
        raise raised

    command(handler)
    assert cli.main(["download"]) == code
    assert capsys.readouterr().err == message


@pytest.mark.parametrize("number, path, code", [
    (errno.ENOSPC, "/elsewhere/a", 3), (errno.EDQUOT, "/d/x/a", 3),  # a full disk or quota anywhere: a rerun resumes
    (errno.EACCES, "/d/x/a", 2), (errno.EROFS, "/d", 2), (errno.ENOTDIR, "/d/x", 2),  # the destination: fix it
    (errno.EEXIST, "/", 2), (errno.EACCES, "/.d.0a1b.tmp", 2),  # a parent of it, a temporary file next to it
    (errno.EACCES, "/dx", 74), (errno.EIO, "/d/x/a", 74),  # elsewhere, or another error: a system error
])
def test_exit_codes_of_system_errors_at_destinations(monkeypatch, capsys, number, path, code):
    """The exit contract for failed system calls: 3 for a full disk or quota, 2 for a destination (here --local-dir)
    that cannot be written or is not a valid path, 74 otherwise."""
    from textprefbench.cli import data

    def handler(args):
        raise OSError(number, os.strerror(number), path)

    def configure(name, parser):
        parser.add_argument("--local-dir")
        parser.set_defaults(handler=handler)

    monkeypatch.setattr(data, "configure", configure)
    assert cli.main(["download", "--local-dir", "/d"]) == code
    err = capsys.readouterr().err
    assert err.startswith({3: "textprefbench: stopped: cannot write ", 2: "textprefbench: error: cannot write ",
                           74: "textprefbench: system error: "}[code]), err


def test_a_read_only_out_is_not_a_destination(monkeypatch, capsys):
    """A command that only reads its --out (link verify, tune collect) prints a failure to read it as a system
    error, not as a destination to choose again."""
    from textprefbench.cli import data

    def handler(args):
        raise OSError(errno.EACCES, os.strerror(errno.EACCES), "/d/x")

    def configure(name, parser):
        parser.add_argument("--out")
        parser.set_defaults(handler=handler, read_only=("out",))

    monkeypatch.setattr(data, "configure", configure)
    assert cli.main(["download", "--out", "/d"]) == 74
    assert capsys.readouterr().err.startswith("textprefbench: system error: ")


def test_unexpected_exception_is_a_bug(command, capsys):
    command(lambda args: 1 / 0)
    assert cli.main(["download"]) == 70
    err = capsys.readouterr().err
    assert "ZeroDivisionError" in err and "a bug" in err


def test_handler_codes(command):
    command(lambda args: None)
    assert cli.main(["download"]) == 0
    command(lambda args: 1)
    assert cli.main(["download"]) == 1


@pytest.mark.parametrize("command, handled", [
    ("run", True), ("profile", True), ("link", True), ("download", True), ("tags", True), ("tune", True),
    ("baselines", True), ("evaluate", False), ("preview", False)])
def test_sigterm_handler_only_while_a_command_that_writes_runs(monkeypatch, command, handled):
    """Commands that hold locks or write partial files (a link output, extracted upstream files, a download) exit
    through their `finally` blocks on SIGTERM; the others keep the default action."""
    import importlib

    seen = []
    module = importlib.import_module(f"textprefbench.cli.{cli.COMMANDS[command][0]}")
    monkeypatch.setattr(module, "configure", lambda name, parser: parser.set_defaults(
        handler=lambda args: seen.append(signal.getsignal(signal.SIGTERM))))
    before = signal.getsignal(signal.SIGTERM)
    assert cli.main([command]) == 0
    assert (seen[0] is not before) is handled
    assert signal.getsignal(signal.SIGTERM) is before


def test_sigterm_exits_with_3_through_finally(tmp_path):
    code = ("import os, signal, sys\nfrom textprefbench import cli\nfrom textprefbench.cli import llm\n"
            "def handler(args):\n    try:\n        os.kill(os.getpid(), signal.SIGTERM)\n"
            f"    finally:\n        open({str(tmp_path / 'released')!r}, 'w').close()\n"
            "llm.configure = lambda name, parser: parser.set_defaults(handler=handler)\n"
            "sys.exit(cli.main(['run']))\n")
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 3 and "SIGTERM" in result.stderr
    assert (tmp_path / "released").exists()


def test_second_sigterm_does_not_abort_cleanup(tmp_path):
    code = ("import os, signal, sys\nfrom textprefbench import cli\nfrom textprefbench.cli import llm\n"
            "def handler(args):\n    try:\n        os.kill(os.getpid(), signal.SIGTERM)\n"
            "    finally:\n        os.kill(os.getpid(), signal.SIGTERM)\n"
            f"        open({str(tmp_path / 'released')!r}, 'w').close()\n"
            "llm.configure = lambda name, parser: parser.set_defaults(handler=handler)\n"
            "try:\n    sys.exit(cli.main(['run']))\n"
            "finally:\n    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL\n")
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert result.returncode == 3 and result.stderr.count("stopped by SIGTERM") == 1
    assert (tmp_path / "released").exists()


# --- errors.require ------------------------------------------------------------------------------------------------


def test_require(tmp_path, monkeypatch):
    assert errors.require("json", "test") is json
    with pytest.raises(errors.MissingExtra, match=r"pip install '\./textprefbench\[vllm\]'") as caught:
        errors.require("vllm_not_installed_here.sub", "vllm")
    assert isinstance(caught.value, ImportError)
    (tmp_path / "broken_extra_module.py").write_text("import not_a_dependency_anywhere\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match="not_a_dependency_anywhere"):
        errors.require("broken_extra_module", "api")


def test_error_types():
    assert issubclass(errors.InputError, ValueError) and issubclass(errors.IntegrityError, ValueError)
    assert issubclass(errors.RunStopped, RuntimeError) and issubclass(errors.MissingExtra, ImportError)
    for error in (errors.InputError, errors.IntegrityError, errors.Incomplete, errors.RunStopped,
                  errors.MissingExtra):
        assert issubclass(error, errors.TextPrefBenchError)


def test_checks_take_numpy_numbers_and_return_python_ones():
    import numpy as np

    for value in (3, np.int64(3), np.uint8(3)):
        assert type(errors.check_int(value, "n", minimum=1)) is int  # as a Python number: JSON takes it
    for value, number in ((2.5, 2.5), (np.float32(0.5), 0.5), (np.int16(4), 4.0), (2**64, 2.0**64)):
        assert repr(errors.check_number(value, "t")) == repr(number)
    for value in (0, np.int64(-1), 1.0, np.float64(2.0), True, np.bool_(True), "3"):
        with pytest.raises(errors.InputError, match=r"^n must be a positive integer, not "):
            errors.check_int(value, "n", minimum=1)
    for value in (0.0, np.float64("nan"), float("inf"), False, np.bool_(True), "3", 10**400, np.complex128(1)):
        with pytest.raises(errors.InputError, match=r"^t must be a positive number, not "):
            errors.check_number(value, "t")
    assert errors.check_seed(errors.SEED_MAX) == 2**32 - 1
    with pytest.raises(errors.InputError, match=r"^seed must be an integer from 0 to 4294967295, not 4294967296$"):
        errors.check_seed(2**32)
    with pytest.raises(errors.InputError, match=r"^threads must be an integer >= 0, not -1$"):
        errors.check_int(-1, "threads")


# --- argument types and option groups ------------------------------------------------------------------------------


def test_argument_types():
    assert _common.shard("1/4") == (1, 4) and _common.positive("3") == 3
    assert _common.key_value("sampling.max_tokens=8192") == "sampling.max_tokens=8192"
    assert _common.key_value("template.reasoning_effort=high") == "template.reasoning_effort=high"
    for function, text in [(_common.shard, "4/4"), (_common.shard, "-1/2"), (_common.shard, "1"),
                           (_common.positive, "0"), (_common.positive, "-2"), (_common.positive, "1.5"),
                           (_common.key_value, "sampling"), (_common.key_value, "=1"), (_common.key_value, "a..b=1")]:
        with pytest.raises(argparse.ArgumentTypeError):
            function(text)


def test_option_groups_defaults():
    parser = argparse.ArgumentParser()
    for add in (_common.add_data, _common.add_select, _common.add_inputs, _common.add_backend):
        add(parser)
    args = parser.parse_args([])
    assert (args.data, args.revision, args.offline) == (None, None, False)  # revision None: the tested one
    assert (args.dataset, args.split, args.max_users) == (None, "test", None)
    assert (args.linked, args.profiles) == (None, None)
    assert (args.backend, args.attempts, args.shard, args.overrides, args.steal_lock) == ("vllm", 5, (0, 1), [], False)
    assert (args.gpus, args.seed, args.trust_remote_code) == (None, 0, False)
    assert (args.base_url, args.api_key_env, args.max_rpm, args.max_tpm, args.workers, args.timeout,
            args.max_requests, args.yes) == (None, "TEXTPREFBENCH_API_KEY", 500, 2_000_000, 16, 600, None, False)
    args = parser.parse_args(["--dataset", "a", "--dataset", "b", "--set", "x.y=1", "--set", "z=2", "--shard", "2/3"])
    assert args.dataset == ["a", "b"] and args.overrides == ["x.y=1", "z=2"] and args.shard == (2, 3)


def test_select_and_inputs_variants():
    parser = argparse.ArgumentParser()
    _common.add_select(parser, max_users=1)
    _common.add_inputs(parser, profiler=True)
    with pytest.raises(SystemExit):
        parser.parse_args([])
    args = parser.parse_args(["--linked", "L"])
    assert args.max_users == 1 and args.linked == Path("L") and not hasattr(args, "profiles")
    assert "output of `textprefbench link profiler-inputs` (or rebuild)" in " ".join(parser.format_help().split())


# --- a closed stdout -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lines", [3, 200_000])  # buffered until exit, and written while the reader is gone
def test_closed_pipe_exits_quietly(lines):
    code = ("import sys\nfrom textprefbench import cli\nfrom textprefbench.cli import data\n"
            f"data.configure = lambda name, parser: parser.set_defaults(handler=lambda args: [print('line', k) "
            f"for k in range({lines})] and None)\n"
            "sys.exit(cli.main(['preview']))\n")
    env = {**os.environ, "PYTHONPATH": str(SRC.parent)}
    reader, writer = os.pipe()
    os.close(reader)  # as `| head` after it has read what it wanted
    try:
        result = subprocess.run([sys.executable, "-c", code], stdout=writer, stderr=subprocess.PIPE, text=True,
                                env=env)
    finally:
        os.close(writer)
    assert result.returncode == cli.EXIT_PIPE == 141 and result.stderr == ""


def test_broken_pipe_in_process(command, monkeypatch):
    def handler(args):
        raise BrokenPipeError(32, "Broken pipe")

    discarded = []
    monkeypatch.setattr(cli, "_discard_stdout", lambda: discarded.append(True))  # keep pytest's own stdout
    command(handler)
    assert cli.main(["download"]) == 141 and discarded == [True]


# --- tests/conftest.py ---------------------------------------------------------------------------------------------


MARKED = """
import pytest

@pytest.mark.benchmark
def test_benchmark(): pass

@pytest.mark.equivalence
def test_equivalence(): pass

@pytest.mark.private
def test_private(): pass

@pytest.mark.gpu
def test_gpu(): pass
"""


def run_marked(tmp_path, require: str | None, tests: str = MARKED, **env_vars: str) -> subprocess.CompletedProcess:
    """pytest on `tests` (four marked tests) with this package's conftest, from a folder whose own inifile does not
    know the markers (as when pytest runs from the repository root)."""
    import shutil

    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("conftest.py", "link_fixtures.py", "fakes.py"):  # the conftest and its link fixtures import fakes
        shutil.copy(Path(__file__).with_name(name), tmp_path / name)
    (tmp_path / "test_marked.py").write_text(tests)
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = --strict-markers -p no:cacheprovider\n")
    env = {key: value for key, value in os.environ.items() if not key.startswith(("TEXTPREFBENCH_", "HF_HUB_"))}
    env |= {"PYTHONPATH": str(SRC.parent), "HF_HUB_CACHE": str(tmp_path / "hf"), "HF_HUB_OFFLINE": "1"} | env_vars
    if require is not None:
        env["TEXTPREFBENCH_REQUIRE"] = require
    return subprocess.run([sys.executable, "-m", "pytest", "-rA", "-W", "error::pytest.PytestUnknownMarkWarning",
                           str(tmp_path)], capture_output=True, text=True, env=env, cwd=tmp_path)


@pytest.mark.parametrize("require, failing", [
    (None, set()), ("", set()), ("benchmark", {"test_benchmark"}),
    ("1", {"test_benchmark", "test_equivalence"}), ("benchmark, gpu", {"test_benchmark", "test_gpu"}),
])
def test_require_names_the_resources(tmp_path, require, failing):
    result = run_marked(tmp_path, require)
    summary = result.stdout.splitlines()[-1]
    assert f"{4 - len(failing)} skipped" in summary, result.stdout[-2000:]
    assert (f"{len(failing)} error" in summary) == bool(failing), summary
    errors = {line.split("::")[-1].split()[0] for line in result.stdout.splitlines() if line.startswith("ERROR")}
    assert errors == failing
    assert "PytestUnknownMarkWarning" not in result.stdout + result.stderr


def test_require_refuses_unknown_names(tmp_path):
    result = run_marked(tmp_path, "benchmarks")
    assert result.returncode == 4 and "unknown resource benchmarks" in result.stderr


OFFLINE = """
import os

import pytest

@pytest.mark.benchmark
def test_offline():
    assert os.environ["HF_HUB_OFFLINE"] == "1"

def test_unmarked_after_it():
    assert os.environ["HF_HUB_OFFLINE"] == "0"  # restored
"""


def test_benchmark_needs_every_part_and_runs_offline(tmp_path, fake_benchmark):
    """A download is the benchmark resource only with every file of every part (a test reads the weights, the
    predictions or the linking code); the marked tests run offline, so that none fetches a file into the cache."""
    import shutil

    full = run_marked(tmp_path / "full", "", OFFLINE, TEXTPREFBENCH_DATA=str(fake_benchmark), HF_HUB_OFFLINE="0")
    assert full.stdout.splitlines()[-1].split()[1:3] == ["2", "passed"], full.stdout[-2000:]
    for rel in ("weights", "predictions", "linking/sources.json"):
        partial = Path(shutil.copytree(fake_benchmark, tmp_path / rel.replace("/", "_") / "bench"))
        (shutil.rmtree if (partial / rel).is_dir() else os.remove)(partial / rel)
        result = run_marked(partial.parent, "", OFFLINE, TEXTPREFBENCH_DATA=str(partial), HF_HUB_OFFLINE="0")
        assert "1 passed, 1 skipped" in result.stdout.splitlines()[-1], (rel, result.stdout[-2000:])

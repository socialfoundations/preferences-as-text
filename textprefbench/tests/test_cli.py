"""The command line as a program: help of every command, exit codes, a stub run and its evaluation in a subprocess,
and no network when offline."""
import os
import subprocess
import sys
from pathlib import Path

import fakes
import pytest
from cli_fakes import textprefbench

import textprefbench as package
from textprefbench import cli
from textprefbench.errors import RunStopped
from textprefbench.llm import backends

SRC = Path(package.__file__).resolve().parents[1]
LINK_TASKS = ("sources", "items", "reviews", "profiler-inputs", "rebuild", "verify")


def program(*argv, env=None, cwd=None, timeout=300) -> subprocess.CompletedProcess:
    """`python -m textprefbench argv...` in a fresh process."""
    environment = {**os.environ, "PYTHONPATH": str(SRC), "HF_HUB_OFFLINE": "1", **(env or {})}
    environment.pop("TEXTPREFBENCH_DATA", None)
    return subprocess.run([sys.executable, "-m", "textprefbench", *map(str, argv)], capture_output=True, text=True,
                          env=environment, cwd=cwd, timeout=timeout)


@pytest.mark.parametrize("argv", [[name] for name in cli.COMMANDS] + [["link", task] for task in LINK_TASKS])
def test_every_command_has_help(argv, capsys):
    code, out, _ = textprefbench(capsys, *argv, "--help")
    assert code == 0 and f"usage: textprefbench {' '.join(argv)}" in out


@pytest.mark.parametrize("command", ["run", "profile"])
def test_model_help_names_the_supported_api_routes(command, capsys, monkeypatch):
    """--model names every provider prefix the api backend takes (api.PROVIDERS), and --base-url for other servers."""
    from textprefbench.llm import api

    monkeypatch.setenv("COLUMNS", "500")  # no line breaks within an option name
    code, out, _ = textprefbench(capsys, command, "--help")
    words = " ".join(out.split())
    assert code == 0 and "openai/<name> (OpenAI, or any OpenAI-compatible server with --base-url)" in words
    assert all(f"{provider}/<" in words for provider in api.PROVIDERS) and "azure/<deployment>" in words


def test_usage_errors_exit_2(capsys):
    for argv in (["run"], ["evaluate"], ["link"], ["link", "items", "all"], ["run", "--out", "o", "--shard", "2/2"],
                 ["evaluate", "x", "--metrics", ","], ["baselines", "--runs", "text_x"]):
        assert textprefbench(capsys, *argv)[0] == 2, argv


def test_stub_run_and_evaluate_in_a_subprocess(tmp_path):
    root = fakes.make_dataset_dir(tmp_path / "bench", baselines=False, linking=False)
    out = tmp_path / "runs" / "stub"
    first = program("run", "--data", root, "--backend", "stub", "--out", out, "--max-users", 3)
    assert first.returncode == 0, first.stderr
    assert "stub backend ready" in first.stdout and "amazon_x] 30/30 pairs" in first.stdout
    again = program("run", "--data", root, "--backend", "stub", "--out", out, "--max-users", 3)
    assert again.returncode == 0 and "amazon_x: already complete (30 pairs)" in again.stdout
    found = program("evaluate", out, "--data", root)
    assert found.returncode == 0, found.stderr
    lines = found.stdout.splitlines()
    assert lines[0] == "| Dataset | Users | NDCG@10 | AUC | MRR | Unscored | Output tokens |"
    assert lines[2].startswith("| amazon_x | 3 |") and lines[-1].startswith("| Mean of 2 |")
    nothing = program("evaluate", out, "--data", root, "--split", "train")
    assert nothing.returncode == 1 and f"No train run under {out}" in nothing.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize("name", ["run.json", "answers.jsonl", "reasoning.jsonl", ".lock"])
def test_a_named_pipe_in_a_run_folder_is_refused_without_blocking(tmp_path, capsys, name):
    """Resuming or evaluating a run refuses a pipe in place of one of its files with exit 2 before opening it, which
    would wait for a writer forever (bounded by the timeout)."""
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x",), baselines=False, linking=False)
    out = tmp_path / "out"
    run = ("run", "--data", root, "--backend", "stub", "--out", out, "--max-users", 2)
    assert textprefbench(capsys, *run)[0] == 0
    shard = out / "amazon_x" / "test" / "part-0-of-1"
    answers = (shard / "answers.jsonl").read_text().splitlines(keepends=True)
    (shard / "answers.jsonl").write_text(answers[0])  # left to resume
    pipe = shard / name
    pipe.unlink(missing_ok=True)
    os.mkfifo(pipe)
    for argv in [run] + ([("evaluate", out, "--data", root)] if name in ("run.json", "answers.jsonl") else []):
        done = program(*argv, timeout=60)
        assert done.returncode == 2 and f"{pipe} is not a file" in done.stderr, done.stderr
        assert "not valid JSON" not in done.stderr, done.stderr


def test_a_stopped_backend_exits_3(tmp_path, capsys, monkeypatch):
    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=("amazon_x",), baselines=False, linking=False)

    def poll(self):
        raise RunStopped("3 requests failed (APIConnectionError): rerun to resume")

    monkeypatch.setattr(backends.StubBackend, "poll", poll)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "out",
                                 "--max-users", 1)
    assert code == 3 and err.endswith("textprefbench: stopped: 3 requests failed (APIConnectionError): rerun to "
                                      "resume\n")


def test_offline_never_downloads(tmp_path):
    """Offline and without a download on disk, the commands stop with a one-line error and open no socket."""
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import socket, sys\n"
        "def refuse(*args, **kwargs):\n"
        "    sys.stderr.write('SOCKET OPENED\\n')\n"
        "    raise OSError('network blocked by the test')\n"
        "socket.socket.connect = refuse\nsocket.create_connection = refuse\nsocket.getaddrinfo = refuse\n")
    env = {"PYTHONPATH": f"{guard}{os.pathsep}{SRC}", "HF_HOME": str(tmp_path / "hf"), "HF_HUB_OFFLINE": "0"}
    commands = (["preview", "--offline"], ["download", "--offline"],
                ["download", "--offline", "--local-dir", tmp_path / "local"], ["evaluate", tmp_path, "--offline"],
                ["baselines", "--offline"], ["link", "sources", "--offline"],
                ["link", "items", "all", "--raw", tmp_path / "raw", "--out", tmp_path / "out", "--download",
                 "--offline"],
                ["run", "--backend", "api", "--model", "openai/m", "--out", tmp_path / "out", "--yes", "--offline"],
                ["profile", "--backend", "api", "--model", "openai/m", "--linked", tmp_path, "--out", tmp_path / "out",
                 "--yes", "--offline"])
    for argv in commands:
        result = program(*argv, env=env)
        assert result.returncode == 2, (argv, result.stderr)
        assert "SOCKET OPENED" not in result.stderr and result.stderr.startswith("textprefbench: error: "), argv
        assert len(result.stderr.splitlines()) == 1, result.stderr
    result = program("preview", env={**env, "HF_HUB_OFFLINE": "1"})
    assert result.returncode == 2 and "network is off" in result.stderr and "SOCKET OPENED" not in result.stderr


def test_version_names_the_tested_revision(capsys, monkeypatch):
    """One line also in a narrow terminal or a log (argparse used to wrap it)."""
    from textprefbench import hub

    monkeypatch.setenv("COLUMNS", "40")
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out == (f"textprefbench {package.__version__} (tested benchmark revision "
                                       f"{hub.TESTED_REVISION})\n")
    assert cli.main(["--help"]) == 0 and "--version" in capsys.readouterr().out


def documented_commands() -> list[tuple[str, list[str]]]:
    """(file, argv) of every `textprefbench ...` line in the bash blocks of the README and docs, without the lines
    that hold placeholders (...) and without a shell redirection or pipe at the end; `$NAME` stands for the words of
    a `NAME="..."` line before it in the block."""
    import re
    import shlex

    root = Path(__file__).resolve().parents[1]
    found = []
    for path in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        blocks = path.read_text(encoding="utf-8").split("```bash\n")[1:]
        for block in blocks:
            text = block.split("```", 1)[0].replace("\\\n", " ")
            variables: dict[str, str] = {}
            for line in text.splitlines():
                command = line.split("#", 1)[0].strip()
                if assigned := re.fullmatch(r"([A-Z_]+)=(.*)", command):
                    variables[assigned[1]] = " ".join(shlex.split(assigned[2]))
                command = re.sub(r"\$([A-Z_]+)", lambda name: variables.get(name[1], name[0]), command)
                if command.startswith("textprefbench ") and "..." not in command:
                    words = shlex.split(command)[1:]
                    shell = [k for k, word in enumerate(words) if word in (">", ">>", "|")]  # output redirection
                    found.append((path.name, words[:shell[0]] if shell else words))
    return found


def test_documented_commands_parse():
    commands = documented_commands()
    assert len(commands) > 20
    for name, argv in commands:
        try:
            cli.build_parser(argv[0]).parse_args(argv)
        except SystemExit:
            pytest.fail(f"{name}: textprefbench {' '.join(argv)} does not parse")

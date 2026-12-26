"""`run`, `profile` and `evaluate` on a fake download: stub, fake vLLM and fake API backends, the cost confirmation,
the refusals, and every kind of evaluate input."""
import errno
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import fakes
import llm_fakes
import pandas as pd
import pytest
from api_fakes import URL, install_api
from cli_fakes import make_download, textprefbench, write_profiler_inputs
from llm_fakes import install_vllm
from test_fit import goodreads_user

from textprefbench import metrics, testing
from textprefbench.data import Benchmark
from textprefbench.datasets import table_path
from textprefbench.errors import InputError
from textprefbench.llm import backends, results
from textprefbench.llm.store import ANSWERS, iter_jsonl
from textprefbench.llm.vllm import chat_tokens
from textprefbench.text import fit, prompts

PAIR = ["user_id", "item_id"]


@pytest.fixture(autouse=True)
def online(monkeypatch):
    """The tests of the API backend start online whatever the caller's environment says."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


@pytest.fixture(scope="module")
def stub_run(root, tmp_path_factory):
    """A stub run of the first 5 sampled test users of both datasets, in two shards. Read only."""
    out = tmp_path_factory.mktemp("runs") / "stub"
    from textprefbench import cli

    for shard in ("0/2", "1/2"):
        assert cli.main(["run", "--data", str(root), "--backend", "stub", "--out", str(out), "--max-users", "5",
                         "--shard", shard]) == 0
    return out


def candidates_file(root, tmp_path, max_users=5):
    """The amazon_x test candidates of the first `max_users` sampled users (all users: None), as tmp_path/c.parquet."""
    path = tmp_path / "c.parquet"
    Benchmark(root).candidates("amazon_x", "test", max_users=max_users).to_parquet(path)
    return path


def stub_scores(bench, dataset, split="test", max_users=5):
    """The stub's scores of the sampled candidates (benchmark --stub rule), as a predictions table."""
    from textprefbench.text import parse

    task = llm_fakes.task(bench, dataset, split, max_users=max_users)
    keys = task.keys()
    return pd.DataFrame(keys, columns=PAIR).assign(
        score=[parse.parse_score(backends.stub_answer(task.chat(key))) for key in keys])


# --- run ---------------------------------------------------------------------------------------------------------


def test_stub_run_evaluates_to_the_stub_scores(root, stub_run, capsys, tmp_path):
    bench = Benchmark(root)
    code, out, _ = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--save", tmp_path / "m.json",
                                 "--export", tmp_path / "scores", "--per-user", tmp_path / "users.csv")
    assert code == 0
    found = results.evaluate(bench, stub_run, "test", bench.datasets)
    capsys.readouterr()
    assert out.splitlines() == results.show(found, 2).splitlines()
    assert json.loads((tmp_path / "m.json").read_text()) == found
    per_user = pd.read_csv(tmp_path / "users.csv", dtype={"user_id": str})
    for dataset in bench.datasets:
        expected = stub_scores(bench, dataset)
        exported = pd.read_parquet(tmp_path / "scores" / f"{dataset}.parquet")
        pd.testing.assert_frame_equal(exported, expected, check_dtype=False)
        candidates = bench.candidates(dataset, "test", max_users=5)
        assert found[dataset]["auc"] == metrics.summarise(candidates, expected)["auc"]
        table = metrics.per_user(candidates, expected).reset_index()
        mine = per_user[per_user.dataset == dataset].drop(columns="dataset").reset_index(drop=True)
        pd.testing.assert_frame_equal(mine, table, check_dtype=False)
    assert list(per_user.columns) == ["dataset", "user_id", "auc", "ndcg@10", "mrr"]


def test_run_resumes_and_refuses_another_run_in_the_same_out(root, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["run", "--data", root, "--backend", "stub", "--out", out, "--max-users", 2, "--dataset", "goodreads_x"]
    assert textprefbench(capsys, *args)[0] == 0
    code, text, _ = textprefbench(capsys, *args)
    assert code == 0 and "goodreads_x: already complete (20 pairs)" in text and "backend ready" not in text
    code, _, err = textprefbench(capsys, *args[:-4], "--max-users", 3, "--dataset", "goodreads_x")
    assert code == 2 and err.startswith("textprefbench: error: ")


def test_run_with_fake_vllm(root, tmp_path, capsys, monkeypatch):
    record = install_vllm(monkeypatch, lambda text, n: "thinking [[1]]</think>[[7]]")
    out = tmp_path / "out"
    code, text, _ = textprefbench(capsys, "run", "--data", root, "--model", "org/Model-1", "--out", out,
                                  "--max-users", 2, "--dataset", "amazon_x", "--set", "answer_after=</think>",
                                  "--gpus", 1, "--seed", 3)
    assert code == 0 and "Model loaded in" in text
    assert record.engines[0].options["seed"] == 3 and record.engines[0].options["tensor_parallel_size"] == 1
    answers = [json.loads(line) for line in (out / "amazon_x/test/part-0-of-1/answers.jsonl").open()]
    assert len(answers) == 20 and {row["score"] for row in answers} == {0.7}


def test_a_date_setting_reaches_the_template_as_text(root, tmp_path, capsys, monkeypatch):
    """A TOML date given with --set is saved as text; the same date in a --settings file is refused."""
    record = install_vllm(monkeypatch, lambda text, n: "</think>[[7]]")
    out = tmp_path / "out"
    args = ["run", "--data", root, "--model", "org/m", "--out", out, "--max-users", 1, "--dataset", "amazon_x"]
    code, _, err = textprefbench(capsys, *args, "--set", "template.current_date=2026-12-23")
    assert code == 0, err
    saved = json.loads((out / "amazon_x/test/part-0-of-1/run.json").read_text())
    assert saved["template"] == {"current_date": "2026-12-23"}
    (tmp_path / "mine.toml").write_text("[template]\ncurrent_date = 2026-12-23\n")
    code, _, err = textprefbench(capsys, *args[:-6], "--out", tmp_path / "other", "--settings", tmp_path / "mine.toml")
    assert code == 2 and "template.current_date is a TOML date or time" in err and len(record.engines) == 1


def test_a_resumed_shard_with_a_shorter_context_says_its_settings_are_fixed(root, tmp_path, capsys, monkeypatch):
    """With engine.max_model_len -1 the context is what the GPUs give: a shard resumed on a smaller one cannot take
    the advice of a first session."""
    args = ["run", "--data", root, "--model", "org/m", "--out", tmp_path / "out", "--max-users", 2, "--dataset",
            "amazon_x", "--set", "engine.max_model_len=-1", "--set", "sampling.max_tokens=8"]
    calls = []

    def stopped(text, n):
        calls.append(text)
        if len(calls) > 3:
            raise KeyboardInterrupt
        return "</think>[[5]]"

    install_vllm(monkeypatch, stopped, max_model_len=100000)
    assert textprefbench(capsys, *args)[0] == 3
    install_vllm(monkeypatch, lambda text, n: "</think>[[5]]", max_model_len=40)
    code, _, err = textprefbench(capsys, *args)
    assert code == 2 and re.search(r"prompts exceed 32 tokens \(.*longest prompt (\d+)\): this shard has saved "
                                   r"sessions, so engine.max_model_len, sampling.max_tokens and the users are fixed "
                                   r"for it; resume on GPUs that give a context of at least \d+ tokens \(earlier "
                                   r"sessions: 100000; .*\), or start again in a new run folder", err), err
    code, _, err = textprefbench(capsys, *args[:6], tmp_path / "new", *args[7:])
    assert code == 2 and "set --set engine.max_model_len=" in err and "saved sessions" not in err


def unwritable(tmp_path, monkeypatch, readonly):
    return readonly / "out"


def a_file(tmp_path, monkeypatch, readonly):
    (tmp_path / "file").write_text("x")
    return tmp_path / "file"


def without_hard_links(tmp_path, monkeypatch, readonly):
    def no_links(source, target, **_):
        raise OSError(errno.EPERM, "Operation not permitted", str(source), None, str(target))

    monkeypatch.setattr(os, "link", no_links)
    return tmp_path / "out"


def an_io_error(tmp_path, monkeypatch, readonly):
    from textprefbench.llm import store

    def count(self, row):
        raise OSError(errno.EIO, "Input/output error", str(tmp_path / "out" / ANSWERS))

    monkeypatch.setattr(store.RunFolder, "_count", count)
    return tmp_path / "out"


def no_model(tmp_path, monkeypatch, readonly):
    """An OSError of no file under --out (here: a model that cannot be found) is not reported as an --out problem."""
    def missing(self):
        raise OSError("org/none is not a local folder and is not a valid model identifier")

    monkeypatch.setattr(backends.StubBackend, "start", missing)
    return tmp_path / "out"


@pytest.mark.parametrize("setup, expected, start, parts", [
    (unwritable, 2, "textprefbench: error: cannot write {out} (Permission denied): choose an --out you can write", ()),
    (a_file, 2, "", ["--out {out} is a file: choose a folder"]),
    (without_hard_links, 2, "", ["cannot make a hard link in ", "runs need a file system with hard links"]),
    (an_io_error, 74, "textprefbench: system error: [Errno 5] Input/output error: ", ()),
    (no_model, 70, "", ["unexpected error, a bug"])])
def test_out_problems_and_os_errors_follow_the_exit_contract(root, tmp_path, capsys, monkeypatch, readonly_dir,
                                                             setup, expected, start, parts):
    """An --out to fix is an input error (2), other OS errors a system error (74), errors of no file a bug (70)."""
    readonly, protected = readonly_dir
    if setup is unwritable and not protected:
        pytest.skip("runs as a user who may write anywhere")
    out = setup(tmp_path, monkeypatch, readonly)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", out, "--max-users", 1,
                                 "--dataset", "amazon_x")
    assert code == expected and err.startswith(start.format(out=out)), err
    assert all(part.format(out=out) in err for part in parts), err


@pytest.mark.parametrize("command", ["run", "profile"])
def test_a_full_disk_stops_a_run_and_a_rerun_resumes(root, tmp_path, capsys, monkeypatch, command):
    """ENOSPC (or EDQUOT) while answers are appended: exit 3, the saved rows are kept and the same command resumes."""
    from textprefbench.llm import store

    args = [command, "--data", root, "--backend", "stub", "--out", tmp_path / "out", "--max-users", 2,
            "--dataset", "amazon_x", "--split", "train"]
    if command == "profile":
        args += ["--linked", fakes.linked_dir(root)]
    real, written = store.RunFolder._count, []

    def count(self, row):
        if len(written) == 1:
            raise OSError(errno.EDQUOT, "Disk quota exceeded")
        written.append(row)
        real(self, row)

    monkeypatch.setattr(store.RunFolder, "_count", count)
    code, _, err = textprefbench(capsys, *args)
    assert code == 3 and err.startswith("textprefbench: stopped: cannot write (Disk quota exceeded): free some space, "
                                        "then rerun the command to resume"), err
    monkeypatch.setattr(store.RunFolder, "_count", real)
    code, _, err = textprefbench(capsys, *args)
    assert code == 0 and len(written) == 1, err


def refused(argv, message, command="run", out=None, env=(), modules=()):
    """A row of test_run_refusals: `argv` split at spaces (LINKED: the link output); `out` "download": ROOT/runs."""
    return pytest.param(command, argv, message, out, dict(env), dict(modules))


API = "--backend api --model openai/m"


@pytest.mark.parametrize("command, argv, message, out, env, modules", [
    refused("--backend vllm", "--backend vllm needs --model"),
    refused("--backend api", "--backend api needs --model"),
    refused(f"--backend vllm --model m --base-url {URL}", "--base-url applies to --backend api"),
    refused(f"{API} --gpus 2", "--gpus applies to --backend vllm"),
    refused("--backend stub --trust-remote-code --max-requests 3", "--trust-remote-code applies to --backend vllm"),
    refused("--backend stub --seed 7", "--seed applies to --backend vllm"),
    *(refused(f"{API} --seed {seed}", "--seed applies to --backend vllm; the API's seed is a request field: --set "
                                      "request.seed=N") for seed in (5, 0)),  # also the engine's default
    refused("--backend stub --yes --workers 3", "--workers, --yes apply to --backend api"),
    refused("--backend vllm --model m --timeout 5 --api-key-env K", "--api-key-env, --timeout apply to --backend api"),
    refused("--backend vllm --model m --max-rpm 5 --max-tpm 9", "--max-rpm, --max-tpm apply"),
    refused("--backend stub --max-rpm 500 --max-tpm 2000000 --workers 16 --timeout 600",  # their defaults
            "--max-rpm, --max-tpm, --workers, --timeout apply to --backend api"),
    *(refused(f"{API} --api-key-env {name}", "--api-key-env applies with --base-url; without it the key is read from "
              "the provider's own") for name in ("FOO", "TEXTPREFBENCH_API_KEY")),
    # before any confirmation, never quoting the value: a key given in place of its variable's name
    *(refused(f"{API} --base-url {URL} --api-key-env {name} --yes", message, env={"TEXTPREFBENCH_API_KEY": None})
      for name, message in [("MARKER_UNSET", "the variable that --api-key-env names is not set: export the endpoint's"),
                            ("TEXTPREFBENCH_API_KEY", "the variable that --api-key-env names is not set"),
                            ("sk-MARKER", "--api-key-env must name an environment variable")]),
    refused(f"{API} --offline", "--backend api sends requests to an endpoint over the network: leave out --offline"),
    refused(f"{API} --base-url http://example.org/v1", "--base-url: use HTTPS"),
    refused("--backend stub --dataset amazon_y", "did you mean amazon_x?"),
    refused("--backend stub --set request.api_key=x", "hold no endpoint or credential"),
    refused("--backend stub --set request.extra_body={a=[{api_key='MARKER'}]}", "hold no endpoint or credential"),
    refused(f"{API} --set request.fallbacks=[{{model='m',api_key='MARKER'}}]",
            "request.fallbacks: the backend sends each request once"),
    refused("--model org/m --set engine.trust_remote_code=true", "--trust-remote-code"),
    refused(f"{API} --base-url {URL} --max-users 2 --yes",  # before any confirmation
            "and HF_HUB_OFFLINE is set: unset it for this command", env={"HF_HUB_OFFLINE": "1"}),
    *(refused(f"--backend {backend} --model openai/m --max-users 1",
              f"{module} is not installed: pip install './textprefbench[{extra}]'", modules={module: None})
      for backend, module, extra in [("vllm", "vllm", "vllm"), ("api", "llm_api_client", "api")]),
    refused("--backend stub", "--linked", "profile"),
    refused("--backend stub", "is inside the benchmark download", out="download"),
    refused("--backend stub --linked LINKED", "is inside the benchmark download", "profile", "download"),
])
def test_run_refusals(root, tmp_path, capsys, monkeypatch, command, argv, message, out, env, modules):
    """Before any model loads, request is sent, question is asked or folder is made."""
    engines = install_vllm(monkeypatch, lambda text, n: pytest.fail("asked the model")).engines
    sent = []  # a failed request, which ends the run at once (pytest.fail would stop only the worker thread)
    install_api(monkeypatch, sent.append)  # the [api] extra, in any install
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked to confirm"))
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)  # not importable
    for name, value in env.items():
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
    out = root / "runs" if out == "download" else tmp_path / "out"
    code, text, err = textprefbench(capsys, command, "--data", root, "--out", out,
                                    *(fakes.linked_dir(root) if arg == "LINKED" else arg for arg in argv.split()))
    assert code == 2 and message in err and "MARKER" not in text + err, err
    assert not out.exists() and engines == [] and sent == []


@pytest.mark.parametrize("command", ["run", "profile"])
@pytest.mark.parametrize("placed", ["copy", "link"])
def test_a_shard_folder_inside_the_link_output_is_refused(root, tmp_path, capsys, command, placed):
    """A dataset folder of --out that is the link output, or a link to it, although --out is outside it."""
    out = tmp_path / "out"
    linked = shutil.copytree(fakes.linked_dir(root), out / ("amazon_x" if placed == "copy" else "L"))
    if placed == "link":
        (out / "amazon_x").symlink_to(linked, target_is_directory=True)
    before = sorted(linked.rglob("*"))
    code, _, err = textprefbench(capsys, command, "--data", root, "--backend", "stub", "--linked", linked,
                                 "--out", out, "--dataset", "amazon_x", "--max-users", 2)
    first = "part-0-of-1" if command == "run" else "profiles-test.parquet"  # the export is checked first
    assert code == 2 and f"{first} is inside the link output {linked}" in err, err
    assert sorted(linked.rglob("*")) == before


def test_profiles_are_never_exported_into_the_link_output(root, tmp_path, capsys):
    """A profiles table of --out that is a link into the link output (also inside --out) is refused."""
    out = tmp_path / "out"
    linked = shutil.copytree(fakes.linked_dir(root), out / "L")
    argv = ["profile", "--data", root, "--backend", "stub", "--linked", linked, "--out", out, "--dataset", "amazon_x",
            "--max-users", 2]
    assert textprefbench(capsys, *argv)[0] == 0
    table = out / "amazon_x" / "profiles-test.parquet"
    table.unlink()
    table.symlink_to(linked / "kept.parquet")
    (linked / "kept.parquet").write_bytes(b"kept")
    code, _, err = textprefbench(capsys, *argv)
    assert code == 2 and "profiles-test.parquet is inside the link output" in err, err
    assert (linked / "kept.parquet").read_bytes() == b"kept" and table.is_symlink()


@pytest.mark.parametrize("placed", ["folder", "link out"])
def test_export_files_are_checked_before_any_request(root, tmp_path, capsys, monkeypatch, placed):
    """Both files of the export are checked before the backend starts, as they are again when written."""
    record = install_api(monkeypatch, lambda kwargs: testing.fake_completion("Likes x.\n[x]"))
    report = tmp_path / "out/amazon_x/profiles-test.json"
    report.parent.mkdir(parents=True)
    report.mkdir() if placed == "folder" else report.symlink_to(tmp_path / "elsewhere")
    code, _, err = textprefbench(capsys, "profile", "--data", root, "--linked", fakes.linked_dir(root), "--backend",
                                 "api", "--model", "openai/w", "--out", tmp_path / "out", "--dataset", "amazon_x",
                                 "--max-users", 2, "--yes")
    assert code == 2 and "profiles-test.json" in err, err
    assert record.clients == [] and not (report.parent / "test").exists()


@pytest.mark.parametrize("placed", ["dataset", "split", "shard", "pipe"])
def test_shard_folders_and_reply_files_are_checked_before_any_request(root, tmp_path, capsys, monkeypatch, placed):
    """Two datasets whose shards share a folder through a link at any level, or a reply file that no write may
    open (a named pipe), stop the command before it asks to send: no request, no saved reply."""
    record = install_api(monkeypatch, lambda kwargs: testing.fake_completion("[[6]]"))
    out = tmp_path / "out"
    level = {"dataset": "", "split": "test"}.get(placed, "test/part-0-of-1")
    (shared := out / "goodreads_x" / level).mkdir(parents=True)
    if placed == "pipe":
        os.mkfifo(shared / "reasoning.jsonl")
    else:
        (out / "amazon_x" / level).parent.mkdir(parents=True, exist_ok=True)
        (out / "amazon_x" / level).symlink_to(shared, target_is_directory=True)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "api", "--model", "openai/m",
                                 "--base-url", URL, "--out", out, "--max-users", 2, "--yes")
    assert code == 2 and ("reasoning.jsonl is not a file" if placed == "pipe" else "one shard folder") in err, err
    assert record.clients == [] and not list(out.rglob(ANSWERS)) and "--backend api sends" not in err


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write any file")
def test_a_finished_run_with_read_only_replies_is_read_but_an_open_one_is_refused(root, tmp_path, capsys):
    """A finished shard is only read (an archived run, or a colleague's): its reply files are not opened to write.
    A shard with open keys is refused before any request if its reply files cannot be appended to."""
    out = tmp_path / "out"
    args = ["run", "--data", root, "--backend", "stub", "--out", out, "--dataset", "goodreads_x", "--max-users", 2]
    assert textprefbench(capsys, *args)[0] == 0
    for path in out.rglob("*.jsonl"):
        path.chmod(0o444)
    code, text, err = textprefbench(capsys, *args)
    assert code == 0 and "goodreads_x: already complete (20 pairs)" in text, err
    answers = next(out.rglob(ANSWERS))
    answers.chmod(0o644)
    answers.write_text("".join(answers.read_text().splitlines(keepends=True)[:-1]))  # one pair open again
    answers.chmod(0o444)
    code, text, err = textprefbench(capsys, *args)
    assert code == 2 and "cannot write" in err and "backend ready" not in text, err


# --- the API backend and its confirmation ------------------------------------------------------------------------


def api_run(root, out, *extra):
    return ["run", "--data", root, "--backend", "api", "--model", "openai/m", "--base-url", URL, "--out", out,
            "--max-users", 2, "--dataset", "amazon_x", "--attempts", 3, *extra]


def test_api_needs_yes_without_a_terminal(root, tmp_path, capsys, monkeypatch):
    install_api(monkeypatch, lambda kwargs: testing.fake_completion("[[6]]"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out"))
    assert code == 2
    assert ("--backend api sends up to 60 requests for 20 open pairs (at most 120 calls: a request that fails in "
            "transport is sent once more) to http://localhost:8000; the endpoint may charge for each request: pass "
            "--yes to send them (stdin is not a terminal)") in err
    assert not (tmp_path / "out").exists()
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out", "--max-requests", 7, "--linked",
                                                  fakes.linked_dir(root)))
    assert code == 2 and "sends at most 7 requests (--max-requests) for 20 open pairs to http://localhost:8000, with " \
                         "the items' original text and community reviews (--linked)" in err
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out", "--max-requests", 200))
    assert code == 2 and "sends up to 60 requests for 20 open pairs (at most 120 calls" in err
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out", "--max-requests", 1))
    assert code == 2 and "sends at most 1 request (--max-requests) for 20 open pairs" in err
    run = [arg for arg in api_run(root, tmp_path / "out") if arg not in ("--base-url", URL)]
    code, _, err = textprefbench(capsys, *run)  # the provider's endpoint, the only one requests go to
    assert code == 2 and "for 20 open pairs (at most 120 calls: a request that fails in transport is sent once " \
                         "more) to https://api.openai.com; the endpoint may charge" in err


def test_api_run_with_yes(root, tmp_path, capsys, monkeypatch):
    calls = []

    def answer(kwargs):
        calls.append(kwargs)
        return testing.fake_completion("[[6]]" if len(calls) > 3 else "no score")

    record = install_api(monkeypatch, answer)
    out = tmp_path / "out"
    code, _, err = textprefbench(capsys, *api_run(root, out, "--yes", "--workers", 1, "--max-rpm", 50))
    assert code == 0 and "sends up to 60 requests for 20 open pairs" in err
    assert record.clients[0].options["max_requests_per_minute"] == 50
    assert len(calls) == 23  # 3 replies without a score asked again
    # A rerun counts the attempts left: nothing is open.
    code, text, err = textprefbench(capsys, *api_run(root, out))
    assert code == 0 and "already complete" in text and "sends" not in err


def test_api_interactive_confirmation(root, tmp_path, capsys, monkeypatch):
    install_api(monkeypatch, lambda kwargs: testing.fake_completion("[[6]]"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "n")
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out"))
    assert code == 1 and "Nothing sent." in err and asked[0].endswith("Send them? [y/N] ")
    assert not list((tmp_path / "out").rglob("answers.jsonl"))

    def end_of_file(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", end_of_file)  # Ctrl-D declines
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out"))
    assert code == 1 and err.endswith("Nothing sent.\n")
    assert not list((tmp_path / "out").rglob("answers.jsonl"))
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert textprefbench(capsys, *api_run(root, tmp_path / "out"))[0] == 0
    assert len((tmp_path / "out/amazon_x/test/part-0-of-1/answers.jsonl").read_text().splitlines()) == 20


# --- own profiles ------------------------------------------------------------------------------------------------


def test_profile_export_and_run_with_own_profiles(root, tmp_path, capsys, monkeypatch):
    linked, profiles, scores = fakes.linked_dir(root), tmp_path / "profiles", tmp_path / "scores"
    base = ["--data", root, "--split", "train", "--max-users", 4, "--backend", "stub"]
    code, text, _ = textprefbench(capsys, "profile", *base, "--linked", linked, "--out", profiles, "--shard", "0/2")
    assert code == 0 and "goodreads_x: incomplete: shard 1/2 not started" in text
    code, text, _ = textprefbench(capsys, "profile", *base, "--linked", linked, "--out", profiles, "--shard", "1/2")
    assert code == 0 and f"goodreads_x: profiles in {profiles}/goodreads_x/profiles-train.parquet" in text
    assert f"Score with them: textprefbench run --profiles {profiles} --split train --max-users 4 ..." in text
    code, text, _ = textprefbench(capsys, "profile", *base, "--linked", linked, "--out", tmp_path / "one",
                                  "--dataset", "goodreads_x")
    assert code == 0 and "--split train --dataset goodreads_x --max-users 4 ..." in text
    code, _, err = textprefbench(capsys, "run", *base[:-3], 5, "--backend", "stub", "--profiles", profiles,
                                 "--out", scores)
    assert code == 2 and "profiles for 4 of 5 sampled users" in err
    assert textprefbench(capsys, "run", *base, "--profiles", profiles, "--out", scores)[0] == 0
    code, text, _ = textprefbench(capsys, "evaluate", scores, "--data", root, "--split", "train")
    assert code == 0 and "| goodreads_x | 4 |" in text
    run = json.loads((scores / "goodreads_x/train/part-0-of-1/run.json").read_text())
    assert run["profiles"] == "own" and run["inputs"]["profiles"].startswith("own:tpb-table-v1:")
    code, text, _ = textprefbench(capsys, "preview", "--data", root, "--split", "train", "--profiles", profiles,
                                  "--dataset", "goodreads_x")
    exported = pd.read_parquet(profiles / "goodreads_x/profiles-train.parquet")
    assert code == 0 and exported.profile_text.iloc[0] in text


def test_the_order_of_the_published_profile_rows_binds_every_sample_of_a_score_run(tmp_path, capsys):
    """The published profile rows decide the sample, also with own profiles: two swapped, a sampled run neither
    resumes nor evaluates on fewer users, nor does a full run; a full run is evaluated in full."""
    import pyarrow.parquet as pq

    root = fakes.make_dataset_dir(tmp_path / "bench", datasets=["amazon_x"], baselines=False)
    bench = Benchmark(root)
    own = fakes.write_own_profiles(bench, tmp_path / "own")
    runs = {"own": ["--max-users", 5, "--profiles", own], "published": ["--max-users", 5], "full": ["--profiles", own]}
    for name, extra in runs.items():
        code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / name,
                                     *extra)
        assert code == 0, err
    sample = bench.sample_users("amazon_x", "test", 5).tolist()
    rel = table_path("amazon_x", "profiles", "test")
    table = pq.read_table(root / rel)
    rows = table.column("user_id").to_pylist()
    order = list(range(len(rows)))
    first, second = rows.index(sample[0]), rows.index(sample[1])
    order[first], order[second] = second, first
    pq.write_table(table.take(order), root / rel)
    fakes.register_files(root, [rel])
    reordered = Benchmark(root).sample_users("amazon_x", "test", 5).tolist()
    assert sorted(reordered) == sorted(sample) and reordered != sample
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "own",
                                 *runs["own"])
    assert code == 2 and "other public_users for amazon_x (test)" in err, err
    for name in runs:
        code, _, err = textprefbench(capsys, "evaluate", tmp_path / name, "--data", root, "--max-users", 1)
        assert code == 2 and "public_users of amazon_x differ" in err, (name, err)
    assert textprefbench(capsys, "evaluate", tmp_path / "full", "--data", root)[0] == 0


def test_the_leaderboard_names_the_writer_of_each_dataset(root, tmp_path, capsys):
    bench = Benchmark(root)
    for dataset in bench.datasets:
        fakes.write_own_profiles(bench, tmp_path / "own", datasets=[dataset], writer=f"writer/{dataset}")
    base = ["--data", root, "--max-users", 3, "--backend", "stub", "--profiles", tmp_path / "own"]
    assert textprefbench(capsys, "run", *base, "--out", tmp_path / "scores")[0] == 0
    assert results.leaderboard_entry(bench, tmp_path / "scores")["settings"]["profiles"] == (
        "own, written by writer/amazon_x (amazon_x), writer/goodreads_x (goodreads_x)")
    assert textprefbench(capsys, "run", *base, "--dataset", "amazon_x", "--out", tmp_path / "one")[0] == 0
    assert results.leaderboard_entry(bench, tmp_path / "one")["settings"]["profiles"] == (
        "own, written by writer/amazon_x")


def test_a_dataset_that_cannot_be_exported_does_not_stop_the_others(root, tmp_path, capsys, monkeypatch):
    from textprefbench.errors import InputError
    from textprefbench.llm import profiles

    export = profiles.export

    def refuse_amazon(out, dataset, split, **options):
        if dataset == "amazon_x":
            raise InputError(f"{out}/amazon_x/train: no profile for any of 3 users")
        return export(out, dataset, split, **options)

    monkeypatch.setattr(profiles, "export", refuse_amazon)
    code, text, err = textprefbench(capsys, "profile", "--data", root, "--linked", fakes.linked_dir(root), "--split",
                                    "train", "--max-users", 3, "--backend", "stub", "--out", tmp_path / "p")
    assert code == 2 and "amazon_x/train: no profile for any of 3 users" in err
    assert (tmp_path / "p/goodreads_x/profiles-train.parquet").is_file() and "--dataset goodreads_x" in text


def test_profile_with_fake_vllm_uses_the_profile_defaults(root, tmp_path, capsys, monkeypatch):
    """`profile` loads the model's own context (max_model_len -1), `run` the scoring default."""
    record = install_vllm(monkeypatch, lambda text, n: "Likes x.\n[x, y]</think>Likes x.\n[x, y]",
                          max_model_len=131072)
    code, text, _ = textprefbench(capsys, "profile", "--data", root, "--linked", fakes.linked_dir(root), "--split",
                                  "train", "--max-users", 2, "--dataset", "goodreads_x", "--model", "org/Model-1",
                                  "--out", tmp_path / "p")
    assert code == 0 and "goodreads_x: profiles in" in text
    assert record.engines[0].options["max_model_len"] == -1
    session = json.loads((tmp_path / "p/goodreads_x/train/part-0-of-1/run.json").read_text())["sessions"][0]
    assert session["engine"]["max_model_len"] == -1 and session["max_model_len"] == 131072  # the length vLLM used
    assert textprefbench(capsys, "run", "--data", root, "--model", "org/Model-1", "--out", tmp_path / "s",
                         "--max-users", 1, "--dataset", "amazon_x")[0] == 0
    assert record.engines[1].options["max_model_len"] == 32768


def test_a_refused_profile_command_can_be_repeated_with_the_advised_length(root, tmp_path, capsys, monkeypatch):
    """The preflight refuses before any session is saved, so the same --out takes the advised --set."""
    reply = lambda text, n: "Likes x.\n[x, y]</think>Likes x.\n[x, y]"  # noqa: E731
    install_vllm(monkeypatch, reply, max_model_len=16384 + 20)
    args = ["profile", "--data", root, "--linked", fakes.linked_dir(root), "--split", "train", "--max-users", 2,
            "--dataset", "goodreads_x", "--model", "org/Model-1", "--out", tmp_path / "p", "--set",
            "max_prompt_tokens=0"]
    code, _, err = textprefbench(capsys, *args)
    assert code == 2 and "--set engine.max_model_len=" in err
    assert not list((tmp_path / "p").rglob("run*.json"))
    needed = int(err.split("--set engine.max_model_len=")[1].split()[0])
    install_vllm(monkeypatch, reply, max_model_len=needed)
    code, text, err = textprefbench(capsys, *args, "--set", f"engine.max_model_len={needed}")
    assert code == 0 and "goodreads_x: profiles in" in text, err


def one_long_user(tmp_path) -> tuple[Benchmark, list[str], str]:
    """A fake download whose goodreads_x train users have short profiler inputs but one: (bench, inputs, its id)."""
    root = make_download(tmp_path / "bench")
    rows = len(pd.read_parquet(fakes.linked_dir(root) / table_path("goodreads_x", "profiler_inputs", "train")))
    texts = [goodreads_user(reviews=(2000,) * 30)] + [goodreads_user(reviews=(40, 60))] * (rows - 1)
    write_profiler_inputs(root, "goodreads_x", "train", texts)
    bench = Benchmark(root, linked=fakes.linked_dir(root))
    inputs = bench.profiler_inputs("goodreads_x", "train")
    return bench, texts, inputs.index[inputs == texts[0]][0]


def fake_tokens(text: str) -> int:
    """The tokens of a profiler prompt for the fake vLLM engine."""
    return chat_tokens(fakes.FakeTokenizer(), prompts.profiler_chat("goodreads_x", text), {})


def profile_args(bench: Benchmark, out, limit: int) -> list:
    return ["profile", "--data", bench.root, "--linked", bench.linked, "--split", "train", "--dataset", "goodreads_x",
            "--model", "org/Model-1", "--out", out, "--set", f"max_prompt_tokens={limit}"]


def test_profile_shortens_the_inputs_over_the_limit(tmp_path, capsys, monkeypatch):
    """Only the prompt over max_prompt_tokens (by the model's tokenizer) is shortened; rows and export record it, the
    record (which names the users) private in a folder others can read."""
    bench, texts, user = one_long_user(tmp_path)
    limit = (fake_tokens(texts[0]) + fake_tokens(texts[1])) // 2
    expected = fit.fit_input("goodreads", texts[0], limit, fake_tokens)
    record = install_vllm(monkeypatch, lambda text, n: "Likes x.\n[x, y]</think>Likes x.\n[x, y]",
                          max_model_len=16384 + limit)
    (tmp_path / "p/goodreads_x").mkdir(parents=True, mode=0o755)
    umask = os.umask(0o022)
    try:
        code, out, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", limit))
    finally:
        os.umask(umask)
    assert code == 0 and f"(1 of {len(texts)} users from shortened profiler inputs)" in out, err
    assert sorted(chat[-1]["content"] for chat in record.engines[0].asked) == sorted([expected.text, *texts[1:]])
    rows = list(iter_jsonl(tmp_path / "p/goodreads_x/train/part-0-of-1" / ANSWERS))
    assert [(row["user_id"], row["fitted"]) for row in rows if "fitted" in row] == [(user, expected.record())]
    assert expected.fitted_tokens <= limit < expected.tokens
    sidecar = json.loads((tmp_path / "p/goodreads_x/profiles-train.json").read_text())
    assert (sidecar["n_fitted"], sidecar["fitted"]) == (1, {user: expected.record()})
    assert (tmp_path / "p/goodreads_x/profiles-train.json").stat().st_mode & 0o777 == 0o600
    assert sidecar["settings"]["max_prompt_tokens"] == limit
    code, _, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", limit + 1))
    assert code == 2 and "holds a run with a different max_prompt_tokens" in err


def test_a_user_too_long_in_every_form_is_refused_before_any_request(tmp_path, capsys, monkeypatch):
    """Named by its row (a dataset directory has the source's ids), with the limit that takes it."""
    bench, texts, user = one_long_user(tmp_path)
    record = install_vllm(monkeypatch, lambda text, n: "Likes x.\n[x, y]</think>Likes x.\n[x, y]",
                          max_model_len=16384 + 10000)
    code, _, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", fake_tokens(texts[1])))
    assert code == 2 and "goodreads_x (train), profiler input in row 0: the profiler input needs " in err
    assert user not in err
    assert "even with no review text, no item details and only ratings (30 items)" in err
    assert "or leave goodreads_x out with --dataset" in err
    assert record.engines[0].asked == [] and not list((tmp_path / "p").rglob("run*.json"))
    needed = int(re.search(r"--set max_prompt_tokens=(\d+)\)", err)[1])
    code, _, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", needed))
    sidecar = json.loads((tmp_path / "p/goodreads_x/profiles-train.json").read_text())
    assert code == 0 and sidecar["fitted"][user]["stage"] == "ratings_only", err


def test_an_input_that_cannot_be_shortened_is_refused(root, tmp_path, capsys):
    """The fake download's profiler inputs are placeholders, not what `link profiler-inputs` writes."""
    code, _, err = textprefbench(capsys, "profile", "--data", root, "--linked", fakes.linked_dir(root),
                                 "--backend", "stub", "--split", "train", "--dataset", "goodreads_x", "--out",
                                 tmp_path / "p", "--set", "max_prompt_tokens=5")
    assert code == 2 and "does not split into its parts, so it cannot be shortened: rebuild it with " \
        f"`textprefbench link profiler-inputs goodreads_x --raw RAW --out {fakes.linked_dir(root)}`" in err


def test_profile_needs_linked(root, tmp_path, capsys):
    code, _, err = textprefbench(capsys, "profile", "--data", root, "--backend", "stub", "--out", tmp_path / "o")
    assert code == 2 and "--linked" in err


def test_api_profile_says_reviews_are_sent(root, tmp_path, capsys, monkeypatch):
    install_api(monkeypatch, lambda kwargs: testing.fake_completion("Likes x.\n[x]"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    code, _, err = textprefbench(capsys, "profile", "--data", root, "--linked", fakes.linked_dir(root),
                                 "--backend", "api", "--model", "openai/w", "--out", tmp_path / "p", "--max-users", 3)
    assert code == 2 and "for 6 open users" in err and "with the users' own reviews (their profiler inputs)" in err


# --- evaluate ----------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def predictions(root, tmp_path_factory):
    """A folder of <dataset>.parquet with the stub scores of the first 5 sampled test users."""
    folder = tmp_path_factory.mktemp("predictions")
    bench = Benchmark(root)
    for dataset in bench.datasets:
        stub_scores(bench, dataset).to_parquet(folder / f"{dataset}.parquet", index=False)
    return folder


def test_evaluate_predictions_folder_and_file(root, predictions, capsys, tmp_path):
    bench = Benchmark(root)
    code, _, err = textprefbench(capsys, "evaluate", predictions, "--data", root)
    assert code == 2 and "scores 5 of 12 users completely: pass --max-users N if they are the benchmark's first N " \
                         "sampled users, or --partial to evaluate the complete users only" in err
    code, text, _ = textprefbench(capsys, "evaluate", predictions, "--data", root, "--max-users", 5, "--save",
                                  tmp_path / "m.json")
    assert code == 0 and text.splitlines()[0] == "| Dataset | Users | NDCG@10 | AUC | MRR |"
    saved = json.loads((tmp_path / "m.json").read_text())
    for dataset in bench.datasets:
        assert saved[dataset] == metrics.summarise(bench.candidates(dataset, "test", max_users=5),
                                                   pd.read_parquet(predictions / f"{dataset}.parquet"))
    code, partial, _ = textprefbench(capsys, "evaluate", predictions, "--data", root, "--partial")
    assert code == 0 and "goodreads_x.parquet (goodreads_x, test): evaluated on 5 of 12 users" in partial
    assert [line for line in partial.splitlines() if line.startswith("|")] == text.splitlines()
    code, one, _ = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--data", root,
                                 "--dataset", "amazon_x", "--max-users", 5, "--ties", "numpy-2.3.5")
    assert code == 0 and len(one.splitlines()) == 3
    code, _, err = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--data", root)
    assert code == 2 and "name it with --dataset" in err
    code, _, err = textprefbench(capsys, "evaluate", predictions, "--data", root, "--max-users", 4)
    assert code == 2 and "amazon_x.parquet (amazon_x, test) scores 1 user beyond the first 4 sampled: pass " \
                         "--max-users 5 if they are the first 5 sampled users, or --partial without --max-users" in err
    code, _, err = textprefbench(capsys, "evaluate", predictions / "goodreads_x.parquet", "--data", root, "--dataset",
                                 "goodreads_x", "--max-users", 2, "--partial")
    assert code == 2 and "scores 3 users beyond the first 2 sampled" in err


def test_evaluate_with_a_candidates_file_is_the_benchmark_script(root, predictions, capsys, tmp_path):
    """--candidates: the benchmark's evaluate.py output, reading no benchmark."""
    bench = Benchmark(root)
    candidates = bench.candidates("amazon_x", "test", max_users=5)
    candidates.to_csv(tmp_path / "candidates.csv", index=False)
    scores = pd.read_parquet(predictions / "amazon_x.parquet")
    table, means = metrics.evaluate(candidates, scores)
    code, text, _ = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--candidates",
                                  tmp_path / "candidates.csv", "--per-user", tmp_path / "users.csv", "--save",
                                  tmp_path / "m.json")
    assert code == 0
    assert text.splitlines() == [f"{name}: {value:.6f}" if name != "n_users" else f"{name}: {value}"
                                 for name, value in means.items()]
    assert json.loads((tmp_path / "m.json").read_text()) == metrics.summarise(candidates, scores)  # as other inputs
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "users.csv", dtype={"user_id": str}, index_col="user_id"),
                                  table)
    full = tmp_path / "all.parquet"
    bench.candidates("amazon_x", "test").to_parquet(full)
    code, _, err = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--candidates", full)
    assert code == 2 and "scores 5 of 12 users completely: pass --partial" in err
    code, text, _ = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--candidates", full,
                                  "--partial")
    assert code == 0 and "evaluated on 5 of 12 users" in text and "n_users: 5" in text


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def linked_run(folder, stub_run):
    """A copy of `stub_run` in `folder`/run with a link out of it for an answers file, the amazon_x folder and a
    kept.json: (the run, the paths of the links)."""
    run, elsewhere = shutil.copytree(stub_run, folder / "run"), folder / "elsewhere"
    answers = run / "goodreads_x" / "test" / "part-0-of-2" / ANSWERS
    answers.rename(folder / "moved")
    answers.symlink_to(folder / "moved")
    elsewhere.mkdir()
    (run / "amazon_x").rename(elsewhere / "amazon_x")
    (run / "amazon_x").symlink_to(elsewhere / "amazon_x", target_is_directory=True)
    name = next((run / "amazon_x" / "test").glob("part-*")).name
    (run / "amazon_x" / "test" / name / "kept.json").symlink_to(folder / "kept.json")
    (folder / "kept.json").write_text("kept")
    return run, {"answers": answers, "part": run / "amazon_x" / "test" / name,
                 "real": elsewhere / "amazon_x" / "test" / name}


@pytest.fixture(scope="module")
def layout(root, stub_run, predictions, tmp_path_factory):
    """The inputs and destinations of evaluate's refusals, shared by its rows (which write nothing)."""
    folder = tmp_path_factory.mktemp("layout")
    run, links = linked_run(folder, stub_run)
    scores = shutil.copytree(predictions, folder / "scores")
    (scores / "amazon_x.parquet").rename(folder / "moved-scores")
    (scores / "amazon_x.parquet").symlink_to(folder / "moved-scores")
    (folder / "neither").mkdir()
    candidates = candidates_file(root, folder / "neither")
    os.link(predictions / "amazon_x.parquet", folder / "p.parquet")
    (folder / "alias.parquet").symlink_to(candidates)
    (folder / "loop").symlink_to(folder / "loop")
    clone = folder / "clone"
    if shutil.which("git"):
        fakes.make_clone(clone, ["/scores/"])
        (clone / "visible").mkdir()
        (clone / "scores").mkdir()
        (clone / "scores" / "amazon_x.parquet").symlink_to(clone / "visible" / "amazon_x.parquet")
    (folder / "ro").mkdir(mode=0o555)
    paths = {"L": folder, "run": run, **links, "scores": scores, "c": candidates, "neither": folder / "neither",
             "stub": stub_run, "pred": predictions, "root": root, "clone": clone, "ro": folder / "ro"}
    yield SimpleNamespace(paths=paths, trees=[folder, stub_run, predictions, root],
                          protected=not os.access(folder / "ro", os.W_OK))
    (folder / "ro").chmod(0o755)


def snapshot(*trees) -> dict:
    """Every path under `trees` (links not followed, .git not entered): bytes, link target or None."""
    found = {}
    for tree in trees:
        for entry in os.scandir(tree):
            if entry.is_symlink():
                found[entry.path] = ("link", os.readlink(entry.path))
            elif entry.is_dir():
                found[entry.path] = None
                if entry.name != ".git":
                    found.update(snapshot(entry.path))
            else:
                found[entry.path] = ("file", Path(entry.path).read_bytes())
    return found


def refuse(name, argv, *parts, elsewhere=False, git=False, protected=False):
    """A row `name` of test_evaluate_refuses_destinations: exit 2 (or InputError) naming `parts`."""
    return pytest.param(argv, parts, elsewhere, protected, marks=[needs_git] if git else [], id=name)


SCORES = ["{L}/p.parquet", "--candidates", "{c}"]  # a hard link of {pred}/amazon_x.parquet
RUN, STUB = ["{run}", "--data", "{root}"], ["{stub}", "--data", "{root}"]


def python_export(name):
    """results.evaluate of the stub run with export=`name` (formatted with the layout's paths)."""
    return lambda paths: results.evaluate(Benchmark(paths["root"]), paths["stub"], "test", ["amazon_x"],
                                          export=Path(name.format(**paths)))


@pytest.mark.parametrize("argv, parts, elsewhere, protected", [
    # an input or another output (also through a symbolic or a hard link), a file of the run or the predictions
    refuse("save-is-the-input", [*SCORES, "--save", "{L}/p.parquet"],
           "--save {L}/p.parquet is the same file as the input", elsewhere=True),
    refuse("per-user-is-a-link-of-candidates", [*SCORES, "--per-user", "{L}/alias.parquet"],
           "is the same file as --candidates", elsewhere=True),
    refuse("save-is-a-hard-link-of-the-input", [*SCORES, "--save", "{pred}/amazon_x.parquet"],
           "is the same file as the input", elsewhere=True),
    refuse("per-user-is-save", [*SCORES, "--save", "{L}/m", "--per-user", "{L}/m"], "is the same file as --save",
           elsewhere=True),
    refuse("per-user-in-the-predictions", ["{pred}", "--data", "{root}", "--per-user", "{pred}/goodreads_x.csv"],
           "inside the predictions folder", elsewhere=True),
    refuse("save-in-the-run", [*STUB, "--save", "{stub}/run-test.json"], "inside the run folder", elsewhere=True),
    refuse("export-in-the-run", [*STUB, "--export", "{stub}/amazon_x"], "inside the run folder", elsewhere=True),
    # a link of the inputs, also one out of their folder: an atomic replace would put the output in the input's place
    refuse("save-is-a-link-of-the-answers", [*RUN, "--save", "{answers}"], "inside the run folder"),
    refuse("per-user-is-a-link-of-the-answers", [*RUN, "--per-user", "{answers}"], "inside the run folder"),
    refuse("save-is-a-link-of-the-predictions",
           ["{scores}", "--data", "{root}", "--save", "{scores}/amazon_x.parquet"], "inside the predictions folder"),
    # in a dataset folder the run reaches through a link (at either name), and the file a link there leads to
    *(refuse(f"save-through-a-folder-link-{name}", [*RUN, "--save", save], "inside the run folder")
      for name, save in [("part-answers", "{part}/answers.jsonl"), ("real-answers", "{real}/answers.jsonl"),
                         ("real-run", "{real}/run.json"), ("real-new", "{real}/new.json"),
                         ("linked-file", "{L}/kept.json")]),
    # in a clone, outputs that name users (source ids in a dataset directory) only where git ignores
    refuse("per-user-in-a-clone",
           ["{pred}", "--data", "{root}", "--max-users", "5", "--per-user", "{clone}/users.csv"],
           "--per-user {clone}/users.csv is inside a clone", "not ignored by git", git=True),
    refuse("export-in-a-clone", [*STUB, "--max-users", "5", "--export", "{clone}/out"],
           "--export {clone}/out is inside a clone", "not ignored by git", git=True),
    refuse("python-export-in-a-clone", python_export("{clone}/raw"), "not ignored by git", git=True),
    refuse("python-export-leads-out-of-a-clone", python_export("{clone}/scores"), "leads out of", git=True),
    *(refuse(f"{flag[2:]}-is-an-export-file",
             [*STUB, "--export", "{L}/exports", flag, "{L}/exports/amazon_x.parquet"],
             "is the same file as --export (amazon_x)") for flag in ("--save", "--per-user")),
    # PyArrow names no file
    refuse("export-unwritable", [*STUB, "--export", "{ro}"], "cannot write {ro}/amazon_x.parquet", protected=True),
    refuse("save-through-a-link-loop", [*STUB, "--save", "{L}/loop/m.json"], "is not a valid path"),
    refuse("partial-of-a-run", [*STUB, "--partial"], "--partial applies to prediction files"),
    refuse("save-in-the-download", [*STUB, "--save", "{root}/m.json"], "is inside the benchmark download"),
    refuse("export-in-the-download", [*STUB, "--export", "{root}/scores"], "is inside the benchmark download"),
    refuse("python-export-in-the-download", python_export("{root}/scores"),
           "export .* is inside the benchmark download"),
    refuse("more-users-than-scored", [*STUB, "--max-users", "6"],
           "scored 5 users of amazon_x: use --max-users 5 or fewer"),
    refuse("missing-run", ["{L}/missing", "--data", "{root}"], "no such run folder or predictions file"),
    refuse("neither-run-nor-predictions", ["{neither}", "--data", "{root}"], "holds neither a run"),
    refuse("export-of-predictions", ["{pred}", "--data", "{root}", "--export", "{L}/x"],
           "--export writes the scores of a run folder"),
    # --candidates reads no benchmark
    *(refuse(f"candidates-with-{flag[2:]}", ["{pred}/amazon_x.parquet", "--candidates", "{c}", flag, value],
             f"{flag} needs the benchmark")
      for flag, value in [("--max-users", "5"), ("--data", "{root}"), ("--split", "train"), ("--revision", "main"),
                          ("--dataset", "amazon_x")]),
    refuse("candidates-with-a-folder", ["{pred}", "--candidates", "{c}"], "takes one predictions file"),
    refuse("candidates-missing", ["{pred}/amazon_x.parquet", "--candidates", "{L}/c.txt"], "no such file"),
])
def test_evaluate_refuses_destinations(layout, capsys, argv, parts, elsewhere, protected):
    """Refused before anything is written: every file and link of the layout stays as it was."""
    if protected and not layout.protected:
        pytest.skip("runs as a user who may write anywhere")
    before = snapshot(*layout.trees)
    if callable(argv):
        with pytest.raises(InputError, match=parts[0]):
            argv(layout.paths)
    else:
        code, _, err = textprefbench(capsys, "evaluate", *(arg.format(**layout.paths) for arg in argv))
        assert code == 2 and all(part.format(**layout.paths) in err for part in parts), err
        assert err.endswith("write it elsewhere\n") or not elsewhere, err
    after = snapshot(*layout.trees)
    assert after == before, sorted(path for path in before.keys() | after.keys() if before.get(path) != after.get(path))


def test_evaluate_writes_where_it_may(root, stub_run, predictions, tmp_path, capsys):
    """A summary next to predictions, other files of an export folder, a run with links evaluated in full."""
    copy, exports = shutil.copytree(predictions, tmp_path / "copy"), tmp_path / "exports"
    run, _ = linked_run(tmp_path, stub_run)
    for argv in ([copy, "--max-users", 5, "--save", copy / "m.json"], [run],
                 [stub_run, "--export", exports, "--per-user", exports / "users.csv", "--save", exports / "m.json"]):
        code, _, err = textprefbench(capsys, "evaluate", *argv, "--data", root)
        assert code == 0, (argv, err)
    assert (copy / "m.json").is_file() and (exports / "amazon_x.parquet").read_bytes()[:4] == b"PAR1"
    assert (exports / "users.csv").is_file() and (exports / "m.json").is_file()


@needs_git
def test_evaluate_outputs_that_name_users_go_where_git_ignores(root, stub_run, tmp_path, capsys):
    """--save (no ids) may go anywhere in a clone."""
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--export", clone / "scores",
                                 "--per-user", clone / "scores" / "users.csv", "--save", clone / "m.json")
    assert code == 0 and (clone / "scores" / "users.csv").is_file() and (clone / "m.json").is_file(), err


def test_evaluate_outputs_follow_the_exit_contract(predictions, root, tmp_path, capsys, monkeypatch, readonly_dir):
    """Unwritable destinations exit 2, a full disk 3 (keeping the file); missing parents are made."""
    candidates = candidates_file(root, tmp_path)
    argv = ["evaluate", predictions / "amazon_x.parquet", "--candidates", candidates]
    code, _, err = textprefbench(capsys, *argv, "--per-user", tmp_path / "new" / "users.csv",
                                 "--save", tmp_path / "new2" / "m.json")
    assert code == 0 and (tmp_path / "new" / "users.csv").is_file() and (tmp_path / "new2" / "m.json").is_file(), err
    (tmp_path / "file").write_text("x")
    code, _, err = textprefbench(capsys, *argv, "--save", tmp_path / "file" / "m.json")
    assert code == 2 and f"cannot write {tmp_path / 'file'} (File exists): choose a --save you can write" in err
    folder, protected = readonly_dir
    if protected:
        code, _, err = textprefbench(capsys, *argv, "--save", folder / "m.json")
        assert code == 2 and "Permission denied" in err, err
    saved = tmp_path / "new2" / "m.json"
    before = saved.read_bytes()

    def full(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(self))

    monkeypatch.setattr(Path, "write_text", full)
    code, _, err = textprefbench(capsys, *argv, "--save", saved)
    assert code == 3 and "free some space, then rerun the command" in err and saved.read_bytes() == before, err


def test_evaluate_per_user_keeps_the_compression_of_its_name(root, stub_run, predictions, tmp_path, capsys):
    """As pandas infers from the name (a zip member named after it), through a temporary file."""
    candidates = candidates_file(root, tmp_path)
    names = ["users.csv.gz", "users.csv.tar.gz", "users.csv.zip"]
    for argv in ([stub_run, "--data", root], [predictions / "amazon_x.parquet", "--candidates", candidates]):
        for name in names:
            path = tmp_path / f"{len(argv)}" / name
            code, _, err = textprefbench(capsys, "evaluate", *argv, "--per-user", path)
            assert code == 0 and len(pd.read_csv(path)) >= 5, err
        assert sorted(os.listdir(path.parent)) == names
        assert (path.parent / names[0]).read_bytes()[:2] == b"\x1f\x8b"
        assert tarfile.is_tarfile(path.parent / names[1])
        assert zipfile.ZipFile(path).namelist() == ["users.csv"]


def test_evaluate_reads_literal_na_ids_from_csv(tmp_path, capsys):
    """"NA" is an id of a custom CSV, not a missing value."""
    (tmp_path / "p.csv").write_text("user_id,item_id,score\nu,x,1\nu,y,0\nNA,x,0\nNA,y,1\n")
    (tmp_path / "c.csv").write_text("user_id,item_id,label\nu,x,1\nu,y,0\nNA,x,1\nNA,y,0\n")
    code, text, err = textprefbench(capsys, "evaluate", tmp_path / "p.csv", "--candidates", tmp_path / "c.csv")
    assert code == 0 and "auc: 0.500000" in text and "n_users: 2" in text, err


def test_evaluate_a_smaller_sample_and_other_metrics(root, stub_run, capsys):
    code, text, _ = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--max-users", 3, "--metrics",
                                  "auc,precision@3,ndcg@5", "--dataset", "goodreads_x")
    lines = text.splitlines()
    assert code == 0 and lines[0] == "| Dataset | Users | NDCG@5 | AUC | P@3 | Unscored | Output tokens |"
    assert lines[2].startswith("| goodreads_x | 3 |") and len(lines) == 3

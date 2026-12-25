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

import fakes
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
def root(tmp_path_factory):
    """A fake download whose link output (`fakes.linked_dir`) has reference digests. Read only."""
    return make_download(tmp_path_factory.mktemp("cli") / "bench")


@pytest.fixture(scope="module")
def stub_run(root, tmp_path_factory):
    """A stub run of the first 5 sampled test users of both datasets, in two shards. Read only."""
    out = tmp_path_factory.mktemp("runs") / "stub"
    from textprefbench import cli

    for shard in ("0/2", "1/2"):
        assert cli.main(["run", "--data", str(root), "--backend", "stub", "--out", str(out), "--max-users", "5",
                         "--shard", shard]) == 0
    return out


def stub_scores(bench, dataset, split="test", max_users=5):
    """The stub's scores of the sampled candidates (benchmark --stub rule), as a predictions table."""
    from textprefbench.llm import tasks
    from textprefbench.text import parse

    task = tasks.score_task(bench, dataset, split, max_users=max_users, shard=(0, 1), linked=False, own_profiles=None)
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
    """--set template.current_date=2026-12-23 (a TOML date) runs and is saved as text; the same unquoted date in a
    --settings file is refused before the model loads."""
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
    """With engine.max_model_len = -1 the context is what the GPUs give. A shard resumed on a smaller one cannot take
    the advice of a first session (other settings in the same --out): the error says to resume on GPUs with a long
    enough context, or to start a new run folder."""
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


def test_an_out_that_cannot_be_written_is_an_input_error(root, tmp_path, capsys):
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("runs as a user who may write anywhere")
        code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", folder / "out",
                                     "--max-users", 1, "--dataset", "amazon_x")
    finally:
        folder.chmod(0o755)
    assert code == 2 and err.startswith(f"textprefbench: error: cannot write {folder / 'out'} (Permission denied): "
                                        "choose an --out you can write"), err


def test_an_out_that_is_a_file_is_an_input_error(root, tmp_path, capsys):
    (tmp_path / "file").write_text("x")
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "file",
                                 "--max-users", 1, "--dataset", "amazon_x")
    assert code == 2 and f"--out {tmp_path / 'file'} is a file: choose a folder" in err, err


def test_an_out_without_hard_links_is_an_input_error(root, tmp_path, capsys, monkeypatch):
    def no_links(source, target, **_):
        raise OSError(errno.EPERM, "Operation not permitted", str(source), None, str(target))

    monkeypatch.setattr(os, "link", no_links)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "out",
                                 "--max-users", 1, "--dataset", "amazon_x")
    assert code == 2 and "cannot make a hard link in " in err and "runs need a file system with hard links" in err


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
    assert code == 3 and err.startswith("textprefbench: stopped: cannot write (Disk quota exceeded): free space or "
                                        "raise the quota, then rerun the command to resume"), err
    monkeypatch.setattr(store.RunFolder, "_count", real)
    code, _, err = textprefbench(capsys, *args)
    assert code == 0 and len(written) == 1, err


def test_an_io_error_under_out_is_a_system_error(root, tmp_path, capsys, monkeypatch):
    from textprefbench.llm import store

    def count(self, row):
        raise OSError(errno.EIO, "Input/output error", str(tmp_path / "out" / ANSWERS))

    monkeypatch.setattr(store.RunFolder, "_count", count)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "out",
                                 "--max-users", 1, "--dataset", "amazon_x")
    assert code == 74 and err.startswith("textprefbench: system error: [Errno 5] Input/output error: "), err


def test_other_os_errors_stay_unexpected(root, tmp_path, capsys, monkeypatch):
    """An OSError of no file under --out (here: a model that cannot be found) is not reported as an --out problem."""

    def missing(self):
        raise OSError("org/none is not a local folder and is not a valid model identifier")

    monkeypatch.setattr(backends.StubBackend, "start", missing)
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", "stub", "--out", tmp_path / "out",
                                 "--max-users", 1, "--dataset", "amazon_x")
    assert code == 70 and "unexpected error, a bug" in err


def test_trust_remote_code_needs_the_flag(root, tmp_path, capsys, monkeypatch):
    install_vllm(monkeypatch, lambda text, n: "[[7]]")
    code, _, err = textprefbench(capsys, "run", "--data", root, "--model", "org/m", "--out", tmp_path / "out",
                                 "--set", "engine.trust_remote_code=true")
    assert code == 2 and "--trust-remote-code" in err and not (tmp_path / "out").exists()


@pytest.mark.parametrize("argv, message", [
    (["--backend", "vllm"], "--backend vllm needs --model"),
    (["--backend", "api"], "--backend api needs --model"),
    (["--backend", "vllm", "--model", "m", "--base-url", URL], "--base-url applies to --backend api"),
    (["--backend", "api", "--model", "openai/m", "--gpus", "2"], "--gpus applies to --backend vllm"),
    (["--backend", "stub", "--trust-remote-code", "--max-requests", "3"], "--trust-remote-code applies to --backend "
                                                                          "vllm"),
    (["--backend", "stub", "--seed", "7"], "--seed applies to --backend vllm"),
    (["--backend", "api", "--model", "openai/m", "--seed", "5"], "--seed applies to --backend vllm; the API's seed is "
                                                                 "a request field: --set request.seed=N"),
    (["--backend", "stub", "--yes", "--workers", "3"], "--workers, --yes apply to --backend api"),
    (["--backend", "vllm", "--model", "m", "--timeout", "5", "--api-key-env", "K"], "--api-key-env, --timeout apply "
                                                                                    "to --backend api"),
    (["--backend", "vllm", "--model", "m", "--max-rpm", "5", "--max-tpm", "9"], "--max-rpm, --max-tpm apply"),
    (["--backend", "api", "--model", "openai/m", "--api-key-env", "FOO"], "--api-key-env applies with --base-url; "
                                                                          "without it the key is read from the "),
    (["--backend", "api", "--model", "openai/m", "--offline"], "--backend api sends requests to an endpoint over the "
                                                               "network: leave out --offline"),
    (["--backend", "api", "--model", "openai/m", "--base-url", "http://example.org/v1"], "--base-url: use HTTPS"),
    (["--backend", "stub", "--dataset", "amazon_y"], "did you mean amazon_x?"),
    (["--backend", "stub", "--set", "request.api_key=x"], "hold no endpoint or credential"),
    (["--backend", "stub", "--set", "request.extra_body={a=[{api_key='MARKER'}]}"], "hold no endpoint or credential"),
    (["--backend", "api", "--model", "openai/m", "--set", "request.fallbacks=[{model='m',api_key='MARKER'}]"],
     "request.fallbacks: the backend sends each request once"),
])
def test_run_refusals(root, tmp_path, capsys, monkeypatch, argv, message):
    install_api(monkeypatch, lambda kwargs: pytest.fail("sent a request"))  # the [api] extra, in any install
    code, out, err = textprefbench(capsys, "run", "--data", root, "--out", tmp_path / "out", *argv)
    assert code == 2 and message in err and "MARKER" not in out + err, err
    assert not (tmp_path / "out").exists()


def test_api_is_refused_when_hf_hub_offline_is_set(root, tmp_path, capsys, monkeypatch):
    install_api(monkeypatch, lambda kwargs: pytest.fail("sent a request"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    code, _, err = textprefbench(capsys, *api_run(root, tmp_path / "out", "--yes"))
    assert code == 2 and "and HF_HUB_OFFLINE is set: unset it for this command" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("backend, module, extra", [("vllm", "vllm", "vllm"), ("api", "llm_api_client", "api")])
def test_a_missing_extra_stops_before_any_work(root, tmp_path, capsys, monkeypatch, backend, module, extra):
    monkeypatch.setitem(sys.modules, module, None)  # not importable
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked to confirm"))
    code, _, err = textprefbench(capsys, "run", "--data", root, "--backend", backend, "--model", "openai/m",
                                 "--out", tmp_path / "out", "--max-users", 1)
    assert code == 2 and f"{module} is not installed: pip install './textprefbench[{extra}]'" in err
    assert not (tmp_path / "out").exists()


def test_out_inside_the_download_is_refused(root, capsys):
    for command in (["run"], ["profile", "--linked", fakes.linked_dir(root)]):
        code, _, err = textprefbench(capsys, *command, "--data", root, "--backend", "stub", "--out", root / "runs")
        assert code == 2 and "is inside the benchmark download" in err
    assert not (root / "runs").exists()


@pytest.mark.parametrize("command", ["run", "profile"])
@pytest.mark.parametrize("placed", ["copy", "link"])
def test_a_shard_folder_inside_the_link_output_is_refused(root, tmp_path, capsys, command, placed):
    """A dataset folder of --out that is the link output, or a link to it, is refused before a reply is written,
    although --out itself is outside it."""
    out = tmp_path / "out"
    linked = shutil.copytree(fakes.linked_dir(root), out / ("amazon_x" if placed == "copy" else "L"))
    if placed == "link":
        (out / "amazon_x").symlink_to(linked, target_is_directory=True)
    before = sorted(linked.rglob("*"))
    code, _, err = textprefbench(capsys, command, "--data", root, "--backend", "stub", "--linked", linked,
                                 "--out", out, "--dataset", "amazon_x", "--max-users", 2)
    assert code == 2 and f"part-0-of-1 is inside the link output {linked}" in err, err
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
    """The published profile rows under user_order decide the sample, also with own profiles: rows of the first two
    sampled users swapped keep the sample's users but not their order, so a sampled run neither resumes nor
    evaluates on fewer users, nor does a full run on fewer users; a full run is still evaluated in full."""
    import pyarrow.parquet as pq

    from textprefbench import datasets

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
    datasets.register_files(root, [rel])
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
    """`profile` loads the engine with the model's own context (max_model_len -1), `run` with the scoring default;
    the preflight then checks the length the engine reports against max_prompt_tokens + sampling.max_tokens."""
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
    """The preflight refuses before any session is saved, so the same --out takes the --set the message names:
    without a prompt limit, the prompts' own lengths."""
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
    """A fake download whose goodreads_x train users have short rendered profiler inputs, but one with 30 long
    reviews: (the benchmark, the inputs in table order, the public id of that user)."""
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
    """The user whose prompt exceeds max_prompt_tokens (counted with the model's tokenizer) gets a shortened input,
    the others their prompts as without a limit; the answer rows and the export record it, and a resume with another
    limit is refused."""
    bench, texts, user = one_long_user(tmp_path)
    limit = (fake_tokens(texts[0]) + fake_tokens(texts[1])) // 2
    expected = fit.fit_input("goodreads", texts[0], limit, fake_tokens)
    record = install_vllm(monkeypatch, lambda text, n: "Likes x.\n[x, y]</think>Likes x.\n[x, y]",
                          max_model_len=16384 + limit)
    code, out, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", limit))
    assert code == 0 and f"(1 of {len(texts)} users from shortened profiler inputs)" in out, err
    assert sorted(chat[-1]["content"] for chat in record.engines[0].asked) == sorted([expected.text, *texts[1:]])
    rows = list(iter_jsonl(tmp_path / "p/goodreads_x/train/part-0-of-1" / ANSWERS))
    assert [(row["user_id"], row["fitted"]) for row in rows if "fitted" in row] == [(user, expected.record())]
    assert expected.fitted_tokens <= limit < expected.tokens
    sidecar = json.loads((tmp_path / "p/goodreads_x/profiles-train.json").read_text())
    assert (sidecar["n_fitted"], sidecar["fitted"]) == (1, {user: expected.record()})
    assert sidecar["settings"]["max_prompt_tokens"] == limit
    code, _, err = textprefbench(capsys, *profile_args(bench, tmp_path / "p", limit + 1))
    assert code == 2 and "holds a run with a different max_prompt_tokens" in err


def test_a_user_too_long_in_every_form_is_refused_before_any_request(tmp_path, capsys, monkeypatch):
    """The refusal names the user's row of the profiler inputs (not the id: a dataset directory has the source's) and
    the limit that takes it; nothing is claimed or sent, so the same --out takes that limit."""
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


def test_evaluate_never_writes_over_what_it_reads(root, stub_run, predictions, tmp_path, capsys):
    """An output that is PATH, --candidates or another output (also through a symlink or a hard link), a file of the
    run folder, or a predictions file of the folder PATH is refused before anything is written."""
    candidates = tmp_path / "c.parquet"
    Benchmark(root).candidates("amazon_x", "test", max_users=5).to_parquet(candidates)
    scores = tmp_path / "p.parquet"
    os.link(predictions / "amazon_x.parquet", scores)
    (tmp_path / "alias.parquet").symlink_to(candidates)
    before = scores.read_bytes()
    for argv, message in [
        ([scores, "--candidates", candidates, "--save", scores], "--save {} is the same file as the input"),
        ([scores, "--candidates", candidates, "--per-user", tmp_path / "alias.parquet"],
         "is the same file as --candidates"),
        ([scores, "--candidates", candidates, "--save", predictions / "amazon_x.parquet"],
         "is the same file as the input"),
        ([scores, "--candidates", candidates, "--save", tmp_path / "m", "--per-user", tmp_path / "m"],
         "is the same file as --save"),
        ([predictions, "--data", root, "--per-user", predictions / "goodreads_x.csv"], "inside the predictions folder"),
        ([stub_run, "--data", root, "--save", stub_run / "run-test.json"], "inside the run folder"),
        ([stub_run, "--data", root, "--export", stub_run / "amazon_x"], "inside the run folder"),
    ]:
        code, _, err = textprefbench(capsys, "evaluate", *argv)
        assert code == 2 and message.format(argv[-1]) in err and err.endswith("write it elsewhere\n"), (argv, err)
    assert scores.read_bytes() == before and not (tmp_path / "m").exists()
    copy = tmp_path / "copy"
    shutil.copytree(predictions, copy)
    code, _, err = textprefbench(capsys, "evaluate", copy, "--data", root, "--max-users", 5, "--save", copy / "m.json")
    assert code == 0 and (copy / "m.json").is_file(), err   # not a predictions file: a summary may go next to them


def test_evaluate_never_replaces_a_link_of_what_it_reads(root, stub_run, predictions, tmp_path, capsys):
    """An output at the name of a link in the run folder or among the predictions of the folder PATH is refused,
    also where the link leads out of the folder: an atomic replace would put the output in the input's place."""
    run, scores = tmp_path / "run", tmp_path / "scores"
    shutil.copytree(stub_run, run)
    shutil.copytree(predictions, scores)
    links = [next(run.rglob("answers.jsonl")), scores / "amazon_x.parquet"]
    for n, link in enumerate(links):
        link.rename(tmp_path / f"moved-{n}")
        link.symlink_to(tmp_path / f"moved-{n}")
    before = [link.read_bytes() for link in links]
    for argv, message in [([run, "--save", links[0]], "inside the run folder"),
                          ([run, "--per-user", links[0]], "inside the run folder"),
                          ([scores, "--save", links[1]], "inside the predictions folder")]:
        code, _, err = textprefbench(capsys, "evaluate", *argv, "--data", root)
        assert code == 2 and message in err, (argv, err)
    assert all(link.is_symlink() for link in links) and [link.read_bytes() for link in links] == before
    code, _, err = textprefbench(capsys, "evaluate", run, "--data", root)
    assert code == 0, err


def test_evaluate_never_writes_where_a_folder_link_of_the_run_leads(root, stub_run, tmp_path, capsys):
    """An output in a dataset folder that the run reaches through a link is refused, at its name in the run folder
    and where the link leads, as is the file a link there leads to."""
    run, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    shutil.copytree(stub_run, run)
    elsewhere.mkdir()
    (run / "amazon_x").rename(elsewhere / "amazon_x")
    (run / "amazon_x").symlink_to(elsewhere / "amazon_x", target_is_directory=True)
    part = next((run / "amazon_x" / "test").glob("part-*"))
    (part / "kept.json").symlink_to(tmp_path / "kept.json")
    (tmp_path / "kept.json").write_text("kept")
    files = sorted(elsewhere.rglob("*"))
    before = [file.read_bytes() for file in files if file.is_file()]
    real = elsewhere / "amazon_x" / "test" / part.name
    for save in (part / ANSWERS, real / ANSWERS, real / "run.json", real / "new.json", tmp_path / "kept.json"):
        code, _, err = textprefbench(capsys, "evaluate", run, "--data", root, "--save", save)
        assert code == 2 and "inside the run folder" in err, (save, err)
    assert sorted(elsewhere.rglob("*")) == files and [file.read_bytes() for file in files if file.is_file()] == before
    assert (tmp_path / "kept.json").read_text() == "kept"
    code, _, err = textprefbench(capsys, "evaluate", run, "--data", root)
    assert code == 0, err


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_evaluate_outputs_that_name_users_go_where_git_ignores(root, stub_run, predictions, tmp_path, capsys):
    """In a clone of the repository, --per-user and --export (user ids: source ids in a dataset directory) go only to
    places git ignores; --save (no ids) may go anywhere."""
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    for argv, flag in [([predictions, "--per-user", clone / "users.csv"], "--per-user"),
                       ([stub_run, "--export", clone / "out"], "--export")]:
        code, _, err = textprefbench(capsys, "evaluate", *argv, "--data", root, "--max-users", 5)
        assert code == 2 and f"{flag} {argv[-1]} is inside a clone" in err and "not ignored by git" in err, err
    assert sorted(path.name for path in clone.iterdir()) == [".git", ".gitignore", "textprefbench"]
    code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--export", clone / "scores",
                                 "--per-user", clone / "scores" / "users.csv", "--save", clone / "m.json")
    assert code == 0 and (clone / "scores" / "users.csv").is_file() and (clone / "m.json").is_file(), err


def test_evaluate_outputs_follow_the_exit_contract(predictions, root, tmp_path, capsys, monkeypatch):
    """A folder that cannot be written or a file where a folder is needed is an input error (2), a full disk a stop
    (3) that keeps the file there; missing parents are made, also with --candidates."""
    candidates = tmp_path / "c.parquet"
    Benchmark(root).candidates("amazon_x", "test", max_users=5).to_parquet(candidates)
    argv = ["evaluate", predictions / "amazon_x.parquet", "--candidates", candidates]
    code, _, err = textprefbench(capsys, *argv, "--per-user", tmp_path / "new" / "users.csv",
                                 "--save", tmp_path / "new2" / "m.json")
    assert code == 0 and (tmp_path / "new" / "users.csv").is_file() and (tmp_path / "new2" / "m.json").is_file(), err
    (tmp_path / "file").write_text("x")
    code, _, err = textprefbench(capsys, *argv, "--save", tmp_path / "file" / "m.json")
    assert code == 2 and f"cannot write {tmp_path / 'file'} (" in err and "choose a destination you can write" in err
    folder = tmp_path / "ro"
    folder.mkdir()
    folder.chmod(0o555)
    try:
        if not os.access(folder, os.W_OK):
            code, _, err = textprefbench(capsys, *argv, "--save", folder / "m.json")
            assert code == 2 and "Permission denied" in err, err
    finally:
        folder.chmod(0o755)
    saved = tmp_path / "new2" / "m.json"
    before = saved.read_bytes()

    def full(self, *args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(self))

    monkeypatch.setattr(Path, "write_text", full)
    code, _, err = textprefbench(capsys, *argv, "--save", saved)
    assert code == 3 and "free some space, then rerun the command" in err and saved.read_bytes() == before, err


def test_evaluate_per_user_keeps_the_compression_of_its_name(root, stub_run, predictions, tmp_path, capsys):
    """--per-user is compressed or archived as pandas infers from its name (a zip member named after it),
    written through a temporary file, from a run and with --candidates; pandas reads it back."""
    candidates = tmp_path / "c.parquet"
    Benchmark(root).candidates("amazon_x", "test", max_users=5).to_parquet(candidates)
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


def test_evaluate_outputs_never_overwrite_an_export(root, stub_run, tmp_path, capsys):
    """--save or --per-user on a file that --export writes is refused before anything is written; another file in
    the export folder is not."""
    exports = tmp_path / "exports"
    for flag in ("--save", "--per-user"):
        code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--export", exports, flag,
                                     exports / "amazon_x.parquet")
        assert code == 2 and "is the same file as --export (amazon_x)" in err and not exports.exists(), err
    code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--export", exports, "--per-user",
                                 exports / "users.csv", "--save", exports / "m.json")
    assert code == 0 and (exports / "amazon_x.parquet").read_bytes()[:4] == b"PAR1", err


def test_evaluate_unwritable_destinations_are_input_errors(root, stub_run, tmp_path, capsys):
    """An --export folder that cannot be written (PyArrow names no file) and a --save through a loop of links exit
    2, naming the destination."""
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--save", tmp_path / "loop" / "m.json")
    assert code == 2 and "is not a valid path" in err, err
    folder = tmp_path / "ro"
    folder.mkdir(mode=0o555)
    try:
        if not os.access(folder, os.W_OK):
            code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--export", folder)
            assert code == 2 and f"cannot write {folder / 'amazon_x.parquet'}" in err, err
    finally:
        folder.chmod(0o755)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_python_evaluate_exports_only_where_git_ignores(root, stub_run, tmp_path):
    clone = fakes.make_clone(tmp_path / "clone", ["/scores/"])
    bench = Benchmark(root)
    with pytest.raises(InputError, match="not ignored by git"):
        results.evaluate(bench, stub_run, "test", ["amazon_x"], export=clone / "raw")
    (clone / "visible").mkdir()
    (clone / "scores").mkdir()
    (clone / "scores" / "amazon_x.parquet").symlink_to(clone / "visible" / "amazon_x.parquet")
    with pytest.raises(InputError, match="leads out of"):
        results.evaluate(bench, stub_run, "test", ["amazon_x"], export=clone / "scores")
    assert not (clone / "raw").exists() and os.listdir(clone / "visible") == []
    with pytest.raises(InputError, match="export .* is inside the benchmark download"):
        results.evaluate(bench, stub_run, "test", ["amazon_x"], export=root / "scores")
    assert not (root / "scores").exists()


def test_evaluate_reads_literal_na_ids_from_csv(tmp_path, capsys):
    """"NA" is an id of a custom CSV, not a missing value."""
    (tmp_path / "p.csv").write_text("user_id,item_id,score\nu,x,1\nu,y,0\nNA,x,0\nNA,y,1\n")
    (tmp_path / "c.csv").write_text("user_id,item_id,label\nu,x,1\nu,y,0\nNA,x,1\nNA,y,0\n")
    code, text, err = textprefbench(capsys, "evaluate", tmp_path / "p.csv", "--candidates", tmp_path / "c.csv")
    assert code == 0 and "auc: 0.500000" in text and "n_users: 2" in text, err


@pytest.mark.parametrize("extra, message", [
    (["--partial"], "--partial applies to prediction files"),
    (["--save", "{root}/m.json"], "is inside the benchmark download"),
    (["--export", "{root}/scores"], "is inside the benchmark download"),
    (["--max-users", "6"], "scored 5 users of amazon_x: use --max-users 5 or fewer"),
])
def test_evaluate_run_refusals(root, stub_run, capsys, extra, message):
    code, _, err = textprefbench(capsys, "evaluate", stub_run, "--data", root,
                                 *[value.format(root=root) for value in extra])
    assert code == 2 and message in err, err


def test_evaluate_other_refusals(root, stub_run, predictions, tmp_path, capsys):
    candidates = tmp_path / "c.parquet"
    Benchmark(root).candidates("amazon_x", "test").to_parquet(candidates)
    for argv, message in [
        ([tmp_path / "missing"], "no such run folder or predictions file"),
        ([tmp_path], "holds neither a run"),
        ([predictions, "--export", tmp_path / "x"], "--export writes the scores of a run folder"),
    ]:
        code, _, err = textprefbench(capsys, "evaluate", *argv, "--data", root)
        assert code == 2 and message in err, (argv, err)
    for extra, message in [  # --candidates reads no benchmark
        (["--max-users", 5], "--max-users needs the benchmark"),
        (["--data", root], "--data needs the benchmark"),
        (["--split", "train"], "--split needs the benchmark"),
        (["--revision", "main"], "--revision needs the benchmark"),
        (["--dataset", "amazon_x"], "--dataset needs the benchmark"),
    ]:
        code, _, err = textprefbench(capsys, "evaluate", predictions / "amazon_x.parquet", "--candidates", candidates,
                                     *extra)
        assert code == 2 and message in err, (extra, err)
    for argv, message in [
        ([predictions, "--candidates", candidates], "takes one predictions file"),
        ([predictions / "amazon_x.parquet", "--candidates", tmp_path / "c.txt"], "no such file"),
    ]:
        code, _, err = textprefbench(capsys, "evaluate", *argv)
        assert code == 2 and message in err, (argv, err)


def test_evaluate_a_smaller_sample_and_other_metrics(root, stub_run, capsys):
    code, text, _ = textprefbench(capsys, "evaluate", stub_run, "--data", root, "--max-users", 3, "--metrics",
                                  "auc,precision@3,ndcg@5", "--dataset", "goodreads_x")
    lines = text.splitlines()
    assert code == 0 and lines[0] == "| Dataset | Users | NDCG@5 | AUC | P@3 | Unscored | Output tokens |"
    assert lines[2].startswith("| goodreads_x | 3 |") and len(lines) == 3

"""`download` and `preview`, and the shared helpers of the command modules."""
import argparse
import json
from pathlib import Path

import fakes
import pandas as pd
import pytest
from cli_fakes import make_download, textprefbench, write_profiler_inputs
from test_fit import goodreads_user

from textprefbench import hub
from textprefbench.cli import data
from textprefbench.data import Benchmark
from textprefbench.datasets import table_path
from textprefbench.errors import InputError
from textprefbench.llm import tasks, vllm
from textprefbench.llm.backends import estimate_tokens
from textprefbench.text import fit, prompts


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_download(tmp_path_factory.mktemp("cli") / "bench")


def test_download_prints_the_parts(root, capsys, monkeypatch, tmp_path):
    calls = []

    def download(**options):
        calls.append(options)
        return root

    monkeypatch.setattr(hub, "download", download)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    code, out, _ = textprefbench(capsys, "download", "--include", "baselines", "--include", "core", "--local-dir",
                                 tmp_path / "local", "--revision", "main")
    assert code == 0
    assert calls == [{"revision": "main", "local_dir": tmp_path / "local", "include": ["baselines", "core"],
                      "offline": False}]
    files = json.loads((root / "MANIFEST.json").read_text())["files"]
    lines = out.splitlines()
    assert lines[0] == f"TextPrefBench (no revision recorded) in {root}"  # a folder without source.json
    assert [line.split(":")[0].strip() for line in lines[1:]] == ["core", "baselines"]
    core = [rel for rel in files if hub.part_of(rel) == "core"]
    assert lines[1].startswith(f"  core: {len(core)} files and MANIFEST.json, ")
    code, out, _ = textprefbench(capsys, "download", "--include", "all")
    assert code == 0 and calls[-1]["include"] == ["all"] and len(out.splitlines()) == 4
    assert textprefbench(capsys, "download")[0] == 0 and calls[-1]["include"] == ["core"]
    assert textprefbench(capsys, "download", "--include", "weights")[0] == 2
    code, _, err = textprefbench(capsys, "download", "--data", tmp_path / "local")  # not a destination
    assert code == 2 and "unrecognized arguments: --data" in err and len(calls) == 3


def test_preview_shows_the_first_chat(root, capsys):
    bench = Benchmark(root)
    code, out, _ = textprefbench(capsys, "preview", "--data", root, "--dataset", "goodreads_x", "--max-users", 2)
    task = tasks.score_task(bench, "goodreads_x", "test", max_users=2, shard=(0, 1), linked=False, own_profiles=None)
    system, user = task.chat(task.keys()[0])
    assert code == 0
    assert out == ("===== goodreads_x: prompt 1 of 20, from the first 2 sampled users\n\n"
                   f"--- system\n{system['content']}\n\n"
                   f"--- user\n{user['content']}\n\n")
    code, out, _ = textprefbench(capsys, "preview", "--data", root)
    assert code == 0 and out.count("===== ") == 2 and "amazon_x: prompt 1 of 10, from the first sampled user" in out


def test_preview_with_linked_items_and_the_profiler(root, capsys):
    linked = fakes.linked_dir(root)
    bench = Benchmark(root, linked=linked)
    code, out, _ = textprefbench(capsys, "preview", "--data", root, "--linked", linked, "--dataset", "amazon_x")
    first = bench.candidates("amazon_x", "test", max_users=1).item_id.iloc[0]
    assert code == 0 and bench.item_text("amazon_x")[first] in out
    code, out, _ = textprefbench(capsys, "preview", "--data", root, "--linked", linked, "--profiler", "--split",
                                 "train", "--dataset", "goodreads_x")
    user = bench.sample_users("goodreads_x", "train", 1)[0]
    assert code == 0 and out == "===== goodreads_x: prompt 1 of 1, from the first sampled user\n\n" + "".join(
        f"--- {m['role']}\n{m['content']}\n\n"
        for m in prompts.profiler_chat("goodreads_x", bench.profiler_inputs("goodreads_x", "train")[user]))
    code, _, err = textprefbench(capsys, "preview", "--data", root, "--profiler")
    assert code == 2 and "pass --linked DIR" in err


def test_preview_shows_the_profiler_input_that_profile_sends(tmp_path, capsys, monkeypatch):
    """With --profiler, the first user's input as `profile` would send it: shortened to the settings' prompt limit,
    counted with the model's tokenizer (vllm with --model) or the byte estimate."""
    root = make_download(tmp_path / "bench")
    rows = len(pd.read_parquet(fakes.linked_dir(root) / table_path("goodreads_x", "profiler_inputs", "train")))
    long = goodreads_user(reviews=(2000,) * 10)
    write_profiler_inputs(root, "goodreads_x", "train", [long] * rows)
    args = ["preview", "--data", root, "--linked", fakes.linked_dir(root), "--profiler", "--split", "train",
            "--dataset", "goodreads_x", "--max-users", 2]
    code, out, _ = textprefbench(capsys, *args)
    title = "===== goodreads_x: prompt 1 of 2, from the first 2 sampled users"
    assert code == 0 and out.startswith(f"{title}\n") and long in out  # within 100,000

    def estimate(text):
        return estimate_tokens(prompts.profiler_chat("goodreads_x", text))

    def model_tokens(text):
        return vllm.chat_tokens(fakes.FakeTokenizer(), prompts.profiler_chat("goodreads_x", text), {})

    monkeypatch.setattr(vllm, "open_tokenizer", lambda model, settings, trust_remote_code: fakes.FakeTokenizer())
    for options, tokens, note in ((["--backend", "stub"], estimate, ", tokens estimated as UTF-8 bytes / 4.4"),
                                  (["--model", "org/m"], model_tokens, "")):
        limit = tokens(long) * 2 // 3
        expected = fit.fit_input("goodreads", long, limit, tokens)
        code, out, _ = textprefbench(capsys, *args, *options, "--set", f"max_prompt_tokens={limit}")
        assert code == 0 and out.startswith(
            f"{title}; profiler input shortened from {expected.tokens} to "
            f"{expected.fitted_tokens} tokens ({expected.stage}{note})\n") and f"--- user\n{expected.text}\n" in out
    limit = estimate(long) * 2 // 3
    monkeypatch.setattr(vllm, "open_tokenizer", lambda model, settings, trust_remote_code: None)  # tokenizer_mode
    code, out, _ = textprefbench(capsys, *args, "--model", "org/m", "--set", f"max_prompt_tokens={limit}",
                                 "--set", "engine.tokenizer_mode=mistral")
    assert code == 0 and (", tokens estimated as UTF-8 bytes / 4.4: engine.tokenizer_mode mistral loads its "
                          "tokenizer only in the engine)\n") in out.partition("\n")[0] + "\n"
    refusing = fakes.FakeTokenizer()
    monkeypatch.setattr(refusing, "apply_chat_template", lambda *a, **k: (_ for _ in ()).throw(ValueError("effort")))
    monkeypatch.setattr(vllm, "open_tokenizer", lambda model, settings, trust_remote_code: refusing)
    code, _, err = textprefbench(capsys, *args, "--model", "org/m")
    assert code == 2 and "the chat template refuses these settings (ValueError: effort)" in err


def test_preview_templates_read_no_data(capsys, monkeypatch):
    monkeypatch.setattr(Benchmark, "open", lambda *args, **kwargs: pytest.fail("opened the benchmark"))
    code, out, _ = textprefbench(capsys, "preview", "--template")
    assert code == 0 and out.count("===== ") == 6
    assert "--- user\n" + prompts.user_message("amazon", "{profile}", "{item}") in out
    code, out, _ = textprefbench(capsys, "preview", "--template", "--profiler", "--dataset", "goodreads_x")
    assert code == 0 and out == ("===== goodreads_x: template (goodreads)\n\n--- system\n"
                                 f"{prompts.PROFILER['goodreads']}\n\n--- user\n{{profiler_input}}\n\n")
    for argv, message in ((["--linked", "x"], "--template reads no data"),
                          (["--profiles", "x", "--profiler"], "leave it out with --profiler"),
                          (["--dataset", "netflix_x"], "netflix"),
                          (["--dataset", "amazon_movies_tz"], "no benchmark dataset 'amazon_movies_tz': did you mean "
                                                              "amazon_movies_tv?")):
        code, _, err = textprefbench(capsys, "preview", "--template", *argv)
        assert code == 2 and message in err, err


def test_select_and_outside(root, tmp_path):
    assert data.select(None, ["a", "b"], "here") == ["a", "b"]
    assert data.select(["b", "a", "b"], ["a", "b"], "here") == ["b", "a"]
    with pytest.raises(InputError, match="here has no dataset 'goodreads_y': did you mean goodreads_x"):
        data.select(["goodreads_y"], ["amazon_x", "goodreads_x"], "here")
    bench = Benchmark(root)
    assert data.outside(bench, tmp_path / "x.json", "--save") == tmp_path / "x.json"
    with pytest.raises(InputError, match="--save .* is inside the benchmark download"):
        data.outside(bench, root / "data" / "x.json", "--save")
    with pytest.raises(InputError, match="--export .* holds the benchmark download"):
        data.outside(bench, root.parent, "--export")
    with pytest.raises(InputError, match="--save .* is inside the textprefbench package"):
        data.outside(bench, Path(data.__file__).parent / "x.json", "--save")
    assert data.size(66_300_000) == "66.3 MB" and data.size(512) == "512 bytes"


def test_offline_flag_switches_the_hub_client_offline(monkeypatch):
    import huggingface_hub.constants as constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")  # restored after the test (offline() sets it)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    assert data.offline(argparse.Namespace(offline=False)) is None and not hub.is_offline()
    assert data.offline(argparse.Namespace(offline=True)) is True
    assert hub.is_offline() and constants.HF_HUB_OFFLINE is True

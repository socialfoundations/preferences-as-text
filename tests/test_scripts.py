"""The paper's entry points under scripts/ end to end on the Goodreads fixture DB: build a dataset directory, write
profiles (fake API client), tag the items (fake embedder), draw training pairs, evaluate every model, print the
split statistics and cluster the tags."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from textprefbench import datasets, fileio, identity, tags, testing
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, counted
from textprefbench.llm import store, tasks
from textprefbench.llm.backends import estimate_tokens
from textprefbench.text import prompts

import _goodreads_fixtures as fx
from _fakes import AZURE, assert_one_error_line, install_api, make_clone, os_error, write_selection
import build_dataset
import cluster_user_tags_validation_fit
import extract_pipeline_stats
import generate_item_tags
import generate_profiles
import generate_train_tabular_pairs
import import_paper_profiles
import print_split_stats
import run_eval
import submit_htcondor_jobs
import summarize_best_results
from llms_for_md import protocol
from llms_for_md.figures import plotting
from llms_for_md.pipeline import eval_artifacts
from llms_for_md.sources import goodreads

DATASET = fx.DATASET
CAPS = (150, 60)
SPLIT_ARGS = fx.split_args()
CF_PARAMS = [f"--param={key}={value}" for key, value in fx.CF_PARAMS.items()]


def split_config() -> protocol.SplitConfig:
    return build_dataset.split_config(build_dataset.build_parser().parse_args(
        ["--db-path", "x", "--category", fx.GENRE, "--dataset", DATASET, "--out", "x", *SPLIT_ARGS]))


build = fx.build_dataset_dir


class FakeEmbedder:
    """Deterministic unit vectors from the words of a text (a stand-in for a sentence-transformers model)."""

    def encode(self, texts, *, prompt=None, batch_size=32, show_progress_bar=False, normalize_embeddings=True,
               convert_to_numpy=True):
        rows = []
        for text in texts:
            vector = np.zeros(16)
            for word in text.lower().split():
                vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % 16] += 1.0
            vector[0] += 1e-3   # never a zero row
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows, dtype=np.float32)


def fake_api(monkeypatch, reply) -> list:
    """A fake API that answers `reply(messages)` and sends nothing; returns the requests that reach it."""
    return install_api(monkeypatch, lambda kwargs: testing.fake_completion(reply(kwargs["messages"]))).called


def profile_replies():
    """Replies with a profile whose tags depend on the user's profiler input, except for the first user asked,
    who never gets a tag list (a failed profile)."""
    failing: list[str] = []

    def reply(messages) -> str:
        text = messages[-1]["content"]
        if not failing:
            failing.append(text)
        digest = hashlib.sha256(text.encode()).hexdigest()
        first, second = fx.VOCABULARY[int(digest[:4], 16) % 6], fx.VOCABULARY[int(digest[4:8], 16) % 6]
        return f"This reader likes {first}." if text == failing[0] else f"Likes {first}.\n\n[{first}, {second}]"
    return reply


def profile(out: Path, run_dir: Path, *extra: str, split: str = "test") -> int:
    return generate_profiles.main(["--dataset-dir", str(out), "--dataset", DATASET, "--split", split,
                                   "--model", "azure/fake-model", "--run-dir", str(run_dir), "--workers", "1",
                                   "--log-level", "WARNING", *extra])


def item_tags(out: Path, *args: str) -> int:
    return generate_item_tags.main(["--dataset-dir", str(out), "--dataset", DATASET, *args])


def eval_main(dataset_dir: Path, *args: str, results: Path, split: str | None = "test") -> int:
    return run_eval.main(["--dataset-dir", str(dataset_dir), "--dataset", DATASET, "--results-dir", str(results),
                          *([] if split is None else ["--split", split]), *args])


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(tags, "load_embedder", lambda *args, **kwargs: pytest.fail("the model was loaded"))


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    """The fixture DB, a dataset directory with both train caps, profiles of both splits and item tags."""
    root = tmp_path_factory.mktemp("scripts")
    db = root / "fixture.db"
    fx.build_fixture_db(db)
    out = root / "dataset"
    caps = ["--train-cap", "n_train_interactions=" + ",".join(map(str, CAPS))]
    assert build(db, out, *caps) == 0
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        for split in ("train", "test"):
            fake_api(patch, profile_replies())
            assert profile(out, root / f"run_{split}", split=split) == 0
        patch.setattr(generate_item_tags.tags, "load_embedder", lambda *args, **kwargs: FakeEmbedder())
        assert item_tags(out, "--k", "3", "--log-level", "WARNING") == 0
    return {"root": root, "db": db, "out": out, "printed": printed.getvalue()}


def test_build_dataset_is_the_protocol(built, tmp_path):
    """The script's directory holds the protocol's tables (the paper's draws) and the pool users of each cap."""
    source = goodreads.load(built["db"], fx.GENRE)
    expected = protocol.build_dataset(source, DATASET, tmp_path / "direct", split_config=split_config(),
                                      candidate_config=protocol.CandidateConfig(n_users=None))
    for table, split in (("candidates", "train"), ("candidates", "test"), ("interactions", "pool"),
                         ("profiler_inputs", "test"), ("item_text", "items")):
        rel = datasets.table_path(DATASET, table, split)
        assert identity.table_digest(built["out"] / rel) == identity.table_digest(expected / rel), rel
    bench = Benchmark(built["out"])
    config = split_config()
    rng = np.random.RandomState(config.seed)
    split = protocol.split_users(source, config, rng)
    for cap in CAPS:
        users = bench.table(DATASET, "train_caps", f"n_train_interactions-{cap}").user_id.tolist()
        assert users == protocol.train_cap(source, split, config, n_train_interactions=cap).tolist()
    for which in ("train", "test"):   # heldout: every held-out interaction of the users with candidates
        heldout = bench.table(DATASET, "heldout", which)
        drawn = set(bench.table(DATASET, "candidates", which).user_id)
        expected = split.eval.loc[split.eval.user_id.astype(str).isin(drawn), ["user_id", "item_id"]].astype(str)
        assert heldout.astype(str).values.tolist() == expected.drop_duplicates().values.tolist()
        hits = bench.table(DATASET, "candidates", which).query("label == 1")
        assert set(map(tuple, hits[["user_id", "item_id"]].to_numpy())) <= set(map(tuple, heldout.to_numpy()))


def test_build_dataset_checks_its_files_before_the_source_loads(built, tmp_path, monkeypatch, capsys):
    """`planned_keys` names every table the build writes, so that a link inside --out that leads out of it is
    refused before the source loads."""
    caps = ("--train-cap", "n_train_interactions=60")
    assert build(built["db"], tmp_path / "built", *caps) == 0
    written = {rel for rel in Benchmark(tmp_path / "built").manifest["files"] if rel.endswith(".parquet")}
    args = build_dataset.build_parser().parse_args(["--db-path", "x", "--category", fx.GENRE, "--dataset", DATASET,
                                                    "--out", "x", *SPLIT_ARGS, *caps])
    assert {datasets.table_path(DATASET, *key) for key in build_dataset.planned_keys(args, {})} == written
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "data").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    monkeypatch.setattr(build_dataset, "load_source", lambda args: pytest.fail("the source was loaded"))
    assert build(built["db"], tmp_path / "nested") == 2 and "through a symbolic link" in capsys.readouterr().err
    assert not os.listdir(tmp_path / "elsewhere")


def test_build_dataset_adds_heldout_to_an_older_directory(built, tmp_path, capsys):
    """A directory without the heldout tables is refused by the pairs script;
    the same build command again adds them and keeps the other tables."""
    source = goodreads.load(built["db"], fx.GENRE)
    old = protocol.build_dataset(source, DATASET, tmp_path / "old", split_config=split_config(),
                                 candidate_config=protocol.CandidateConfig(n_users=None))
    before = json.loads((old / "MANIFEST.json").read_text())["files"]
    assert generate_train_tabular_pairs.main(["--dataset-dir", str(old), "--dataset", DATASET, "--output-path",
                                              str(tmp_path / "pairs"), "--user-source", "validation_test"]) == 2
    assert "no heldout table of train, test" in capsys.readouterr().err
    assert build(built["db"], old) == 0
    after = json.loads((old / "MANIFEST.json").read_text())["files"]
    assert {rel: after[rel] for rel in before} == before
    heldout = {datasets.table_path(DATASET, "heldout", which) for which in ("train", "test")}
    assert {rel for rel in after if "/heldout/" in rel} == heldout


def test_profiles_and_item_tags(built, capsys):
    bench = Benchmark(built["out"])
    for split in ("train", "test"):
        profiles = bench.table(DATASET, "profiles", split)
        inputs = bench.profiler_inputs(DATASET, split)
        assert set(profiles.user_id) <= set(inputs.index) and len(profiles)
        assert profiles.user_id.tolist() == [u for u in inputs.index if u in set(profiles.user_id)]  # file order
        assert profiles.writer_model.eq("azure/fake-model").all()
        assert all(set(tags) <= set(fx.VOCABULARY) for tags in profiles.tags)
        assert len(profiles) == len(inputs) - 1   # the failed profile
        assert profiles.profile_text.str.startswith("Likes ").all()
        vocabulary = sorted({tag for tags in profiles.tags for tag in tags})
        item_tags = bench.item_tags(DATASET, split)
        assert len(item_tags) == len(bench.items(DATASET))
        assert all(len(tags) == min(3, len(vocabulary)) and set(tags) <= set(vocabulary) for tags in item_tags)


def test_profiles_resume_without_requests(built, monkeypatch, tmp_path):
    """A second run on a finished run folder sends nothing and writes the same table (kept as is)."""
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(built["out"], built["root"] / "run_test") == 0
    assert requests == []


def test_profiles_shorten_the_prompts_over_the_limit(built, tmp_path, monkeypatch, capsys):
    """Prompts over the limit are shortened, counted with the API backend's byte estimate: no request exceeds it,
    the answer rows and the run record it, and the summary counts the users shortened."""
    assert build(built["db"], tmp_path / "dataset") == 0
    inputs = Benchmark(tmp_path / "dataset").profiler_inputs(DATASET, "test")
    tokens = sorted(estimate_tokens(prompts.profiler_chat(DATASET, text)) for text in inputs)
    limit = tokens[len(tokens) // 2]
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(tmp_path / "dataset", tmp_path / "run", "--set", f"profile.max_prompt_tokens={limit}") == 0
    assert max(estimate_tokens(request["messages"]) for request in requests) <= limit
    part = tmp_path / "run" / DATASET / "test" / "part-0-of-1"
    run = json.loads((part / "run.json").read_text())
    assert (run["max_prompt_tokens"], run["token_estimate"]) == (limit, "utf8_bytes/4.4")
    fitted = {row["user_id"] for row in list(fileio.iter_jsonl(part / "answers.jsonl")) if "fitted" in row}
    assert fitted and f"; {counted(len(fitted), 'user')} with shortened profiler inputs" in capsys.readouterr().out


def test_profiles_test_run_writes_no_table(built, tmp_path, monkeypatch, capsys):
    """--max-users is a test run: its replies stay in the run folder and the directory keeps no profiles table, so
    the full run that follows can write its own."""
    assert build(built["db"], tmp_path / "dataset") == 0
    fake_api(monkeypatch, profile_replies())
    assert profile(tmp_path / "dataset", tmp_path / "test_run", "--max-users", "2") == 0
    assert "no table was written" in capsys.readouterr().out
    manifest = Benchmark(tmp_path / "dataset").manifest["files"]
    assert datasets.table_path(DATASET, "profiles", "test") not in manifest
    fake_api(monkeypatch, profile_replies())
    assert profile(tmp_path / "dataset", tmp_path / "full_run") == 0
    profiles = Benchmark(tmp_path / "dataset").table(DATASET, "profiles", "test")
    assert len(profiles) == len(Benchmark(tmp_path / "dataset").profiler_inputs(DATASET, "test")) - 1


def test_profiles_table_written_once_refused_before_requests(built, monkeypatch, tmp_path, capsys):
    """A new run on a directory that holds the split's profiles stops before its first request (the table could
    not be stored) and names the way out."""
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(built["out"], tmp_path / "another_run") == 2
    assert requests == []
    err = capsys.readouterr().err
    assert "already holds the profiles" in err and "nothing was sent" in err and "build_dataset.py" in err


def test_profiles_over_the_token_limit_name_the_option_of_the_script(built, monkeypatch, tmp_path, capsys):
    """A prompt above the client's token limit is refused before a request, naming this script's option."""
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(built["out"], tmp_path / "run", "--max-users", "1", "--max-api-tpm", "2") == 2
    err = capsys.readouterr().err
    assert requests == [] and "raise --max-api-tpm" in err and "--max-tpm" not in err, err


@pytest.mark.parametrize("option", ["--attempts", "--max-users", "--max-api-rpm", "--timeout-s", "--max-requests"])
def test_profiles_refuse_a_bad_limit_before_the_run_folder(built, monkeypatch, tmp_path, capsys, option):
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(built["out"], tmp_path / "run", option, "0") == 2
    assert requests == [] and not (tmp_path / "run").exists() and f"{option} must be" in capsys.readouterr().err


def test_profiles_refusals_name_a_new_run_folder(built, monkeypatch, tmp_path, capsys):
    """The advice names a run folder, not the package's --out: for no profile at all (with a larger --attempts,
    which is part of a run's identity), and for a resume with another prompt limit."""
    assert build(built["db"], tmp_path / "dataset") == 0
    fake_api(monkeypatch, lambda messages: "No tag list here.")
    assert profile(tmp_path / "dataset", tmp_path / "run") == 2
    assert "profile again with more --attempts into a new run folder" in capsys.readouterr().err
    assert profile(tmp_path / "dataset", tmp_path / "run", "--set", "max_prompt_tokens=0") == 2
    err = capsys.readouterr().err
    assert "a different token_estimate, max_prompt_tokens" in err and "use one run folder per run" in err, err
    assert "--out" not in err


def test_profiles_take_the_settings_of_the_profile_task(built, monkeypatch, tmp_path):
    """`--set profile.KEY=VALUE` (the package's syntax for the profile task only) reaches the requests."""
    assert build(built["db"], tmp_path / "dataset") == 0
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(tmp_path / "dataset", tmp_path / "run", "--set", "profile.request.max_completion_tokens=9000") == 0
    assert requests and {kwargs.get("max_completion_tokens") for kwargs in requests} == {9000}


def test_profiles_ask_four_times_as_the_paper(built, monkeypatch, tmp_path):
    """The paper asked up to three more times after a reply without tags (max_retries_invalid_answers=3): a user who
    never gets tags is asked 4 times, every other user once."""
    assert generate_profiles.build_parser().get_default("attempts") == generate_profiles.PROFILE_ATTEMPTS == 4
    assert build(built["db"], tmp_path / "dataset") == 0
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(tmp_path / "dataset", tmp_path / "run") == 0
    asked = pd.Series([kwargs["messages"][-1]["content"] for kwargs in requests]).value_counts()
    assert sorted(asked.tolist(), reverse=True) == [4] + [1] * (len(asked) - 1)


def test_item_tags_written_once_refused_before_the_model(built, no_model, capsys):
    assert item_tags(built["out"], "--k", "4", "--log-level", "WARNING") == 2
    assert "already holds the item tags" in capsys.readouterr().err


def test_an_unusable_table_destination_is_refused_before_the_requests_and_the_model(built, monkeypatch, tmp_path,
                                                                                    capsys, no_model):
    """The files a full run would write are checked first: a link out of the dataset directory where the profiles or
    item tags go, or a folder where the table goes, costs no request and no model load."""
    out = tmp_path / "dataset"
    assert build(built["db"], out) == 0
    (tmp_path / "elsewhere").mkdir()

    def link(table: str, split: str) -> Path:
        folder = (out / datasets.table_path(DATASET, table, split)).parent
        folder.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
        return folder

    profiles = link("profiles", "test")
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(out, tmp_path / "run") == 2 and requests == []
    profiles.unlink()
    (out / datasets.table_path(DATASET, "profiles", "test")).mkdir(parents=True)  # a folder where the table goes
    assert profile(out, tmp_path / "run") == 2 and requests == []
    (out / datasets.table_path(DATASET, "profiles", "test")).rmdir()
    for split in ("train", "test"):
        fake_api(monkeypatch, profile_replies())
        assert profile(out, tmp_path / f"run_{split}", split=split) == 0
    link("item_tags", "items")
    assert item_tags(out, "--log-level", "WARNING") == 2
    err = capsys.readouterr().err
    assert err.count("through a symbolic link") == 2 and err.count("profiles/test.parquet is a folder") == 1


def test_a_file_that_cannot_be_the_table_is_refused_before_the_requests(built, monkeypatch, tmp_path, capsys):
    """A file where the profiles table or its user_order goes that the directory does not list: one that is no
    Parquet file, or no permutation (or not the one it writes), costs no request; the table of an earlier run that
    stopped before its MANIFEST entry is compared at the write and kept."""
    out = tmp_path / "dataset"
    assert build(built["db"], out) == 0
    table = out / datasets.table_path(DATASET, "profiles", "test")
    table.parent.mkdir(parents=True)
    table.write_bytes(b"old unfinished data")
    requests = fake_api(monkeypatch, profile_replies())
    assert profile(out, tmp_path / "run") == 2 and requests == []
    assert "test.parquet exists and is not a Parquet file" in capsys.readouterr().err
    shutil.copyfile(built["out"] / datasets.table_path(DATASET, "profiles", "test"), table)
    order = out / datasets.user_order_path(DATASET, "test")
    order.parent.mkdir(parents=True, exist_ok=True)
    np.save(order, np.array([0, 1, 1], dtype=np.uint16))
    assert profile(out, tmp_path / "run") == 2 and requests == []
    assert "exists and is not a user_order" in capsys.readouterr().err
    np.save(order, np.array([1, 0], dtype=np.uint16))  # a permutation, but not the rows in order, which it writes
    assert profile(out, tmp_path / "run") == 2 and requests == []
    assert "holds another user order than the profile rows in order" in capsys.readouterr().err
    np.save(order, np.arange(len(Benchmark(out).profiler_inputs(DATASET, "test")) + 1, dtype=np.uint16))  # too long
    assert profile(out, tmp_path / "run") == 2 and requests == []
    assert "holds another user order than the profile rows in order" in capsys.readouterr().err
    order.unlink()
    assert profile(out, tmp_path / "run") == 0 and requests
    assert Benchmark(out).table(DATASET, "profiles", "test").equals(Benchmark(built["out"]).table(
        DATASET, "profiles", "test"))


def test_profiles_from_rebuilds_for_the_profiled_users(built, tmp_path, capsys):
    """A user with candidates and no profile: the script names the rebuild; --profiles-from draws candidates only
    for the profiled users (the paper's filter) and copies the profiles over."""
    first = Benchmark(built["out"])
    assert "--profiles-from" in built["printed"]
    assert build(built["db"], tmp_path / "again", "--profiles-from", str(built["out"])) == 0
    again = Benchmark(tmp_path / "again")
    for split in ("train", "test"):
        profiled = set(first.table(DATASET, "profiles", split).user_id)
        drawn = set(again.table(DATASET, "candidates", split).user_id)
        assert drawn <= profiled
        assert again.table(DATASET, "profiles", split).equals(first.table(DATASET, "profiles", split))
    # A CF run records the profile interactions it folded in: those of the profiled users only.
    cf = evaluate({"out": tmp_path / "again"}, tmp_path, "cf", "--split", "test", "--model",
                  "collaborative_filtering_baseline", *CF_PARAMS)
    folded = cf["data_details"]["n_profile_interactions_actual"]
    assert folded == len(again.profile_interactions(DATASET, "test")) < len(first.profile_interactions(DATASET, "test"))
    assert build(built["db"], built["out"], "--profiles-from", str(built["out"])) == 2


def test_profiles_from_refuses_profiles_of_another_split(built, tmp_path, capsys):
    """Another seed or other split arguments give other profiler inputs: refused before anything is written."""
    for n, changed in enumerate((["--seed", "7"], ["--seed", "99"], ["--n-profile-users", "2"])):
        out = tmp_path / f"again_{n}"
        assert build(built["db"], out, *changed, "--profiles-from", str(built["out"])) == 2   # last value wins
        assert "other profiler inputs" in capsys.readouterr().err
        assert not (out / "MANIFEST.json").exists()
    assert build(built["db"], tmp_path / "first") == 0   # profiles of a user without a profiler input: counted
    tables = {}
    for which in ("train", "test"):
        copied = Benchmark(built["out"]).table(DATASET, "profiles", which)
        tables["profiles", which] = pd.concat([copied, copied.iloc[:1].assign(user_id="someone-else")])
    datasets.write_dataset(tmp_path / "first", DATASET, tables)
    capsys.readouterr()
    assert build(built["db"], tmp_path / "again", "--profiles-from", str(tmp_path / "first")) == 2
    err = capsys.readouterr().err
    assert "profiles 1 user of" in err and "without a profiler input in this build" in err and "someone-else" not in err


def test_profiles_from_needs_both_splits_and_rows(built, tmp_path, capsys):
    """A directory with the profiles of one split is refused unless --allow-missing-split (that split then has no
    profile filter); an empty profiles table is refused."""
    assert build(built["db"], tmp_path / "first") == 0
    copied = Benchmark(built["out"]).table(DATASET, "profiles", "test")
    datasets.write_dataset(tmp_path / "first", DATASET, {("profiles", "test"): copied})
    assert build(built["db"], tmp_path / "b", "--profiles-from", str(tmp_path / "first")) == 2
    assert "--allow-missing-split" in capsys.readouterr().err
    assert build(built["db"], tmp_path / "c", "--allow-missing-split") == 2
    assert build(built["db"], tmp_path / "d", "--profiles-from", str(tmp_path / "first"),
                 "--allow-missing-split") == 0
    again, plain = Benchmark(tmp_path / "d"), Benchmark(tmp_path / "first")
    assert set(again.table(DATASET, "candidates", "test").user_id) <= set(copied.user_id)
    assert again.table(DATASET, "candidates", "train").equals(plain.table(DATASET, "candidates", "train"))
    assert datasets.table_path(DATASET, "profiles", "train") not in again.manifest["files"]
    assert build(built["db"], tmp_path / "empty") == 0
    datasets.write_dataset(tmp_path / "empty", DATASET, {("profiles", which): copied.iloc[:0]
                                                         for which in ("train", "test")})
    capsys.readouterr()
    assert build(built["db"], tmp_path / "e", "--profiles-from", str(tmp_path / "empty")) == 2
    assert "empty profiles table" in capsys.readouterr().err


def evaluate(built, tmp_path: Path, name: str, *args: str) -> dict:
    results = tmp_path / name
    assert eval_main(built["out"], *args, results=results, split=None) == 0
    (stats_file,) = results.glob("*_eval_stats.json")
    assert len(list(results.glob("*_predictions.csv"))) == len(list(results.glob("*_eval.log"))) == 1
    return json.loads(stats_file.read_text())


def test_run_eval_equals_evaluate(built, tmp_path):
    """The script is `eval_artifacts.evaluate` with the job's parameters: the seed of seeded models, the train cap
    of its table, n_train_interactions in data_details."""
    bench = Benchmark(built["out"])
    stats = evaluate(built, tmp_path, "cf", "--split", "test", "--model", "collaborative_filtering_baseline",
                     *CF_PARAMS, "--n-train-interactions", "60")
    users = bench.table(DATASET, "train_caps", "n_train_interactions-60").user_id.tolist()
    params = dict(fx.CF_PARAMS)
    direct = eval_artifacts.evaluate("collaborative_filtering_baseline", bench, DATASET, "test",
                                     {**params, "seed": 123, "train_users": users}, results_dir=tmp_path / "direct",
                                     data_details={"n_train_interactions": 60})
    assert stats["eval_metrics"] == direct["eval_metrics"]
    assert stats["data_details"]["n_train_interactions"] == 60
    assert stats["data_details"]["n_train_users_actual"] == len(users)
    random_stats = evaluate(built, tmp_path, "random", "--split", "train", "--model", "random_baseline",
                            "--seed", "7")
    assert random_stats["classifier_details"]["seed"] == 7 and random_stats["eval_split"] == "validation"
    popularity = evaluate(built, tmp_path, "pop", "--split", "test", "--model", "review_count_baseline",
                          "--n-eval-users", "2")
    assert popularity["data_details"]["n_eval_users"] == 2


@pytest.mark.parametrize("args, message", [
    (["--model", "random_baseline", "--n-train-interactions", "60"], "takes no train cap"),
    (["--model", "review_count_baseline", "--n-train-interactions", "61"], "no train_caps table"),
    (["--model", "review_count_baseline", "--param", "seed=7"], "takes no parameter seed"),
    (["--model", "collaborative_filtering_baseline", "--n-train-interactions", "60", "--param", "train_users=[]"],
     "not as --param"),
    (["--model", "unknown_baseline"], "unknown model"),
])
def test_run_eval_refusals(built, tmp_path, capsys, args, message):
    assert eval_main(built["out"], *args, results=tmp_path) == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.glob("*_eval_stats.json"))


@pytest.mark.parametrize("missing", ["BIFROST_KEY", "BIFROST_API_BASE"])
def test_a_missing_gateway_variable_is_an_input_error(built, profiled, tmp_path, monkeypatch, capsys, missing):
    """A bifrost/ model without one of the gateway's variables: exit 2 with a message that names it, nothing sent,
    for profiles and for scoring."""
    requests = fake_api(monkeypatch, profile_replies())
    for script in (generate_profiles, run_eval):
        monkeypatch.setattr(script, "load_dotenv", lambda: None)
    monkeypatch.setenv("BIFROST_KEY", "fake-gateway-key")
    monkeypatch.setenv("BIFROST_API_BASE", "https://gateway.example/openai")
    monkeypatch.delenv(missing)
    assert build(built["db"], tmp_path / "dataset") == 0
    assert generate_profiles.main(["--dataset-dir", str(tmp_path / "dataset"), "--dataset", DATASET, "--split",
                                   "test", "--model", "bifrost/fake-model", "--run-dir", str(tmp_path / "profiles"),
                                   "--log-level", "WARNING"]) == 2
    argv = llm_argv(profiled, tmp_path / "results", tmp_path / "scores")
    argv[argv.index("azure/fake-model")] = "bifrost/fake-model"
    assert run_eval.main(argv) == 2
    assert capsys.readouterr().err.count(f"'{missing}' environment variable") == 2 and requests == []


def test_a_selection_refuses_a_folder_of_several_runs(built, tmp_path, monkeypatch, capsys):
    """A selection links run folders, not files: one --results-dir reused for the CF fits of both train caps cannot
    say which fit was selected, so summarize_best_results.py refuses to link it, and the figures and the pipeline
    statistics refuse such a folder. With a folder per configuration all three read the selected fit."""
    stamps = iter(range(10))
    monkeypatch.setattr(eval_artifacts, "results_file_prefix", lambda model, split: f"2026-01-01_0{next(stamps)}_cf")
    root = tmp_path / "goodreads_history-and-biography_gpt-5"
    for split, folder in (("train", "validation"), ("test", "test")):
        for cap in CAPS:
            assert eval_main(built["out"], "--model", "collaborative_filtering_baseline", *CF_PARAMS,
                             "--n-train-interactions", str(cap), "--log-level", "WARNING", split=split,
                             results=root / folder / "cf") == 0

    def select(cap: int) -> Path:
        monkeypatch.setattr(sys, "argv", [
            "summarize_best_results.py", "--results-dir", str(root), "--selection-metric", "user_wise_ndcg_at_10",
            "--update-symlinks", "--symlinks-dir", f"cap-{cap}",
            "--config-filter", f"CollaborativeFilteringClassifier:n_train_interactions={cap}"])
        summarize_best_results.main()
        return root / "test" / f"cap-{cap}_sel-ndcg-at-10"

    def figure_cap(selected: Path) -> int:
        """The train cap of the CF fit in the figures' bundle."""
        bundle = plotting.load_results_bundle(dataset_name=selected, results_base_dir=root, create_images_dir=False,
                                              selection_metric="user_wise_ndcg_at_10")
        return bundle.model_results["CollaborativeFilteringClassifier"]["data_details"]["n_train_interactions"]

    def stats_total(selected: Path) -> int:
        """The CF training interactions of the pipeline statistics."""
        variant = selected.name.split("_sel-")[0]
        return extract_pipeline_stats._extract_dataset(root, "user_wise_ndcg_at_10", variant)["cf_train_test"]

    with pytest.raises(SystemExit) as raised:
        select(60)
    assert raised.value.code == 1 and "give each configuration its own --results-dir" in capsys.readouterr().err
    assert not (root / "test" / "cap-60_sel-ndcg-at-10").exists()
    manual = root / "test" / "manual_sel-ndcg-at-10"
    manual.mkdir()
    (manual / "cf").symlink_to(root / "test" / "cf", target_is_directory=True)
    write_selection(manual, [("Collaborative Filtering", None, "cf")])
    for reader in (figure_cap, stats_total):
        with pytest.raises(ValueError, match="give each configuration its own --results-dir"):
            reader(manual)
    (manual / "cf").unlink()
    for folder in (root / "validation" / "cf", root / "test" / "cf"):
        split_by_cap(folder)
    for cap in CAPS:
        details = json.loads(next((root / "test" / f"cf-{cap}").glob("*_eval_stats.json")).read_text())["data_details"]
        selected = select(cap)
        assert figure_cap(selected) == cap
        assert stats_total(selected) == details["n_train_interactions_actual"] + details[
            "n_profile_interactions_actual"]


def test_a_selection_reads_the_run_each_of_its_folders_holds(built, tmp_path, monkeypatch, capsys):
    """A selected run folder holds its run directly: the figures never read a fit in a folder below it (cf/current/
    later) in its place. Two selected run folders of one name (cf/current, popularity/current) would share one link:
    the selection refuses them before it changes a link of either split, also when their names differ only in case
    (one link on a case-insensitive file system)."""
    stamps = iter(range(10))
    monkeypatch.setattr(eval_artifacts, "results_file_prefix", lambda model, split: f"2026-01-01_0{next(stamps)}_x")
    root = tmp_path / "goodreads_history-and-biography_gpt-5"
    runs = (("collaborative_filtering_baseline", 60, "cf/current"), ("collaborative_filtering_baseline", 150,
            "cf/current/later"), ("review_count_baseline", None, "popularity/current"))
    for split, folder in (("train", "validation"), ("test", "test")):
        for model, cap, where in runs:
            extra = [*CF_PARAMS, "--n-train-interactions", str(cap)] if cap else []
            assert eval_main(built["out"], "--model", model, *extra, "--log-level", "WARNING", split=split,
                             results=root / folder / where) == 0
    monkeypatch.setattr(sys, "argv", [
        "summarize_best_results.py", "--results-dir", str(root), "--selection-metric", "user_wise_ndcg_at_10",
        "--update-symlinks", "--symlinks-dir", "cap-60",
        "--config-filter", "CollaborativeFilteringClassifier:n_train_interactions=60"])
    for clash in ("current", "Current"):
        for folder in ("validation", "test"):
            (root / folder / "popularity" / "current").rename(root / folder / "popularity" / clash)
        with pytest.raises(SystemExit) as raised:
            summarize_best_results.main()
        assert raised.value.code == 1 and "have the same name current" in capsys.readouterr().err.lower()
        assert not list(root.glob("*/cap-60*"))
        for folder in ("validation", "test"):
            (root / folder / "popularity" / clash).rename(root / folder / "popularity" / "current")
    for folder in ("validation", "test"):
        (root / folder / "popularity" / "current").rename(root / folder / "popularity" / "other")
    summarize_best_results.main()
    for folder in ("validation", "test"):
        selected = root / folder / "cap-60_sel-ndcg-at-10"
        assert sorted(link.name for link in selected.iterdir() if link.is_symlink()) == ["current", "other"]
        bundle = plotting.load_results_bundle(dataset_name=selected, results_base_dir=root, create_images_dir=False,
                                              selection_metric="user_wise_ndcg_at_10")
        assert len(bundle.model_results) == 2
        assert bundle.model_results["CollaborativeFilteringClassifier"]["data_details"]["n_train_interactions"] == 60


def split_by_cap(folder: Path) -> None:
    """Move the files of each CF run in `folder` to a folder of its train cap next to it, cf-<cap>."""
    for stats in folder.glob("*_eval_stats.json"):
        cap = json.loads(stats.read_text())["data_details"]["n_train_interactions"]
        (folder.parent / f"cf-{cap}").mkdir(exist_ok=True)
        for path in folder.glob(stats.name.removesuffix("eval_stats.json") + "*"):
            path.rename(folder.parent / f"cf-{cap}" / path.name)


@pytest.fixture(scope="module")
def profiled(tmp_path_factory) -> tuple[Path, str]:
    """A dataset directory whose candidate users all have profiles (the golden test's), and its dataset name."""
    from test_experiments import _fixture_dir

    bench, _ = _fixture_dir(tmp_path_factory.mktemp("profiled"))
    return bench.root, bench.datasets[0]


def llm_argv(profiled, results: Path, run_dir: Path, *extra: str) -> list[str]:
    return ["--dataset-dir", str(profiled[0]), "--dataset", profiled[1], "--split", "test", "--results-dir",
            str(results), "--model", "azure/fake-model", "--run-dir", str(run_dir), "--param", "workers=1", *extra]


def lock_of_another_node(run_dir: Path, dataset: str) -> None:
    """The lock a job left when it was killed on another execute node."""
    folder = run_dir / dataset / "test" / "part-0-of-1"
    folder.mkdir(parents=True)
    (folder / store.LOCK).write_text(json.dumps({"host": "other-node", "pid": 1, "started": "2026-01-01T00:00:00Z"}))


def test_llm_scripts_take_over_a_lock_with_steal_lock(built, profiled, tmp_path, monkeypatch, capsys):
    fake_api(monkeypatch, lambda messages: "[[7]]")
    lock_of_another_node(tmp_path / "scores", profiled[1])
    assert run_eval.main(llm_argv(profiled, tmp_path / "r", tmp_path / "scores")) == 2
    assert "is written by other-node pid 1" in capsys.readouterr().err
    assert run_eval.main(llm_argv(profiled, tmp_path / "r", tmp_path / "scores", "--steal-lock")) == 0
    assert eval_main(built["out"], "--model", "review_count_baseline", "--steal-lock", results=tmp_path / "pop") == 2
    assert "steal_lock is for the run folders of API LLMs" in capsys.readouterr().err
    fake_api(monkeypatch, profile_replies())
    lock_of_another_node(tmp_path / "profiles", DATASET)
    assert profile(built["out"], tmp_path / "profiles", "--max-users", "2") == 2
    assert profile(built["out"], tmp_path / "profiles", "--max-users", "2", "--steal-lock") == 0


def test_the_requests_of_an_llm_eval_can_be_rebuilt(profiled, tmp_path, monkeypatch):
    """answers.jsonl keeps no messages: the recipe of docs/paper_reproduction.md renders the ones sent."""
    requests = fake_api(monkeypatch, lambda messages: "[[7]]")
    assert run_eval.main(llm_argv(profiled, tmp_path / "r", tmp_path / "run")) == 0
    rows = list(fileio.iter_jsonl(tmp_path / "run" / profiled[1] / "test" / "part-0-of-1" / "answers.jsonl"))
    assert not any("messages" in row for row in rows)
    sent = {json.dumps(request["messages"]) for request in requests}
    for row in rows[:3]:
        task = tasks.score_task(Benchmark(profiled[0]), profiled[1], "test", max_users=None, shard=(0, 1),
                                linked=True, own_profiles=None, pairs=[(row["user_id"], row["item_id"])])
        assert json.dumps(task.chat(task.keys()[0])) in sent


def test_a_stopped_llm_eval_exits_with_3(profiled, tmp_path, monkeypatch, capsys):
    """--param max_requests stops the run: a resumable stop (3), not an input error (2)."""
    fake_api(monkeypatch, lambda messages: "[[7]]")
    assert run_eval.main(llm_argv(profiled, tmp_path / "r", tmp_path / "run", "--param", "max_requests=1")) == 3
    assert "--param max_requests reached" in capsys.readouterr().err  # the option of run_eval.py


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_private_outputs_go_only_to_ignored_folders(built, profiled, tmp_path, monkeypatch, capsys, no_model):
    """Dataset directories, run folders, predictions and training pairs hold source ids or text: in a clone of the
    repository, each script refuses a folder git does not ignore before it loads a source or a model or sends a
    request."""
    clone = make_clone(tmp_path / "clone")
    requests = fake_api(monkeypatch, lambda messages: "[[7]]")
    shutil.copytree(built["out"], clone / "scratch")
    users = Benchmark(built["out"]).profiler_inputs(DATASET, "test").index
    (tmp_path / "profiles.json").write_text(json.dumps({user: {"text_profile": "x\n[war]", "tags": ["war"]}
                                                        for user in users}))
    refused = {
        "build": build(built["db"], clone / "other"),
        "profiles": profile(clone / "scratch", tmp_path / "run"),
        "tags": item_tags(clone / "scratch"),
        "import": import_paper_profiles.main(["--dataset-dir", str(clone / "scratch"), "--dataset", DATASET,
                                              "--profiles", f"test={tmp_path / 'profiles.json'}"]),
        "pairs": pairs(built["out"], clone / "pairs", "--user-source", "validation"),
        "predictions": eval_main(built["out"], "--model", "random_baseline", results=clone / "res"),
        "llm run": run_eval.main(llm_argv(profiled, tmp_path / "r", clone / "llm")),
        "clusters": cluster_user_tags_validation_fit.main(["--dataset-dir", str(built["out"]), "--dataset", DATASET,
                                                           "--n-clusters", "2", "--out-dir", str(clone / "clusters")]),
    }
    err = capsys.readouterr().err
    assert refused == dict.fromkeys(refused, 2) and err.count("not ignored by git") == len(refused), err
    assert requests == [] and not (clone / "other").exists() and not (clone / "pairs").exists()
    assert not (clone / "res").exists() and not (clone / "llm").exists()  # not even the log file
    assert not (clone / "clusters").exists()
    assert build(built["db"], clone / "data" / "x") == 0   # an ignored folder takes them
    assert eval_main(built["out"], "--model", "random_baseline", results=clone / "results" / "r") == 0
    for folder in (clone / "data" / "x", clone / "results" / "r"):  # readable by the owner alone
        assert (os.stat(folder).st_mode & 0o777) == 0o700, folder


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_links_in_ignored_folders_lead_nowhere(built, profiled, tmp_path, monkeypatch, capsys):
    """A link inside an ignored dataset directory or run folder to a place git sees is refused before a request."""
    clone = make_clone(tmp_path / "clone")
    requests = fake_api(monkeypatch, lambda messages: "[[7]]")
    (clone / "visible").mkdir()
    (clone / "data" / "x").mkdir(parents=True)
    (clone / "data" / "x" / "data").symlink_to(clone / "visible", target_is_directory=True)
    shutil.copytree(built["out"], clone / "data" / "copy")
    (clone / "data" / "run").mkdir()
    (clone / "data" / "run" / DATASET).symlink_to(clone / "visible", target_is_directory=True)
    assert build(built["db"], clone / "data" / "x") == 2
    assert profile(clone / "data" / "copy", clone / "data" / "run") == 2
    err = capsys.readouterr().err
    assert err.count("through a symbolic link") == 2 and requests == [] and os.listdir(clone / "visible") == [], err


def test_scheduled_results_are_private(built, tmp_path, monkeypatch):
    """The launcher creates the results folders 0700 and run_eval writes predictions 0600, whatever the umask; a
    file as --results-dir is an input error (2), before any fit."""
    launched = []

    def launch(self, results_dir):  # no scheduler: the folder made for the job
        launched.append(results_dir)
        return SimpleNamespace(cluster=lambda: 0)

    monkeypatch.setattr(submit_htcondor_jobs.HtcondorJob, "launch", launch)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"script_path": "scripts/run_eval.py", "model": "random_baseline"}))
    root = tmp_path / "results" / "x" / "test"
    monkeypatch.setattr(sys, "argv", ["submit", "--job-file", str(job), "--root-results-dir", str(root)])
    previous = os.umask(0o022)
    try:
        submit_htcondor_jobs.main()
        folder = Path(launched[0])
        assert eval_main(built["out"], "--model", "random_baseline", results=folder) == 0
    finally:
        os.umask(previous)
    for path in (tmp_path / "results", root.parent, root, folder):
        assert (path.stat().st_mode & 0o777) == 0o700, path
    assert all((path.stat().st_mode & 0o777) == 0o600 for path in folder.glob("*predictions.csv"))
    (tmp_path / "file").write_text("x")
    assert eval_main(built["out"], "--model", "random_baseline", results=tmp_path / "file") == 2


def test_a_failed_dataset_write_leaves_no_partial_file(built, tmp_path, monkeypatch, capsys):
    """A full disk stops the build with 3 (a rerun resumes once there is room); no temporary file is left behind,
    also after several failures, and the rerun succeeds."""
    write = datasets.write_parquet

    def full(arrow, path):
        path.write_bytes(b"part")
        raise os_error("ENOSPC", path)

    monkeypatch.setattr(datasets, "write_parquet", full)
    for _ in range(3):
        assert build(built["db"], tmp_path / "x") == 3
    assert "No space left on device" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.partial"))
    monkeypatch.setattr(datasets, "write_parquet", write)
    assert build(built["db"], tmp_path / "x") == 0 and not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize("script", ["build_dataset", "generate_profiles"])
def test_an_io_error_of_a_dataset_write_exits_74(built, tmp_path, monkeypatch, capsys, script):
    """An operating-system error such as EIO is one line and exit 74, as for the textprefbench command: also at the
    write of the profiles, after every request."""
    def broken(arrow, path):
        raise os_error("EIO", path)

    if script == "generate_profiles":
        assert build(built["db"], tmp_path / "x") == 0
        fake_api(monkeypatch, profile_replies())
    monkeypatch.setattr(datasets, "write_parquet", broken)
    code = build(built["db"], tmp_path / "x") if script == "build_dataset" else profile(tmp_path / "x", tmp_path / "r")
    err = capsys.readouterr().err
    assert code == 74 and "system error" in err and "Traceback" not in err, err
    assert not list(tmp_path.rglob("*.partial"))


@pytest.mark.parametrize("target", ["log", "predictions", "stats"])
@pytest.mark.parametrize("code, status", [("ENOSPC", 3), ("EACCES", 2), ("EIO", 74)])
def test_a_failed_results_write_is_one_line(built, tmp_path, monkeypatch, capsys, target, code, status):
    """The log, the predictions and the eval stats: a full disk stops (3), a destination that cannot be written is
    an input error (2), any other operating-system error is 74; each is one line, and no eval stats are left."""
    def reject(path):
        raise os_error(code, path)

    if target == "log":
        monkeypatch.setattr(run_eval, "setup_log_file", lambda **kwargs: reject(kwargs["file_path"]))
    else:
        write = eval_artifacts.fileio.write_atomic
        suffix = "_predictions.csv" if target == "predictions" else "_eval_stats.json"
        monkeypatch.setattr(eval_artifacts.fileio, "write_atomic", lambda path, fn: reject(path) if str(
            path).endswith(suffix) else write(path, fn))
    assert eval_main(built["out"], "--model", "random_baseline", results=tmp_path / "r") == status
    assert_one_error_line(capsys.readouterr().err)
    assert not list(tmp_path.rglob("*_eval_stats.json"))


SIGTERMED = """
import sys, time
from types import ModuleType
from textprefbench import testing
from textprefbench.llm import api

api.ChatAPIBackend._provider_client = lambda backend, bound: None  # nothing is sent

def answer(kwargs):
    time.sleep(0.2)
    return testing.fake_completion("[[6]]")

module = ModuleType("llm_api_client")
module.APIClient = lambda **options: testing.FakeAPIClient(answer)
sys.modules["llm_api_client"] = module
sys.path.insert(0, sys.argv[1])
import run_eval
sys.exit(run_eval.main(sys.argv[2:]))
"""


def test_a_sigtermed_llm_eval_leaves_no_lock(profiled, tmp_path, monkeypatch):
    """condor_rm or an eviction sends SIGTERM: the script exits with 3 through its `finally` blocks, so the run
    folder keeps no lock and the job resumes on any node."""
    repo = Path(__file__).resolve().parents[1]
    script = tmp_path / "child.py"
    script.write_text(SIGTERMED)
    argv = llm_argv(profiled, tmp_path / "r", tmp_path / "run")
    environment = {**os.environ, **AZURE,
                   "PYTHONPATH": os.pathsep.join([str(repo / "textprefbench" / "src"), str(repo)])}
    child = subprocess.Popen([sys.executable, str(script), str(repo / "scripts"), *argv], env=environment,
                             stderr=subprocess.PIPE, text=True)
    answers = tmp_path / "run" / profiled[1] / "test" / "part-0-of-1" / "answers.jsonl"
    deadline = time.monotonic() + 120
    while not (answers.is_file() and answers.read_text()) and time.monotonic() < deadline and child.poll() is None:
        time.sleep(0.1)
    child.send_signal(signal.SIGTERM)
    _, err = child.communicate(timeout=120)
    assert child.returncode == 3, err
    assert "stopped by SIGTERM" in err and not list((tmp_path / "run").rglob(".lock"))
    fake_api(monkeypatch, lambda messages: "[[6]]")
    assert run_eval.main(argv) == 0  # resumes


def pairs(dataset_dir: Path, out: Path, *args: str) -> int:
    return generate_train_tabular_pairs.main(["--dataset-dir", str(dataset_dir), "--dataset", DATASET,
                                              "--output-path", str(out), "--neg-pos-ratio", "2", *args])


def test_training_pairs_and_the_mlp(built, tmp_path):
    bench = Benchmark(built["out"])
    assert pairs(built["out"], tmp_path, "--user-source", "validation", "--no-eval-interactions",
                 "--exclude-eval-candidates") == 0
    path = tmp_path / "val_pairs_popularity_weighted_2x_profile-only_no-eval-candidates.parquet"
    frame = pd.read_parquet(path)
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["n_positive"] == int(frame.label.sum()) and record["n_users"] == frame.user_id.nunique()
    history = bench.history(DATASET, "train")
    profiled = set(bench.table(DATASET, "profiles", "train").user_id)
    positives = frame[frame.label == 1]
    assert set(map(tuple, positives[["user_id", "item_id"]].to_numpy())) == {
        (u, i) for u, i in history[["user_id", "item_id"]].to_numpy() if u in profiled}
    candidates = bench.table(DATASET, "candidates", "train")
    negatives = frame[frame.label == 0].merge(candidates, on=["user_id", "item_id"])
    assert negatives.empty   # --exclude-eval-candidates
    assert set(frame.item_id) <= set(bench.table(DATASET, "catalogue", "items").item_id)
    assert pairs(built["out"], tmp_path, "--user-source", "validation", "--no-eval-interactions",
                 "--exclude-eval-candidates") == 2   # exists
    stats = evaluate(built, tmp_path, "mlp", "--split", "train", "--model", "supervised_tabular_baseline",
                     f"--param=train_pairs={path}", "--param=hidden_layer_sizes=[8]", "--param=max_iter=30")
    assert stats["classifier_details"]["train_pairs"] == str(path)
    assert pairs(built["out"], tmp_path, "--user-source", "validation_test", "--sampling-strategy", "random") == 0
    test_pairs = pd.read_parquet(tmp_path / "val_test_pairs_random_2x.parquet")
    assert set(test_pairs.user_id) <= profiled | set(bench.table(DATASET, "profiles", "test").user_id)


@pytest.mark.parametrize("source, extra", [("validation", ["--no-eval-interactions", "--exclude-eval-candidates"]),
                                           ("validation_test", ["--exclude-eval-candidates"]),
                                           ("validation_test", [])])
def test_training_negatives_are_never_rated_items(built, tmp_path, source, extra):
    """As in the paper, no negative is an item the user interacted with: neither a profile item nor any held-out
    interaction (also those not drawn as candidates)."""
    bench = Benchmark(built["out"])
    rated = pd.concat([bench.history(DATASET, w)[["user_id", "item_id"]] for w in ("train", "test")]
                      + [bench.table(DATASET, "heldout", w) for w in ("train", "test")]).astype(str)
    assert generate_train_tabular_pairs.main(["--dataset-dir", str(built["out"]), "--dataset", DATASET,
                                              "--output-path", str(tmp_path), "--neg-pos-ratio", "10",
                                              "--user-source", source, *extra]) == 0
    (path,) = tmp_path.glob("*.parquet")
    negatives = pd.read_parquet(path).query("label == 0")[["user_id", "item_id"]].astype(str)
    assert len(negatives) and negatives.merge(rated.drop_duplicates(), on=["user_id", "item_id"]).empty


def paper_positives(bench, split: str, *, heldout: bool) -> dict[str, set[str]]:
    """The paper's positives per profiled user of a split: the profile items, plus every held-out interaction."""
    profiled = set(bench.table(DATASET, "profiles", split).user_id)
    tables = [bench.history(DATASET, split)] + ([bench.table(DATASET, "heldout", split)] if heldout else [])
    out: dict[str, set[str]] = {}
    for user, item in pd.concat([t[["user_id", "item_id"]] for t in tables]).astype(str).to_numpy():
        if user in profiled:
            out.setdefault(user, set()).add(item)
    return out


def by_user(frame: pd.DataFrame, label: int) -> dict[str, set[str]]:
    rows = frame[frame.label == label]
    return {user: set(group.item_id) for user, group in rows.groupby("user_id")}


def test_full_validation_pairs_train_for_the_test_split(built, tmp_path, capsys):
    """The paper's full val_pairs_*: the train users' profile items and every held-out interaction (not only the
    positive candidates), checked against the test candidates (the split they train for); --exclude-eval-candidates
    has nothing to exclude there."""
    bench = Benchmark(built["out"])
    assert pairs(built["out"], tmp_path, "--user-source", "validation") == 0
    frame = pd.read_parquet(tmp_path / "val_pairs_popularity_weighted_2x.parquet")
    expected = paper_positives(bench, "train", heldout=True)
    assert by_user(frame, 1) == expected
    candidates = bench.table(DATASET, "candidates", "train")
    hits = candidates.loc[candidates.label == 1, ["user_id", "item_id"]].astype(str)
    beyond = bench.table(DATASET, "heldout", "train").astype(str).merge(hits, how="left", indicator=True)
    assert (beyond._merge == "left_only").any()   # held-out interactions that are no positive candidate
    assert pairs(built["out"], tmp_path / "x", "--user-source", "validation", "--exclude-eval-candidates") == 2
    assert "no effect on the full validation pairs" in capsys.readouterr().err


def test_test_split_pairs_have_the_papers_counts(built, tmp_path):
    """val_test_pairs_* hold the paper's positives (every interaction of the validation users, profile and
    held-out, then the test users' profile items) and ceil(ratio * positives) negatives per user, drawn from the
    whole catalogue (the paper's sampler pool), never a rated item."""
    bench = Benchmark(built["out"])
    assert pairs(built["out"], tmp_path, "--user-source", "validation_test") == 0
    path = tmp_path / "val_test_pairs_popularity_weighted_2x.parquet"
    frame = pd.read_parquet(path)
    expected = {**paper_positives(bench, "train", heldout=True), **paper_positives(bench, "test", heldout=False)}
    assert by_user(frame, 1) == expected
    users = bench.table(DATASET, "profiles", "train").user_id.tolist() + \
        bench.table(DATASET, "profiles", "test").user_id.tolist()
    assert list(pd.unique(frame.user_id)) == [u for u in pd.unique(pd.concat(
        [bench.history(DATASET, w).user_id.astype(str) for w in ("train", "test")])) if u in set(users)]
    negatives = by_user(frame, 0)
    catalogue = set(bench.table(DATASET, "catalogue", "items").item_id.astype(str))
    for user, positives in expected.items():
        assert len(negatives[user]) == 2 * len(positives) and negatives[user] <= catalogue
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["n_positive"] == sum(map(len, expected.values())) and record["n_negative"] == 2 * record[
        "n_positive"]
    outside = set(frame.item_id) - set(bench.items(DATASET).item_id.astype(str))
    assert record["n_items_outside_items_table"] == len(outside) > 0   # catalogue items beyond the dataset's items


def test_catalogue_tags_give_every_pair_item_its_tags(built, tmp_path, caplog, capsys):
    """The paper tagged the whole catalogue, and the MLP's pairs draw negatives from it. build_dataset.py
    --catalogue-texts writes the texts of every catalogue item (the items' rows as without it), generate_item_tags.py
    --catalogue tags them all (the items' tags as without it), and the MLP then trains with no zero-feature item;
    without --catalogue-texts, --catalogue is refused before the model loads."""
    out = tmp_path / "dataset"
    assert build(built["db"], out, "--profiles-from", str(built["out"]), "--catalogue-texts") == 0
    bench, plain = Benchmark(out), Benchmark(built["out"])
    catalogue = bench.table(DATASET, "catalogue", "items").item_id.tolist()
    items = plain.items(DATASET).item_id.tolist()
    assert len(catalogue) > len(items)
    for table, column in (("item_text", "text_full"), ("item_metadata", "text_concise")):
        frame = bench.table(DATASET, table, "items")
        assert frame.item_id.tolist() == catalogue
        before = plain.table(DATASET, table, "items")[column].tolist()
        assert frame.set_index("item_id")[column][items].tolist() == before
    assert build(built["db"], tmp_path / "items_only", "--profiles-from", str(built["out"])) == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generate_item_tags.tags, "load_embedder", lambda *args, **kwargs: FakeEmbedder())
        assert item_tags(tmp_path / "items_only", "--catalogue", "--log-level", "WARNING") == 2
        assert "--catalogue-texts" in capsys.readouterr().err
        assert item_tags(out, "--k", "3", "--catalogue", "--log-level", "WARNING") == 0
    bench = Benchmark(out)
    for split in ("train", "test"):
        tagged, before = bench.item_tags(DATASET, split), plain.item_tags(DATASET, split)
        assert sorted(tagged.index) == sorted(catalogue)
        assert tagged[items].tolist() == before[items].tolist()
    assert pairs(out, tmp_path / "pairs", "--user-source", "validation_test") == 0
    path = tmp_path / "pairs" / "val_test_pairs_popularity_weighted_2x.parquet"
    assert json.loads(path.with_suffix(".json").read_text())["n_items_outside_items_table"] > 0
    caplog.set_level("WARNING", logger="llms_for_md.experiments")
    assert eval_main(out, "--model", "supervised_tabular_baseline", f"--param=train_pairs={path}",
                     "--param=hidden_layer_sizes=[8]", "--param=max_iter=30", results=tmp_path / "mlp") == 0
    assert "items without tags get zero features" not in caplog.text


def test_training_pairs_leak_is_refused(built, tmp_path, capsys, monkeypatch):
    """The content check stays: full validation pairs checked against the train candidates are a leak."""
    monkeypatch.setattr(generate_train_tabular_pairs, "evaluated_split", lambda args: "train")
    assert pairs(built["out"], tmp_path, "--user-source", "validation") == 2
    assert "training data leak" in capsys.readouterr().err
    assert pairs(built["out"], tmp_path, "--user-source", "validation_test", "--no-eval-interactions") == 2
    assert not list(tmp_path.iterdir())


def test_a_pairs_destination_is_checked_before_the_draw(built, tmp_path, monkeypatch, capsys):
    """Pairs and their record already there without --overwrite, or a folder where the record goes: refused (2)
    before any pairs are drawn."""
    args = ("--user-source", "validation", "--no-eval-interactions")
    assert pairs(built["out"], tmp_path / "out", *args) == 0
    (path,) = (tmp_path / "out").glob("*.parquet")
    folder = tmp_path / "folder"
    folder.mkdir()
    path.with_suffix(".json").rename(folder / path.with_suffix(".json").name)
    path.rename(folder / path.name)
    (tmp_path / "out" / path.with_suffix(".json").name).mkdir()
    monkeypatch.setattr(generate_train_tabular_pairs, "make_pairs", lambda *a: pytest.fail("the pairs were drawn"))
    assert pairs(built["out"], folder, *args) == 2 and "exists: pass --overwrite" in capsys.readouterr().err
    assert pairs(built["out"], tmp_path / "out", *args) == 2 and "json is a folder" in capsys.readouterr().err
    assert not (tmp_path / "out" / path.name).exists()


@pytest.mark.parametrize("code, status", [("ENOSPC", 3), ("EACCES", 2), ("EIO", 74)])
def test_a_failed_pairs_record_is_written_by_a_rerun(built, tmp_path, monkeypatch, capsys, code, status):
    """A failed write of the JSON record after the pairs: 3 (full disk), 2 (cannot be written) or 74, in one line. A
    rerun writes only the record once it finds the same pairs in the Parquet file; other pairs there are refused, and
    --overwrite moves the old record away before it replaces the pairs, and back if it cannot replace them."""
    args = ("--user-source", "validation", "--no-eval-interactions")
    write = generate_train_tabular_pairs.fileio.write_atomic

    def fail_record(*extra: str) -> None:
        def reject(path, fn):
            if str(path).endswith(".json"):
                raise os_error(code, path)
            return write(path, fn)
        with monkeypatch.context() as patch:
            patch.setattr(generate_train_tabular_pairs.fileio, "write_atomic", reject)
            assert pairs(built["out"], tmp_path, *args, *extra) == status
        assert_one_error_line(capsys.readouterr().err)

    fail_record()
    (path,) = tmp_path.glob("*.parquet")
    record, written = path.with_suffix(".json"), path.read_bytes()
    assert not record.exists()
    assert pairs(built["out"], tmp_path, *args, "--seed", "1") == 2 and "holds other pairs" in capsys.readouterr().err
    assert pairs(built["out"], tmp_path, *args) == 0 and path.read_bytes() == written
    assert json.loads(record.read_text())["n_positive"] == int(pd.read_parquet(path).label.sum())
    assert pairs(built["out"], tmp_path, *args) == 2 and "exists" in capsys.readouterr().err
    fail_record("--overwrite", "--seed", "1")
    assert not record.exists() and path.read_bytes() != written
    assert pairs(built["out"], tmp_path, *args, "--seed", "1") == 0 and json.loads(record.read_text())["seed"] == 1
    old = {place: place.read_bytes() for place in (path, record)}
    replace = os.replace

    def fail_pairs(source, target):
        if Path(target) == path:
            raise os_error(code, target)
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pairs)
        assert pairs(built["out"], tmp_path, *args, "--overwrite", "--seed", "2") == status
    assert_one_error_line(capsys.readouterr().err)
    assert {place: place.read_bytes() for place in (path, record)} == old and sorted(tmp_path.iterdir()) == sorted(old)


def test_a_pairs_record_without_its_pairs_is_kept(built, tmp_path, monkeypatch, capsys):
    """A record without its pairs is refused before the draw unless --overwrite; a failed write with --overwrite
    keeps it too (it moves away only once the new pairs are written in full, and back if they are not). A named pipe
    at a destination is refused before the draw (a reader would block on it)."""
    args = ("--user-source", "validation", "--no-eval-interactions")
    name = "val_pairs_popularity_weighted_2x_profile-only.parquet"
    path = tmp_path / name
    record = path.with_suffix(".json")
    record.write_bytes(b"other bytes")
    write = generate_train_tabular_pairs.fileio.write_atomic
    with monkeypatch.context() as patch:
        patch.setattr(generate_train_tabular_pairs, "make_pairs", lambda *a: pytest.fail("the pairs were drawn"))
        assert pairs(built["out"], tmp_path, *args) == 2 and "without the pairs" in capsys.readouterr().err
        (tmp_path / "pipe").mkdir()
        for place in (tmp_path / "pipe" / name, tmp_path / "pipe" / datasets.LOCK):
            os.mkfifo(place)
            assert pairs(built["out"], tmp_path / "pipe", *args) == 2 and "is not a file" in capsys.readouterr().err
            place.unlink()

    def full(destination, fn):
        if Path(destination) == path:
            raise os_error("ENOSPC", destination)
        return write(destination, fn)

    replace = os.replace

    def locked(source, target):
        if Path(source) == record:
            raise os_error("EACCES", source)
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(generate_train_tabular_pairs.fileio, "write_atomic", full)
        assert pairs(built["out"], tmp_path, *args, "--overwrite") == 3
    assert record.read_bytes() == b"other bytes" and not path.exists()
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", locked)
        assert pairs(built["out"], tmp_path, *args, "--overwrite") == 2
    assert f"cannot move {record} (" in capsys.readouterr().err
    assert record.read_bytes() == b"other bytes" and not path.exists()
    assert pairs(built["out"], tmp_path, *args, "--overwrite") == 0
    assert json.loads(record.read_text())["n_positive"] == int(pd.read_parquet(path).label.sum())


def test_two_runs_that_write_the_same_pairs_never_mix_them(built, tmp_path, monkeypatch, capsys):
    """Two runs with other seeds and the same destination, the second started while the first writes its pairs: the
    second waits for the folder's lock, finds both files and is refused, so the record describes the pairs there."""
    args = ("--user-source", "validation", "--no-eval-interactions")
    assert pairs(built["out"], tmp_path / "control", *args, "--seed", "2") == 0
    (control,) = (tmp_path / "control").glob("*.parquet")
    path = tmp_path / "out" / control.name
    claim, write = fileio.claim_json, fileio.write_private
    waiting, codes = threading.Event(), {}

    def claim_json(lock, obj):
        if not (won := claim(lock, obj)):
            waiting.set()
        return won

    def second() -> None:
        codes[1] = pairs(built["out"], path.parent, *args, "--seed", "1")
        waiting.set()

    def write_private(destination, fn, **kwargs):
        if destination == path and runner.ident is None:
            runner.start()
            assert waiting.wait(30)  # the second run is waiting for the lock, or (without it) has written the pairs
        return write(destination, fn, **kwargs)

    runner = threading.Thread(target=second)
    monkeypatch.setattr(fileio, "claim_json", claim_json)
    monkeypatch.setattr(fileio, "write_private", write_private)
    codes[2] = pairs(built["out"], path.parent, *args, "--seed", "2")
    runner.join(30)
    assert codes == {2: 0, 1: 2} and "exists: pass --overwrite" in capsys.readouterr().err
    assert json.loads(path.with_suffix(".json").read_text())["seed"] == 2
    assert path.read_bytes() == control.read_bytes()


def test_print_split_stats(built, tmp_path, capsys):
    assert print_split_stats.main(["--db-path", str(built["db"]), "--category", fx.GENRE, "--dataset", DATASET,
                                   *SPLIT_ARGS, "--appendix-stats", "--results-dir", str(tmp_path),
                                   "--log-level", "WARNING"]) == 0
    printed = capsys.readouterr()
    summary = json.loads(printed.out)  # only the summary: scripts/results/extract_pipeline_stats.py reads the log
    assert f"Wrote {tmp_path / 'appendix_stats.json'}" in printed.err
    stats = json.loads((tmp_path / "appendix_stats.json").read_text())
    assert stats["basic_summary"] == json.loads(json.dumps(summary, default=str))
    assert summary["eval_split"]["users"]["test"]["count"] == fx.SPLIT["n_test_users"]
    assert print_split_stats.main(["--db-path", str(built["db"]), "--category", fx.GENRE, "--dataset", DATASET,
                                   "--appendix-stats"]) == 2


@pytest.mark.parametrize("code, status", [("ENOSPC", 3), ("EACCES", 2), ("EIO", 74)])
def test_print_split_stats_checks_the_results_dir_first(built, tmp_path, monkeypatch, capsys, code, status):
    """A file or a read-only folder as --results-dir is refused (2) before the database loads; a failed write of the
    appendix statistics is 3 (full disk), 2 or 74, in one line."""
    argv = ["--db-path", str(built["db"]), "--category", fx.GENRE, "--dataset", DATASET, *SPLIT_ARGS,
            "--appendix-stats", "--log-level", "WARNING", "--results-dir"]
    (tmp_path / "file").write_text("")
    (tmp_path / "read-only").mkdir(mode=0o555)
    refused = ["file"] if getattr(os, "geteuid", lambda: 1)() == 0 else ["file", "read-only"]  # root writes any
    with monkeypatch.context() as patch:
        patch.setattr(print_split_stats, "load_source", lambda args: pytest.fail("the database was loaded"))
        for name in refused:
            assert print_split_stats.main([*argv, str(tmp_path / name)]) == 2
            assert "--results-dir" in capsys.readouterr().err

    def reject(path, fn):
        raise os_error(code, path)
    monkeypatch.setattr(fileio, "write_atomic", reject)
    assert print_split_stats.main([*argv, str(tmp_path / "stats")]) == status
    assert_one_error_line(capsys.readouterr().err)


def test_cluster_tags(built, tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    loaded = []

    def load(name, *, revision=None, device=None):
        loaded.append((name, revision))
        return FakeEmbedder()

    monkeypatch.setattr(cluster_user_tags_validation_fit.tags, "load_embedder", load)
    assert cluster_user_tags_validation_fit.main(["--dataset-dir", str(built["out"]), "--dataset", DATASET,
                                                  "--n-clusters", "2", "--out-dir", str(tmp_path / "clusters"),
                                                  "--log-level", "WARNING"]) == 0
    assert loaded == [(tags.EMBEDDER, tags.EMBEDDER_REVISION)]  # pinned, as the item tags
    assert (os.stat(tmp_path / "clusters").st_mode & 0o777) == 0o700
    (path,) = (tmp_path / "clusters").glob("tag_clusters.*.2.json")
    clusters = json.loads(path.read_text())
    assert set(clusters) == {"train", "test", "merged"}
    assert set(clusters["merged"]) == set(clusters["train"]) | set(clusters["test"])
    assert set(clusters["train"].values()) <= {0, 1}


class PublishedDownload:
    """A download with published profiles and a link output whose users table names each profile user's source
    id (`user_order` order), as `import_paper_profiles.published_table` reads them."""

    def __init__(self, root: Path, sources: dict[str, list[str]]):
        self.linked, self.sources, self.checked = root, sources, []
        for split, users in sources.items():
            path = root / datasets.table_path(DATASET, "users", split)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"user_id": users}).to_parquet(path, index=False)

    def input_digest(self, dataset, table, split):
        self.checked.append((table, split))
        return "linked:x"

    def user_order(self, dataset, split):
        return np.array([f"public-{split}-{k}" for k in range(len(self.sources[split]))], dtype=object)

    def profiles(self, dataset, split):
        users = self.user_order(dataset, split)
        return pd.DataFrame({"user_id": users, "profile_text": [f"Published {u}" for u in users],
                             "tags": [[u, "tag"] for u in users], "writer_model": "gpt-x"})


def test_import_published_profiles(built, tmp_path, monkeypatch, capsys):
    """--published writes the benchmark's profiles under the source's ids, in profiler-input order; a published user
    without a profiler input in the directory is refused; --profiles-from then draws the profiled users' candidates."""
    assert build(built["db"], tmp_path / "first") == 0
    folder = Benchmark(tmp_path / "first")
    order = {split: folder.profiler_inputs(DATASET, split).index.astype(str).tolist() for split in datasets.SPLITS}
    sources = {split: users[1:][::-1] for split, users in order.items()}  # the first user has no published profile
    download = PublishedDownload(tmp_path / "linked", sources)
    monkeypatch.setattr(Benchmark, "open", classmethod(lambda cls, data=None, linked=None: download))
    args = ["--dataset-dir", str(tmp_path / "first"), "--dataset", DATASET, "--published", str(tmp_path / "linked")]
    assert import_paper_profiles.main([*args, "--profiles", f"test={tmp_path / 'x.json'}"]) == 2
    assert "leave out --profiles" in capsys.readouterr().err
    assert import_paper_profiles.main(args) == 0
    assert sorted(download.checked) == [("users", "test"), ("users", "train")]
    for split in datasets.SPLITS:
        profiles = Benchmark(tmp_path / "first").table(DATASET, "profiles", split)
        assert profiles.user_id.tolist() == order[split][1:]
        public = {source: f"public-{split}-{k}" for k, source in enumerate(sources[split])}
        assert profiles.profile_text.tolist() == [f"Published {public[u]}" for u in profiles.user_id]
        assert all(list(tags) == [public[u], "tag"] for u, tags in zip(profiles.user_id, profiles.tags))
        assert profiles.writer_model.eq("gpt-x").all()
    assert build(built["db"], tmp_path / "final", "--profiles-from", str(tmp_path / "first")) == 0
    assert set(Benchmark(tmp_path / "final").table(DATASET, "candidates", "test").user_id) <= set(order["test"][1:])
    download.sources["test"] = [*download.sources["test"], "someone else"]
    download.__init__(tmp_path / "linked", download.sources)
    assert build(built["db"], tmp_path / "other") == 0
    other = ["--dataset-dir", str(tmp_path / "other"), "--dataset", DATASET, "--published", str(tmp_path / "linked")]
    assert import_paper_profiles.main(other) == 2
    assert "1 published user of" in capsys.readouterr().err


def test_import_paper_profiles(built, tmp_path, capsys):
    """The paper's profile and item-tag files go into a directory as they are; --profiles-from then draws the
    candidates of the profiled users."""
    assert build(built["db"], tmp_path / "first") == 0
    bench = Benchmark(tmp_path / "first")
    files = {}
    for split in ("train", "test"):
        users = bench.profiler_inputs(DATASET, split).index.tolist()
        data = {user: {"user_id": user, "text_profile": f"Profile of {user}\n[history, war]",
                       "tags": ["history", "war"]} for user in users[1:]}
        files[split] = tmp_path / f"user_profiles_x_{split}.json"
        files[split].write_text(json.dumps(data))
    args = ["--dataset-dir", str(tmp_path / "first"), "--dataset", DATASET]
    assert import_paper_profiles.main([*args, "--profiles", f"train={files['train']}",
                                       "--profiles", f"test={files['test']}"]) == 0
    profiles = Benchmark(tmp_path / "first").table(DATASET, "profiles", "test")
    assert profiles.user_id.tolist() == bench.profiler_inputs(DATASET, "test").index.tolist()[1:]
    assert profiles.writer_model.eq("user_profiles_x_test").all()
    assert build(built["db"], tmp_path / "other") == 0
    nothing = tmp_path / "nothing.json"   # no user with a profile text: refused (a table is written once)
    for content in ({}, {users[1]: {"text_profile": None, "tags": []}}):
        nothing.write_text(json.dumps(content))
        assert import_paper_profiles.main(["--dataset-dir", str(tmp_path / "other"), "--dataset", DATASET,
                                           "--profiles", f"test={nothing}"]) == 2
        assert "no profile text" in capsys.readouterr().err
    assert datasets.table_path(DATASET, "profiles", "test") not in Benchmark(tmp_path / "other").manifest["files"]
    assert all(list(tags) == ["history", "war"] for tags in profiles.tags)
    assert build(built["db"], tmp_path / "final", "--profiles-from", str(tmp_path / "first")) == 0
    final = Benchmark(tmp_path / "final")
    assert set(final.table(DATASET, "candidates", "test").user_id) <= set(profiles.user_id)
    items = final.items(DATASET).item_id.tolist()
    catalogue = final.table(DATASET, "catalogue", "items").item_id.tolist()
    others = [item for item in catalogue if item not in set(items)]
    assert others   # the fixture's catalogue holds items of no candidate set or history
    tag_files = {split: tmp_path / f"book_to_tags.{split}.json" for split in ("train", "test")}
    for split, path in tag_files.items():   # the paper's files tag the whole catalogue
        path.write_text(json.dumps({item: [split] for item in catalogue if item != items[0]}))
    final_args = ["--dataset-dir", str(tmp_path / "final"), "--dataset", DATASET]
    assert import_paper_profiles.main([*final_args, "--item-tags", f"train={tag_files['train']}"]) == 2
    assert "both vocabularies" in capsys.readouterr().err
    capsys.readouterr()
    assert import_paper_profiles.main([*final_args, "--item-tags", f"train={tag_files['train']}",
                                       "--item-tags", f"test={tag_files['test']}"]) == 0
    printed = capsys.readouterr().out
    for split in ("train", "test"):
        assert f"  {split}: 1 of {len(catalogue)} items have no tags in book_to_tags.{split}.json" in printed
    item_tags = Benchmark(tmp_path / "final").item_tags(DATASET, "test")
    assert item_tags[items[0]] == [] and all(item_tags[i] == ["test"] for i in items[1:])
    assert item_tags.index.tolist() == items + others   # every catalogue item: the MLP's pairs draw from it
    assert all(item_tags[i] == ["test"] for i in others)
    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({**json.loads(files["train"].read_text()),
                                 "someone-else": {"text_profile": "x", "tags": []}}))
    assert import_paper_profiles.main([*args, "--profiles", f"train={mixed}"]) == 2
    err = capsys.readouterr().err
    assert "profiles 1 user without a profiler input" in err and "someone-else" not in err  # source ids stay out
    train_users = bench.profiler_inputs(DATASET, "train").index.tolist()
    mixed.write_text(json.dumps({**json.loads(files["train"].read_text()), train_users[0]: "x"}))
    assert import_paper_profiles.main([*args, "--profiles", f"train={mixed}"]) == 2
    err = capsys.readouterr().err
    assert f"entry {len(train_users) - 1} (from 0) is not an object" in err and train_users[0] not in err
    texts = {user: {"text_profile": 123 if n == 0 else "SYNTHETIC_MARKER", "tags": ["war"]}
             for n, user in enumerate(train_users)}
    mixed.write_text(json.dumps(texts))
    assert import_paper_profiles.main([*args, "--profiles", f"train={mixed}"]) == 2
    err = capsys.readouterr().err  # profile text stays out
    assert "the text_profile of entry 0 (from 0) is not text" in err and "SYNTHETIC_MARKER" not in err, err
    aliased = tmp_path / "aliased.json"   # the archive's copies: every id an alias
    aliased.write_text(json.dumps({f"a{n:04d}": {"text_profile": "x\n[war]", "tags": ["war"]} for n in range(3)}))
    assert import_paper_profiles.main([*args, "--profiles", f"train={aliased}"]) == 2
    err = capsys.readouterr().err
    assert "none of the 3 users" in err and "paper-inputs.tar.gz use aliases" in err


def test_import_paper_profiles_refuses_tags_that_are_not_lists_of_strings(built, tmp_path, capsys):
    """A string or an object as an item's or a user's tags would become one tag per character or key."""
    bench = Benchmark(built["out"])
    items = bench.items(DATASET).item_id.astype(str).tolist()
    for n, bad in enumerate(("sixchr", {"history": 1}, ["war", 3])):
        path = tmp_path / f"tags_{n}.json"
        path.write_text(json.dumps({items[0]: bad, items[1]: ["war"]}))
        with pytest.raises(InputError, match=f"tags of item {items[0]} in tags_{n}.json are not a list of strings"):
            import_paper_profiles.item_tags_table(bench, DATASET, {"train": path, "test": path})
        user = bench.profiler_inputs(DATASET, "test").index[0]
        path.write_text(json.dumps({user: {"text_profile": "x", "tags": bad}}))
        with pytest.raises(InputError, match=f"tags of entry 0 .from 0. in tags_{n}.json are not a list of strings"
                           ) as refused:
            import_paper_profiles.profiles_table(bench, DATASET, "test", path)
        assert str(user) not in str(refused.value)
    path.write_text(json.dumps({items[0]: None, items[1]: ["war"]}))   # null or missing: no tags
    tags = import_paper_profiles.item_tags_table(bench, DATASET, {"train": path, "test": path})
    assert tags.tags.iloc[0] == [] and tags.tags.iloc[1] == ["war"] and tags.tags.iloc[2] == []


def test_new_cf_results_feed_the_scaling_figures(built, tmp_path, monkeypatch):
    """The CF scaling curves (Figs. 1 and 4) read the pool size from data_details (n_users - n_test_users -
    n_validation_users, as the paper's split recorded them): results written by run_eval are kept on both axes."""
    pytest.importorskip("seaborn")
    from notebooks import plot_cf_scaling_curve as plot

    results = tmp_path / "results" / DATASET / "test"
    stats = evaluate(built, results, "capped", "--split", "test", "--model", "collaborative_filtering_baseline",
                     *CF_PARAMS, "--n-train-interactions", "60")
    evaluate(built, results, "full", "--split", "test", "--model", "collaborative_filtering_baseline", *CF_PARAMS)
    bench = Benchmark(built["out"])
    details = stats["data_details"]
    pool = bench.pool(DATASET).user_id.nunique()
    assert details["n_pool_users"] == pool == details["n_users"] - details["n_test_users"] - details[
        "n_validation_users"]
    assert details["n_test_users"] == bench.table(DATASET, "candidates", "test").user_id.nunique()
    monkeypatch.setattr(plot, "RESULTS_ROOT", tmp_path / "results")
    by_interactions = plot._load_split(DATASET, "test", "user_wise_auc", axis="interactions")
    assert [(row["actual_n"], row["pool"]) for row in by_interactions] == [(60, pool)]  # the capped run
    by_users = plot._load_split(DATASET, "test", "user_wise_auc", axis="users")
    assert [row["actual_n"] for row in by_users] == [pool]  # the full-train run; the capped one is on the other axis

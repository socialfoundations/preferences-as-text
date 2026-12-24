"""Evaluation of saved runs on a fake download (ported from the vLLM runner prefs-bench, with its messages), unscored
pairs, and leaderboard entries."""
import json

import fakes
import pandas as pd
import pytest

from textprefbench import metrics
from textprefbench.data import Benchmark
from textprefbench.errors import Incomplete, InputError
from textprefbench.llm import results, store
from textprefbench.llm.results import final_scores

DATASETS = ("amazon_x", "amazon_y", "goodreads_z")
DS = DATASETS[0]


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    """Two test users with two candidates each per dataset."""
    root = fakes.make_dataset_dir(tmp_path_factory.mktemp("bench") / "bench", datasets=DATASETS, n_users=2,
                                  n_candidates=2, n_items=8, baselines=False, linking=False)
    return Benchmark(root)


def pairs(bench, dataset=DS):
    """The candidate pairs (file order): the first user's two, then the second user's."""
    candidates = bench.candidates(dataset, "test")
    return list(zip(candidates.user_id, candidates.item_id))


def first_user(bench, dataset=DS):
    """U: the first user's requests: the first pair scored, the second unscored after both attempts."""
    p = pairs(bench, dataset)
    return [(*p[0], 1, 0.1), (*p[1], 1, None), (*p[1], 2, None)]


def second_user(bench, dataset=DS):
    """V: the second user's requests: one pair scored at the second attempt, one at the first."""
    p = pairs(bench, dataset)
    return [(*p[2], 1, None), (*p[2], 2, 0.3), (*p[3], 1, 0.6)]


def both_users(bench, dataset=DS):
    """Every request of a complete run (U then V)."""
    return [*first_user(bench, dataset), *second_user(bench, dataset)]


def save(bench, out, rows, dataset=DS, shard="0/1", place=None, **changes):
    """Write one shard as prefs-bench did (no inputs; the download's MANIFEST digest)."""
    folder = out / (place or f"{dataset}/test/{store.part_name(shard)}")
    folder.mkdir(parents=True)
    run = {"model": "m", "dataset": dataset, "split": "test", "max_users": None, "shard": shard, "attempts": 2,
           "items": "public descriptions", "benchmark_manifest_sha256": bench.manifest_sha256(),
           "sessions": [{"model_path": "m", "seed": 0, "engine": {}, "sampling": "T=1"}], **changes}
    (folder / "run.json").write_text(json.dumps(run))
    (folder / store.ANSWERS).write_text("".join(json.dumps(
        {**dict(zip(("user_id", "item_id", "attempt", "score"), row)), "finish_reason": "stop", "prompt_tokens": 3,
         "output_tokens": 1, "reasoning_tokens": 0}) + "\n" for row in rows))
    return folder


def evaluate(bench, out, *datasets, max_users=None):
    """{dataset: (result row, final scores in candidate order)}."""
    export = out.parent / f"{out.name}-scores"
    found = results.evaluate(bench, out, "test", list(datasets or [DS]), max_users=max_users, export=export)
    return {name: (row, pd.read_parquet(export / f"{name}.parquet").score.tolist()) for name, row in found.items()}


def answers(*rows):
    return pd.DataFrame(rows, columns=["user_id", "item_id", "score"])


def test_scores_follow_the_candidate_order():
    candidates = pd.DataFrame({"user_id": ["u", "u", "v"], "item_id": ["a", "b", "a"], "label": [1, 0, 1]})
    found = final_scores(candidates, answers(("v", "a", 0.3), ("u", "b", None), ("u", "b", 0.2), ("u", "a", None),
                                             ("u", "a", None)), attempts=2)
    assert found.isna().tolist() == [True, False, False] and found[1:].tolist() == [0.2, 0.3]


def test_unscored_is_half(bench, tmp_path):
    """A pair without a score after all its attempts counts as 0.5."""
    save(bench, tmp_path / "out", both_users(bench))
    row, scores = evaluate(bench, tmp_path / "out")[DS]
    assert scores == [0.1, results.UNSCORED, 0.3, 0.6] and row["unscored_pairs"] == 1
    candidates = bench.candidates(DS, "test")
    assert {key: row[key] for key in ("n_users", "auc", "ndcg@10", "mrr")} == metrics.summarise(
        candidates, pd.Series([0.1, 0.5, 0.3, 0.6]).to_numpy())


def test_open_attempts_incomplete(bench):
    """A pair with attempts left makes the dataset incomplete, never silently 0.5."""
    candidates = bench.candidates(DS, "test")
    rows = [(user, item, score) for user, item, _, score in first_user(bench)[:2]]
    with pytest.raises(Incomplete, match="3 of 4 pairs still need an answer"):
        final_scores(candidates, answers(*rows), attempts=2)


def test_shards_are_combined(bench, tmp_path):
    save(bench, tmp_path / "out", first_user(bench), shard="0/2")
    save(bench, tmp_path / "out", second_user(bench), shard="1/2")
    row, scores = evaluate(bench, tmp_path / "out")[DS]
    assert scores == [0.1, 0.5, 0.3, 0.6] and (row["requests"], row["unscored_pairs"]) == (6, 1)
    assert (row["n_pairs"], row["truncated_requests"], row["mean_output_tokens"]) == (4, 0, 1.0)


@pytest.mark.parametrize("extra, message", [
    (lambda p: [(p[2][0], "a9999999", 1, 0.5)], "outside"),  # not a candidate
    (lambda p: [(*p[3], 2, 0.5)], "attempt 2"),  # after a score
    (lambda p: [(*p[2], 1, None)], "attempt 1"),  # twice
    (lambda p: [(*p[0], 1, 0.5)], "attempt 1"),
    (lambda p: [("x", "y", 1, 1.7)], "score 1.7"),
    (lambda p: [("x", "y", 1, float("nan"))], "score nan"),
])
def test_damaged_answers_are_refused(bench, tmp_path, extra, message):
    save(bench, tmp_path / "out", [*both_users(bench), *extra(pairs(bench))])
    with pytest.raises(InputError, match=message):
        evaluate(bench, tmp_path / "out")


def test_swapped_shards_are_refused(bench, tmp_path):
    save(bench, tmp_path / "out", second_user(bench), shard="0/2")
    save(bench, tmp_path / "out", first_user(bench), shard="1/2")
    with pytest.raises(InputError, match="outside"):
        evaluate(bench, tmp_path / "out")


def test_rows_beyond_the_user_limit_are_refused(bench, tmp_path):
    save(bench, tmp_path / "out", both_users(bench), max_users=1)
    with pytest.raises(InputError, match="outside"):
        evaluate(bench, tmp_path / "out", max_users=1)


def test_a_full_run_can_be_evaluated_on_fewer_users(bench, tmp_path):
    save(bench, tmp_path / "out", both_users(bench))
    sampled = bench.sample_users(DS, "test", 1)[0]
    expected = [0.1, 0.5] if sampled == pairs(bench)[0][0] else [0.3, 0.6]
    assert evaluate(bench, tmp_path / "out", max_users=1)[DS][1] == expected


def test_a_sample_is_evaluated_on_at_most_its_users(bench, tmp_path):
    sampled = bench.sample_users(DS, "test", 1)[0]
    rows = [row for row in both_users(bench) if row[0] == sampled]
    save(bench, tmp_path / "out", rows, max_users=1)
    assert evaluate(bench, tmp_path / "out")[DS][0]["n_users"] == 1  # the run's own limit by default
    with pytest.raises(InputError, match="scored 1 user of amazon_x: use --max-users 1 or fewer"):
        evaluate(bench, tmp_path / "out", max_users=2)


def test_runs_of_the_old_scoring_rule_are_evaluated_but_not_mixed(bench, tmp_path):
    save(bench, tmp_path / "out", first_user(bench), shard="0/2")
    save(bench, tmp_path / "out", second_user(bench), shard="1/2")
    assert evaluate(bench, tmp_path / "out")[DS][1] == [0.1, 0.5, 0.3, 0.6]
    other = DATASETS[1]
    save(bench, tmp_path / "out", both_users(bench, other), dataset=other, scoring=2)
    with pytest.raises(InputError, match="scoring"):
        evaluate(bench, tmp_path / "out")


def test_overlapping_shards_are_refused(bench, tmp_path):
    save(bench, tmp_path / "out", both_users(bench), shard="0/2")
    save(bench, tmp_path / "out", second_user(bench), shard="1/2")
    with pytest.raises(InputError, match="attempt 1"):
        evaluate(bench, tmp_path / "out")


@pytest.mark.parametrize("changes, message", [
    ({"shard": "0/3"}, "shards"),
    ({"shard": "1/2", "template": "low"}, "template"),
    ({"dataset": DATASETS[1], "template": "low"}, "template"),  # another dataset of the same run
    ({"shard": "1/2", "sessions": [{"model_path": "m", "seed": 1, "engine": {}, "sampling": "T=1"}]}, "seed"),
    ({"place": f"{DS}/test/part-1-of-2"}, "belongs in"),
    ({"shard": "1/2", "sessions": []}, "sessions"),
])
def test_parts_of_different_runs_are_refused(bench, tmp_path, changes, message):
    save(bench, tmp_path / "out", first_user(bench), shard="0/2")
    save(bench, tmp_path / "out", second_user(bench), **changes)
    with pytest.raises(InputError, match=message):
        evaluate(bench, tmp_path / "out")


def test_answers_without_their_settings_are_refused(bench, tmp_path):
    folder = save(bench, tmp_path / "out", both_users(bench))
    (folder / "run.json").rename(folder / "moved.json")
    with pytest.raises(InputError, match="run.json"):
        evaluate(bench, tmp_path / "out")


def test_another_benchmark_version_is_refused(bench, tmp_path):
    save(bench, tmp_path / "old", both_users(bench), benchmark_manifest_sha256="0" * 64)
    with pytest.raises(InputError, match="names benchmark manifest 000000000000, unknown to textprefbench"):
        evaluate(bench, tmp_path / "old")
    inputs = {**bench.inputs(DS, "test"), "candidates": "sha256:" + "0" * 64}
    save(bench, tmp_path / "new", both_users(bench), inputs=inputs)
    with pytest.raises(InputError, match=r"another version of the benchmark than --data \(candidates of amazon_x"):
        evaluate(bench, tmp_path / "new")


def test_a_commit_that_adds_results_keeps_a_run(bench, tmp_path):
    """Only the inputs that fix pairs and labels are compared: other inputs (and the manifest) may differ."""
    inputs = {**bench.inputs(DS, "test"), "profiles": "sha256:other", "items": "linked:other"}
    save(bench, tmp_path / "out", both_users(bench), inputs=inputs,
         benchmark_manifest_sha256="0" * 64)
    assert evaluate(bench, tmp_path / "out")[DS][1] == [0.1, 0.5, 0.3, 0.6]


def test_a_new_shard_next_to_a_prefs_bench_shard_of_an_older_manifest(bench, tmp_path, monkeypatch):
    """A prefs-bench shard of an earlier (known) manifest and a shard this package added on the current download:
    their inputs agree, so the dataset is evaluated, although their manifests differ."""
    files = {rel: entry["sha256"] for rel, entry in bench.manifest["files"].items()}
    monkeypatch.setattr(results.identity, "known_manifest",
                        lambda sha: {"revision": "r0", "files": files} if sha == "e" * 64 else None)
    out = tmp_path / "out"
    save(bench, out, first_user(bench), shard="0/2", benchmark_manifest_sha256="e" * 64)
    save(bench, out, second_user(bench), shard="1/2", inputs=bench.inputs(DS, "test"))
    folder = out / DS / "test"
    with pytest.raises(InputError, match="different benchmark_manifest_sha256"):
        results.load_parts(folder)  # without the benchmark, the prefs-bench rule: one manifest
    parts = results.load_parts(folder, bench=bench)
    assert len(parts) == 2
    answers_found, _ = results.load_answers(folder, bench=bench)
    results.check_pairs(bench, folder, answers_found, next(iter(parts.values())))
    assert evaluate(bench, out)[DS][1] == [0.1, 0.5, 0.3, 0.6]


def test_unfinished_datasets_are_named_and_left_out(bench, tmp_path, capsys):
    done, no_pair, no_shard = DATASETS
    save(bench, tmp_path / "out", both_users(bench, done), dataset=done)
    save(bench, tmp_path / "out", [*first_user(bench, no_pair), *second_user(bench, no_pair)[:2]], dataset=no_pair)
    save(bench, tmp_path / "out", first_user(bench, no_shard), dataset=no_shard, shard="0/2")
    found = results.evaluate(bench, tmp_path / "out", "test", [*DATASETS, "goodreads_absent"])
    assert list(found) == [done]
    assert capsys.readouterr().out.splitlines() == [f"{no_pair}: incomplete: 1 of 4 pairs still need an answer",
                                                    f"{no_shard}: incomplete: shard 1/2 not started",
                                                    "goodreads_absent: not started"]


def test_a_mean_over_some_datasets_is_marked():
    row = {"n_users": 1, "unscored_pairs": 0, "mean_output_tokens": 1,
           **{name: {"mean": 0.5} for name in ("auc", "ndcg@10", "mrr")}}
    table = results.show({"d": row, "e": row}, 3)
    assert "| Partial mean, 2 of 3 |" in table and table.splitlines()[0].startswith("| Dataset | Users | NDCG@10 | AUC")
    assert "| Mean of 2 |" in results.show({"d": row, "e": row}, 2)
    other = {**row, "mean_output_tokens": None, "precision@5": {"mean": 0.25}}
    assert "| P@5 |" in results.show({"d": other}, 1).splitlines()[0]


def test_other_metrics_and_ties(bench, tmp_path):
    save(bench, tmp_path / "out", both_users(bench))
    found = results.evaluate(bench, tmp_path / "out", "test", [DS], ties="numpy-2.3.5",
                             metrics=["precision@1", "auc"])[DS]
    assert list(found)[:3] == ["n_users", "precision@1", "auc"]


def test_save_writes_json(tmp_path):
    results.save({"d": {"n_users": 1}}, tmp_path / "a" / "b.json")
    assert json.loads((tmp_path / "a" / "b.json").read_text()) == {"d": {"n_users": 1}}


# --- leaderboard entries -------------------------------------------------------------------------------------


SAMPLING = ("SamplingParams(n=1, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, "
            "temperature=1.0, top_p=0.95, top_k=0, min_p=0.0, seed=None, max_tokens=32768, min_tokens=0)")
# The keys of a published open-weight row (reference_results.json, text_ergo).
ROW_KEYS = ["attempts", "item_text", "labels", "model", "n_pairs", "reasoning", "requests", "revision", "sampling",
            "seed", "split", "tokens", "truncated_requests", "unscored_pairs", "users"]


def test_leaderboard_entry_of_a_vllm_run(bench, tmp_path):
    session = {"model_path": "/models/Org--Model-7B", "seed": 0, "engine": {}, "sampling": SAMPLING,
               "model_commit": "abc123"}
    for dataset in DATASETS:
        save(bench, tmp_path / "out", both_users(bench, dataset), dataset=dataset,
             attempts=2, template={"reasoning_effort": "high"}, model="Org--Model-7B", sessions=[session])
    entry = results.leaderboard_entry(bench, tmp_path / "out")
    settings = entry["settings"]
    assert list(settings) == ROW_KEYS
    assert settings["model"] == "Org/Model-7B" and settings["revision"] == "abc123"
    assert settings["sampling"] == {"presence_penalty": 0.0, "temperature": 1.0, "top_p": 0.95, "top_k": 0,
                                    "min_p": 0.0, "max_tokens": 32768}
    assert settings["reasoning"] == {"reasoning_effort": "high"} and settings["users"] == "all test users"
    assert settings["tokens"] == {"input": 54, "output": 18, "reasoning": 0}
    assert (settings["requests"], settings["unscored_pairs"], settings["n_pairs"]) == (18, 3, dict.fromkeys(
        DATASETS, 4))
    assert list(entry["results"]) == list(DATASETS)
    assert list(entry["results"][DS]["test"]) == ["n_users", "auc", "ndcg@10", "mrr"]


def test_sampling_values_keep_signs_and_exponents(capsys):
    effective = ("SamplingParams(n=1, presence_penalty=-0.5, temperature=1.0, top_p=0.95, top_k=-1, min_p=1e-05, "
                 "seed=None, max_tokens=None)")
    sampling = results._sampling({}, [{"sampling": effective, "seed": 0}], False)[0]
    assert sampling == {"presence_penalty": -0.5, "temperature": 1.0, "top_p": 0.95, "top_k": -1, "min_p": 1e-05}
    assert capsys.readouterr().err == ""
    assert results._sampling_values("SamplingParams(temperature=1, top_p=1.0, min_p=2.5E-3)") == {
        "temperature": 1, "top_p": 1.0, "min_p": 0.0025}
    assert results._sampling_values("SamplingParams(temperature=inf, top_k=20)") == {"top_k": 20}
    assert "sampling temperature=inf is not a number" in capsys.readouterr().err


def test_leaderboard_entry_of_an_api_run(bench, tmp_path):
    for dataset in DATASETS:
        folder = save(bench, tmp_path / "out", both_users(bench, dataset),
                      dataset=dataset, backend="api", model="openai/gpt-6-luna", max_users=2,
                      request={"temperature": 1.0, "seed": 0, "reasoning_effort": "low"},
                      sessions=[{"model_path": "openai/gpt-6-luna"}])
        (folder / store.REASONING).write_text(json.dumps({"model": "gpt-6-luna-2026"}) + "\n")
    settings = results.leaderboard_entry(bench, tmp_path / "out")["settings"]
    assert settings["model"] == "openai/gpt-6-luna" and settings["model_returned"] == ["gpt-6-luna-2026"]
    assert settings["sampling"] == {"temperature": 1.0} and settings["seed"] == 0
    assert settings["reasoning"] == {"reasoning_effort": "low"}
    assert settings["users"] == 2 and "revision" not in settings


def test_an_api_run_without_reasoning_fields(bench, tmp_path, capsys):
    for dataset in DATASETS:
        save(bench, tmp_path / "out", both_users(bench, dataset), dataset=dataset,
             backend="api", model="openai/m", request={"temperature": 1.0}, sessions=[{"model_path": "openai/m"}])
    settings = results.leaderboard_entry(bench, tmp_path / "out")["settings"]
    assert settings["reasoning"] == "the provider's default (none sent)" and settings["seed"] is None
    assert settings["model"] == "openai/m" and "warning" not in capsys.readouterr().err


@pytest.mark.parametrize("path, commit, given, model, revision", [
    ("/cache/models--Org--Model-7B/snapshots/0123abcd", None, None, "Org/Model-7B", "0123abcd"),
    ("/models/Org--Model-7B", None, "feed42", "Org/Model-7B", "feed42"),
    ("/models/Org--Model-7B", "feed42", "feed42", "Org/Model-7B", "feed42"),
    ("Org/Model-7B", "c0ffee", None, "Org/Model-7B", "c0ffee"),
    ("checkpoints/Model-7B", None, None, "Model-7B", None),  # a relative folder, not a Hub id
])
def test_the_revision_and_model_of_a_row(bench, tmp_path, monkeypatch, capsys, path, commit, given, model, revision):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "checkpoints" / "Model-7B").mkdir(parents=True)
    session = {"model_path": path, "seed": 0, "engine": {}, "sampling": SAMPLING, "model_commit": commit}
    name = path.rstrip("/").split("/")[-1] if "snapshots" not in path else "models--Org--Model-7B"
    for dataset in DATASETS:
        save(bench, tmp_path / "out", both_users(bench, dataset), dataset=dataset,
             model=name, sessions=[session])
    settings = results.leaderboard_entry(bench, tmp_path / "out", revision=given)["settings"]
    assert (settings["model"], settings.get("revision")) == (model, revision)
    assert ("records no revision of the model" in capsys.readouterr().err) == (revision is None)
    if commit:
        with pytest.raises(InputError, match=f"was run on model revision {commit}, not other"):
            results.leaderboard_entry(bench, tmp_path / "out", revision="other")


def test_leaderboard_entry_needs_every_dataset(bench, tmp_path):
    save(bench, tmp_path / "out", both_users(bench))
    save(bench, tmp_path / "out", first_user(bench, DATASETS[1]), dataset=DATASETS[1])
    with pytest.raises(Incomplete, match="amazon_y: incomplete: 2 of 4 pairs"):
        results.leaderboard_entry(bench, tmp_path / "out")
    with pytest.raises(Incomplete, match="no run of the test split"):
        results.leaderboard_entry(bench, tmp_path / "empty")

"""`llms_for_md.experiments`: the paper's models on dataset directories (synthetic tables and the golden fixture DB)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from textprefbench import datasets, testing
from textprefbench.data import Benchmark
from textprefbench.errors import InputError, IntegrityError, RunStopped
from textprefbench.llm import results
from textprefbench.llm.backends import StubBackend
from textprefbench.models import als, matrix, tag_features
from textprefbench.text import prompts

import _goodreads_fixtures as fx
import test_goodreads_eval_golden as golden
from _fakes import GATEWAY, install_api, write_selection
from llms_for_md import experiments, protocol
from llms_for_md.figures import plotting
from llms_for_md.pipeline.eval_artifacts import save_user_interactions_eval_artifacts
from llms_for_md.sources import goodreads
from llms_for_md.utils.user_wise_metrics import SeveralRuns

TINY = "goodreads_tiny"
FIXTURE = "goodreads_test_genre"   # the golden fixture's dataset (test_goodreads_eval_golden.DATASET)


def _pairs(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user_id", "item_id", "label"]).astype({"label": np.int8})


def directory(root: Path, name: str, tables: dict, ratings: float | dict = 5.0) -> Benchmark:
    """The dataset directory of `tables` plus the profile_interactions of both splits: the history rows with their
    position per user and a rating (`ratings`: one value, or per split one per row)."""
    for split in ("train", "test"):
        history = tables["history", split]
        rating = ratings[split] if isinstance(ratings, dict) else [ratings] * len(history)
        tables["profile_interactions", split] = history.assign(
            position=history.groupby("user_id").cumcount().astype(np.int32),
            rating=np.array(rating, dtype=np.float32))[["user_id", "position", "item_id", "rating"]]
    return Benchmark(datasets.write_dataset(root, name, tables))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Benchmark:
    """A hand-made paper dataset directory: pool users p0-p5 (p5 rated nothing, p4 left item i7 unrated), train
    users t0, t1 (t1's only profile item is unrated) and test users s0, s1 (s0 left profile item i3 unrated)."""
    root = tmp_path_factory.mktemp("tiny")
    pool = pd.DataFrame([("p0", "i0", 5.0), ("p0", "i1", 4.0), ("p0", "i2", 3.0), ("p1", "i0", 4.0), ("p1", "i3", 2.0),
                         ("p2", "i1", 5.0), ("p2", "i3", 1.0), ("p2", "i4", 4.0), ("p3", "i0", 3.0), ("p3", "i4", 2.0),
                         ("p4", "i2", 5.0), ("p4", "i7", 0.0), ("p5", "i6", 0.0)],
                        columns=["user_id", "item_id", "rating"]).astype({"rating": np.float32})
    tables = {("interactions", "pool"): pool,
              ("candidates", "train"): _pairs([("t0", "i0", 1), ("t0", "i3", 0), ("t0", "i5", 0), ("t1", "i4", 1),
                                               ("t1", "i1", 0), ("t1", "i2", 0)]),
              ("candidates", "test"): _pairs([("s1", "i2", 0), ("s1", "i0", 1), ("s1", "i5", 0), ("s0", "i4", 1),
                                              ("s0", "i3", 0), ("s0", "i1", 0)]),
              ("history", "train"): pd.DataFrame({"user_id": ["t0", "t0", "t1"], "item_id": ["i1", "i2", "i3"]}),
              ("history", "test"): pd.DataFrame({"user_id": ["s0", "s0", "s1", "s1"],
                                                 "item_id": ["i0", "i3", "i4", "i9"]})}
    return directory(root, TINY, tables, {"train": [4.0, 5.0, 0.0], "test": [4.0, 0.0, 3.0, 5.0]})


def test_random_baseline_is_one_stream_over_the_rows(tiny):
    scored = experiments.run("random_baseline", tiny, TINY, "test", {"seed": 7})
    assert np.array_equal(scored.scores, np.random.RandomState(7).random(6))
    assert scored.details == {"class_name": "RandomClassifier", "seed": 7}
    assert np.array_equal(experiments.run("random_baseline", tiny, TINY, "test").scores,
                          np.random.RandomState(experiments.PAPER_SEED).random(6))


def test_popularity_counts_rated_pool_users(tiny):
    """Counts of users with a positive rating (i0: 3, i1: 2, i2: 2, i3: 2, i4: 2, i5: 0), log1p and min-max per
    user in float32; the matrix shape counts every pool user and item, rated or not."""
    scored = experiments.run("review_count_baseline", tiny, TINY, "test")
    counts = np.array([2, 3, 0, 2, 2, 2], dtype=np.float32)   # s1: i2, i0, i5; s0: i4, i3, i1
    logs = np.log1p(counts)
    expected = np.concatenate([(logs[:3] - logs[:3].min()) / (logs[:3].max() - logs[:3].min()), np.zeros(3)])
    assert scored.scores.dtype == np.float32 and np.array_equal(scored.scores, expected.astype(np.float32))
    assert scored.details["interactions_matrix_shape"] == [6, 7]
    assert scored.data_details == {}
    capped = experiments.run("review_count_baseline", tiny, TINY, "test", {"train_users": ["p1", "p0"]})
    assert capped.data_details == {"n_train_interactions_actual": 5, "n_train_users_actual": 2}
    assert capped.details["interactions_matrix_shape"] == [2, 4]


def test_paper_popularity_constant_user_gives_zeros():
    scores = experiments.paper_popularity(np.array([4, 4, 1, 9, 1]), np.array(["a", "a", "b", "b", "a"], dtype=object))
    assert scores.dtype == np.float32
    assert scores.tolist() == pytest.approx([1.0, 1.0, 0.0, 1.0, 0.0])
    assert experiments.paper_popularity(np.array([3, 3]), np.array(["u", "u"], dtype=object)).tolist() == [0, 0]
    assert experiments.paper_popularity(np.zeros(0), np.zeros(0, dtype=object)).tolist() == []
    assert [rows.tolist() for rows in experiments.user_rows(np.array(["b", "a", "b"], dtype=object))] == [[0, 2], [1]]
    with pytest.raises(InputError, match="one length"):
        experiments.paper_popularity(np.array([1, 2]), np.array(["u"], dtype=object))


def test_paper_cf_scores_gather_and_scale():
    """Dot products per user, 0 for an unseen item and for a user without factors, min-max per user only when
    outside [0, 1]."""
    model = als.ALSModel(users=pd.Index(["a", "b"], dtype=object), items=pd.Index(["x", "y", "z"], dtype=object),
                         user_factors=np.array([[1.0, 0.0], [0.1, 0.1]], dtype=np.float32),
                         item_factors=np.array([[2.0, 0.0], [-1.0, 0.0], [0.5, 1.0]], dtype=np.float32),
                         settings={"factors": 2, "regularization": 0.0, "alpha": 1.0})
    candidates = pd.DataFrame({"user_id": ["a", "a", "a", "b", "b", "c"], "item_id": ["x", "y", "w", "x", "z", "x"]})
    scores = experiments.paper_cf_scores(model, candidates)
    assert scores.dtype == np.float32
    # a: 2, -1, 0 -> min-max; b: 0.2, 0.15 stay (inside [0, 1]); c: no factors -> 0
    assert scores.tolist() == pytest.approx([1.0, 0.0, 1 / 3, 0.2, 0.15, 0.0])


def test_paper_cf_scores_run_blas_on_one_thread(monkeypatch):
    """The per-user products (as the fit) run on one BLAS thread, whatever the caller's pool: OpenBLAS's sums
    depend on its thread count."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    seen, rows_of = [], experiments.user_rows

    def spy(user_ids):
        seen.extend(i["num_threads"] for i in threadpoolctl.threadpool_info() if i["user_api"] == "blas")
        return rows_of(user_ids)

    monkeypatch.setattr(experiments, "user_rows", spy)
    model = als.ALSModel(users=pd.Index(["a"], dtype=object), items=pd.Index(["x"], dtype=object),
                         user_factors=np.ones((1, 2), dtype=np.float32), item_factors=np.ones((1, 2), dtype=np.float32),
                         settings={"factors": 2, "regularization": 0.0, "alpha": 1.0})
    with threadpoolctl.threadpool_limits(4, "blas"):
        experiments.paper_cf_scores(model, pd.DataFrame({"user_id": ["a"], "item_id": ["x"]}))
    assert seen and set(seen) == {1}


def test_cf_fits_rated_cells_on_every_item_of_the_training_users(tiny):
    """Sorted users and items of all training rows (p5 and i6, i7 have no rating), cells of the rated rows only
    (the paper stored the unrated ones as explicit zeros: see fit_paper_cf), then the fold-in of the evaluated
    users from their rated profile items (s0's unrated i3 and the unknown item i9 left out)."""
    params = {"factors": 3, "iterations": 4, "alpha": 2.0, "seed": 11, "regularization": 0.05}
    scored = experiments.run("collaborative_filtering_baseline", tiny, TINY, "test", params)
    pool = tiny.pool(TINY)
    users, items = matrix.index(pool.user_id), matrix.index(pool.item_id)
    assert items.tolist() == ["i0", "i1", "i2", "i3", "i4", "i6", "i7"] and len(users) == 6
    fitted = als.fit(pool[pool.rating > 0], users=users, items=items, factors=3, regularization=0.05, alpha=2.0,
                     iterations=4, seed=11)
    model = als.fold_in(fitted, pd.DataFrame({"user_id": ["s0", "s1", "s1"], "item_id": ["i0", "i4", "i9"]}))
    assert np.array_equal(scored.scores, experiments.paper_cf_scores(model, tiny.candidates(TINY, "test")))
    with_unrated = als.fold_in(fitted, tiny.history(TINY, "test"))   # the unrated item would change s0's factors
    assert not np.array_equal(scored.scores, experiments.paper_cf_scores(with_unrated, tiny.candidates(TINY, "test")))
    assert scored.details == {"class_name": "CollaborativeFilteringClassifier", "model_name": "AlternatingLeastSquares",
                              "model_kwargs": {"factors": 3, "regularization": 0.05, "iterations": 4, "alpha": 2.0,
                                               "random_state": 11},
                              "seed": 11, "interactions_matrix_shape": [8, 7]}


def test_train_users_are_checked(tiny):
    with pytest.raises(InputError, match="1 train user of train_users not in the pool") as raised:
        experiments.run("review_count_baseline", tiny, TINY, "test", {"train_users": ["t0"]})
    assert "t0" not in str(raised.value)  # counted, not named: a dataset directory has the source's ids
    with pytest.raises(InputError, match="collection of pool user ids"):
        experiments.run("review_count_baseline", tiny, TINY, "test", {"train_users": "p0"})
    with pytest.raises(InputError, match="twice"):
        experiments.run("review_count_baseline", tiny, TINY, "test", {"train_users": ["p0", "p0"]})


def test_unknown_models_and_parameters(tiny, tmp_path):
    with pytest.raises(InputError, match="did you mean review_count_baseline"):
        experiments.run("review_count_baselin", tiny, TINY, "test")
    with pytest.raises(InputError, match="takes no parameter seed: use train_users"):
        experiments.run("review_count_baseline", tiny, TINY, "test", {"seed": 1})
    with pytest.raises(InputError, match="pass a run folder"):
        experiments.run("azure/gpt-5", tiny, TINY, "test")
    with pytest.raises(InputError, match="unknown split"):
        experiments.run("random_baseline", tiny, TINY, "validation")
    with pytest.raises(InputError, match="factors must be"):
        experiments.run("collaborative_filtering_baseline", tiny, TINY, "test", {"factors": 0})
    assert experiments.is_llm("bifrost/gpt-6-luna") and not experiments.is_llm("random_baseline")


@pytest.mark.parametrize("params", [{"top_k": 10}, {"oracle": True}, {"popularity_type": "average"}])
def test_popularity_options_of_the_old_classifier_are_refused(tiny, params):
    """The old PopularityClassifier's top_k zeroed the scores of `~indices` (a bit-negation, not the other items),
    its oracle variants read a key that is never present, and its average is constant on the unary matrix. They
    are not ported: asking for one is an error, not a silently different ranking."""
    with pytest.raises(InputError, match=f"takes no parameter {next(iter(params))}"):
        experiments.run("review_count_baseline", tiny, TINY, "test", params)
    for name in ("oracle_review_count_baseline", "oracle_average_rating_baseline", "average_rating_baseline"):
        assert name not in experiments.MODELS


@pytest.mark.parametrize("path, split, refused", [
    pytest.param("/x/eval_points/eval-points_amazon_toys_validation_seed-123.pkl", "train", "eval-points",
                 id="eval_points_file_rejected_for_any_split-train"),
    pytest.param("/x/eval_points/eval-points_amazon_toys_validation_seed-123.pkl", "test", "eval-points",
                 id="eval_points_file_rejected_for_any_split-test"),
    # eval-inclusive pairs (val_pairs, and val_test_pairs) carry the held-out validation targets as positives
    pytest.param("/x/train_tabular/val_pairs_random_5x.parquet", "train", "profile-only",
                 id="train_split_requires_profile_only-val_pairs"),
    pytest.param("/x/train_tabular/val_test_pairs_random_5x.parquet", "train", "profile-only",
                 id="train_split_requires_profile_only-val_test_pairs"),
    pytest.param("/x/train_tabular/val_pairs_random_5x_profile-only.parquet", "train", None,
                 id="profile_only_accepted_for_the_train_split"),
    pytest.param("/x/train_tabular/val_test_pairs_random_5x.parquet", "test", None,
                 id="val_test_pairs_accepted_for_test"),
    pytest.param(None, "train", None, id="none_disables_the_check"),
])
def test_validate_train_pairs_for_split(path, split, refused):
    """The guard against training-data leaks of the supervised tabular model (split train: the validation users)."""
    if refused is None:
        experiments.validate_train_pairs_for_split(path, split)
    else:
        with pytest.raises(InputError, match=refused):
            experiments.validate_train_pairs_for_split(path, split)


def test_test_with_non_val_test_pairs_warns_but_passes(caplog):
    """Val-only pairs for the test split are suboptimal, not a leak."""
    experiments.validate_train_pairs_for_split("/x/train_tabular/val_pairs_random_5x.parquet", "test")
    assert "val_test_pairs" in caplog.text


def test_read_pairs(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("user_id,item_id,label\n7,0012,1\n8,13,0\n")
    pairs = experiments.read_pairs(path)
    assert pairs.user_id.tolist() == ["7", "8"] and pairs.item_id.tolist() == ["0012", "13"]
    assert pairs.label.dtype == np.int8
    path.write_text("user_id,item_id,label\n7,1,2\n")
    with pytest.raises(InputError, match="label 0 or 1"):
        experiments.read_pairs(path)
    with pytest.raises(InputError, match="not found"):
        experiments.read_pairs(tmp_path / "missing.parquet")


def _fixture_dir(root: Path, *, unprofiled: int = 0) -> tuple[Benchmark, Path]:
    """The golden test's dataset directory plus profiles (tags) of both splits (none for the first `unprofiled`
    train users), item tags of both vocabularies and profile-only training pairs of the train split."""
    fx.build_fixture_db(root / "fixture.db")
    source = goodreads.load(root / "fixture.db", fx.GENRE)
    out = protocol.build_dataset(source, golden.DATASET, root / "dataset", split_config=golden.SPLIT_CONFIG)
    bench = Benchmark(out)
    rng = np.random.RandomState(0)
    tables = {}
    for split in ("train", "test"):
        users = pd.unique(bench.candidates(golden.DATASET, split).user_id)[unprofiled if split == "train" else 0:]
        tables["profiles", split] = pd.DataFrame({
            "user_id": users, "profile_text": [f"Reader {k} of {split}" for k in range(len(users))],
            "tags": [sorted(rng.choice(fx.VOCABULARY, 2, replace=False).tolist()) for _ in users],
            "writer_model": "fake"})
    items = bench.items(golden.DATASET).item_id.tolist()
    tags = [sorted(rng.choice(fx.VOCABULARY, 3, replace=False).tolist()) for _ in items]
    tables["item_tags", "items"] = pd.DataFrame({"item_id": items * 2, "tags": tags * 2,
                                                 "vocabulary": ["train"] * len(items) + ["test"] * len(items)})
    datasets.write_dataset(out, golden.DATASET, tables)
    history = bench.history(golden.DATASET, "train")
    negatives = history.assign(item_id=rng.choice(items, len(history)))
    pairs = pd.concat([history.assign(label=1), negatives.assign(label=0)]).drop_duplicates(["user_id", "item_id"])
    path = root / "val_pairs_random_1x_profile-only.parquet"
    pairs.to_parquet(path, index=False)
    return Benchmark(out), path


@pytest.fixture(scope="module")
def fixture_bench(tmp_path_factory) -> tuple[Benchmark, Path]:
    return _fixture_dir(tmp_path_factory.mktemp("fixture"))


def test_mlp_fits_the_pairs_on_tag_features(fixture_bench):
    bench, pairs = fixture_bench
    params = {"train_pairs": str(pairs), "hidden_layer_sizes": [8], "max_iter": 30}
    first = experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train", params)
    again = experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train", params)
    assert first.scores.dtype == np.float32 and np.array_equal(first.scores, again.scores)
    assert len(first.scores) == len(bench.candidates(FIXTURE, "train"))
    assert ((first.scores >= 0) & (first.scores <= 1)).all()
    stats = first.details["training_stats"]
    labels = pd.read_parquet(pairs).label
    assert (stats["n_samples"], stats["n_positive"]) == (len(labels), int(labels.sum()))
    assert first.details["hidden_layer_sizes"] == [8] and first.details["vocabulary_size"] == 6
    with pytest.raises(InputError, match="not ported"):
        experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train",
                        {**params, "scoring_function": "bilinear"})
    with pytest.raises(InputError, match="needs train_pairs"):
        experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train")
    with pytest.raises(InputError, match="list of layer sizes"):
        experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train",
                        {**params, "hidden_layer_sizes": "[8]"})


def test_llm_run_stores_answers_and_resumes(fixture_bench, tmp_path, capsys):
    """With the stub backend: one stored answer per pair, its score k/10 of the stub rule, no new request on a
    rerun; the run.json is a score run of the api backend on the dataset's item texts."""
    bench, _ = fixture_bench
    scored = experiments.run_llm("openai/fake-model", bench, FIXTURE, "test", tmp_path, {"attempts": 2},
                                 backend_factory=StubBackend)
    candidates = bench.candidates(FIXTURE, "test")
    profiles = bench.profiles(FIXTURE, "test").set_index("user_id").profile_text
    texts = bench.item_text(FIXTURE)
    expected = [hashlib.sha256(prompts.user_message(FIXTURE, profiles[u], texts[i]).encode()).digest()[0] % 11 / 10
                for u, i in zip(candidates.user_id, candidates.item_id)]
    assert scored.scores.dtype == np.float64 and scored.scores.tolist() == pytest.approx(expected)
    assert scored.details["requests"] == len(candidates) and scored.details["unscored_pairs"] == 0
    run = json.loads((tmp_path / FIXTURE / "test" / "part-0-of-1" / "run.json").read_text())
    assert (run["backend"], run["items"], run["attempts"], run["model"]) == (
        "api", "linked text and reviews", 2, "openai/fake-model")
    capsys.readouterr()
    again = experiments.run_llm("openai/fake-model", bench, FIXTURE, "test", tmp_path, {"attempts": 2},
                                backend_factory=StubBackend)
    assert "already complete" in capsys.readouterr().out
    assert np.array_equal(again.scores, scored.scores)
    with pytest.raises(InputError, match="list of KEY=VALUE"):
        experiments.run_llm("openai/fake-model", bench, FIXTURE, "test", tmp_path, {"set": "request.seed=0"},
                            backend_factory=StubBackend)


def test_llm_results_are_the_text_row_of_the_figures(fixture_bench, tmp_path, capsys):
    """An LLM result of run_llm, saved as run_eval.py saves it, is found by the figure code as the Text model, next to
    a CF result (it was dropped without a message when its class name did not end with the paper's)."""
    bench, _ = fixture_bench
    candidates = bench.candidates(FIXTURE, "test")
    llm = experiments.run_llm("openai/fake-model", bench, FIXTURE, "test", tmp_path / "runs",
                              backend_factory=StubBackend)
    cf = experiments.Scored(np.linspace(0, 1, len(candidates)), {"class_name": "CollaborativeFilteringClassifier"})
    results = tmp_path / "results" / "goodreads_history-and-biography_gpt-5" / "test"  # a name the figures know
    for name, scored in (("llm", llm), ("cf", cf)):
        save_user_interactions_eval_artifacts(candidates=candidates, scores=scored.scores, num_profile_interactions={},
                                              classifier_details=scored.details, data_details={},
                                              results_dir=results / name, results_file_prefix=f"2026_{name}_test",
                                              eval_split="test")
    bundle = plotting.load_results_bundle(dataset_name=results, create_images_dir=False)
    assert bundle.llm_model_key == experiments.LLM_CLASS_NAME
    assert set(bundle.model_predictions) == {"CollaborativeFilteringClassifier", experiments.LLM_CLASS_NAME}


def test_test_results_never_choose_among_variants(tmp_path):
    """Of two LLM variants that rank in opposite orders on validation and test, a test selection shows the
    validation winner. A selection whose folder does not hold what its SUMMARY.md lists (a link missing, one to a run
    of the other split, a run folder it cannot read or one of several runs), a validation selection without a
    variant, or none (test results outside a `test` folder) is an error, never a choice by the test metric."""
    root = tmp_path / "goodreads_history-and-biography_gpt-5"
    rows = pd.DataFrame({"user_id": ["u"] * 4, "item_id": list("abcd"), "label": [1, 1, 0, 0]})

    def save(split: str, model: str, good: bool, prefix: str) -> None:
        save_user_interactions_eval_artifacts(
            candidates=rows, scores=np.array([.9, .8, .2, .1] if good else [.1, .2, .8, .9]),
            num_profile_interactions={"u": 5}, data_details={}, results_dir=root / split / model,
            classifier_details={"class_name": experiments.LLM_CLASS_NAME, "model_name": f"openai/{model}"},
            results_file_prefix=prefix, eval_split=split)

    for split in ("validation", "test"):
        for model in ("first", "second"):
            save(split, model, (model == "first") == (split == "validation"), model)
            (root / split / "sel" / model).parent.mkdir(exist_ok=True)
            (root / split / "sel" / model).symlink_to(root / split / model, target_is_directory=True)
        write_selection(root / split / "sel", [("LLM (first)", "first", "first"), ("LLM (second)", "second", "second")])

    def winner(folder: str = "test") -> str:
        bundle = plotting.load_results_bundle(dataset_name=root / folder / "sel", results_base_dir=root,
                                              create_images_dir=False)
        return bundle.model_results[experiments.LLM_CLASS_NAME]["classifier_details"]["model_name"]

    assert winner() == "openai/first"
    shutil.copytree(root / "test", root / "test-sel", symlinks=True)  # test results in a folder of no split
    with pytest.raises(ValueError, match="a selection outside a validation/ or test/ folder"):
        winner("test-sel")
    for split, other in (("test", "validation"), ("validation", "test")):  # what SUMMARY.md lists, or an error
        link = root / split / "sel" / "first"
        link.unlink()
        with pytest.raises(ValueError, match=r"missing: \['first'\]"):
            winner()
        link.symlink_to(root / other / "first", target_is_directory=True)
        with pytest.raises(ValueError, match=f"holds no {split} run"):
            winner()
        link.unlink()
        link.symlink_to(root / split / "first", target_is_directory=True)
        if os.geteuid() != 0:
            (root / split / "first").chmod(0)
            with pytest.raises(PermissionError):
                winner()
            (root / split / "first").chmod(0o700)
    assert winner() == "openai/first"
    save("validation", "first", False, "another")
    with pytest.raises(SeveralRuns):
        winner()
    (root / "validation" / "sel" / "first").unlink()
    write_selection(root / "validation" / "sel", [("LLM (first)", None, "first"), ("LLM (second)", "second", "second")])
    with pytest.raises(ValueError, match="no validation user_wise_auc for the .* variant"):
        winner()


def _paper_subsample(users: list[str], n: int, seed: int) -> list[str]:
    """`sample_eval_points_by_user_id` of the paper's scripts/utils/commons.py, on user ids."""
    ordered = sorted(users)
    if n > len(ordered):
        return list(users)
    indices = np.random.RandomState(seed).choice(len(ordered), size=n, replace=False)
    indices.sort()
    return [ordered[i] for i in indices]


@pytest.fixture(scope="module")
def many(tmp_path_factory) -> Benchmark:
    """30 test users (ids not in sorted order), 3 candidates each, pool users p0-p3."""
    rng = np.random.RandomState(5)
    users = [f"u{k:02d}" for k in rng.permutation(30)]
    rows = [(user, f"i{(j + k) % 9}", int(j == 0)) for k, user in enumerate(users) for j in range(3)]
    pool = pd.DataFrame({"user_id": ["p0", "p1", "p2", "p3"] * 3, "item_id": [f"i{k}" for k in range(12)],
                         "rating": np.float32(4.0)})
    tables = {("interactions", "pool"): pool, ("candidates", "test"): _pairs(rows),
              ("candidates", "train"): _pairs([("t0", "i0", 1), ("t0", "i1", 0)]),
              ("history", "test"): pd.DataFrame({"user_id": users, "item_id": "i0"}),
              ("history", "train"): pd.DataFrame({"user_id": ["t0"], "item_id": ["i2"]})}
    return directory(tmp_path_factory.mktemp("many"), "goodreads_many", tables)


def test_eval_candidates_replay_the_paper_subsample(many, caplog):
    full = experiments.eval_candidates(many, "goodreads_many", "test")
    users = pd.unique(full.user_id).tolist()
    for n, seed in ((7, 123), (7, 0), (30, 123), (1, 9)):
        chosen = experiments.eval_candidates(many, "goodreads_many", "test", n_eval_users=n, seed=seed)
        expected = _paper_subsample(users, n, seed)
        assert pd.unique(chosen.user_id).tolist() == expected
        assert expected == sorted(expected)   # the paper evaluated the sample in id order
        rows = pd.concat([full[full.user_id == user] for user in expected], ignore_index=True)
        pd.testing.assert_frame_equal(chosen, rows)   # each user's rows in file order
    with caplog.at_level("WARNING"):
        more = experiments.eval_candidates(many, "goodreads_many", "test", n_eval_users=31)
    pd.testing.assert_frame_equal(more, full)   # the paper's warning case: every user, file order
    assert "31 eval users asked for, 30 available" in caplog.text
    with pytest.raises(InputError, match="n_eval_users must be"):
        experiments.eval_candidates(many, "goodreads_many", "test", n_eval_users=0)


def test_run_scores_the_subsample_in_its_order(many):
    """The random baseline's one stream runs over the subsample's rows (the paper's RNG stream); the model's
    data_details record the subsample."""
    scored = experiments.run("random_baseline", many, "goodreads_many", "test", n_eval_users=5)
    subsample = experiments.eval_candidates(many, "goodreads_many", "test", n_eval_users=5)
    pd.testing.assert_frame_equal(scored.candidates, subsample)
    assert np.array_equal(scored.scores, np.random.RandomState(experiments.PAPER_SEED).random(15))
    assert scored.data_details == {"n_eval_users": 5, "eval_users_seed": experiments.PAPER_SEED}
    full = experiments.run("review_count_baseline", many, "goodreads_many", "test")
    part = experiments.run("review_count_baseline", many, "goodreads_many", "test", n_eval_users=5, eval_seed=3)
    by_pair = pd.Series(full.scores, index=pd.MultiIndex.from_frame(full.candidates[["user_id", "item_id"]]))
    keys = pd.MultiIndex.from_frame(part.candidates[["user_id", "item_id"]])
    assert np.array_equal(part.scores, by_pair[keys].to_numpy())
    cf = experiments.run("collaborative_filtering_baseline", many, "goodreads_many", "test",
                         {"factors": 2, "iterations": 2}, n_eval_users=4)
    assert cf.details["interactions_matrix_shape"] == [4 + 30, 12]   # pool users + every folded-in split user


def test_cf_scores_do_not_depend_on_thread_counts(tmp_path):
    """Neither `threads` (implicit's) nor the caller's BLAS threads change the paper CF: OpenBLAS's results depend
    on its thread count (Y^T Y with its AVX2 kernels, threadpoolctl architecture 'Haswell'; the conjugate-gradient
    step's ssymv from about 200 factors with its AVX2 and AVX-512 kernels alike), so the fit runs BLAS on one
    thread (docs/paper_reproduction.md). 250 factors make the check fail without that cap on both kernel classes;
    with 100 factors it would fail only on AVX2 machines."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    kernels = sorted({str(i.get("architecture")) for i in threadpoolctl.threadpool_info() if i["user_api"] == "blas"})
    rng = np.random.RandomState(4)
    pool = pd.DataFrame([(f"p{u:03d}", f"i{i:03d}", 4.0) for u in range(600) for i in rng.choice(800, 20, False)],
                        columns=["user_id", "item_id", "rating"]).astype({"rating": np.float32})
    users = [f"s{u:02d}" for u in range(20)]
    history = pd.DataFrame([(u, f"i{i:03d}") for u in users for i in rng.choice(800, 10, False)],
                           columns=["user_id", "item_id"])
    tables = {("interactions", "pool"): pool,
              ("candidates", "test"): _pairs([(u, f"i{i:03d}", int(j == 0)) for u in users
                                             for j, i in enumerate(rng.choice(800, 5, False))]),
              ("candidates", "train"): _pairs([("t0", "i000", 1), ("t0", "i001", 0)]),
              ("history", "test"): history,
              ("history", "train"): pd.DataFrame({"user_id": ["t0"], "item_id": ["i002"]})}
    bench = directory(tmp_path, "goodreads_threads", tables)
    runs = []
    for threads, blas_threads in ((1, 1), (4, 1), (1, 8), (0, 8)):
        with threadpoolctl.threadpool_limits(blas_threads, "blas"):
            runs.append(experiments.run("collaborative_filtering_baseline", bench, "goodreads_threads", "test",
                                        {"factors": 250, "iterations": 5, "alpha": 4.0, "threads": threads}).scores)
    for other in runs[1:]:
        assert np.array_equal(other, runs[0]), f"BLAS kernels {kernels}"


def test_cf_user_without_a_rated_profile_item_gets_zero_factors(tiny):
    """t1's only profile item is unrated: no fold-in, zero scores, and it still counts in the matrix shape."""
    scored = experiments.run("collaborative_filtering_baseline", tiny, TINY, "train", {"factors": 2, "iterations": 2})
    candidates = scored.candidates
    assert scored.details["interactions_matrix_shape"] == [8, 7]
    assert (scored.scores[(candidates.user_id == "t1").to_numpy()] == 0).all()
    assert scored.scores[(candidates.user_id == "t0").to_numpy()].any()


def test_mlp_gives_zero_features_to_users_without_a_profile(fixture_bench, tmp_path, caplog):
    """As the paper: a candidate user without a profile row and items without tags get zero vectors instead of an
    error (the profiles table may cover other users than the candidates)."""
    bench, _ = fixture_bench
    copy, pairs = _fixture_dir(tmp_path, unprofiled=1)
    profiles = bench.profiles(FIXTURE, "train")
    dropped = profiles.user_id.iloc[0]
    with pytest.raises(IntegrityError, match="name different users"):   # the benchmark's own check
        copy.candidates(FIXTURE, "train")
    params = {"train_pairs": str(pairs), "hidden_layer_sizes": [8], "max_iter": 30}
    with caplog.at_level("WARNING"):
        scored = experiments.run("supervised_tabular_baseline", copy, FIXTURE, "train", params)
    assert "1 users without a profile" in caplog.text
    assert len(scored.scores) == len(bench.candidates(FIXTURE, "train"))
    assert scored.details["n_users"] == len(profiles) - 1
    space = tag_features.TagSpace.build(pd.Series([["a", "b"]]))
    encoded = tag_features.encode(["x"], [["a"]], space)
    covered = experiments.with_zero_rows(encoded, np.array(["y", "x", "y"], dtype=object))
    assert covered.ids.tolist() == ["x", "y"] and covered.matrix.toarray().tolist() == [[1, 0], [0, 0]]
    assert experiments.with_zero_rows(encoded, np.array(["x"], dtype=object)) is encoded
    assert dropped not in copy.profiles(FIXTURE, "train").user_id.tolist()


def test_mlp_counts_items_with_an_empty_tag_list_as_untagged(fixture_bench, tmp_path, caplog, monkeypatch):
    """An item whose item_tags row has no tag (import_paper_profiles.py writes an empty list for every catalogue
    item a paper tag file lacks) gets zero features as an item without a row does: the warning and n_items count
    it as untagged."""
    bench, _ = fixture_bench
    copy, pairs = _fixture_dir(tmp_path)
    real = tag_features.benchmark_features

    def emptied(*args, **kwargs):
        space, users, items = real(*args, **kwargs)
        matrix = items.matrix.tolil()
        matrix[0, :] = 0
        return space, users, tag_features.Encoded(items.ids, sparse.csr_matrix(matrix, dtype=np.float32))

    monkeypatch.setattr(tag_features, "benchmark_features", emptied)
    params = {"train_pairs": str(pairs), "hidden_layer_sizes": [8], "max_iter": 30}
    with caplog.at_level("WARNING"):
        scored = experiments.run("supervised_tabular_baseline", copy, FIXTURE, "train", params)
    _, _, items = real(copy, FIXTURE, "train")
    assert "0 users without a profile or tags and 1 items without tags get zero features" in caplog.text
    assert scored.details["n_items"] == len(items.ids) - 1


def test_leak_guard_checks_the_pairs_content(fixture_bench, tmp_path):
    """A pairs file with a proper name whose positives include a positive candidate of the split is refused;
    negatives that coincide with candidates are allowed."""
    bench, pairs = fixture_bench
    candidates = bench.candidates(FIXTURE, "train")
    frame = pd.read_parquet(pairs)
    leaked = pd.concat([frame, candidates[candidates.label == 1].head(1).astype({"label": frame.label.dtype})])
    path = tmp_path / "val_pairs_random_1x_profile-only.parquet"
    leaked.to_parquet(path, index=False)
    with pytest.raises(InputError, match="1 positives of .* are positive candidates"):
        experiments.run("supervised_tabular_baseline", bench, FIXTURE, "train", {"train_pairs": str(path)})
    negatives = pd.concat([frame, candidates.head(3).assign(label=0).astype({"label": frame.label.dtype})])
    negatives = negatives.drop_duplicates(["user_id", "item_id"])
    experiments.check_pairs_against_candidates(experiments.read_pairs(pairs), candidates, "pairs")
    negatives.to_parquet(path, index=False)
    experiments.check_pairs_against_candidates(experiments.read_pairs(path), candidates, "pairs")


def fake_gateway(monkeypatch, reply, *, options: dict = GATEWAY, asked: list | None = None):
    """The fake API of `install_api` with the Bifrost gateway's options and a stand-in provider client."""
    return install_api(monkeypatch, reply, provider_client="provider client", options=options, asked=asked)


def test_run_llm_names_its_params_in_the_messages_of_the_backend(fixture_bench, tmp_path, monkeypatch):
    """A prompt above max_api_tpm is refused before a request, naming the --param of scripts/run_eval.py."""
    bench, _ = fixture_bench
    clients = fake_gateway(monkeypatch, lambda kwargs: testing.fake_completion("[[7]]")).clients
    monkeypatch.setenv("BIFROST_KEY", "secret-key-value")
    with pytest.raises(InputError, match=r"exceed --param max_api_tpm .*: raise --param max_api_tpm$"):
        experiments.run_llm("bifrost/fake-model", bench, FIXTURE, "test", tmp_path, {"max_api_tpm": 2})
    assert all(client.requests == [] for client in clients)


@pytest.mark.parametrize("gateway, reply, message", [
    ("http://gateway.example.org/openai", None, r"^\$BIFROST_API_BASE: use HTTPS"),
    ("https://gateway.example.org/openai", None, r"check \$BIFROST_API_BASE, --model and \$BIFROST_KEY; ")])
def test_run_llm_names_the_gateway_by_its_variable(fixture_bench, tmp_path, monkeypatch, gateway, reply, message):
    """The gateway's root comes from $BIFROST_API_BASE, which the backend's messages name (scripts/run_eval.py has
    no --base-url): an insecure root is refused before a request, and failing requests name it in the advice."""
    bench, _ = fixture_bench
    fake_gateway(monkeypatch, lambda kwargs: reply, options={**GATEWAY, "base_url": gateway})
    monkeypatch.setenv("BIFROST_KEY", "secret-key-value")
    with pytest.raises((InputError, RunStopped), match=message) as raised:
        experiments.run_llm("bifrost/fake-model", bench, FIXTURE, "test", tmp_path, {"workers": 1})
    assert "--base-url" not in str(raised.value)


def test_run_llm_default_backend_wires_the_gateway(fixture_bench, tmp_path, monkeypatch):
    """Without backend_factory: the litellm model name of llm_providers, its backend options (the gateway and its key
    variable), the client options from params; no key in the requests or the details; api_stats from the stored
    token counts."""
    bench, _ = fixture_bench
    asked = []
    fake = fake_gateway(monkeypatch, lambda kwargs: testing.fake_completion(
        "Score [[7]]", prompt_tokens=11, completion_tokens=3, reasoning_tokens=2), asked=asked)
    clients, called = fake.clients, fake.called
    monkeypatch.setenv("BIFROST_KEY", "secret-key-value")
    scored = experiments.run_llm("bifrost/fake-model", bench, FIXTURE, "test", tmp_path,
                                 {"attempts": 2, "workers": 2, "max_api_rpm": 50, "max_api_tpm": 9000,
                                  "timeout_s": 30})
    n = len(bench.candidates(FIXTURE, "test"))
    assert asked == ["bifrost/fake-model"] and len(clients) == 1
    assert scored.scores.tolist() == [0.7] * n
    requests = clients[0].requests
    assert len(requests) == n and {r["model"] for r in requests} == {"openai/fake-model"}
    assert len(called) == n and all(kwargs["api_base"] == "https://gateway.example.org/openai"
                                    and kwargs["api_key"] == "secret-key-value" for kwargs in called)
    assert not any("client" in r or "api_key" in r for r in requests)
    options = clients[0].options
    assert (options["max_requests_per_minute"], options["max_tokens_per_minute"]) == (50, 9000)
    assert options["max_delay_seconds"] == 30.0
    text = json.dumps(requests) + json.dumps(
        scored.details) + json.dumps(scored.stats) + (tmp_path / FIXTURE / "test" / "part-0-of-1" / "run.json"
                                                      ).read_text()
    assert "secret-key-value" not in text
    assert scored.stats["api_stats"] == {"total_cost": None, "num_api_calls": n, "total_prompt_tokens": 11 * n,
                                         "total_completion_tokens": 3 * n, "total_reasoning_tokens": 2 * n}
    run = json.loads((tmp_path / FIXTURE / "test" / "part-0-of-1" / "run.json").read_text())
    assert (run["model"], run["sessions"][0]["model_path"]) == ("bifrost/fake-model", "openai/fake-model")
    assert results.model_id(run, run["sessions"]) == "bifrost/fake-model"  # the leaderboard's and profiles' name


@pytest.mark.parametrize("model, params, seed", [
    ("azure/fake-model", {}, experiments.PAPER_SEED),             # no seed in the model's settings
    ("bifrost/gpt-6-luna", {}, experiments.PAPER_SEED),           # the job's seed over the model file's seed 0
    ("bifrost/gpt-6-luna", {"seed": None}, 0),                    # the model file's seed
    ("azure/fake-model", {"seed": None}, None),                   # no seed sent
    ("azure/fake-model", {"seed": 7, "set": ["request.seed=5"]}, 5),   # set wins
])
def test_run_llm_sends_the_paper_seed(fixture_bench, tmp_path, monkeypatch, model, params, seed):
    """Like the paper's LLMClassifier (seed=<job seed> and temperature 1.0 in every request), by default."""
    bench, _ = fixture_bench
    clients = fake_gateway(monkeypatch, lambda kwargs: testing.fake_completion("Score [[6]]")).clients
    monkeypatch.setenv("BIFROST_KEY", "fake-gateway-key")  # the gateway's key variable, which must be set
    experiments.run_llm(model, bench, FIXTURE, "test", tmp_path, params)
    requests = clients[0].requests
    assert requests and {r.get("seed") for r in requests} == {seed}
    assert {r["temperature"] for r in requests} == {1.0}


def test_run_llm_allows_the_paper_attempts(fixture_bench, tmp_path, monkeypatch):
    """The paper sent a pair twice at most (max_retries_invalid_answers=1): an answer without a score is asked
    again once, then the pair gets 0.5."""
    bench, _ = fixture_bench
    clients = fake_gateway(monkeypatch, lambda kwargs: testing.fake_completion("no score here")).clients
    scored = experiments.run_llm("azure/fake-model", bench, FIXTURE, "test", tmp_path)
    n = len(bench.candidates(FIXTURE, "test"))
    assert experiments.DEFAULT_ATTEMPTS == 2 and scored.details["attempts"] == 2
    assert sum(len(client.requests) for client in clients) == 2 * n
    assert scored.scores.tolist() == [0.5] * n and scored.details["unscored_pairs"] == n
    run = json.loads((tmp_path / FIXTURE / "test" / "part-0-of-1" / "run.json").read_text())
    assert run["attempts"] == 2

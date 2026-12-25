"""Reference methods on a synthetic download: scores, matched users, refits, runs, `check` statuses and `save`."""
import importlib.util
import inspect
import json
import os
import shutil
import sys

import fakes
import numpy as np
import pandas as pd
import pytest

from textprefbench import baselines, datasets, metrics
from textprefbench.data import Benchmark
from textprefbench.errors import Incomplete, InputError, IntegrityError
from textprefbench.llm import store
from textprefbench.models import als, item_als, mlp


def installed(module):
    """Whether `module` can be imported (without importing it)."""
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # a parent package is missing
        return False


FILE_KEYS = ("random", "popularity", "tag_overlap", "als", "als_alpha40", "categorical_mlp", "text_gpt-6-luna",
             "text_gpt-6-luna_hub", "text_gpt-6.3-astra_hub")
CLICKS = {"factors": 6, "regularization": 0.01, "alpha": 10.0, "iterations": 5, "max_interactions": 120}
pytestmark = pytest.mark.usefixtures("fresh_memo")


@pytest.fixture
def clicks_settings(monkeypatch):
    """Small clicks_1m settings for the synthetic datasets (the real ones fit 25 to 250 factors)."""
    monkeypatch.setattr(baselines, "CLICKS_1M", {"amazon_x": CLICKS, "goodreads_x": CLICKS})


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """104 test users: the Luna files hold the first 100 sampled, so the matched users are a strict subset."""
    root = fakes.make_dataset_dir(tmp_path_factory.mktemp("big") / "bench", datasets=("amazon_x",), n_users=104,
                                  n_items=40, n_candidates=4, linking=False)
    return Benchmark(root)


@pytest.fixture
def bench(fake_benchmark):
    return Benchmark(fake_benchmark)


def copy_download(source, target):
    """A copy of the download `source` and of its link output (fakes.linked_dir)."""
    shutil.copytree(source, target)
    shutil.copytree(fakes.linked_dir(source), fakes.linked_dir(target))
    return target


def with_reference(root, reference, matched=None, linked=None):
    """Write reference_results.json and matched_results.json into the download `root`, listed in its MANIFEST.json."""
    for name, rows in (("reference_results.json", reference), ("matched_results.json", matched or {})):
        (root / name).write_text(json.dumps(rows))
    fakes.register_files(root, ["reference_results.json", "matched_results.json"])
    return Benchmark(root, linked=linked)


def row(results):
    """A reference row {"settings", "results": {dataset: {split: summary}}}."""
    return {"settings": {}, "results": results}


def test_methods_table():
    assert list(baselines.METHODS)[:len(FILE_KEYS)] == list(FILE_KEYS)
    assert list(baselines.METHODS)[len(FILE_KEYS):] == ["clicks_1m", "item_als", "item_als_alpha40"]
    assert [key for key, found in baselines.METHODS.items() if not found.interval] == ["random"]
    assert [key for key, found in baselines.METHODS.items() if not found.reference] == ["item_als",
                                                                                        "item_als_alpha40"]
    assert baselines.METHODS["clicks_1m"].needs == {"extra", "linked"} and baselines.METHODS["clicks_1m"].kind == "fit"
    assert all(found.needs == {"extra"} for key, found in baselines.METHODS.items() if key.startswith("item_als"))
    assert all(found.key == key and found.label for key, found in baselines.METHODS.items())
    assert set(baselines.CLICKS_1M) == set(datasets.DATASETS)
    with pytest.raises(TypeError):
        baselines.TOLERANCE["clicks_1m"] = 1.0  # read only, as CLICKS_1M and METHODS


@pytest.mark.parametrize("split", ["test", "train"])
def test_simple_methods_follow_the_benchmark_formulas(bench, split):
    """As simple_baselines.py: random all ties (no ci95), popularity rating_count, tag overlap the shared tags."""
    for dataset in bench.datasets:
        candidates = bench.candidates(dataset, split)
        counts = dict(zip(bench.items(dataset).item_id, bench.items(dataset).rating_count))
        profiles = bench.profiles(dataset, split)
        user_tags = dict(zip(profiles.user_id, profiles.tags.map(set)))
        tags = bench.table(dataset, "item_tags", "items")
        item_tags = dict(zip(tags.item_id[tags.vocabulary == split], tags.tags[tags.vocabulary == split].map(set)))
        expected = {
            "random": metrics.summarise(candidates, np.zeros(len(candidates)), interval=False),
            "popularity": metrics.summarise(candidates, candidates.item_id.map(counts).to_numpy(dtype=float)),
            "tag_overlap": metrics.summarise(candidates, np.array(
                [len(user_tags[u] & item_tags[i]) for u, i in zip(candidates.user_id, candidates.item_id)], float))}
        for key, summary in expected.items():
            assert baselines.score(bench, key, dataset, split).result == summary
        assert "ci95" not in expected["random"]["auc"] and "ci95" in expected["popularity"]["auc"]


def test_als_scores_are_the_shipped_factors(bench):
    users = pd.Index(pd.concat([bench.profiles("amazon_x", split).user_id for split in ("test", "train")]))
    items = pd.Index(bench.items("amazon_x").item_id)
    candidates = bench.candidates("amazon_x", "train")
    for key, alpha in (("als", 1), ("als_alpha40", 40)):
        with np.load(bench.root / f"weights/amazon_x/als-{alpha}.npz") as weights:
            expected = np.einsum("nd,nd->n", weights["users"][users.get_indexer(candidates.user_id)],
                                 weights["items"][items.get_indexer(candidates.item_id)])
        scores, settings = baselines.METHODS[key].scores(bench, "amazon_x", "train", candidates, baselines.Options())
        assert settings == {} and scores.dtype == np.float64
        np.testing.assert_array_equal(scores, expected)


def test_prediction_files_and_the_matched_users(big):
    test = big.candidates("amazon_x", "test")
    matched = baselines.matched_users(big, "amazon_x")
    assert list(matched) == list(big.sample_users("amazon_x", "test", 100))
    luna = baselines.candidates(big, "text_gpt-6-luna", "amazon_x", "test")
    assert luna.equals(test[test.user_id.isin(matched)].reset_index(drop=True))
    assert baselines.candidates(big, "popularity", "amazon_x", "test").equals(test)
    assert baselines.candidates(big, "popularity", "amazon_x", "test", matched=True).equals(luna)
    for key, name in (("text_gpt-6-luna", "luna"), ("categorical_mlp", "mlp")):
        scored = baselines.score(big, key, "amazon_x", "test")
        file = big.predictions("amazon_x", name)
        assert scored.candidates.equals(luna if name == "luna" else test) and scored.settings == {}
        expected = scored.candidates.merge(file, on=["user_id", "item_id"]).score.to_numpy(dtype=float)
        np.testing.assert_array_equal(scored.scores, expected)
        assert scored.result == metrics.summarise(scored.candidates, file)
    assert baselines.score(big, "categorical_mlp", "amazon_x", "test", matched=True).result["n_users"] == 100
    assert baselines.score(big, "categorical_mlp", "amazon_x", "test").result["n_users"] == 104
    with pytest.raises(InputError, match="test users only"):
        baselines.score(big, "random", "amazon_x", "train", matched=True).result
    with pytest.raises(InputError, match="test users only"):
        baselines.score(big, "text_gpt-6-luna_hub", "amazon_x", "train").result
    with pytest.raises(InputError, match="test split only: pass refit=True"):
        baselines.score(big, "categorical_mlp", "amazon_x", "train").result


def test_luna_files_with_other_users_are_refused(big, monkeypatch):
    original = Benchmark.predictions

    def fewer(self, dataset, name):
        frame = original(self, dataset, name)
        return frame[frame.user_id != frame.user_id.iloc[0]] if name == "luna_hub" else frame

    monkeypatch.setattr(Benchmark, "predictions", fewer)
    with pytest.raises(IntegrityError, match="score different users"):
        baselines.matched_users(big, "amazon_x")


@pytest.mark.parametrize("change, message", [
    ("drop_pair", "does not score exactly the candidate pairs"),
    ("extra_pair", "does not score exactly the candidate pairs"),
    ("duplicate", "lists a pair twice"),
    ("drop_user", "no scores for 1 of the 104 users"),
])
def test_prediction_files_must_hold_the_candidate_pairs(big, monkeypatch, change, message):
    original = Benchmark.predictions

    def changed(self, dataset, name):
        frame = original(self, dataset, name)
        if change == "drop_pair":
            return frame.iloc[1:]
        if change == "extra_pair":
            return pd.concat([frame, frame.iloc[:1].assign(item_id="not-a-candidate")])
        if change == "duplicate":
            return pd.concat([frame, frame.iloc[:1]])
        return frame[frame.user_id != frame.user_id.iloc[0]]

    monkeypatch.setattr(Benchmark, "predictions", changed)
    with pytest.raises(IntegrityError, match=message):
        baselines.score(big, "categorical_mlp", "amazon_x", "test").result
    # check: a defect of a published file "differs" (exit 1), like a changed score; it is not a missing input. The
    # change applies to every file, so the Luna files no longer agree on the matched users either.
    found = {c.method: c for c in baselines.check(big, ["categorical_mlp", "text_gpt-6.3-astra_hub"], ["amazon_x"])}
    assert {c.status for c in found.values()} == {"differs"} and message in found["categorical_mlp"].detail


def example_clicks(pool, profile, candidates, settings):
    """examples/interactions_als.py of the full rebuild (the clicks_1m reference run), on DataFrames."""
    from implicit.als import AlternatingLeastSquares
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits

    def unary(frame, users, items):
        cells = (users.get_indexer(frame["user_id"]), items.get_indexer(frame["item_id"]))
        return csr_matrix((np.ones(len(frame), dtype=np.float32), cells), shape=(len(users), len(items)))

    per_user = pool.groupby("user_id", sort=True).size()
    order = np.random.RandomState(0).permutation(len(per_user))
    n_users = int(np.searchsorted(np.cumsum(per_user.to_numpy()[order]), settings["max_interactions"])) + 1
    pool = pool[pool["user_id"].isin(per_user.index[order[:n_users]])]
    users, items = pd.Index(pool["user_id"].unique()), pd.Index(pool["item_id"].unique())
    evaluated = pd.Index(candidates["user_id"].unique())
    profile = profile[profile["item_id"].isin(items)]
    with threadpool_limits(1, "blas"):  # as the example asks (OPENBLAS_NUM_THREADS=1)
        model = AlternatingLeastSquares(factors=settings["factors"], regularization=settings["regularization"],
                                        alpha=settings["alpha"], iterations=settings["iterations"], random_state=0,
                                        num_threads=0, use_gpu=False)
        model.fit(unary(pool, users, items), show_progress=False)
        user_factors = model.recalculate_user(np.arange(len(evaluated)), unary(profile, evaluated, items))
    item_row = items.get_indexer(candidates["item_id"])
    scores = np.einsum("nd,nd->n", user_factors[evaluated.get_indexer(candidates["user_id"])],
                       np.asarray(model.item_factors)[item_row])
    return np.where(item_row >= 0, scores, 0.0), len(pool)


@pytest.mark.parametrize("dataset", ["amazon_x", "goodreads_x"])
def test_clicks_1m_equals_the_reference_example(root, clicks_settings, monkeypatch, dataset):
    pytest.importorskip("implicit")
    fits = []
    monkeypatch.setattr(als, "fit", lambda *args, _fit=als.fit, **kw: fits.append(1) or _fit(*args, **kw))
    linked = Benchmark(root, linked=fakes.linked_dir(root))
    pool = linked.pool(dataset)
    assert len(pool) > CLICKS["max_interactions"]  # the cap is exercised
    for split in ("test", "train"):
        candidates = linked.candidates(dataset, split)
        expected, n_interactions = example_clicks(pool, linked.profile_interactions(dataset, split), candidates,
                                                  CLICKS)
        scored = baselines.score(linked, "clicks_1m", dataset, split)
        np.testing.assert_array_equal(scored.scores, expected)
        assert scored.settings == {**CLICKS, "seed": 0, "n_interactions": n_interactions}
    assert len(fits) == 1  # one fit for both splits


def test_clicks_1m_has_settings_for_the_benchmark_datasets_only(fake_benchmark, fake_linked):
    with pytest.raises(InputError, match="clicks_1m has settings for amazon_movies_tv"):
        baselines.score(Benchmark(fake_benchmark, linked=fake_linked), "clicks_1m", "amazon_x", "test")


def test_item_als_fits_once_for_both_splits(bench, monkeypatch):
    pytest.importorskip("implicit")
    calls = []
    fit_score = item_als.fit_score
    monkeypatch.setattr(item_als, "fit_score", lambda *args, **kw: calls.append(kw) or fit_score(*args, **kw))
    expected = fit_score(bench, "goodreads_x", alpha=40.0, threads=2)
    for split in ("test", "train"):
        scored = baselines.score(bench, "item_als_alpha40", "goodreads_x", split, options=baselines.Options(threads=2))
        np.testing.assert_array_equal(scored.scores, expected[split])
        assert scored.settings == {"alpha": 40.0, **baselines.ITEM_ALS, "seed": 0}
    assert calls == [{"alpha": 40.0, **baselines.ITEM_ALS, "seed": 0, "threads": 2}]
    defaults = inspect.signature(fit_score).parameters  # the settings of the module are those of the fit
    assert {name: defaults[name].default for name in baselines.ITEM_ALS} == baselines.ITEM_ALS


def test_categorical_mlp_refit(bench, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2)})
    options = baselines.Options(refit=True)
    for split in ("train", "test"):
        candidates, scores, settings = mlp.benchmark_mlp(bench, "amazon_x", split)
        scored = baselines.score(bench, "categorical_mlp", "amazon_x", split, options=options)
        np.testing.assert_array_equal(scored.scores, scores)
        assert scored.settings == settings and scored.result == metrics.summarise(candidates, scores)
    assert [c.status for c in baselines.check(bench, ["categorical_mlp"], ["amazon_x"], options=options)] == [
        "reported"] * 2


def write_run(bench, out, dataset, scores, *, attempts=2, max_users=None):
    """A complete one-shard run folder (`llm.store`): one answer per pair (None: unscored after every attempt)."""
    candidates = bench.candidates(dataset, "test", max_users=max_users)
    folder = out / dataset / "test" / store.part_name("0/1")
    folder.mkdir(parents=True)
    run = {"model": "m", "dataset": dataset, "split": "test", "max_users": max_users, "shard": "0/1",
           "attempts": attempts, "items": "public descriptions", "scoring": 2,
           "benchmark_manifest_sha256": bench.manifest_sha256(),
           "sessions": [{"model_path": "m", "seed": 0, "engine": {}, "sampling": "T=1"}]}
    (folder / "run.json").write_text(json.dumps(run))
    lines = []
    for user, item, value in zip(candidates.user_id, candidates.item_id, scores):
        for attempt in range(1, (attempts if value is None else 1) + 1):
            lines.append(json.dumps({"user_id": user, "item_id": item, "attempt": attempt, "score": value,
                                     "finish_reason": "stop", "prompt_tokens": 3, "output_tokens": 1,
                                     "reasoning_tokens": 0}) + "\n")
    (folder / store.ANSWERS).write_text("".join(lines))
    return candidates


def test_a_run_folder_is_scored_by_its_evaluation(bench, tmp_path):
    n = len(bench.candidates("amazon_x", "test"))
    values = [None if k % 7 == 0 else round((k % 11) / 10, 1) for k in range(n)]
    candidates = write_run(bench, tmp_path / "run", "amazon_x", values)
    options = baselines.Options(runs={"text_mine": tmp_path / "run"})
    scored = baselines.score(bench, "text_mine", "amazon_x", "test", options=options)
    expected = np.array([0.5 if value is None else value for value in values])
    np.testing.assert_array_equal(scored.scores, expected)
    assert scored.candidates.equals(candidates) and scored.result == metrics.summarise(candidates, expected)
    assert scored.settings["run"] == str(tmp_path / "run") and scored.settings["unscored_pairs"] == values.count(None)
    assert baselines.method("text_mine", options).label == "mine"


def test_a_sampled_run_is_evaluated_on_its_users(bench, tmp_path):
    candidates = write_run(bench, tmp_path / "run", "goodreads_x", [0.3] * 1000, max_users=5)
    options = baselines.Options(runs={"text_mine": tmp_path / "run"})
    assert baselines.candidates(bench, "text_mine", "goodreads_x", "test", options=options).equals(candidates)
    assert baselines.score(bench, "text_mine", "goodreads_x", "test", options=options).result["n_users"] == 5
    checks = baselines.check(bench, ["text_mine"], ["goodreads_x"], matched=True, options=options)
    assert [c.status for c in checks] == ["skipped"] and "scored 5 users of goodreads_x, fewer" in checks[0].detail
    assert [c.status for c in baselines.check(bench, ["text_mine"], ["goodreads_x"], options=options)] == [
        "reported"]


def test_a_run_that_contradicts_the_benchmark_differs(bench, fake_benchmark_copy, tmp_path):
    """Answers one run cannot have written, or a run of another benchmark version: "differs", not "skipped"."""
    n = len(bench.candidates("amazon_x", "test"))
    write_run(bench, tmp_path / "run", "amazon_x", [0.5] * n)
    answers = tmp_path / "run/amazon_x/test" / store.part_name("0/1") / store.ANSWERS
    extra = {**json.loads(answers.read_text().splitlines()[0]), "item_id": "not-a-candidate"}
    answers.write_text(answers.read_text() + json.dumps(extra) + "\n")
    options = baselines.Options(runs={"text_mine": tmp_path / "run"})
    [found] = baselines.check(bench, ["text_mine"], ["amazon_x"], options=options)
    assert found.status == "differs" and "1 answers are for pairs outside their shard" in found.detail
    write_run(bench, tmp_path / "other", "amazon_x", [0.5] * n)
    path = fake_benchmark_copy / datasets.table_path("amazon_x", "candidates", "test")
    frame = pd.read_parquet(path)
    frame.label = 1 - frame.label
    frame.to_parquet(path, index=False)
    fakes.register_files(fake_benchmark_copy, [path.relative_to(fake_benchmark_copy).as_posix()])
    options = baselines.Options(runs={"text_mine": tmp_path / "other"})
    [found] = baselines.check(Benchmark(fake_benchmark_copy), ["text_mine"], ["amazon_x"], options=options)
    assert found.status == "differs" and "names benchmark manifest" in found.detail


def without_the_extra(monkeypatch):
    """A core-only install: the libraries of the [baselines] extra do not import."""
    for module in ("implicit.als", "sklearn.neural_network"):
        monkeypatch.setitem(sys.modules, module, None)


def _unlinked(fx):
    fx("clicks_settings")
    return Benchmark(fx("fake_benchmark")), baselines.Options()


def _linked_without(*patterns):
    """The download `root` with a copy of its link output without the files or folders `patterns`."""
    def setup(fx):
        fx("clicks_settings")
        linked = shutil.copytree(fakes.linked_dir(fx("root")), fx("tmp_path") / "linked")
        for path in [found for pattern in patterns for found in linked.glob(pattern)]:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        return Benchmark(fx("root"), linked=linked), baselines.Options()
    return setup


def _test_files_with_train_rows(fx):
    bench = Benchmark(fx("fake_benchmark_copy"))
    rows = {key: row({"amazon_x": dict.fromkeys(datasets.SPLITS, baselines.score(bench, key, "amazon_x", "test")
                                                .result)}) for key in ("categorical_mlp", "text_gpt-6-luna")}
    return with_reference(bench.root, rows), baselines.Options()


def _incomplete_run(fx):
    bench, run = Benchmark(fx("fake_benchmark")), fx("tmp_path") / "run"
    write_run(bench, run, "amazon_x", [0.5] * len(bench.candidates("amazon_x", "test")))
    answers = run / "amazon_x/test" / store.part_name("0/1") / store.ANSWERS
    answers.write_text("".join(answers.read_text().splitlines(keepends=True)[1:]))
    return bench, baselines.Options(runs={"text_mine": run})


def _without_parts(fx):
    root = fakes.make_dataset_dir(fx("tmp_path") / "bench", datasets=("amazon_x",), baselines=False, linking=False)
    return with_reference(root, {}), baselines.Options()


def _unlisted_cooccurrences(fx):
    root = fx("fake_benchmark_copy")
    manifest = json.loads((root / "MANIFEST.json").read_text())
    del manifest["files"][datasets.table_path("goodreads_x", "cooccurrences", "pool")]
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    return Benchmark(root), baselines.Options()


def _runs_parent(fx):
    """A folder that holds no <dataset>/<split> (e.g. the parent of the run folders)."""
    (fx("tmp_path") / "runs" / "model_a").mkdir(parents=True)
    return Benchmark(fx("fake_benchmark")), baselines.Options(runs={"text_mine": fx("tmp_path") / "runs"})


def _refit(paper_settings, extra=True):
    def setup(fx):
        if paper_settings:
            fx("monkeypatch").setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2)})
        if not extra:
            without_the_extra(fx("monkeypatch"))
        return Benchmark(fx("fake_benchmark")), baselines.Options(refit=True)
    return setup


def both(name, status, detail=""):
    return [(f"{name} {split}", status, detail) for split in datasets.SPLITS]


IMPLICIT = installed("implicit")
EXTRA = "pip install './textprefbench[baselines]'"
POOL = datasets.table_path("amazon_x", "interactions", "pool")
SKIPS = [  # (setup, keys, datasets, [("method dataset split", status, a part of the detail)])
    pytest.param(_unlinked, ["clicks_1m"], ["amazon_x"], both("clicks_1m amazon_x", "skipped", "pass --linked DIR"),
                 id="clicks_1m without a link output"),
    pytest.param(_linked_without(datasets.table_path("amazon_x", "users", "test")), ["clicks_1m"], ["amazon_x"],
                 both("clicks_1m amazon_x", *(("reported", "") if IMPLICIT else ("skipped", EXTRA))),
                 id="clicks_1m needs only the pool of the link output"),
    pytest.param(_linked_without(POOL), ["clicks_1m"], ["amazon_x"],
                 both("clicks_1m amazon_x", "skipped", f"has no {POOL}: run"), id="a link output without the pool"),
    pytest.param(_linked_without("data/*/goodreads_x"), ["clicks_1m"], None,
                 both("clicks_1m amazon_x", "reported") + both(
                     "clicks_1m goodreads_x", "skipped", "has no data/core/goodreads_x/interactions/pool.parquet: run "
                     "`textprefbench link rebuild goodreads_x --raw RAW --out {tmp_path}/linked`"),
                 marks=pytest.mark.skipif(not IMPLICIT, reason="needs implicit"), id="a dataset the link output lacks"),
    pytest.param(_test_files_with_train_rows, ["categorical_mlp", "text_gpt-6-luna"], ["amazon_x"],
                 [("categorical_mlp amazon_x test", "exact", ""),
                  ("categorical_mlp amazon_x train", "skipped", "test split only: pass refit=True"),
                  ("text_gpt-6-luna amazon_x test", "exact", ""),
                  ("text_gpt-6-luna amazon_x train", "skipped", "test split only")], id="train rows of test files"),
    pytest.param(_incomplete_run, ["text_mine"], None, [("text_mine amazon_x test", "skipped", "still need an answer")],
                 id="an incomplete run"),
    pytest.param(_runs_parent, ["text_mine"], None,
                 [(f"text_mine {dataset} test", "skipped", f"has no {dataset}/test: pass the --out folder")
                  for dataset in ("amazon_x", "goodreads_x")], id="a folder without runs"),
    pytest.param(_without_parts, ["random", "als", "categorical_mlp", "text_gpt-6-luna"], None,
                 both("random amazon_x", "reported", "no reference row")
                 + both("als amazon_x", "skipped", "the download has no")
                 + [("categorical_mlp amazon_x test", "skipped", "the download has no"),
                    ("text_gpt-6-luna amazon_x test", "skipped", "the download has no")], id="missing parts"),
    pytest.param(lambda fx: (Benchmark(fx("fake_benchmark"), linked=fx("fake_linked")), baselines.Options()),
                 ["clicks_1m"], ["amazon_x"], both("clicks_1m amazon_x", "skipped", "clicks_1m has settings for"),
                 id="clicks_1m without settings for the dataset"),
    pytest.param(_unlisted_cooccurrences, ["item_als"], ["goodreads_x"],
                 both("item_als goodreads_x", "skipped", "item ALS reads cooccurrences (pool): the download has no"),
                 id="item_als without cooccurrences"),
    pytest.param(_refit(False), ["categorical_mlp"], ["amazon_x"],
                 both("categorical_mlp amazon_x", "skipped", "paper settings for amazon_movies_tv"),
                 id="a refit without paper settings"),
    pytest.param(_refit(True, extra=False), ["categorical_mlp"], ["amazon_x"],
                 both("categorical_mlp amazon_x", "skipped", f"is not installed: {EXTRA}"),
                 id="a refit without the extra"),
]


@pytest.mark.parametrize("setup, keys, names, expected", SKIPS)
def test_check_skips_what_it_cannot_score(request, tmp_path, setup, keys, names, expected):
    """A missing optional input, setting or extra is "skipped" with the reason, not "differs"."""
    bench, options = setup(request.getfixturevalue)
    checks = baselines.check(bench, keys, names, options=options)
    assert [(f"{c.method} {c.dataset} {c.split}", c.status) for c in checks] == [row[:2] for row in expected]
    for check, (_, _, detail) in zip(checks, expected):
        assert detail.format(tmp_path=tmp_path) in check.detail, check.detail


def test_score_refuses_what_check_skips(request):
    with pytest.raises(InputError, match="link rebuild"):
        baselines.score(_unlinked(request.getfixturevalue)[0], "clicks_1m", "amazon_x", "test").result
    bench, options = _incomplete_run(request.getfixturevalue)
    with pytest.raises(Incomplete, match="1 of .* pairs still need an answer"):
        baselines.score(bench, "text_mine", "amazon_x", "test", options=options).result


@pytest.fixture
def referenced(root, clicks_settings, tmp_path):
    """A copy of the download whose reference rows are its own results (perturbed per test) and a run of amazon_x
    for `text_mine` (written after the reference: a run records the manifest)."""
    pytest.importorskip("implicit")  # the clicks_1m rows are fits
    root = copy_download(root, tmp_path / "bench")
    fake_linked = fakes.linked_dir(root)
    bench = Benchmark(root, linked=fake_linked)
    reference, matched = {}, {}
    for key in (*FILE_KEYS, "clicks_1m"):
        results = {}
        for dataset in bench.datasets:
            splits = ["test"] if key == "categorical_mlp" or key in baselines._TEXT_FILES else ["test", "train"]
            results[dataset] = {split: baselines.score(bench, key, dataset, split).result
                                for split in splits}
        reference[key] = row(results)
        if key != "clicks_1m":
            matched[key] = {"results": {
                dataset: {"test": baselines.score(bench, key, dataset, "test", matched=True).result}
                for dataset in bench.datasets}}
    n = len(bench.candidates("amazon_x", "test"))
    values = [round((k % 9) / 10, 1) for k in range(n)]
    reference["text_mine"] = row({"amazon_x": {"test": metrics.summarise(bench.candidates("amazon_x", "test"),
                                                                         np.array(values))}})
    reference["text_other"] = row({dataset: {"test": {}} for dataset in bench.datasets})

    def make(change=None):
        rows = json.loads(json.dumps(reference))
        if change:
            change(rows)
        bench = with_reference(root, rows, matched, fake_linked)
        run = tmp_path / "run"
        shutil.rmtree(run, ignore_errors=True)
        write_run(bench, run, "amazon_x", values)
        return bench, baselines.Options(runs={"text_mine": run})

    return make


def statuses(checks):
    return {(c.method, c.dataset, c.split): c.status for c in checks}


def test_check_exact_against_its_own_rows(referenced):
    bench, options = referenced()
    checks = baselines.check(bench, options=options)
    found = statuses(checks)
    assert all(found[(key, ds, "test")] == "exact" for key in (*FILE_KEYS, "clicks_1m") for ds in bench.datasets)
    assert found[("text_mine", "amazon_x", "test")] == "exact"
    assert ("text_mine", "goodreads_x", "test") not in found  # the run has no goodreads_x
    assert {found[("item_als", ds, split)] for ds in bench.datasets for split in ("test", "train")} == {"reported"}
    assert {status for (key, *_), status in found.items() if key == "text_other"} == {"skipped"}
    # Order: dataset, then method (METHODS, runs, other reference rows), then split.
    assert [c.dataset for c in checks] == sorted([c.dataset for c in checks], key=list(bench.datasets).index)
    first = [(c.method, c.split) for c in checks if c.dataset == "amazon_x"]
    assert first[:3] == [("random", "test"), ("random", "train"), ("popularity", "test")]
    assert first[-2:] == [("text_mine", "test"), ("text_other", "test")]


def shift(key, dataset, split, metric, delta):
    def change(rows):
        rows[key]["results"][dataset][split][metric]["mean"] += delta
    return change


@pytest.mark.parametrize("change, key, status, detail", [
    (shift("popularity", "amazon_x", "test", "auc", 1e-6), "popularity", "differs", "auc"),
    (shift("clicks_1m", "amazon_x", "test", "ndcg@10", 0.001), "clicks_1m", "within",
     "largest difference 0.001000 <= 0.003"),
    (shift("clicks_1m", "amazon_x", "test", "ndcg@10", 0.004), "clicks_1m", "differs", "ndcg@10"),
    (shift("clicks_1m", "amazon_x", "test", "mrr", 0.1), "clicks_1m", "differs", "mrr"),
    (lambda rows: rows["als"]["results"]["amazon_x"]["test"].update(n_users=1), "als", "differs", "n_users"),
    (lambda rows: rows["tag_overlap"]["results"]["amazon_x"]["test"]["auc"].update(ci95=[0, 1]), "tag_overlap",
     "differs", "the 95% intervals differ"),
    (lambda rows: rows["random"]["results"]["amazon_x"].pop("test"), "random", None, None),
])
def test_check_statuses(referenced, change, key, status, detail):
    bench, options = referenced(change)
    checks = {(c.method, c.split): c for c in baselines.check(bench, [key], ["amazon_x"], options=options)}
    if status is None:  # a split without a reference row is not checked
        assert list(checks) == [(key, "train")]
        return
    assert checks[(key, "test")].status == status and detail in checks[(key, "test")].detail
    assert checks[(key, "train")].status == "exact"


def test_check_refuses_unknown_keys_before_any_work(referenced):
    bench, options = referenced()
    with pytest.raises(InputError, match="did you mean popularity"):
        baselines.check(bench, ["random", "popularty"], options=options)
    with pytest.raises(InputError, match="pass --runs text_unknown=DIR"):
        baselines.check(bench, ["text_unknown"], options=options)
    assert {c.status for c in baselines.check(bench, ["text_other"], options=options)} == {"skipped"}
    with pytest.raises(InputError, match="no dataset 'amazon_y': did you mean amazon_x"):
        baselines.check(bench, ["random"], ["goodreads_x", "amazon_y"], options=options)


def test_save_shape_and_refusals(root, tmp_path, clicks_settings):
    pytest.importorskip("implicit")
    bench = Benchmark(root, linked=fakes.linked_dir(root))
    rows = [baselines.score(bench, key, "amazon_x", split)
            for key in ("random", "clicks_1m") for split in ("test", "train")]
    path = tmp_path / "out" / "results.json"
    baselines.save(path, rows[:3], bench=bench)
    baselines.save(path, rows[3:], bench=bench)
    saved = json.loads(path.read_text())
    assert list(saved) == ["clicks_1m", "random"]
    random = {"test": rows[0].result, "train": rows[1].result}
    assert saved["random"] == {"settings": {}, "results": {"amazon_x": random}}
    assert saved["clicks_1m"]["settings"] == {"amazon_x": rows[3].settings}
    assert saved["clicks_1m"]["results"]["amazon_x"]["train"] == rows[3].result
    with pytest.raises(InputError, match="inside the benchmark download"):
        baselines.save(root / "results.json", rows, bench=bench)
    for bad in ("[1]", '{"random": [1]}', '{"random": {"settings": [], "results": {}}}',
                '{"random": {"results": {"amazon_x": 1}}}'):
        (tmp_path / "bad.json").write_text(bad)
        with pytest.raises(InputError, match="not a results file"):
            baselines.save(tmp_path / "bad.json", rows)
    with pytest.raises(InputError, match="is a folder"):
        baselines.save(tmp_path, rows)
    linked = Benchmark(root, linked=fakes.linked_dir(root))
    with pytest.raises(InputError, match="inside the link output"):
        baselines.save(fakes.linked_dir(root) / "results.json", rows, bench=linked)


def test_save_replaces_the_settings_of_a_method_saved_again(bench, tmp_path, monkeypatch):
    """A file row saved after a refit row of its method and dataset drops the refit's settings (as common.save)."""
    pytest.importorskip("sklearn")
    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2), "goodreads_x": (1e-3, 2)})
    refit = baselines.score(bench, "categorical_mlp", "amazon_x", "test", options=baselines.Options(refit=True))
    file = baselines.score(bench, "categorical_mlp", "amazon_x", "test")
    other = baselines.score(bench, "categorical_mlp", "goodreads_x", "test", options=baselines.Options(refit=True))
    path = tmp_path / "results.json"
    baselines.save(path, [refit, other])
    assert set(json.loads(path.read_text())["categorical_mlp"]["settings"]) == {"amazon_x", "goodreads_x"}
    baselines.save(path, [file])
    saved = json.loads(path.read_text())["categorical_mlp"]
    assert list(saved["settings"]) == ["goodreads_x"] and saved["results"]["amazon_x"]["test"] == file.result
    baselines.save(path, [refit])
    assert json.loads(path.read_text())["categorical_mlp"]["settings"]["amazon_x"] == json.loads(
        json.dumps(refit.settings))


def test_save_refuses_a_split_of_other_settings(bench, tmp_path, monkeypatch):
    """Settings are kept per dataset: a split fitted with other settings than the saved split would be mislabelled."""
    pytest.importorskip("sklearn")
    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2), "goodreads_x": (1e-3, 2)})
    train, test = (baselines.score(bench, "categorical_mlp", "amazon_x", split, options=baselines.Options(refit=True))
                   for split in ("train", "test"))
    path = tmp_path / "results.json"
    baselines.save(path, [train])
    with pytest.raises(InputError, match=r"holds categorical_mlp on amazon_x \(train\) with other settings \(.*n_pairs"
                                         r".*split.* differ\) than these test rows"):
        baselines.save(path, [test])
    assert json.loads(path.read_text())["categorical_mlp"]["settings"]["amazon_x"]["split"] == "train"
    baselines.save(path, [train])  # the same split again replaces it


def test_save_keeps_study_rows_apart(bench, tmp_path):
    """A study row may have a published method's key: it never replaces, is replaced by or is saved with its rows."""
    import dataclasses

    full = baselines.score(bench, "tag_overlap", "amazon_x", "test")
    study = dataclasses.replace(full, settings={"grid": "tag_overlap"}, rows="study")
    path = tmp_path / "results.json"
    baselines.save(path, [full])
    with pytest.raises(InputError, match="holds rows of every user of the split for tag_overlap, and these are rows "
                                         "of a tune study: save them to another file"):
        baselines.save(path, [study])
    other = tmp_path / "study.json"
    baselines.save(other, [study])
    baselines.save(other, [study])
    assert json.loads(other.read_text())["tag_overlap"]["rows"] == "study"
    with pytest.raises(InputError, match="holds rows of a tune study for tag_overlap"):
        baselines.save(other, [full])
    mixed = tmp_path / "mixed.json"
    with pytest.raises(InputError, match="for tag_overlap mix rows of every user of the split and rows of a tune "
                                         "study: save them to separate files"):
        baselines.save(mixed, [full, study])
    assert not mixed.exists()
    (tmp_path / "bad.json").write_text('{"x": {"settings": {}, "results": {}, "rows": "other"}}')
    with pytest.raises(InputError, match="not a results file"):
        baselines.save(tmp_path / "bad.json", [full])


def test_save_refuses_a_symlinked_file_of_a_cache_download(tmp_path):
    """A cache download's files link to blobs outside the snapshot: saving onto one would replace a download file."""
    root = fakes.make_dataset_dir(tmp_path / "hub" / "snapshots" / "rev", datasets=("amazon_x",), linking=False)
    blob = tmp_path / "hub" / "blobs" / "abc"
    blob.parent.mkdir()
    blob.write_text(json.dumps({"als": {"settings": {}, "results": {}}}))
    os.symlink(blob, root / "reference_results.json")
    os.symlink(root, tmp_path / "alias")
    bench = Benchmark(root)
    rows = [baselines.score(bench, "random", "amazon_x", "test")]
    for path in (root / "reference_results.json", tmp_path / "alias" / "reference_results.json",
                 tmp_path / "alias" / "new.json", root / "sub" / ".." / "new.json"):
        with pytest.raises(InputError, match="inside the (benchmark download|Hugging Face cache folder)"):
            baselines.save(path, rows, bench=bench)
    with pytest.raises(InputError, match="inside the Hugging Face cache folder"):
        baselines.save(blob.with_name("other.json"), rows, bench=bench)
    assert (root / "reference_results.json").is_symlink() and json.loads(blob.read_text()) == {
        "als": {"settings": {}, "results": {}}}
    baselines.save(tmp_path / "results.json", rows, bench=bench)
    assert list(json.loads((tmp_path / "results.json").read_text())) == ["random"]


@pytest.mark.parametrize("options, match", [
    *[({"runs": {key: "."}}, "must be text_<name>")  # a key is a folder name of --export
      for key in ("mine", "text_", "text_x/../../elsewhere", "text_a b")],
    ({"runs": {"text_gpt-6-luna": "."}}, "is a published method"),
    ({"runs": {"text_mine": "missing"}}, "is not a folder"),
    ({"threads": -1}, "threads"), ({"seed": 2 ** 32}, "seed"), ({"refit": "yes"}, "refit")])
def test_option_refusals(tmp_path, monkeypatch, options, match):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(InputError, match=match):
        baselines.Options(**options)


def test_options_and_method_lookup(tmp_path):
    options = baselines.Options(runs={"text_mine": str(tmp_path)})
    assert options.runs["text_mine"] == tmp_path
    with pytest.raises(TypeError):
        options.runs["text_other"] = tmp_path  # read only
    assert baselines.method("als") is baselines.METHODS["als"]
    with pytest.raises(InputError, match="unknown method 'nothing': use one of random"):
        baselines.method("nothing")
    with pytest.raises(InputError, match="unknown split"):
        baselines.METHODS["random"].scores(None, "amazon_x", "valid", pd.DataFrame(columns=["user_id", "item_id"]),
                                           baselines.Options())


def test_check_skips_fits_without_the_extra(fake_benchmark, fake_linked, monkeypatch, clicks_settings):
    """A core-only install: the file methods are checked, the fits are skipped and name the extra."""
    without_the_extra(monkeypatch)
    checks = baselines.check(Benchmark(fake_benchmark, linked=fake_linked), datasets=["amazon_x"])
    skipped = {c.method: c.detail for c in checks if c.status == "skipped"}
    assert set(skipped) == {"clicks_1m", "item_als", "item_als_alpha40"}
    assert all("pip install './textprefbench[baselines]'" in detail for detail in skipped.values())
    assert {c.status for c in checks if c.method in FILE_KEYS} == {"reported"}


def test_check_keys_and_datasets(referenced):
    bench, options = referenced()
    with pytest.raises(InputError, match="keys must be a list of names, not the string 'random'"):
        baselines.check(bench, "random", options=options)
    with pytest.raises(InputError, match="datasets must be a list"):
        baselines.check(bench, ["random"], "amazon_x", options=options)
    checks = baselines.check(bench, ["random", "popularity", "random"], ["amazon_x", "amazon_x"], options=options)
    assert [(c.method, c.split) for c in checks] == [("random", "test"), ("random", "train"),
                                                     ("popularity", "test"), ("popularity", "train")]
    matched = baselines.check(bench, matched=True, options=options)  # no refit of methods without matched rows
    assert list(dict.fromkeys(c.method for c in matched)) == [*FILE_KEYS, "text_mine"]
    assert {c.status for c in matched if c.method != "text_mine"} == {"exact"}
    assert {c.split for c in matched} == {"test"} and len(matched) == (len(FILE_KEYS) + 1) * len(bench.datasets)
    run = [(c.dataset, c.status) for c in matched if c.method == "text_mine"]
    assert run == [("amazon_x", "reported"), ("goodreads_x", "skipped")]


def test_check_compares_the_settings_of_a_refit(referenced):
    pytest.importorskip("implicit")
    bench, options = referenced()
    settings = baselines.score(bench, "clicks_1m", "amazon_x", "test", options=options).settings

    def with_settings(**changed):
        def change(rows):
            rows["clicks_1m"]["settings"] = {"amazon_x": {**json.loads(json.dumps(settings)), **changed}}
        return change

    bench, options = referenced(with_settings())
    assert {c.status for c in baselines.check(bench, ["clicks_1m"], ["amazon_x"], options=options)} == {"exact"}
    bench, options = referenced(with_settings(n_interactions=settings["n_interactions"] + 1))
    checks = baselines.check(bench, ["clicks_1m"], ["amazon_x"], options=options)
    assert {c.status for c in checks} == {"differs"}
    assert checks[0].detail == f"n_interactions {settings['n_interactions']} (reference " \
                               f"{settings['n_interactions'] + 1})"


@pytest.mark.parametrize("change, status, detail", [
    (None, "exact", None),
    (lambda row, settings: settings.update(epochs=settings["epochs"] + 1), "exact", "epochs"),
    (lambda row, settings: row["auc"].update(mean=row["auc"]["mean"] + 0.001), "within",
     "largest difference 0.001000 <= 0.002"),
    (lambda row, settings: row["auc"].update(mean=row["auc"]["mean"] + 0.005), "differs", "auc"),
    (lambda row, settings: settings.update(n_pairs=settings["n_pairs"] + 1), "differs", "n_pairs"),
    (lambda row, settings: settings.update(n_positive=0), "differs", "n_positive"),
])
def test_check_of_the_categorical_mlp_refit(fake_benchmark_copy, monkeypatch, change, status, detail):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2)})
    options = baselines.Options(refit=True)
    scored = baselines.score(Benchmark(fake_benchmark_copy), "categorical_mlp", "amazon_x", "test", options=options)
    result, settings = json.loads(json.dumps(scored.result)), json.loads(json.dumps(scored.settings))
    if change:
        change(result, settings)
    bench = with_reference(fake_benchmark_copy, {"categorical_mlp": {"settings": {"amazon_x": settings},
                                                                     "results": {"amazon_x": {"test": result}}}})
    [found] = baselines.check(bench, ["categorical_mlp"], ["amazon_x"], options=options)
    assert found.status == status
    assert detail is None or detail in found.detail

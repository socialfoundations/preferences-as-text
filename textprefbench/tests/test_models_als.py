"""ALS: the unary matrix, fit order, fold-in (= implicit's partial_fit_users), scores, pool caps and the shipped
weights; equal to the benchmark's als.py, the paper's CF classifier and the clicks_1m example."""
import json
import os
import subprocess
import sys

import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import data
from textprefbench.errors import InputError, IntegrityError
from textprefbench.models import als
from textprefbench.models.matrix import index, unary_matrix

pytest.importorskip("implicit")


def synthetic_pairs(n_users=30, n_items=25, per_user=6, seed=0, prefix="p"):
    rng = np.random.RandomState(seed)
    rows = [(f"{prefix}{u:03d}", f"i{i:03d}") for u in rng.permutation(n_users)
            for i in rng.choice(n_items, per_user, replace=False)]
    return pd.DataFrame(rows, columns=["user_id", "item_id"])


@pytest.fixture(scope="module")
def pool():
    return synthetic_pairs()


@pytest.fixture(scope="module")
def model(pool):
    return als.fit(pool, factors=6, iterations=4, alpha=2.0)


def test_index_sorted_unique():
    assert list(index(["b", "a", "b", "c"])) == ["a", "b", "c"]
    with pytest.raises(InputError, match="missing"):
        index(["a", None])


def test_unary_matrix_collapses_repeats_and_checks_ids():
    pairs = pd.DataFrame({"user_id": ["v", "u", "v", "v"], "item_id": ["b", "a", "b", "a"]})
    users, items = pd.Index(["u", "v"]), pd.Index(["b", "a", "c"])
    matrix = unary_matrix(pairs, users, items)
    np.testing.assert_array_equal(matrix.toarray(), [[0, 1, 0], [1, 1, 0]])
    assert matrix.dtype == np.float32 and matrix.has_sorted_indices
    with pytest.raises(InputError, match="unknown item 'z'"):
        unary_matrix(pd.concat([pairs, pd.DataFrame({"user_id": ["u"], "item_id": ["z"]})]), users, items)
    extra = pd.concat([pairs, pd.DataFrame({"user_id": ["w", "u"], "item_id": ["a", "z"]})])
    np.testing.assert_array_equal(unary_matrix(extra, users, items, drop_unknown=True).toarray(),
                                  matrix.toarray())


def test_fit_orders_and_determinism(pool):
    first = als.fit(pool, factors=4, iterations=3)
    assert list(first.users) == list(pd.unique(pool.user_id)) and list(first.items) == list(pd.unique(pool.item_id))
    again = als.fit(pool, factors=4, iterations=3)
    np.testing.assert_array_equal(first.user_factors, again.user_factors)
    np.testing.assert_array_equal(first.item_factors, again.item_factors)
    ordered = als.fit(pool, users=index(pool.user_id), items=index(pool.item_id), factors=4,
                      iterations=3)
    assert list(ordered.users) == sorted(set(pool.user_id))
    assert not np.array_equal(ordered.item_factors[ordered.items.get_indexer(first.items)], first.item_factors)
    assert first.settings == {"factors": 4, "regularization": 0.01, "alpha": 1.0, "iterations": 3, "seed": 0}
    assert first.user_factors.dtype == first.item_factors.dtype == np.float32
    with pytest.raises(InputError, match="unknown user"):
        als.fit(pool, users=pd.Index(["p000"]))
    with pytest.raises(InputError, match="alpha"):
        als.fit(pool, alpha=0)
    with pytest.raises(InputError, match="empty"):
        als.fit(pool.iloc[:0])


def test_fit_and_fold_in_do_not_depend_on_thread_counts():
    """implicit's threads change the speed only, and the caller's BLAS pool does not reach the fit (see als.fit for
    why BLAS runs on one thread). 250 factors make the check fail without that cap on AVX2 and AVX-512 kernels
    alike; 100 factors only on AVX2."""
    threadpoolctl = pytest.importorskip("threadpoolctl")
    kernels = sorted({str(i.get("architecture")) for i in threadpoolctl.threadpool_info() if i["user_api"] == "blas"})
    pool = synthetic_pairs(n_users=600, n_items=800, per_user=20, seed=2)
    history = synthetic_pairs(n_users=20, n_items=800, per_user=10, seed=3, prefix="e")
    runs = []
    for threads, blas_threads in ((1, 1), (4, 1), (1, 8), (0, 8)):
        with threadpoolctl.threadpool_limits(blas_threads, "blas"):
            runs.append(als.fold_in(als.fit(pool, factors=250, iterations=5, alpha=4.0, threads=threads), history))
    for other in runs[1:]:
        np.testing.assert_array_equal(other.user_factors, runs[0].user_factors, err_msg=f"BLAS kernels {kernels}")
        np.testing.assert_array_equal(other.item_factors, runs[0].item_factors, err_msg=f"BLAS kernels {kernels}")


def test_fold_in_runs_on_the_threads_asked_for(model, monkeypatch):
    from implicit.cpu.als import AlternatingLeastSquares

    seen, solve = [], AlternatingLeastSquares.recalculate_user

    def spy(self, *args):
        seen.append(self.num_threads)
        return solve(self, *args)

    monkeypatch.setattr(AlternatingLeastSquares, "recalculate_user", spy)
    history = synthetic_pairs(n_users=3, per_user=4, seed=1, prefix="e")
    als.fold_in(model, history)
    als.fold_in(model, history, threads=1)
    als.fold_in_scores(model, history, history, threads=2)
    assert seen == [0, 1, 2]


def test_fold_in_equals_partial_fit_users_per_user(model):
    """One batched solve = implicit's partial_fit_users called for one user after the other, bit for bit."""
    from implicit.cpu.als import AlternatingLeastSquares
    from scipy.sparse import csr_matrix

    history = synthetic_pairs(n_users=7, per_user=4, seed=1, prefix="e")
    folded = als.fold_in(model, history)
    reference = AlternatingLeastSquares(factors=6, regularization=0.01, alpha=2.0)
    reference.user_factors, reference.item_factors = model.user_factors.copy(), model.item_factors.copy()
    for user in pd.unique(history.user_id):
        row = np.zeros(len(model.items), dtype=np.float32)
        row[model.items.get_indexer(history.item_id[history.user_id == user])] = 1.0
        index = reference.user_factors.shape[0]
        reference.partial_fit_users(np.array([index]), csr_matrix(row.reshape(1, -1)))
        np.testing.assert_array_equal(folded.user_factors[folded.users.get_loc(user)], reference.user_factors[index])
    np.testing.assert_array_equal(folded.user_factors[:len(model.users)], model.user_factors)


def test_fold_in_closed_form_for_unary_feedback(pool):
    """alpha 1, all confidences 1: u = solve(YtY + reg I, sum of the user's item factors) (the paper's test)."""
    fitted = als.fit(pool, factors=6, iterations=4)
    history = pd.DataFrame({"user_id": ["new"] * 3, "item_id": ["i001", "i004", "i010"]})
    factors = als.fold_in(fitted, history).user_factors[-1]
    y = fitted.item_factors
    expected = np.linalg.solve(y.T @ y + 0.01 * np.eye(6), y[fitted.items.get_indexer(history.item_id)].sum(0))
    np.testing.assert_allclose(factors, expected, atol=1e-5)


def test_fold_in_unknown_items_replaced_users_and_no_mutation(model):
    before = model.user_factors.copy()
    history = pd.DataFrame({"user_id": ["n1", "n1", "n2", model.users[0]],
                            "item_id": ["i001", "unknown", "unknown", "i002"]})
    folded = als.fold_in(model, history)
    np.testing.assert_array_equal(model.user_factors, before)
    assert list(folded.users) == list(model.users) + ["n1", "n2"]
    np.testing.assert_array_equal(folded.user_factors[-1], np.zeros(6, dtype=np.float32))  # no known item
    only_known = als.fold_in(model, history.iloc[[0]])
    np.testing.assert_array_equal(folded.user_factors[-2], only_known.user_factors[-1])
    np.testing.assert_array_equal(folded.user_factors[0], als.fold_in(model, history.iloc[[3]]).user_factors[0])
    assert not np.array_equal(folded.user_factors[0], model.user_factors[0])
    np.testing.assert_array_equal(als.fold_in(folded, history).user_factors, folded.user_factors)  # idempotent
    with pytest.raises(InputError, match="settings"):
        als.fold_in(als.ALSModel(model.users, model.items, model.user_factors, model.item_factors, {}), history)


def test_score_is_the_dot_product(model):
    candidates = pd.DataFrame({"user_id": [model.users[1], model.users[0]], "item_id": [model.items[3], "new"]})
    scores = als.score(model, candidates, unseen_item=-1.0)
    assert scores.dtype == np.float64
    assert scores[0] == np.einsum("nd,nd->n", model.user_factors[[1]], model.item_factors[[3]])[0]
    assert scores[1] == -1.0
    assert als.score(model, candidates)[1] == 0.0
    with pytest.raises(InputError, match="unknown user 'nobody'"):
        als.score(model, candidates.assign(user_id="nobody"))


def test_cap_pool_takes_whole_users_in_permuted_order():
    pool = pd.DataFrame({"user_id": list("ccbbbaad"), "item_id": list("xyxyzxyz")})
    per_user = pool.groupby("user_id").size()  # a 2, b 3, c 2, d 1
    order = np.random.RandomState(4).permutation(4)
    expected, total = [], 0
    for k in order:
        expected.append(per_user.index[k])
        total += per_user.iloc[k]
        if total >= 4:
            break
    capped = als.cap_pool(pool, 4, seed=4)
    assert set(capped.user_id) == set(expected)
    assert capped.equals(pool[pool.user_id.isin(expected)].reset_index(drop=True))  # file order kept
    assert als.cap_pool(pool, 8).equals(pool)
    with pytest.raises(InputError, match="max_interactions"):
        als.cap_pool(pool, 0)


def test_pool_model_and_fold_in_scores(pool):
    settings = {"factors": 4, "regularization": 0.01, "alpha": 2.0, "iterations": 3, "seed": 0}
    model, n = als.pool_model(pool, max_interactions=None, **settings)
    whole = als.fit(pool[["user_id", "item_id"]], **settings)
    assert n == len(pool) and len(model.users) == 0 and list(model.items) == list(whole.items)
    np.testing.assert_array_equal(model.item_factors, whole.item_factors)
    capped, n_capped = als.pool_model(pool, max_interactions=5, **settings)
    assert n_capped == len(als.cap_pool(pool, 5)) < n
    items = list(model.items)
    history = pd.DataFrame({"user_id": ["n1", "n1", "n2", "other"],
                            "item_id": [items[0], items[1], "unknown", items[2]]})
    candidates = pd.DataFrame({"user_id": ["n1", "n1", "n2", "n3"],
                               "item_id": [items[2], "unknown", items[0], items[1]]})
    scores = als.fold_in_scores(model, history, candidates)
    folded = als.fold_in(model, history[history.user_id == "n1"])
    assert scores[0] == als.score(folded, candidates.iloc[:1])[0] != 0
    assert scores[1:].tolist() == [0.0, 0.0, 0.0]  # an unknown item, a user without known items, no history


def test_load_weights(fake_benchmark):
    bench = data.Benchmark(fake_benchmark)
    model = als.load_weights(bench, "amazon_x", 40)
    profiles = [bench.profiles("amazon_x", split).user_id.tolist() for split in ("test", "train")]
    assert list(model.users) == profiles[0] + profiles[1]
    assert list(model.items) == bench.items("amazon_x").item_id.tolist()
    assert model.settings["alpha"] == 40.0 and model.settings["factors"] == 100
    with pytest.raises(InputError, match="alpha"):
        als.load_weights(bench, "amazon_x", 2)
    for alpha in (1.0, np.int64(40), np.float32(40)):  # the same files as 1 and 40
        als.load_weights(bench, "amazon_x", alpha)
    for alpha in (1.5, True, "1"):
        with pytest.raises(InputError, match="alpha must be one of"):
            als.load_weights(bench, "amazon_x", alpha)


def test_weights_that_do_not_match_the_tables(fake_benchmark, tmp_path, monkeypatch):
    bench = data.Benchmark(fake_benchmark)
    bad = tmp_path / "bad.npz"
    np.savez(bad, users=np.zeros((2, 100), np.float32), items=np.zeros((3, 100), np.float32))
    real = bench.file
    monkeypatch.setattr(bench, "file", lambda rel: bad if rel.endswith(".npz") else real(rel))
    with pytest.raises(IntegrityError, match="download the benchmark again"):
        als.load_weights(bench, "amazon_x", 1)


@pytest.mark.benchmark
def test_scores_equal_als_script(benchmark_root, fake_benchmark, tmp_path):
    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    jobs = [{"kind": "als", "dataset": ds, "split": split, "alpha": alpha}
            for ds in bench.datasets for split in ("test", "train") for alpha in (1, 40)]
    for job, expected in zip(jobs, _hf_baselines.run(code, fake_benchmark, jobs, tmp_path)):
        model = als.load_weights(bench, job["dataset"], job["alpha"])
        ours = als.score(model, bench.candidates(job["dataset"], job["split"]))
        np.testing.assert_array_equal(ours, expected["scores"])


PAPER_CF = r'''
import importlib.util, json, sys
import numpy as np
spec = importlib.util.spec_from_file_location("old_cf_tests", sys.argv[1] + "/tests/test_collaborative_filtering.py")
tests = sys.modules["old_cf_tests"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
from llms_for_md.classifiers.collaborative_filtering import CollaborativeFilteringClassifier
train, evaluated, _ = tests.make_synthetic_dataset(n_train=40, n_eval=6, n_items=60, interactions_per_user=8)
cf = CollaborativeFilteringClassifier(factors=10, regularization=0.01, iterations=10, seed=42)
cf.fit(train)
before = cf._model.user_factors.copy()
folded = [cf.fold_in_new_user_interactions(user).tolist() for user in evaluated]
matrix = cf._interactions_matrix
pairs = lambda users: [(u.get_user_id(), i.get_item_id()) for u in users for i in u.get_interactions_sorted()]
json.dump({"train": pairs(train), "eval": pairs(evaluated), "users": [matrix.index_to_user_id[k] for k in range(40)],
           "items": [matrix.index_to_item_id[k] for k in range(len(matrix.index_to_item_id))],
           "user_factors": before.tolist(), "item_factors": cf._model.item_factors.tolist(), "folded": folded},
          open(sys.argv[2], "w"))
'''


@pytest.mark.equivalence
def test_fit_and_fold_in_equal_the_paper_classifier(old_code, tmp_path):
    """The paper's CF classifier (sorted ids, fold-in one user at a time) = fit + fold_in with sorted indexes."""
    out = tmp_path / "cf.json"
    done = subprocess.run([sys.executable, "-c", PAPER_CF, str(old_code), str(out)], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(old_code), "PYTHONDONTWRITEBYTECODE": "1"},
                          cwd=old_code, timeout=600)  # cwd: `-c` puts it first on sys.path
    assert done.returncode == 0, done.stderr[-3000:]
    paper = json.loads(out.read_text())
    train = pd.DataFrame(paper["train"], columns=["user_id", "item_id"])
    model = als.fit(train, users=index(train.user_id), items=index(train.item_id), factors=10,
                    regularization=0.01, iterations=10, seed=42)
    assert list(model.users) == paper["users"] and list(model.items) == paper["items"]
    np.testing.assert_array_equal(model.user_factors, np.array(paper["user_factors"], dtype=np.float32))
    np.testing.assert_array_equal(model.item_factors, np.array(paper["item_factors"], dtype=np.float32))
    folded = als.fold_in(model, pd.DataFrame(paper["eval"], columns=["user_id", "item_id"]))
    np.testing.assert_array_equal(folded.user_factors[len(model.users):], np.array(paper["folded"], np.float32))


CLICKS = r'''
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1] + "/examples")
sys.path.insert(0, sys.argv[1] + "/baselines")
import common
common.ROOT = sys.argv[2]
import interactions_als as example
model, items = example.fit("goodreads_x", factors=8, regularization=0.01, alpha=10.0, iterations=6,
                           max_interactions=150, seed=0, threads=0)
_, scores = example.score(model, items, "goodreads_x", "test")
json.dump(np.asarray(scores, dtype=float).tolist(), open(sys.argv[3], "w"))
'''


@pytest.mark.private
def test_clicks_pipeline_equals_the_v2_example(v2_root, tmp_path):
    """cap_pool -> fit -> fold_in -> score = examples/interactions_als.py of the full rebuild (code only; the data
    are synthetic)."""
    pool = synthetic_pairs(n_users=60, n_items=40, per_user=5, seed=3, prefix="p")
    profile = synthetic_pairs(n_users=8, n_items=45, per_user=4, seed=4, prefix="e")  # some items no pool user has
    rng = np.random.RandomState(5)
    candidates = pd.DataFrame([(u, f"i{i:03d}", int(k < 2)) for u in pd.unique(profile.user_id)
                               for k, i in enumerate(rng.choice(45, 6, replace=False))],
                              columns=["user_id", "item_id", "label"])
    root = tmp_path / "tree"
    for table, split, frame in (("interactions", "pool", pool), ("profile_interactions", "test", profile),
                                ("candidates", "test", candidates)):
        (root / "data" / "core" / "goodreads_x" / table).mkdir(parents=True)
        frame.to_parquet(root / "data" / "core" / "goodreads_x" / table / f"{split}.parquet", index=False)
    out = tmp_path / "clicks.json"
    done = subprocess.run([sys.executable, "-I", "-c", CLICKS, str(v2_root), str(root), str(out)],
                          capture_output=True, text=True, timeout=600, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-3000:]
    model = als.fit(als.cap_pool(pool, 150, seed=0), factors=8, regularization=0.01, alpha=10.0, iterations=6)
    ours = als.score(als.fold_in(model, profile), candidates)
    np.testing.assert_array_equal(ours, json.loads(out.read_text()))

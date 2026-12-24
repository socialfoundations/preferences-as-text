"""The tag MLP: fit and predict, balanced weights, input checks, and the scores of categorical_mlp.fit_and_score."""
import _hf_baselines
import numpy as np
import pytest

from textprefbench import data
from textprefbench.errors import InputError
from textprefbench.models import mlp

pytest.importorskip("sklearn", minversion="1.7")
from scipy.sparse import csr_matrix  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def separable(n=600, seed=0):
    rng = np.random.RandomState(seed)
    y = (rng.random(n) < 0.25).astype(np.int8)
    X = np.zeros((n, 6), dtype=np.float32)
    X[np.arange(n), rng.randint(0, 3, n) + 3 * y] = 1.0
    return csr_matrix(X), y


def test_fit_predict_learns_a_separable_task():
    X, y = separable()
    model = mlp.fit(X, y, hidden=(16,), alpha=1e-4, learning_rate_init=0.01, seed=0)
    scores = mlp.predict(model, X)
    assert scores.dtype == np.float64 and scores.shape == (len(y),)
    assert roc_auc_score(y, scores) > 0.95
    again = mlp.predict(mlp.fit(X, y, hidden=(16,), alpha=1e-4, learning_rate_init=0.01, seed=0), X)
    np.testing.assert_array_equal(scores, again)


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_balanced_weights(monkeypatch):
    from sklearn.neural_network import MLPClassifier

    seen = {}
    real = MLPClassifier.fit

    def fit(self, X, y, sample_weight=None):
        seen["weights"] = sample_weight
        return real(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(MLPClassifier, "fit", fit)
    X, y = separable()
    mlp.fit(X, y, hidden=(4,), max_iter=5)
    n, positives = len(y), int(y.sum())
    expected = np.where(y == 1, n / (2.0 * positives), n / (2.0 * (n - positives)))
    np.testing.assert_array_equal(seen["weights"], expected)
    assert seen["weights"].dtype == np.float64
    mlp.fit(X, y, hidden=(4,), max_iter=5, balanced=False)
    assert seen["weights"] is None


def test_fit_checks_labels():
    X, y = separable()
    with pytest.raises(InputError, match="both labels"):
        mlp.fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(InputError, match="one label 0 or 1"):
        mlp.fit(X, y[:-1])
    with pytest.raises(InputError, match="hidden"):
        mlp.fit(X, y, hidden=(0,))


def test_benchmark_mlp_on_a_synthetic_download(fake_benchmark):
    bench = data.Benchmark(fake_benchmark)
    with pytest.raises(InputError, match="no paper settings"):
        mlp.benchmark_mlp(bench, "amazon_x")
    candidates, scores, settings = mlp.benchmark_mlp(bench, "amazon_x", "train", alpha=1e-3,
                                                     negatives_per_positive=2, hidden=(8,))
    assert candidates.equals(bench.candidates("amazon_x", "train"))
    assert scores.shape == (len(candidates),) and ((0 <= scores) & (scores <= 1)).all()
    assert settings["split"] == "train" and settings["hidden"] == [8] and settings["n_tags"] > 0
    assert set(mlp.PAPER_SETTINGS) == set(data.datasets.DATASETS)


@pytest.mark.benchmark
@pytest.mark.parametrize("split", ["test", "train"])
def test_scores_equal_categorical_mlp_script(benchmark_root, fake_benchmark, tmp_path, split):
    """Same pairs, features, fit and prediction order: the scores are equal bit for bit."""
    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    job = {"kind": "mlp", "dataset": "goodreads_x", "split": split, "alpha": 1e-3, "npp": 3, "seed": 0}
    (expected,) = _hf_baselines.run(code, fake_benchmark, [job], tmp_path)
    _, scores, settings = mlp.benchmark_mlp(bench, "goodreads_x", split, alpha=1e-3, negatives_per_positive=3)
    np.testing.assert_array_equal(scores, expected["scores"])
    assert settings == expected["settings"]


def test_benchmark_mlp_with_own_inputs_and_random_sampling(fake_benchmark_copy, tmp_path):
    import fakes

    from textprefbench import tags
    from textprefbench.llm.profiles import ProfileSet

    bench = data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))
    own = ProfileSet(fakes.write_own_profiles(bench, tmp_path / "profiles"))
    tags.derive(bench, "goodreads_x", tmp_path / "tags", tags.Embedder(fakes.FakeEmbedder(), "fake/embedder"),
                profiles=own)
    found = {}
    for sampling in ("popularity", "random"):
        candidates, scores, settings = mlp.benchmark_mlp(
            bench, "goodreads_x", "test", alpha=1e-3, negatives_per_positive=2, hidden=[8], sampling=sampling,
            profiles=own, tags=tags.TagSet(tmp_path / "tags"))
        assert settings.get("sampling", "popularity") == sampling and settings["hidden"] == [8]
        assert ("sampling" in settings) == (sampling == "random") and len(scores) == len(candidates)
        found[sampling] = scores
    assert not np.array_equal(found["popularity"], found["random"])

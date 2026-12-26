"""metrics against the benchmark download's own evaluate.py (loaded by file path)."""
import _hf_baselines
import fakes
import numpy as np
import pandas as pd
import pytest

from textprefbench import metrics
from textprefbench.datasets import DATASETS

pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def hf_evaluate(benchmark_root):
    """The download's evaluate.py under a unique module name (no sys.path change)."""
    root = _hf_baselines.hf_code(benchmark_root, scripts=())
    return fakes.load_file(root / "evaluate.py", "_textprefbench_hf_evaluate")


def test_every_prediction_file(benchmark_root, hf_evaluate):
    """Per-user values, user order and means are bit-identical to evaluate.py on every shipped prediction file."""
    files = sorted((benchmark_root / "predictions").glob("*/*.parquet"))
    assert len(files) == 4 * len(DATASETS)
    for path in files:
        candidates = pd.read_parquet(benchmark_root / "data/core" / path.parent.name / "candidates/test.parquet")
        predictions = pd.read_parquet(path)
        candidates = candidates[candidates.user_id.isin(predictions.user_id)]
        expected, expected_means = hf_evaluate.evaluate(candidates, predictions)
        got, means = metrics.evaluate(candidates, predictions)
        assert list(got.index) == list(expected.index), path
        assert list(got.columns) == list(expected.columns)
        np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy(), err_msg=str(path))
        assert means == expected_means, path


def test_tied_lists_equal_evaluate_py(hf_evaluate):
    """Heavy ties, every cut-off k: the same bits as evaluate.user_metrics."""
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(2, 80))
        labels = rng.permutation(np.r_[1, 0, rng.integers(0, 2, n - 2)])
        scores = rng.integers(0, int(rng.integers(1, 12)), n) / 10.0
        k = int(rng.integers(1, 60))
        got = metrics.user_metrics(labels, scores, metrics=("auc", f"ndcg@{k}", "mrr"))
        assert tuple(got.values()) == hf_evaluate.user_metrics(labels, scores, k)

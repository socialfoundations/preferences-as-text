"""metrics against the benchmark download: its own evaluate.py (loaded by file path) and its reference rows."""
import importlib.util
import json
from pathlib import Path

import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import metrics
from textprefbench.datasets import DATASETS

pytestmark = pytest.mark.benchmark

TEXT_FILES = {"text_gpt-6-luna": "luna", "text_gpt-6-luna_hub": "luna_hub", "text_gpt-6.3-astra_hub": "astra_hub"}


@pytest.fixture(scope="module")
def hf_evaluate(benchmark_root):
    """The download's evaluate.py under a unique module name (no sys.path change)."""
    root = _hf_baselines.hf_code(benchmark_root, scripts=())
    spec = importlib.util.spec_from_file_location("_textprefbench_hf_evaluate", root / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _core(root: Path, dataset: str, table: str, split: str) -> pd.DataFrame:
    return pd.read_parquet(root / "data" / "core" / dataset / table / f"{split}.parquet")


def _prediction(root: Path, dataset: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(root / "predictions" / dataset / f"{name}.parquet")


def test_every_prediction_file(benchmark_root, hf_evaluate):
    """Per-user values, user order and means are bit-identical to evaluate.py on every shipped prediction file."""
    files = sorted((benchmark_root / "predictions").glob("*/*.parquet"))
    assert len(files) == 4 * len(DATASETS)
    for path in files:
        candidates = _core(benchmark_root, path.parent.name, "candidates", "test")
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


def _reference_scores(root: Path, dataset: str, method: str, pairs: pd.DataFrame) -> np.ndarray | None:
    """The scores behind a reference row, or None for rows that need fitted models or runs (baselines, llm)."""
    if method in TEXT_FILES or method == "categorical_mlp":
        name = TEXT_FILES.get(method, "mlp")
        predictions = _prediction(root, dataset, name)
        return pairs.merge(predictions, on=["user_id", "item_id"], how="left", validate="one_to_one").score.to_numpy()
    if method == "popularity":
        items = _core(root, dataset, "items", "items").set_index("item_id").rating_count
        return pairs.item_id.map(items).to_numpy()
    if method == "random":
        return np.zeros(len(pairs))
    return None


@pytest.mark.parametrize("matched", [False, True])
def test_summarise_reproduces_reference_rows(benchmark_root, matched):
    """summarise equals the reference rows that need only shipped files (prediction files, popularity
    and random), bit for bit."""
    name = "matched_results.json" if matched else "reference_results.json"
    reference = json.loads((benchmark_root / name).read_text(encoding="utf-8"))
    checked = 0
    for dataset in DATASETS:
        pairs = _core(benchmark_root, dataset, "candidates", "test")
        luna = _prediction(benchmark_root, dataset, "luna").user_id.unique()
        for method in sorted(reference):
            rows = pairs[pairs.user_id.isin(luna)] if matched or method in TEXT_FILES else pairs
            scores = _reference_scores(benchmark_root, dataset, method, rows)
            if scores is None:
                continue
            got = metrics.summarise(rows, scores, interval=method != "random")
            assert got == reference[method]["results"][dataset]["test"], (dataset, method)
            checked += 1
    assert checked == len(DATASETS) * 6

"""The paper's Amazon path end to end on the synthetic fixture (tests/data/amazon, scripts/tools/
synthesize_amazon_test_data.py): ingest into DuckDB, build a dataset directory, evaluate the baselines with a
train cap."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

duckdb = pytest.importorskip("duckdb")

import run_eval  # noqa: E402
from textprefbench.data import Benchmark  # noqa: E402

from _amazon_fixtures import DATASET, amazon_dataset  # noqa: E402

CHAR_SPLIT = "['"   # a list field rendered as its Python repr: the garbled Amazon metadata of the paper's runs


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("amazon")
    out = amazon_dataset(root, "--train-cap", "n_train_users=3")
    assert len(list((root / "tmp").glob("amazon-*.db"))) == 1   # local_copy keys the copy by the source path
    return out


def test_dataset_directory(dataset_dir):
    bench = Benchmark(dataset_dir)
    for split in ("train", "test"):
        candidates = bench.table(DATASET, "candidates", split)
        assert candidates.user_id.nunique() >= 1
        assert candidates.groupby("user_id").label.sum().eq(2).all()   # min_eval_nonreview_ratings positives
        assert set(bench.history(DATASET, split).user_id) == set(candidates.user_id)
        assert len(bench.profiler_inputs(DATASET, split))
    texts = bench.item_text(DATASET)
    assert set(texts.index) == set(bench.items(DATASET).item_id)
    assert not texts.str.contains(CHAR_SPLIT, regex=False).any()
    assert len(bench.table(DATASET, "train_caps", "n_train_users-3")) == 3


@pytest.mark.parametrize("model, extra", [
    ("random_baseline", []),
    ("review_count_baseline", ["--n-train-users", "3"]),
    ("collaborative_filtering_baseline", ["--param", "factors=4", "--param", "iterations=3", "--n-train-users", "3"]),
])
def test_baselines(dataset_dir, tmp_path, model, extra):
    bench = Benchmark(dataset_dir)
    for split in ("train", "test"):
        results = tmp_path / split
        assert run_eval.main(["--dataset-dir", str(dataset_dir), "--dataset", DATASET, "--split", split,
                              "--model", model, "--results-dir", str(results), *extra]) == 0
        (path,) = results.glob("*_eval_stats.json")
        stats = json.loads(path.read_text())
        n_rows = len(bench.table(DATASET, "candidates", split))
        assert stats["data_details"]["n_eval_samples"] == n_rows
        assert 0.0 <= stats["eval_metrics"]["user_wise_auc"] <= 1.0
        if extra and extra[-2] == "--n-train-users":
            assert stats["data_details"]["n_train_users"] == stats["data_details"]["n_train_users_actual"] == 3

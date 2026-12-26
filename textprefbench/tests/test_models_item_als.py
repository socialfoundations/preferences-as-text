"""Item ALS: the matrix layout (HF test_item_als ported) and the scores of baselines/item_als.py."""
import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import data
from textprefbench.errors import InputError
from textprefbench.models import item_als

pytest.importorskip("implicit")


def test_counts_are_symmetric_and_profile_edges_binary():
    items = pd.Index(["a", "b", "c"])
    pairs = pd.DataFrame({"item_id": ["a"], "other_item_id": ["b"], "n_users": [7]})
    history = pd.DataFrame({"user_id": ["v", "u"], "item_id": ["b", "a"]})
    matrix, users = item_als.build_matrix(items, pairs, history)
    assert list(users) == ["u", "v"]
    assert matrix.dtype == np.float32
    np.testing.assert_array_equal(matrix.toarray(), [[0, 7, 0], [7, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.raises(InputError, match="at least 5"):
        item_als.build_matrix(items, pairs.assign(n_users=4), history)
    with pytest.raises(InputError, match="ordered"):
        item_als.build_matrix(items, pairs.assign(item_id="b", other_item_id="a"), history)
    with pytest.raises(InputError, match="twice"):
        item_als.build_matrix(items, pd.concat([pairs, pairs]), history)
    with pytest.raises(InputError, match="twice"):
        item_als.build_matrix(items, pairs, pd.concat([history, history]))
    with pytest.raises(InputError, match="unknown item 'unknown'"):
        item_als.build_matrix(items, pairs, history.assign(item_id="unknown"))


def test_fit_score_scores_both_splits(fake_benchmark):
    bench = data.Benchmark(fake_benchmark)
    scores = item_als.fit_score(bench, "goodreads_x", factors=8, iterations=3)
    assert list(scores) == ["test", "train"]
    for split, values in scores.items():
        assert values.dtype == np.float64 and len(values) == len(bench.candidates("goodreads_x", split))
    again = item_als.fit_score(bench, "goodreads_x", factors=8, iterations=3)
    np.testing.assert_array_equal(scores["test"], again["test"])


@pytest.mark.benchmark
@pytest.mark.parametrize("alpha", [1, 40])
def test_scores_equal_item_als_script(benchmark_root, fake_benchmark, tmp_path, alpha):
    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    job = {"kind": "item_als", "dataset": "amazon_x", "alpha": alpha, "seed": 0, "threads": 3}
    (expected,) = _hf_baselines.run(code, fake_benchmark, [job], tmp_path)
    ours = item_als.fit_score(bench, "amazon_x", alpha=alpha)
    for split in ("test", "train"):
        np.testing.assert_array_equal(ours[split], expected[split])

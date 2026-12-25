"""Random, popularity and tag-overlap scores; the benchmark rows they give equal baselines/simple_baselines.py."""
import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import baselines, data, metrics
from textprefbench.errors import InputError
from textprefbench.models import matrix, simple

CANDIDATES = pd.DataFrame({"user_id": ["u1", "u1", "u2", "u2"], "item_id": ["a", "b", "a", "c"],
                           "label": np.array([1, 0, 0, 1], dtype=np.int8)})


def test_popularity_from_a_dict_and_input_errors():
    np.testing.assert_array_equal(simple.popularity_scores(CANDIDATES, {"a": 3, "c": 1}), [3, 0, 3, 1])
    with pytest.raises(InputError, match="seed"):
        simple.random_scores(CANDIDATES, seed=2**32)
    assert simple.random_scores(CANDIDATES, seed=2**32 - 1).shape == (4,)
    with pytest.raises(InputError, match="strings"):
        matrix.index(["a", 1])


def test_hf_code_skips_or_fails_without_the_scripts(tmp_path, monkeypatch):
    monkeypatch.delenv("TEXTPREFBENCH_REQUIRE", raising=False)
    with pytest.raises(pytest.skip.Exception, match="evaluate.py"):
        _hf_baselines.hf_code(tmp_path)
    for value in ("1", "benchmark", "equivalence, benchmark"):
        monkeypatch.setenv("TEXTPREFBENCH_REQUIRE", value)
        with pytest.raises(pytest.fail.Exception, match="baselines/common.py"):
            _hf_baselines.hf_code(tmp_path)
    monkeypatch.setenv("TEXTPREFBENCH_REQUIRE", "equivalence")
    with pytest.raises(pytest.skip.Exception):
        _hf_baselines.hf_code(tmp_path)


def test_random_zeros_or_one_generator_over_the_rows():
    np.testing.assert_array_equal(simple.random_scores(CANDIDATES), np.zeros(4))
    expected = np.random.RandomState(3).random(4)
    np.testing.assert_array_equal(simple.random_scores(CANDIDATES, 3), expected)
    # the paper drew one user after the other from one generator: the same numbers
    rng = np.random.RandomState(3)
    np.testing.assert_array_equal(np.concatenate([rng.random(2), rng.random(2)]), expected)
    assert simple.random_scores(CANDIDATES).dtype == np.float64
    with pytest.raises(InputError, match="seed"):
        simple.random_scores(CANDIDATES, -1)


def test_item_counts_count_distinct_users():
    pairs = pd.DataFrame({"user_id": ["x", "x", "y", "z", "z"], "item_id": ["b", "b", "b", "a", "b"]})
    counts = simple.item_counts(pairs)
    assert counts.to_dict() == {"a": 1, "b": 3}
    assert list(counts.index) == ["a", "b"] and counts.dtype == np.int64


def test_popularity_is_the_raw_count_and_unknown_items_zero():
    counts = pd.Series([5, 2], index=pd.Index(["a", "b"], name="item_id"))
    np.testing.assert_array_equal(simple.popularity_scores(CANDIDATES, counts), [5, 2, 5, 0])
    no_pairs = simple.item_counts(pd.DataFrame({"user_id": [], "item_id": []}, dtype=str))  # e.g. no rated train rows
    for empty in (no_pairs, {}, pd.Series([], dtype=float)):
        np.testing.assert_array_equal(simple.popularity_scores(CANDIDATES, empty), [0, 0, 0, 0])
    with pytest.raises(InputError, match="numeric"):
        simple.popularity_scores(CANDIDATES, pd.Series([1, None], index=["a", "b"]))


def test_tag_overlap_counts_shared_distinct_tags():
    users = pd.Series([["x", "y", "y"], []], index=["u1", "u2"])
    items = pd.Series([["y", "x", "z"], ["q"], ["x"]], index=["a", "b", "c"])
    np.testing.assert_array_equal(simple.tag_overlap_scores(CANDIDATES, users, items), [2, 0, 0, 0])
    with pytest.raises(InputError, match="unknown item 'c'"):
        simple.tag_overlap_scores(CANDIDATES, users, items.drop("c"))
    with pytest.raises(InputError, match="lists of strings"):
        simple.tag_overlap_scores(CANDIDATES, pd.Series(["x y", "z"], index=["u1", "u2"]), items)


def test_inputs_are_checked():
    with pytest.raises(InputError, match="lacks the column 'item_id'"):
        simple.random_scores(CANDIDATES[["user_id"]])
    with pytest.raises(InputError, match="without user_id or item_id"):
        simple.popularity_scores(CANDIDATES.assign(item_id=[None, "a", "b", "c"]), pd.Series([1], index=["a"]))
    with pytest.raises(InputError, match="not unique"):
        matrix.positions(pd.Index(["a", "a"]), ["a"], "item")


@pytest.mark.benchmark
def test_rows_equal_simple_baselines_script(benchmark_root, fake_benchmark, tmp_path):
    """random, popularity and tag_overlap on a synthetic download, from the models and metrics.summarise and from
    baselines.score = the summaries of the benchmark's own script."""
    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    jobs = [{"kind": "simple", "dataset": dataset} for dataset in bench.datasets]
    saved = _hf_baselines.run(code, fake_benchmark, jobs, tmp_path)[-1]  # the results file holds every job
    for dataset in bench.datasets:
        counts = bench.items(dataset).set_index("item_id").rating_count
        for split in ("test", "train"):
            candidates = bench.candidates(dataset, split)
            user_tags = bench.profiles(dataset, split).set_index("user_id").tags
            ours = {"random": metrics.summarise(candidates, simple.random_scores(candidates), interval=False),
                    "popularity": metrics.summarise(candidates, simple.popularity_scores(candidates, counts)),
                    "tag_overlap": metrics.summarise(candidates, simple.tag_overlap_scores(
                        candidates, user_tags, bench.item_tags(dataset, split)))}
            for method, result in ours.items():
                expected = saved[method]["results"][dataset][split]
                scored = baselines.score(bench, method, dataset, split).result
                assert result == expected == scored, (method, dataset, split)

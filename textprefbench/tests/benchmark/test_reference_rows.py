"""The reference rows of the benchmark download, recomputed: every row of scores read from files is exact, in
reference_results.json and matched_results.json; the simple methods equal the download's simple_baselines.py."""
import _hf_baselines
import pytest

from textprefbench import baselines
from textprefbench.data import Benchmark
from textprefbench.datasets import DATASETS

pytestmark = pytest.mark.benchmark

FILE_KEYS = ("random", "popularity", "tag_overlap", "als", "als_alpha40", "categorical_mlp", "text_gpt-6-luna",
             "text_gpt-6-luna_hub", "text_gpt-6.3-astra_hub")
TEST_ONLY = ("categorical_mlp", "text_gpt-6-luna", "text_gpt-6-luna_hub", "text_gpt-6.3-astra_hub")


@pytest.fixture(scope="module")
def bench(benchmark_root):
    return Benchmark(benchmark_root)


@pytest.mark.parametrize("matched", [False, True])
def test_every_file_row_is_exact(bench, matched):
    checks = baselines.check(bench, FILE_KEYS, matched=matched)
    assert {(c.method, c.dataset, c.split): c.status for c in checks if c.status != "exact"} == {}
    expected = (len(FILE_KEYS) if matched else 2 * len(FILE_KEYS) - len(TEST_ONLY)) * len(DATASETS)
    assert len(checks) == expected


def test_every_reference_row_is_checked_or_skipped(bench):
    """Without a link output or run folders, clicks_1m and the open-weight rows are skipped, naming the input."""
    reference = bench.reference_results()
    assert set(reference) - set(baselines.METHODS) == {key for key in reference if key.startswith("text_")} - set(
        baselines.METHODS)
    keys = [key for key in reference if key not in FILE_KEYS]
    checks = baselines.check(bench, keys, ["amazon_movies_tv"])
    assert {c.status for c in checks} == {"skipped"}
    assert {c.method for c in checks} == set(keys)
    assert all("--linked" in c.detail for c in checks if c.method == "clicks_1m")
    assert all("--runs" in c.detail for c in checks if c.method != "clicks_1m")


def test_matched_users_are_the_first_100_sampled(bench):
    for dataset in DATASETS:
        users = baselines.matched_users(bench, dataset)
        assert len(users) == 100 and list(users) == list(bench.sample_users(dataset, "test", 100))


def test_simple_methods_equal_simple_baselines_script(benchmark_root, fake_benchmark, tmp_path):
    """random, popularity and tag_overlap as the download's baselines/simple_baselines.py writes them, on a
    synthetic download."""
    code = _hf_baselines.hf_code(benchmark_root)
    fake = Benchmark(fake_benchmark)
    jobs = [{"kind": "simple", "dataset": dataset} for dataset in fake.datasets]
    saved = _hf_baselines.run(code, fake_benchmark, jobs, tmp_path)[-1]  # the results file holds every job
    for key in ("random", "popularity", "tag_overlap"):
        for dataset in fake.datasets:
            for split in ("test", "train"):
                assert baselines.score(fake, key, dataset, split).result == saved[key]["results"][dataset][split]

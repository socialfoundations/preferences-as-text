"""Refits of the rows of reference_results.json and matched_results.json (categorical_mlp, and clicks_1m with a link
output) and the record of their differences, tests/benchmark/tolerances.json, from which baselines.TOLERANCE follows.

The refit test is long (minutes per dataset): it runs only with TEXTPREFBENCH_REFIT=1 (a cluster job), clicks_1m
also needs TEXTPREFBENCH_LINKED (a `textprefbench link rebuild` output). With TEXTPREFBENCH_RECORD=FILE it writes
the observed differences there, one JSON object per refit, for review and merging into tolerances.json; the record
is written before the statuses are asserted, so a refit outside the tolerance is recorded too.
"""
from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import math
import os
import platform
from pathlib import Path

import fakes
import numpy as np
import pytest

from textprefbench import baselines
from textprefbench import datasets as layout
from textprefbench.data import Benchmark
from textprefbench.datasets import DATASETS
from textprefbench.errors import TextPrefBenchError

TOLERANCES = Path(__file__).with_name("tolerances.json")
MATCHED = " (matched)"  # suffix of the method name in the checks of matched_results.json rows


def record() -> dict:
    found = json.loads(TOLERANCES.read_text(encoding="utf-8"))
    assert found["format"] == 2 and set(found["initial"]) == set(found["observed"]) == set(found["minimum"])
    return found


def derived(found: dict) -> dict[str, float]:
    """The tolerance of each method by the rule of tolerances.json: the initial value until the observations come
    from two CPUs or more, then 2 x the largest difference rounded up to 0.001, at least the minimum."""
    out = {}
    for method, initial in found["initial"].items():
        entries = found["observed"][method]
        if len({entry["platform"]["cpu"] for entry in entries}) < 2:
            out[method] = initial
            continue
        largest = max(entry["largest"] for entry in entries)
        out[method] = max(found["minimum"][method], math.ceil(round(2 * largest / 1e-3, 9)) * 1e-3)
    return out


def test_tolerance_follows_the_record():
    """baselines.TOLERANCE is the value the record gives, and none is above its reviewed initial value."""
    found = record()
    assert set(found["initial"]) == set(baselines.TOLERANCE)
    expected = derived(found)
    assert {method: round(value, 6) for method, value in baselines.TOLERANCE.items()} == {
        method: round(value, 6) for method, value in expected.items()}
    for method, value in expected.items():
        assert found["minimum"][method] <= value <= found["initial"][method] + 1e-12, (
            f"{method}: {value} above the initial value: review it")
    for entries in found["observed"].values():
        for entry in entries:
            assert {"dataset", "split", "largest", "platform", "date"} <= set(entry), entry
            assert entry["dataset"] in DATASETS and entry["largest"] >= 0 and entry["platform"].get("cpu"), entry


def _entries(*observed: tuple[str, float]) -> list[dict]:
    return [{"largest": largest, "platform": {"cpu": cpu}} for cpu, largest in observed]


def test_rule_rounds_up():
    found = {"initial": {"m": 0.01}, "minimum": {"m": 0.002},
             "observed": {"m": _entries(("amd", 0.0012), ("intel", 0.0004))}}
    assert derived(found) == {"m": pytest.approx(0.003)}
    found["observed"]["m"] = _entries(("amd", 0.0015), ("intel", 0.0))
    assert derived(found) == {"m": pytest.approx(0.003)}


def test_rule_keeps_the_initial_value_and_the_minimum():
    """One CPU (e.g. the reference platform, where refits are equal) never lowers the tolerance, and two never
    below the minimum."""
    found = {"initial": {"m": 0.01}, "minimum": {"m": 0.002}, "observed": {"m": []}}
    assert derived(found) == {"m": 0.01}
    found["observed"]["m"] = _entries(("amd", 0.0), ("amd", 0.0003))
    assert derived(found) == {"m": 0.01}
    found["observed"]["m"] = _entries(("amd", 0.0), ("intel", 0.0))
    assert derived(found) == {"m": pytest.approx(0.002)}
    found["observed"]["m"] = _entries(("amd", 0.0), ("intel", 0.0003))
    assert derived(found) == {"m": pytest.approx(0.002)}


def _platform() -> dict:
    """Where a refit ran: Python, the libraries of the fits, the BLAS kernel and the CPU."""
    import implicit
    import numpy
    import sklearn
    from threadpoolctl import threadpool_info

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else ""
    blas = sorted({f"{i.get('internal_api')} {i.get('architecture')}" for i in threadpool_info()
                   if i.get("user_api") == "blas"})
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scikit-learn": sklearn.__version__,
            "implicit": implicit.__version__, "blas": blas, "cpu": cpu}


def _largest(actual: dict, expected: dict) -> float:
    return max(abs(actual[name]["mean"] - value["mean"]) for name, value in expected.items() if isinstance(value, dict))


def observe(bench: Benchmark, keys: list[str], datasets: tuple[str, ...], options: baselines.Options,
            platform_info: dict) -> tuple[list[baselines.Check], list[dict]]:
    """(the checks of `keys` on `datasets` against reference_results.json, then matched_results.json for the keys
    with a matched row, the largest difference of each scored refit from its row). The checks of the matched rows
    carry the method name with the suffix MATCHED; their observations have "matched": true. One method at a time:
    `baselines.score` then scores the fits that `check` has just made (baselines keeps the last two; a method has
    at most two, one per split, and the matched users reuse the fit of the test split), so every refit runs once."""
    references = {False: bench.reference_results()}
    if "matched_results.json" in bench.manifest["files"]:
        references[True] = bench.reference_results(matched=True)
    checks, observed = [], []
    for dataset in datasets:
        for key in keys:
            for matched, reference in references.items():
                rows = reference.get(key, {}).get("results", {}).get(dataset, {})
                if matched and not rows:
                    continue
                for check in baselines.check(bench, [key], [dataset], matched=matched, options=options):
                    checks.append(dataclasses.replace(check, method=key + MATCHED) if matched else check)
                    expected = rows.get(check.split)
                    if check.status not in ("exact", "within", "differs") or expected is None:
                        continue
                    try:
                        actual = baselines.score(bench, key, dataset, check.split, matched=matched,
                                                 options=options).result
                    except TextPrefBenchError:  # inputs that contradict each other: the check's detail says so
                        continue
                    observed.append({"method": key, "dataset": dataset, "split": check.split, "matched": matched,
                                     "largest": _largest(actual, expected), "platform": platform_info,
                                     "date": datetime.date.today().isoformat()})
    return checks, observed


def test_observe_fits_each_refit_once_and_keeps_differences(fake_benchmark_copy: Path, monkeypatch):
    """`observe` on a fake download whose MLP fit is a stub: one fit per split, also when another fitted method
    (item ALS) follows and when the matched row is checked too; the difference of a refit that differs from its
    row is observed, of the full and of the matched users."""
    for module in ("scipy.sparse", "threadpoolctl", "sklearn.neural_network", "implicit.als"):  # checked before a fit
        pytest.importorskip(module)
    from textprefbench.models import mlp

    fits = []

    def fake_fit(bench, dataset, split, *, seed=0, **_):
        fits.append(split)
        candidates = bench.candidates(dataset, split)
        return candidates, np.random.RandomState(layout.SPLITS.index(split)).rand(len(candidates)), {"epochs": 3}

    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2)})
    monkeypatch.setattr(mlp, "benchmark_mlp", fake_fit)
    monkeypatch.setattr(baselines, "_memo", collections.OrderedDict())
    options = baselines.Options(refit=True)
    bench = Benchmark(fake_benchmark_copy)
    rows = {split: baselines.score(bench, "categorical_mlp", "amazon_x", split, options=options).result
            for split in layout.SPLITS}
    matched = baselines.score(bench, "categorical_mlp", "amazon_x", "test", matched=True, options=options).result
    rows["test"]["auc"]["mean"] += 0.05
    matched["mrr"]["mean"] -= 0.02
    (fake_benchmark_copy / "reference_results.json").write_text(json.dumps(
        {"categorical_mlp": {"settings": {}, "results": {"amazon_x": rows}}}))
    (fake_benchmark_copy / "matched_results.json").write_text(json.dumps(
        {"categorical_mlp": {"results": {"amazon_x": {"test": matched}}}}))
    fakes.register_files(fake_benchmark_copy, ["reference_results.json", "matched_results.json"])
    fits.clear()
    monkeypatch.setattr(baselines, "_memo", collections.OrderedDict())
    checks, observed = observe(Benchmark(fake_benchmark_copy), ["categorical_mlp", "item_als"], ("amazon_x",),
                               options, {"cpu": "test"})
    assert sorted(fits) == sorted(layout.SPLITS)
    assert {(check.method, check.split): check.status for check in checks} == {
        ("categorical_mlp", "test"): "differs", ("categorical_mlp", "train"): "exact",
        ("categorical_mlp" + MATCHED, "test"): "differs",
        ("item_als", "test"): "reported", ("item_als", "train"): "reported"}
    largest = {(entry["split"], entry["matched"]): entry["largest"] for entry in observed}
    assert largest == {("train", False): 0, ("test", False): pytest.approx(0.05),
                       ("test", True): pytest.approx(0.02)}


def test_observe_without_matched_rows(fake_benchmark_copy: Path, monkeypatch):
    """A download without matched_results.json, or without a matched row of the method, checks the full rows
    only."""
    rows = {"test": baselines.score(Benchmark(fake_benchmark_copy), "popularity", "amazon_x", "test").result}
    (fake_benchmark_copy / "reference_results.json").write_text(json.dumps(
        {"popularity": {"results": {"amazon_x": rows}}}))
    (fake_benchmark_copy / "matched_results.json").write_text(json.dumps({"random": {"results": {"amazon_x": {}}}}))
    fakes.register_files(fake_benchmark_copy, ["reference_results.json", "matched_results.json"])
    checks, observed = observe(Benchmark(fake_benchmark_copy), ["popularity"], ("amazon_x",), baselines.Options(),
                               {"cpu": "test"})
    assert [(check.method, check.split, check.status) for check in checks] == [("popularity", "test", "exact")]
    assert [(entry["matched"], entry["largest"]) for entry in observed] == [(False, 0)]


@pytest.mark.benchmark
@pytest.mark.skipif(os.environ.get("TEXTPREFBENCH_REFIT") != "1", reason="long: set TEXTPREFBENCH_REFIT=1")
def test_refits_within_tolerance(benchmark_root: Path):
    pytest.importorskip("sklearn")
    pytest.importorskip("implicit")
    bench = Benchmark(benchmark_root)
    linked = os.environ.get("TEXTPREFBENCH_LINKED")
    options = baselines.Options(refit=True, linked=Path(linked) if linked else None)
    keys = ["categorical_mlp"] + (["clicks_1m"] if linked else [])
    checks, observed = observe(bench, keys, DATASETS, options, _platform())
    if target := os.environ.get("TEXTPREFBENCH_RECORD"):
        Path(target).write_text("".join(json.dumps(entry) + "\n" for entry in observed), encoding="utf-8")
    assert [check for check in checks if check.status not in ("exact", "within")] == []
    assert {entry["method"] for entry in observed} == set(keys)

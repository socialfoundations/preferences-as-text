"""Collaborative filtering, popularity and random scores and their eval stats against the paper's classifiers at
the tag paper-reproduction (its `run_goodreads_interactions_eval.run_evaluation`, run in a subprocess) on the
fixture DB of the paper's golden test, with settings beyond the golden's: other factors, regularisation, alpha and
iterations, capped and uncapped training users, both splits. Same machine, same BLAS: the predictions (scores,
confidences, class predictions), the pooled metrics and the per-user metrics are equal bit for bit.

The paper's golden test (tests/test_goodreads_eval_golden.py) keeps the golden's four scenarios in unit CI, one
golden per OpenBLAS kernel; these settings are compared only here, live.
"""
from __future__ import annotations

import json
from pathlib import Path

import equivalence_cases as cases
import numpy as np
import pandas as pd
import pytest

pytestmark = [pytest.mark.equivalence, pytest.mark.paper]

CF, POPULARITY, RANDOM = "collaborative_filtering_baseline", "review_count_baseline", "random_baseline"
# (name, model, paper split, train cap, CF settings beyond the fixture's CF_PARAMS). The first scenario of a
# split writes its eval points (the validation ones after the cap of 150 interactions, as in the paper's golden);
# the others reuse them.
SCENARIOS = (
    ("cf_val_cap150", CF, "validation", 150, {}),
    ("cf_val_f8_a10", CF, "validation", None, {"factors": 8, "alpha": 10.0, "regularization": 0.1, "iterations": 10}),
    ("pop_val", POPULARITY, "validation", None, {}),
    ("random_val", RANDOM, "validation", None, {}),
    ("cf_test", CF, "test", None, {}),
    ("cf_test_cap60_f6_a40", CF, "test", 60, {"factors": 6, "alpha": 40.0, "iterations": 15}),
    ("cf_test_cap10k", CF, "test", 10_000, {"regularization": 0.1}),
    ("pop_test", POPULARITY, "test", None, {}),
    ("random_test", RANDOM, "test", None, {}),
)
SPLIT = {"validation": "train", "test": "test"}  # the paper's split -> the package's
# read_csv options that give the written digits: pandas 3 does by default and deprecates float_precision
EXACT = {"float_precision": "round_trip"} if int(pd.__version__.split(".")[0]) < 3 else {}

OLD = r'''
import json, sys
from pathlib import Path
import pandas as pd
import _goodreads_fixtures as fx
spec = json.loads(sys.argv[1])
root = Path(spec["root"])
inputs = fx.prepare_inputs(root)
out = {}
for name, model, split, cap, settings in spec["scenarios"]:
    results = root / name
    results.mkdir()
    params = dict(fx.EVAL_PARAMS if model == "collaborative_filtering_baseline" else fx.POPULARITY_EVAL_PARAMS)
    params.update({"model_" + key: value for key, value in settings.items()})
    stats = fx.run_eval(db_path=inputs["db_path"], results_dir=results, model_name=model, eval_split=split,
                        profiles_path=inputs["profiles_" + split], eval_points_path=root / f"ep_{split}.pkl",
                        n_train_interactions=cap, eval_params=params)
    predictions = pd.read_csv(results / f"{stats['results_file_prefix']}_predictions.csv", float_precision="round_trip")
    out[name] = {"eval_metrics": stats["eval_metrics"], "user_wise_metrics": stats["user_wise_metrics"],
                 "predictions": predictions.to_dict(orient="list")}
print(json.dumps(out))
'''


def new_runs(root: Path) -> dict:
    """SCENARIOS through the new path: the dataset directory of `protocol.build_dataset` (validation candidates
    drawn after the cap of 150, as the old eval points) and `pipeline.eval_artifacts.evaluate`."""
    from textprefbench.data import Benchmark

    from llms_for_md import protocol
    from llms_for_md.pipeline import eval_artifacts
    from llms_for_md.sources import goodreads

    fx = cases.repo_module("tests/_goodreads_fixtures.py", "_tpb_goodreads_fixtures")
    source = goodreads.load(root / "fixture.db", fx.GENRE)
    config = protocol.SplitConfig(**fx.SPLIT)
    dataset = f"goodreads_{fx.GENRE}"
    bench = Benchmark(protocol.build_dataset(source, dataset, root / "dataset", split_config=config,
                                             drawn_after_cap={"train": {"n_train_interactions": 150}}))
    split = protocol.split_users(source, config, np.random.RandomState(config.seed))
    defaults = {**fx.CF_PARAMS, "seed": config.seed}
    out = {}
    for name, model, which, cap, settings in SCENARIOS:
        params = {**defaults, **settings} if model == CF else {}
        details = {}
        if cap is not None:
            params["train_users"] = protocol.train_cap(source, split, config, n_train_interactions=cap)
            details["n_train_interactions"] = cap
        stats = eval_artifacts.evaluate(model, bench, dataset, SPLIT[which], params, results_dir=root / name,
                                        data_details=details)
        predictions = pd.read_csv(root / name / f"{stats['results_file_prefix']}_predictions.csv", **EXACT)
        out[name] = {"eval_metrics": stats["eval_metrics"], "user_wise_metrics": stats["user_wise_metrics"],
                     "predictions": predictions.to_dict(orient="list")}
    return json.loads(json.dumps(out))


@pytest.fixture(scope="module")
def runs(old_code: Path, tmp_path_factory) -> tuple[dict, dict]:
    old_root, new_root = tmp_path_factory.mktemp("old_runs"), tmp_path_factory.mktemp("new_runs")
    spec = {"root": str(old_root), "scenarios": [list(s) for s in SCENARIOS]}
    old = cases.run_old(old_code, OLD, json.dumps(spec), cwd=old_root, paths=("tests", "scripts"))
    (new_root / "fixture.db").write_bytes((old_root / "fixture.db").read_bytes())  # the same DB on both sides
    return old, new_runs(new_root)


@pytest.mark.parametrize("name", [s[0] for s in SCENARIOS])
def test_scenario_bit_for_bit(runs, name):
    """Bit for bit when the old code runs with this NumPy (else within cases.REL: see cases.live_rel)."""
    old, new = runs
    assert cases.first_difference(new[name], old[name], rel=cases.live_rel(), path=name) is None


def test_scenarios_are_distinct(runs):
    """The settings change the CF scores (else the comparison would not test them), and every run has users with
    positives and negatives."""
    old, _ = runs
    cf = [tuple(old[name]["predictions"]["score"]) for name, model, which, *_ in SCENARIOS
          if model == CF and which == "test"]
    assert len(set(cf)) == len(cf)
    assert all(0 < np.mean(run["predictions"]["label"]) < 1 for run in old.values())

"""No eval label reaches a training input: on a dataset directory of scripts/build_dataset.py (the Goodreads fixture
DB and the synthetic Amazon fixture), the pool holds no train or test user, a user's held-out items never reach their
history or profile interactions, the CF matrix has no eval user row, and the CF and popularity scores do not change
when the candidate labels are permuted."""
from __future__ import annotations

from pathlib import Path

import build_dataset
import numpy as np
import pandas as pd
import pytest
from textprefbench import datasets
from textprefbench.data import Benchmark

import _goodreads_fixtures as fx
from _amazon_fixtures import DATASET as AMAZON
from _amazon_fixtures import amazon_dataset
from llms_for_md import experiments

GOODREADS = f"goodreads_{fx.GENRE}"
WHICH = ("train", "test")
CF_PARAMS = {"factors": 4, "regularization": 0.01, "iterations": 3, "alpha": 1.0, "seed": 123, "threads": 1}


def pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return set(map(tuple, frame[["user_id", "item_id"]].astype(str).to_numpy()))


def _goodreads(root: Path) -> tuple[Path, str]:
    db = root / "fixture.db"
    fx.build_fixture_db(db)
    assert build_dataset.main(["--db-path", str(db), "--category", fx.GENRE, "--dataset", GOODREADS,
                               "--out", str(root / "dataset"), *fx.split_args(), "--log-level", "WARNING"]) == 0
    return root / "dataset", GOODREADS


def _amazon(root: Path) -> tuple[Path, str]:
    return amazon_dataset(root), AMAZON


@pytest.fixture(scope="module", params=["goodreads", "amazon"])
def built(request, tmp_path_factory) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp(request.param)
    return {"goodreads": _goodreads, "amazon": _amazon}[request.param](root)


def test_pool_and_eval_users_are_disjoint(built):
    out, dataset = built
    bench = Benchmark(out)
    pool = set(bench.pool(dataset).user_id.astype(str))
    users = {which: set(bench.table(dataset, "candidates", which).user_id.astype(str)) for which in WHICH}
    assert pool and users["train"] and users["test"]
    assert pool.isdisjoint(users["train"]) and pool.isdisjoint(users["test"])
    assert users["train"].isdisjoint(users["test"])
    for which in WHICH:
        profile = set(bench.profile_interactions(dataset, which).user_id.astype(str))
        assert profile == users[which] and pool.isdisjoint(profile)


def test_held_out_items_never_reach_the_profile(built):
    out, dataset = built
    bench = Benchmark(out)
    for which in WHICH:
        candidates = bench.table(dataset, "candidates", which)
        positives = pairs(candidates[candidates.label == 1])
        heldout = pairs(bench.table(dataset, "heldout", which))
        history = pairs(bench.history(dataset, which))
        profile = pairs(bench.profile_interactions(dataset, which))
        assert positives and positives <= heldout
        assert history == profile
        assert history.isdisjoint(heldout) and history.isdisjoint(positives)


def test_cf_matrix_has_no_eval_user_rows(built):
    out, dataset = built
    bench = Benchmark(out)
    rows, _ = experiments.training_pool(bench, dataset)
    pool = set(rows.user_id.astype(str))
    for which in WHICH:
        model, _, _ = experiments.fit_paper_cf(bench, dataset, which, CF_PARAMS)
        trained = model.users[:len(pool)]
        folded = model.users[len(pool):]
        assert set(trained.astype(str)) == pool
        assert set(folded.astype(str)) == set(bench.profile_interactions(dataset, which).user_id.astype(str))
        heldout_only = (set(bench.table(dataset, "heldout", which).item_id.astype(str))
                        - set(rows.item_id.astype(str)))
        assert heldout_only.isdisjoint(set(model.items.astype(str)))


def _with_permuted_labels(out: Path, dataset: str, target: Path) -> Path:
    """A copy of the directory whose candidate labels are permuted within each user."""
    bench = Benchmark(out)
    tables = {}
    for rel in bench.manifest["files"]:
        parts = Path(rel).parts
        if len(parts) == 5 and parts[0] == "data" and parts[2] == dataset and rel.endswith(".parquet"):
            table, which = parts[3], Path(parts[4]).stem
            tables[table, which] = bench.table(dataset, table, which)
    rng = np.random.RandomState(0)
    for which in WHICH:
        frame = tables["candidates", which].copy()
        labels = frame.label.to_numpy().copy()
        for _, index in frame.groupby("user_id", sort=False).indices.items():
            labels[index] = labels[index][rng.permutation(len(index))]
        assert (labels != frame.label.to_numpy()).any()
        frame["label"] = labels
        tables["candidates", which] = frame
    return datasets.write_dataset(target, dataset, tables)


def test_scores_do_not_depend_on_candidate_labels(built, tmp_path):
    out, dataset = built
    permuted = _with_permuted_labels(out, dataset, tmp_path / "permuted")
    for which in WHICH:
        for model, params in (("collaborative_filtering_baseline", CF_PARAMS), ("review_count_baseline", {})):
            scores = [experiments.run(model, Benchmark(root), dataset, which, params).scores
                      for root in (out, permuted)]
            assert np.array_equal(scores[0], scores[1]), (model, which)

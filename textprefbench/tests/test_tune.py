"""tune on the synthetic download: the paper's grids, results per config, selection, the test fit, study rows."""
from __future__ import annotations

import json
import shutil

import fakes
import numpy as np
import pytest
from test_baselines import CLICKS, write_run

from textprefbench import baselines, data, datasets, metrics, tags, tune
from textprefbench.errors import InputError, IntegrityError
from textprefbench.llm.profiles import ProfileSet
from textprefbench.models import mlp

SMALL_CF = tune.Grid("cf", {"factors": (4, 6), "regularization": (0.01,), "alpha": (1.0, 10.0), "iterations": (5,)},
                     {"max_interactions": 120, "seed": 0})
SMALL_MLP = tune.Grid("mlp", {"hidden": ((8,),), "alpha": (1e-3,), "negatives_per_positive": (2, 3),
                              "sampling": ("popularity", "random")}, {"seed": 0})
pytestmark = pytest.mark.usefixtures("fresh_memo")


@pytest.fixture
def own(linked_bench, tmp_path):
    """Own profiles of every user and the item tags derived from them."""
    return fakes.own_inputs(linked_bench, tmp_path, linked_bench.datasets)


# --- grids -----------------------------------------------------------------------------------------------------


def test_paper_grids():
    sizes = {found.name: len(found.configs()) for found in tune.grids()}
    assert sizes == {"cf-100000": 154, "cf-1000000": 154, "cf_default-100000": 1, "cf_default-1000000": 1,
                     "mlp": 160, "popularity": 1, "tag_overlap": 1}
    cf = tune.grid("cf", max_interactions=None)
    assert cf.name == "cf-all"
    assert cf.configs()[0].values == {"factors": 10, "regularization": 0.01, "alpha": 0.4, "iterations": 100,
                                      "max_interactions": None, "seed": 0}
    assert cf.configs()[1].values["alpha"] == 1.0 and cf.configs()[11].values["regularization"] == 0.1  # last fastest
    assert [config.index for config in cf.configs()] == list(range(154))
    default = tune.grid("cf_default").configs()
    assert [dict(c.values) for c in default] == [
        {"factors": 100, "regularization": 0.01, "alpha": 1.0, "iterations": 15, "max_interactions": 1_000_000,
         "seed": 0}]
    first = tune.grid("mlp").configs()[0]
    assert first.values == {"hidden": [32], "alpha": 1e-4, "negatives_per_positive": 5, "sampling": "popularity",
                            "seed": 0}
    # Golden ids: a change of the id rule or of the grids changes every result file name.
    assert [tune.grid("cf").configs()[k].id for k in (0, 77, 153)] == GOLDEN_IDS["cf"]
    assert [tune.grid("mlp").configs()[k].id for k in (0, 80, 159)] == GOLDEN_IDS["mlp"]
    assert tune.grid("popularity").configs()[0].id == GOLDEN_IDS["popularity"]
    for method in ("cf", "mlp"):
        for config in tune.grid(method).configs()[:5]:
            assert tune.grid(method).config(config.id) == config
    with pytest.raises(InputError, match="grid mlp has no config 'mlp-0'"):
        tune.grid("mlp").config("mlp-0")
    with pytest.raises(InputError, match="unknown method"):
        tune.grid("svd")
    assert tune.grid("mlp", seed=1).configs()[0].id != first.id  # the seed is part of the point
    # ... and of the grid's name, so that each seed keeps its own selection in one --out
    assert [tune.grid(method, seed=123).name for method in ("cf", "cf_default", "mlp", "popularity")] == [
        "cf-1000000-seed123", "cf_default-1000000-seed123", "mlp-seed123", "popularity"]
    assert tune.grid("cf").sha256() != tune.grid("cf", max_interactions=100_000).sha256()


GOLDEN_IDS = {"cf": ["cf-b7b414f94282", "cf-56e372b94132", "cf-f5fb668be442"],
              "mlp": ["mlp-741cc6588346", "mlp-2c2a62ea1a27", "mlp-a275294cf747"],
              "popularity": "popularity-44136fa355b3"}


def test_paper_settings_are_grid_points():
    """The published clicks_1m and categorical_mlp settings are points of the paper's grids."""
    cf = {tuple(c.values[k] for k in ("factors", "regularization", "alpha", "iterations"))
          for c in tune.grid("cf").configs()}
    for settings in baselines.CLICKS_1M.values():
        assert (settings["factors"], settings["regularization"], settings["alpha"], settings["iterations"]) in cf
    points = {(tuple(c.values["hidden"]), c.values["alpha"], c.values["negatives_per_positive"], c.values["sampling"])
              for c in tune.grid("mlp").configs()}
    for alpha, ratio in mlp.PAPER_SETTINGS.values():
        assert ((128,), alpha, ratio, "popularity") in points


# --- scoring equals the baselines ------------------------------------------------------------------------------


def test_cf_equals_the_clicks_1m_path(linked_bench, monkeypatch):
    pytest.importorskip("implicit")
    monkeypatch.setattr(baselines, "CLICKS_1M", {"amazon_x": CLICKS})
    found = tune.Grid("cf", {}, {**CLICKS, "seed": 0}).configs()[0]
    for split in datasets.SPLITS:
        candidates, scores, settings = tune.score(linked_bench, found, "amazon_x", split)
        expected = baselines.score(linked_bench, "clicks_1m", "amazon_x", split, options=baselines.Options())
        assert candidates.equals(expected.candidates)
        np.testing.assert_array_equal(scores, expected.scores)
        assert settings["n_interactions"] == expected.settings["n_interactions"]


def test_mlp_popularity_and_tag_overlap_equal_the_baselines(linked_bench, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setattr(mlp, "PAPER_SETTINGS", {"amazon_x": (1e-3, 2)})
    point = tune.Grid("mlp", {}, {"hidden": (128,), "alpha": 1e-3, "negatives_per_positive": 2,
                                  "sampling": "popularity", "seed": 0}).configs()[0]
    options = baselines.Options(refit=True)
    for split in datasets.SPLITS:
        _, scores, _ = tune.score(linked_bench, point, "amazon_x", split)
        np.testing.assert_array_equal(scores, baselines.score(linked_bench, "categorical_mlp", "amazon_x", split,
                                                              options=options).scores)
        for method in ("popularity", "tag_overlap"):
            _, scores, _ = tune.score(linked_bench, tune.grid(method).configs()[0], "amazon_x", split)
            np.testing.assert_array_equal(scores, baselines.score(linked_bench, method, "amazon_x", split).scores)


def test_own_inputs_are_checked(linked_bench, own, tmp_path):
    profiles, own_tags = own
    point = tune.grid("tag_overlap").configs()[0]
    with pytest.raises(InputError, match="own profiles need own item tags"):
        tune.score(linked_bench, point, "amazon_x", "train", profiles=profiles)
    with pytest.raises(InputError, match="derived from other profiles"):
        tune.score(linked_bench, point, "amazon_x", "train", tags=own_tags)
    _, scores, _ = tune.score(linked_bench, point, "amazon_x", "train", profiles=profiles, tags=own_tags)
    assert scores.max() > 0
    fewer = ProfileSet(fakes.write_own_profiles(linked_bench, tmp_path / "fewer", drop=1))
    with pytest.raises(InputError, match="own profiles cover 11 of 12 users of amazon_x"):
        tune.score(linked_bench, point, "amazon_x", "train", profiles=fewer, tags=own_tags)


def test_inputs_cover_what_own_profiles_read(linked_bench, own):
    """With own profiles, the published profiles and user_order (the users to cover) are recorded."""
    profiles, own_tags = own
    for method in ("tag_overlap", "mlp"):
        config = tune.grid(method).configs()[0]
        published = tune.inputs(linked_bench, config, "amazon_x", "train")
        mine = tune.inputs(linked_bench, config, "amazon_x", "train", profiles=profiles, tags=own_tags)
        assert "published_profiles/train" not in published
        assert mine["published_profiles/train"] == published["profiles/train"]
        assert mine["profiles/train"] == "own:" + profiles.digest("amazon_x", "train")
        assert mine["user_order/train"] == linked_bench.input_digest("amazon_x", "user_order", "train")
        assert ("user_order/train" in published) == (method == "mlp")


def test_cf_and_mlp_grids_set_exactly_the_method_settings():
    """An unknown setting (a typo) or a missing one is refused when the grid is made, for cf as for mlp."""
    for method, base in (("cf", SMALL_CF), ("mlp", SMALL_MLP)):
        with pytest.raises(InputError, match=f"^grid {method}: note is not a setting of {method}: use "):
            tune.Grid(method, {**base.axes, "note": ("a",)}, dict(base.fixed))
        with pytest.raises(InputError, match=f"^grid {method}: the setting seed is missing"):
            tune.Grid(method, dict(base.axes), {key: value for key, value in base.fixed.items() if key != "seed"})
    assert tune.Grid("popularity", {"note": ("a", "b")}).configs()  # no settings to check
    for base, axis, values in ((SMALL_CF, "max_interactions", (60, 150)), (SMALL_CF, "cap_users", ("table", "draw")),
                               (SMALL_MLP, "shuffle_pairs", (False, True))):
        fixed = {key: value for key, value in base.fixed.items() if key != axis}
        with pytest.raises(InputError, match=f"^grid {base.method}: {axis} cannot be an axis "):
            tune.Grid(base.method, {**base.axes, axis: values}, fixed)  # selection compares one set of inputs


def test_fit_records_the_grid_point(linked_bench, tmp_path):
    found = tune.Grid("popularity", {"note": ("a", "b")}, {"seed": 0})
    point = found.configs()[1]
    path = tune.fit(linked_bench, found, tune.Config("popularity", 0, dict(point.values)), "amazon_x", tmp_path / "s")
    assert json.loads(path.read_text())["grid_index"] == 1
    with pytest.raises(InputError, match="threads must be an integer >= 0"):
        tune.fit(linked_bench, found, point, "amazon_x", tmp_path / "t", threads=-1)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_outputs_are_refused(linked_bench, own, tmp_path):
    """Into a clone where git does not ignore, the download (also through a link in `out`) or the link output."""
    bench, grid = linked_bench, tune.grid("popularity")
    embedder = tags.Embedder(fakes.FakeEmbedder(), "fake/embedder", "r1", "c" * 40)
    (tmp_path / "grouped").mkdir()
    (tmp_path / "grouped" / grid.name).symlink_to(bench.root, target_is_directory=True)
    clone = fakes.make_clone(tmp_path / "clone", ["/runs/"])
    before = sorted(tmp_path.rglob("*"))
    for out, message in ((clone / "T", "not ignored by git"), (bench.root / "T", "inside the benchmark download"),
                         (bench.linked / "T", "inside the link output")):
        with pytest.raises(InputError, match=message):
            tags.derive(bench, "amazon_x", out, embedder, profiles=own[0])
    for out, predictions, named in ((bench.root / "study", False, "out .* "), (tmp_path / "grouped", False, ""),
                                    (tmp_path / "grouped", True, "")):
        with pytest.raises(InputError, match=named + "is inside the benchmark download"):
            tune.fit(bench, grid, grid.configs()[0], "amazon_x", out, save_predictions=predictions)
    assert sorted(tmp_path.rglob("*")) == before


# --- fit, select ---------------------------------------------------------------------------------------------------


def spy_tables(monkeypatch, bench):
    """The (table, split) pairs read from the download and the link output."""
    read = []
    table, linked = bench.table, bench._linked
    monkeypatch.setattr(bench, "table", lambda ds, name, split, columns=None: read.append((name, split)) or table(
        ds, name, split, columns=columns))
    monkeypatch.setattr(bench, "_linked", lambda ds, name, split, columns=None: read.append((name, split)) or linked(
        ds, name, split, columns=columns))
    return read


@pytest.mark.parametrize("found", [SMALL_CF, SMALL_MLP, tune.grid("popularity"), tune.grid("tag_overlap")],
                         ids=lambda found: found.name)
def test_train_fits_read_no_test_table(linked_bench, own, tmp_path, monkeypatch, found):
    pytest.importorskip("implicit")
    pytest.importorskip("sklearn")
    profiles, own_tags = own
    read = spy_tables(monkeypatch, linked_bench)
    tune.fit(linked_bench, found, found.configs()[0], "goodreads_x", tmp_path / "study", profiles=profiles,
             tags=own_tags)
    assert read and all(split != "test" for _, split in read), read


def test_fit_writes_one_result_and_resumes(linked_bench, tmp_path, monkeypatch):
    pytest.importorskip("implicit")
    out = tmp_path / "study"
    config = SMALL_CF.configs()[1]
    path = tune.fit(linked_bench, SMALL_CF, config, "amazon_x", out, save_predictions=True)
    assert path == out / "cf-120" / "amazon_x" / "train" / f"{config.id}.json"
    result = json.loads(path.read_text())
    assert result["kind"] == "tune-result" and result["config"] == dict(config.values)
    assert result["grid_index"] == 1 and result["split"] == "train" and result["ties"] == "average"
    assert set(result["inputs"]) == {"candidates/train", "history/train", "pool"}
    assert result["profiles"] is None and result["tags"] is None
    assert set(result["means"]) == set(tune.REPORT_METRICS) == set(result["summary"]) - {"n_users"}
    assert round(result["means"]["ndcg@10"], 6) == result["summary"]["ndcg@10"]["mean"]
    predictions = metrics.read_predictions(path.with_suffix(".parquet"))
    assert metrics.summarise(linked_bench.candidates("amazon_x", "train"), predictions,
                             metrics=tune.REPORT_METRICS) == result["summary"]
    monkeypatch.setattr(tune, "score", lambda *args, **kwargs: pytest.fail("a kept result is not scored again"))
    assert tune.fit(linked_bench, SMALL_CF, config, "amazon_x", out) == path
    with pytest.raises(InputError, match=r"\(ties differ\): use another --out"):
        tune.fit(linked_bench, SMALL_CF, config, "amazon_x", out, ties="numpy-2.3.5")
    with pytest.raises(InputError, match="is not a point of grid"):
        tune.fit(linked_bench, SMALL_CF, tune.grid("cf").configs()[0], "amazon_x", out)


def test_select_picks_the_best_and_breaks_ties_by_grid_order(linked_bench, tmp_path, monkeypatch):
    calls = []

    def scorer(bench, config, dataset, split, **kwargs):
        calls.append((config.index, split))
        candidates = bench.candidates(dataset, split)
        good = candidates.label.to_numpy(dtype=float)
        # configs 1 and 3 are perfect (a tie), the others random-like
        return candidates, good if config.index in (1, 3) else np.zeros(len(candidates)), {}

    monkeypatch.setattr(tune, "score", scorer)
    out = tmp_path / "study"
    configs = SMALL_CF.configs()
    tune.fit(linked_bench, SMALL_CF, configs[0], "amazon_x", out)
    with pytest.raises(InputError, match="3 of 4 configs of cf-120 on amazon_x have no train result"):
        tune.select(linked_bench, SMALL_CF, "amazon_x", out)
    partial = tune.select(linked_bench, SMALL_CF, "amazon_x", out, partial=True)
    assert partial["selected"]["grid_index"] == 0 and len(partial["missing"]) == 3
    for config in configs[1:]:
        tune.fit(linked_bench, SMALL_CF, config, "amazon_x", out)
    calls.clear()
    selected = tune.select(linked_bench, SMALL_CF, "amazon_x", out)
    assert selected["selected"]["grid_index"] == 1
    assert [row["grid_index"] for row in selected["ranking"]] == [1, 3, 0, 2]
    assert calls == [(1, "test")]  # one test fit, of the chosen config
    test = json.loads((out / "cf-120" / "amazon_x" / selected["test"]).read_text())
    assert test["split"] == "test" and test["config_id"] == configs[1].id and test["predictions"]["file"]
    assert json.loads((out / "cf-120" / "amazon_x" / "selected.json").read_text()) == selected
    calls.clear()
    assert tune.select(linked_bench, SMALL_CF, "amazon_x", out) == selected and calls == []  # the test result is kept
    other = tune.Grid("cf", {**SMALL_CF.axes, "factors": (4, 6, 8)}, dict(SMALL_CF.fixed))  # shares its points
    assert other.name == SMALL_CF.name and other.configs()[0].id == configs[0].id
    with pytest.raises(InputError, match="result of another grid"):
        tune.select(linked_bench, other, "amazon_x", out)
    # The order of the axes sets the grid indices, so the winner of a tie: the same points in another order are
    # another grid, whose results would otherwise be selected with other indices
    swapped = tune.Grid("cf", dict(reversed(SMALL_CF.axes.items())), dict(SMALL_CF.fixed))
    assert {config.id for config in swapped.configs()} == {config.id for config in configs}
    assert swapped.sha256() != SMALL_CF.sha256()
    for step in (lambda: tune.select(linked_bench, swapped, "amazon_x", out),
                 lambda: tune.fit(linked_bench, swapped, configs[1], "amazon_x", out)):
        with pytest.raises(InputError, match="another grid|other inputs or settings"):
            step()


def test_select_refuses_results_of_other_inputs(linked_bench, own, tmp_path, monkeypatch):
    profiles, own_tags = own
    out = tmp_path / "study"
    point = tune.grid("tag_overlap")
    tune.fit(linked_bench, point, point.configs()[0], "amazon_x", out, profiles=profiles, tags=own_tags)
    with pytest.raises(InputError, match="fitted on other inputs .*item_tags/train, profiles/train, "
                                         "published_profiles/train, user_order/train differ"):
        tune.select(linked_bench, point, "amazon_x", out)
    selected = tune.select(linked_bench, point, "amazon_x", out, profiles=profiles, tags=own_tags)
    test = json.loads((out / "tag_overlap" / "amazon_x" / selected["test"]).read_text())
    assert test["profiles"] == {"test": {"digest": "own:" + profiles.digest("amazon_x", "test"),
                                         "writer_model": "fake/own-writer", "missing": 0}}
    assert test["tags"]["embedder"] == "fake/embedder" and test["tags"]["k"] == tags.K


def test_results_of_another_revision_of_the_fitting_code_are_refused(linked_bench, tmp_path, monkeypatch):
    # After a change that raises the mlp code revision, its earlier results are neither kept by `fit`, selected by
    # `select`, nor collected next to rows of the current code
    monkeypatch.setattr(tune, "score", lambda bench, config, dataset, split, **kwargs: (
        bench.candidates(dataset, split), np.zeros(len(bench.candidates(dataset, split))), {}))
    out = tmp_path / "study"
    configs = SMALL_MLP.configs()
    paths = [tune.fit(linked_bench, SMALL_MLP, config, "amazon_x", out) for config in configs]
    tune.select(linked_bench, SMALL_MLP, "amazon_x", out)
    monkeypatch.setattr(tune, "REVISIONS", {**tune.REVISIONS, "mlp": tune.REVISIONS["mlp"] + 1})
    for config in configs:
        tune.fit(linked_bench, SMALL_MLP, config, "goodreads_x", out)
    tune.select(linked_bench, SMALL_MLP, "goodreads_x", out)
    refused = r"is not a result of this textprefbench's mlp code .*: fit and select again into another --out"
    for call in (lambda: tune.fit(linked_bench, SMALL_MLP, configs[1], "amazon_x", out),
                 lambda: tune.select(linked_bench, SMALL_MLP, "amazon_x", out),
                 lambda: tune.collect(linked_bench, out)):
        with pytest.raises(InputError, match=refused):
            call()
    paths[1].write_text(json.dumps({**json.loads(paths[1].read_text()), "inputs": None}))
    with pytest.raises(InputError, match=refused):
        tune.fit(linked_bench, SMALL_MLP, configs[1], "amazon_x", out)


def test_a_missing_or_changed_test_prediction_file_is_fitted_again(linked_bench, tmp_path, monkeypatch):
    out = tmp_path / "study"
    point = tune.grid("popularity")
    tune.fit(linked_bench, point, point.configs()[0], "amazon_x", out)
    selected = tune.select(linked_bench, point, "amazon_x", out)
    result = out / "popularity" / "amazon_x" / selected["test"]
    predictions = result.with_suffix(".parquet")
    kept = predictions.read_bytes()
    predictions.unlink()
    with pytest.raises(IntegrityError, match=r"are missing or differ .*: run `textprefbench tune select` for "
                                             r"popularity on amazon_x again"):
        tune.collect(linked_bench, out)
    assert tune.select(linked_bench, point, "amazon_x", out) == selected  # fitted again, not kept
    assert predictions.read_bytes() == kept and len(tune.collect(linked_bench, out)) == 1
    frame = metrics.read_predictions(predictions)
    frame.loc[0, "score"] += 1
    frame.to_parquet(predictions, index=False)
    assert tune.select(linked_bench, point, "amazon_x", out) == selected and predictions.read_bytes() == kept
    monkeypatch.setattr(tune, "score", lambda *args, **kwargs: pytest.fail("a complete test result is kept"))
    assert tune.select(linked_bench, point, "amazon_x", out) == selected


def test_collect_rows_record_the_selection(linked_bench, tmp_path, monkeypatch):
    def scorer(bench, config, dataset, split, **kwargs):
        candidates = bench.candidates(dataset, split)
        return candidates, candidates.label.to_numpy(dtype=float) * (config.index + 1), {}

    monkeypatch.setattr(tune, "score", scorer)
    out = tmp_path / "study"
    configs = SMALL_CF.configs()
    tune.fit(linked_bench, SMALL_CF, configs[0], "amazon_x", out)
    selected = tune.select(linked_bench, SMALL_CF, "amazon_x", out, metric="auc", partial=True)
    (row,) = tune.collect(linked_bench, out)
    assert row.settings["selection"] == {"metric": "auc", "n_configs": 4, "missing": [c.id for c in configs[1:]],
                                         "partial": True, "inputs_sha256": selected["inputs_sha256"]}
    assert tune.describe_selection(row.settings["selection"]) == "by auc, partial 1/4"
    for config in configs[1:]:
        tune.fit(linked_bench, SMALL_CF, config, "amazon_x", out)
    tune.select(linked_bench, SMALL_CF, "amazon_x", out)
    (row,) = tune.collect(linked_bench, out)
    assert row.settings["selection"]["metric"] == "ndcg@10" and row.settings["selection"]["partial"] is False
    assert tune.describe_selection(row.settings["selection"]) == ""
    baselines.save(tmp_path / "study.json", [row])
    saved = json.loads((tmp_path / "study.json").read_text())
    assert saved["cf-120"]["settings"]["amazon_x"]["selection"]["n_configs"] == 4


def test_select_takes_the_tie_mode_of_the_train_results(linked_bench, tmp_path):
    out = tmp_path / "study"
    point = tune.grid("popularity")
    tune.fit(linked_bench, point, point.configs()[0], "amazon_x", out, ties="numpy-2.3.5")
    selected = tune.select(linked_bench, point, "amazon_x", out)
    assert selected["ties"] == "numpy-2.3.5"
    assert json.loads((out / "popularity" / "amazon_x" / selected["test"]).read_text())["ties"] == "numpy-2.3.5"
    with pytest.raises(InputError, match="unknown selection metric"):
        tune.select(linked_bench, point, "amazon_x", out, metric="ndcg@5")


# --- collect -------------------------------------------------------------------------------------------------------


def test_collect_rows_are_the_study_file(linked_bench, tmp_path):
    out = tmp_path / "study"
    for method in ("popularity", "tag_overlap"):
        found = tune.grid(method)
        for dataset in linked_bench.datasets:
            tune.fit(linked_bench, found, found.configs()[0], dataset, out)
            tune.select(linked_bench, found, dataset, out)
    rows = tune.collect(linked_bench, out)
    assert [(row.method, row.dataset) for row in rows] == [("popularity", "amazon_x"), ("popularity", "goodreads_x"),
                                                           ("tag_overlap", "amazon_x"), ("tag_overlap", "goodreads_x")]
    for row in rows:
        assert row.result == baselines.score(linked_bench, row.method, row.dataset, "test").result | {
            "recall@10": row.result["recall@10"]}
        assert set(row.result) == {"n_users", *tune.REPORT_METRICS}
        assert row.settings["grid"] == row.method and row.settings["train"]["n_users"] == 12
    baselines.save(tmp_path / "study.json", rows)
    saved = json.loads((tmp_path / "study.json").read_text())
    assert saved["popularity"]["results"]["amazon_x"]["test"] == rows[0].result
    predictions = out / "popularity" / "amazon_x" / "test" / f"{tune.grid('popularity').configs()[0].id}.parquet"
    frame = metrics.read_predictions(predictions)
    frame.loc[0, "score"] += 1
    frame.to_parquet(predictions, index=False)
    with pytest.raises(IntegrityError, match="are missing or differ from the file the result recorded"):
        tune.collect(linked_bench, out)


def test_collect_scores_text_runs_with_the_report_metrics(linked_bench, tmp_path):
    out = tmp_path / "study"
    (out / "empty").mkdir(parents=True)
    candidates = linked_bench.candidates("amazon_x", "test")
    values = [round((k % 9) / 10, 1) for k in range(len(candidates))]
    write_run(data.Benchmark(linked_bench.root), tmp_path / "run", "amazon_x", values)
    rows = tune.collect(data.Benchmark(linked_bench.root), out, runs={"text_mine": tmp_path / "run"})
    assert [(row.method, row.dataset) for row in rows] == [("text_mine", "amazon_x")]
    assert rows[0].result == metrics.summarise(candidates, np.array(values), metrics=tune.REPORT_METRICS)
    for wrong in (tmp_path / "run" / "amazon_x", tmp_path / "empty"):  # one level too deep; no test split
        (tmp_path / "empty" / "amazon_x" / "train").mkdir(parents=True, exist_ok=True)
        with pytest.raises(InputError, match=rf"--runs text_mine={wrong} holds no <dataset>/test folder"):
            tune.collect(data.Benchmark(linked_bench.root), out, runs={"text_mine": wrong})


def test_collect_scores_text_runs_with_the_tie_mode_of_the_selections(linked_bench, tmp_path):
    """Text rows (heavily tied LLM scores) are scored with the study's tie mode; mixed tie modes are refused."""
    out = tmp_path / "study"
    point = tune.grid("popularity")
    tune.fit(linked_bench, point, point.configs()[0], "amazon_x", out, ties="numpy-2.3.5")
    tune.select(linked_bench, point, "amazon_x", out)
    candidates = linked_bench.candidates("amazon_x", "test")
    values = np.array([round((k % 9) / 10, 1) for k in range(len(candidates))])
    write_run(data.Benchmark(linked_bench.root), tmp_path / "run", "amazon_x", values.tolist())
    rows = tune.collect(data.Benchmark(linked_bench.root), out, runs={"text_mine": tmp_path / "run"})
    text = rows[-1]
    assert text.method == "text_mine" and text.settings["ties"] == "numpy-2.3.5" and text.rows == "study"
    assert text.result == metrics.summarise(candidates, values, metrics=tune.REPORT_METRICS, ties="numpy-2.3.5")
    assert text.result != metrics.summarise(candidates, values, metrics=tune.REPORT_METRICS)  # the modes differ here
    other = tune.grid("tag_overlap")
    tune.fit(linked_bench, other, other.configs()[0], "amazon_x", out)
    tune.select(linked_bench, other, "amazon_x", out)
    with pytest.raises(InputError, match=r"use different tie modes \(average, numpy-2.3.5\)"):
        tune.collect(linked_bench, out)


def test_study_rows_saved_in_two_calls_keep_one_tie_mode(linked_bench, tmp_path):
    """The study rows a file holds already count: rows of another tie mode are refused, the file left as it was."""
    path = tmp_path / "study.json"
    for ties, method in (("average", "popularity"), ("numpy-2.3.5", "tag_overlap")):
        out = tmp_path / ties
        point = tune.grid(method)
        tune.fit(linked_bench, point, point.configs()[0], "amazon_x", out, ties=ties)
        tune.select(linked_bench, point, "amazon_x", out)
        if ties == "average":
            baselines.save(path, tune.collect(linked_bench, out))
    saved = path.read_bytes()
    with pytest.raises(InputError, match=r"would hold study rows of the tie modes average, numpy-2.3.5"):
        baselines.save(path, tune.collect(linked_bench, out))
    assert path.read_bytes() == saved

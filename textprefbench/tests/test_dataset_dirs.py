"""The options for a dataset directory built from source data (`fakes.make_source_dir`): `--linked` naming the
directory itself, `tags --items catalogue`, and the tune options `--negatives-from catalogue`, `--heldout-positives`,
`--cap-users table` and `--matrix-order sorted`, each refused where its table is missing, and `--exclude-from-negatives`
and `--shuffle-pairs` (tests/equivalence/test_protocol.py compares their draws with the paper's)."""
import json

import fakes
import numpy as np
import pandas as pd
import pytest
from cli_fakes import textprefbench

from textprefbench import tags, tune
from textprefbench.data import Benchmark
from textprefbench.errors import InputError
from textprefbench.models import als, sampling


@pytest.fixture
def bench(source_dir):
    return Benchmark(source_dir, linked=source_dir)


@pytest.fixture
def baselines_extra():
    for module in ("scipy", "implicit", "sklearn"):
        pytest.importorskip(module)


def embedder():
    return tags.Embedder(fakes.FakeEmbedder(), "fake/embedder")


def pairs_of(frame):
    return set(map(tuple, frame[["user_id", "item_id"]].to_numpy().tolist()))


# --- --linked DIR = --data DIR ----------------------------------------------------------------------------------


def test_linked_names_the_dataset_directory(source_dir, bench, capsys, tmp_path):
    """The tables of a link output are read from the directory, checked by its MANIFEST.json."""
    assert bench.linked is None
    assert len(bench.item_text("amazon_x")) == len(bench.table("amazon_x", "catalogue", "items"))
    assert bench.inputs("amazon_x", "test", linked_items=True)["items"] == bench.input_digest(
        "amazon_x", "item_text", "items")
    data = ["--data", source_dir, "--linked", source_dir, "--backend", "stub", "--model", "stub", "--dataset",
            "goodreads_x"]
    code, _, err = textprefbench(capsys, "run", *data, "--out", tmp_path / "S", "--max-users", 3)
    assert code == 0, err
    saved = json.loads((tmp_path / "S" / "goodreads_x" / "test" / "run.json").read_text())
    assert saved["inputs"]["items"] == bench.input_digest("goodreads_x", "item_text", "items")
    code, _, err = textprefbench(capsys, "profile", *data, "--out", tmp_path / "P", "--max-users", 2, "--split",
                                 "train")
    assert code == 0, err
    code, out, err = textprefbench(capsys, "tune", "collect", "--data", source_dir, "--linked", source_dir, "--out",
                                   tmp_path / "O", "--runs", f"text_stub={tmp_path / 'S'}")
    assert code == 0 and "text_stub" in out, err


# --- tags --items catalogue ------------------------------------------------------------------------------------


def test_tags_of_the_catalogue(bench, tmp_path, fake_benchmark):
    tags.derive(bench, "amazon_x", tmp_path / "T", embedder(), items="catalogue")
    own = tags.TagSet(tmp_path / "T")
    catalogue = bench.table("amazon_x", "catalogue", "items").item_id
    for split in ("test", "train"):
        assert sorted(own.item_tags("amazon_x", split).index) == sorted(catalogue)
        assert own.provenance("amazon_x", split)["items"] == "catalogue"
        assert len(bench.item_tags("amazon_x", split, own=own)) == len(catalogue)  # more items than the items table
    with pytest.raises(InputError, match="--items catalogue tags the items of a catalogue table"):
        tags.pending(Benchmark(fake_benchmark), "amazon_x", tmp_path / "T2", embedder(), items="catalogue")


# --- tune options: training pairs and CF fits ----------------------------------------------------------------


def test_negatives_from_the_catalogue(bench, fake_benchmark):
    items, counts = sampling.negative_pool(bench, "amazon_x", "catalogue")
    catalogue = bench.table("amazon_x", "catalogue", "items")
    assert list(items) == catalogue.item_id.tolist() and counts.tolist() == catalogue.popularity.tolist()
    pairs = sampling.benchmark_training_pairs(bench, "amazon_x", "test", 5, seed=1, negatives_from="catalogue")
    negatives = pairs[pairs.label == 0].item_id
    extra = [item for item in catalogue.item_id if item not in set(bench.items("amazon_x").item_id)]
    assert negatives.isin(catalogue.item_id).all() and negatives.isin(extra).any()
    uniform = sampling.benchmark_training_pairs(bench, "amazon_x", "test", 5, seed=1, negatives_from="catalogue",
                                                sampling="random")
    # The extra items are the most popular ones: popularity-weighted draws pick them more often than uniform ones.
    assert negatives.isin(extra).sum() > uniform[uniform.label == 0].item_id.isin(extra).sum()
    with pytest.raises(InputError, match="--negatives-from catalogue reads the catalogue table"):
        sampling.benchmark_training_pairs(Benchmark(fake_benchmark), "amazon_x", "test", 5,
                                          negatives_from="catalogue")


def test_heldout_positives(bench, fake_benchmark):
    history = {split: pairs_of(bench.history("amazon_x", split)) for split in ("train", "test")}
    heldout = {split: pairs_of(bench.table("amazon_x", "heldout", split)) for split in ("train", "test")}
    test = sampling.benchmark_training_pairs(bench, "amazon_x", "test", 2, heldout_positives=True)
    assert pairs_of(test[test.label == 1]) == history["train"] | history["test"] | heldout["train"]
    assert not pairs_of(test[test.label == 0]) & (heldout["train"] | heldout["test"])
    train = sampling.benchmark_training_pairs(bench, "amazon_x", "train", 2, heldout_positives=True)
    assert pairs_of(train[train.label == 1]) == history["train"]
    assert not pairs_of(train[train.label == 0]) & heldout["train"]
    with pytest.raises(InputError, match="--heldout-positives reads the heldout table"):
        sampling.benchmark_training_pairs(Benchmark(fake_benchmark), "amazon_x", "test", 2, heldout_positives=True)


def test_mlp_needs_tags_of_the_catalogue(bench, tmp_path, baselines_extra):
    with pytest.raises(InputError, match="tags --items catalogue"):
        tune.score(bench, tune.grid("mlp", negatives_from="catalogue").configs()[0], "amazon_x", "train")
    tags.derive(bench, "amazon_x", tmp_path / "T", embedder(), items="catalogue")
    config = tune.grid("mlp", negatives_from="catalogue", heldout_positives=True).configs()[0]
    _, scores, settings = tune.score(bench, config, "amazon_x", "test", tags=tags.TagSet(tmp_path / "T"))
    assert np.isfinite(scores).all() and settings["n_pairs"] > 0


def test_cap_users_from_the_table(bench, fake_benchmark, baselines_extra):
    pool = bench.pool("amazon_x")
    users = als.cap_table_users(bench, "amazon_x", fakes.SOURCE_CAPS[0])
    assert list(users) == bench.table("amazon_x", "train_caps", f"n_train_interactions-{fakes.SOURCE_CAPS[0]}"
                                      ).user_id.tolist()
    settings = {"factors": 4, "regularization": 0.01, "alpha": 1.0, "iterations": 2,
                "max_interactions": fakes.SOURCE_CAPS[0], "seed": 0}
    candidates = bench.candidates("amazon_x", "test")
    _, n_rows = als.benchmark_scores(bench, "amazon_x", "test", candidates, cap_users="table", **settings)
    assert n_rows == int(pool.user_id.isin(users).sum())
    model, _ = als.pool_model(pool, users=users, **settings)
    assert set(model.items) == set(pool[pool.user_id.isin(users)].item_id)
    with pytest.raises(InputError, match="--cap-users table reads train_caps/n_train_interactions-"):
        als.cap_table_users(Benchmark(fake_benchmark), "amazon_x", fakes.SOURCE_CAPS[0])
    with pytest.raises(InputError, match="needs a training cap"):
        tune.grid("cf", max_interactions=None, cap_users="table")


def test_matrix_order_sorted(bench, baselines_extra):
    pool = bench.pool("amazon_x")
    settings = {"factors": 4, "regularization": 0.01, "alpha": 1.0, "iterations": 2, "max_interactions": None}
    model, _ = als.pool_model(pool, matrix_order="sorted", **settings)
    direct = als.fit(pool, users=pd.Index(sorted(set(pool.user_id))), items=pd.Index(sorted(set(pool.item_id))),
                     factors=4, iterations=2)
    assert list(model.items) == sorted(set(pool.item_id))
    np.testing.assert_array_equal(model.item_factors, direct.item_factors)
    appearance, _ = als.pool_model(pool, **settings)
    assert list(appearance.items) != list(model.items)


def test_options_keep_the_default_grids():
    """An option at its default is not recorded: the config ids and grid digests stay those without it."""
    for method in tune.METHODS:
        plain = tune.grid(method)
        same = tune.grid(method, cap_users="draw", matrix_order="appearance", negatives_from="items",
                         heldout_positives=False, exclude_from_negatives="candidates", shuffle_pairs=False)
        assert same.sha256() == plain.sha256() and [c.id for c in same.configs()] == [c.id for c in plain.configs()]
    assert tune.grid("cf", cap_users="table").fixed["cap_users"] == "table"
    assert tune.grid("mlp", exclude_from_negatives="interactions", shuffle_pairs=True).fixed == {
        "seed": 0, "exclude_from_negatives": "interactions", "shuffle_pairs": True}
    assert "negatives_from" not in tune.grid("cf", negatives_from="catalogue").fixed  # not a cf option
    with pytest.raises(InputError, match="matrix_order must be one of"):
        tune.grid("cf", matrix_order="random")


# --- tune options on the command line -------------------------------------------------------------------------


def test_tune_commands_carry_the_options(source_dir, capsys, tmp_path, baselines_extra):
    """`tune grid` writes the options into each fit command; `tune select` without them names them; a download
    without the tables refuses them before any fit."""
    data = ["--data", source_dir, "--linked", source_dir, "--dataset", "amazon_x", "--out", tmp_path / "O"]
    options = ["--seed", "123", "--cap-users", "table", "--matrix-order", "sorted", "--max-interactions",
               str(fakes.SOURCE_CAPS[0])]
    code, out, err = textprefbench(capsys, "tune", "grid", *data, "--method", "cf_default", *options)
    assert code == 0, err
    (command,) = out.splitlines()
    (config,) = tune.grid("cf_default", max_interactions=fakes.SOURCE_CAPS[0], seed=123, cap_users="table",
                          matrix_order="sorted").configs()
    assert command.endswith(f"--seed 123 --cap-users table --matrix-order sorted --config {config.id}")
    code, _, err = textprefbench(capsys, *command.split()[1:])
    assert code == 0, err
    code, _, err = textprefbench(capsys, "tune", "select", *data, "--method", "cf_default", "--seed", "123",
                                 "--max-interactions", str(fakes.SOURCE_CAPS[0]))
    assert code == 2 and "--cap-users, --matrix-order differ" in err
    code, out, err = textprefbench(capsys, "tune", "select", *data, "--method", "cf_default", *options)
    assert code == 0 and "cap_users table" in out, err
    mlp = ["tune", "grid", "--data", source_dir, "--dataset", "amazon_x", "--out", tmp_path / "O2", "--method", "mlp",
           "--heldout-positives", "--negatives-from", "catalogue", "--exclude-from-negatives", "interactions",
           "--shuffle-pairs"]
    code, out, err = textprefbench(capsys, *mlp)  # the published item tags do not tag the whole catalogue
    assert code == 2 and not out and "tags --items catalogue" in err
    tags.derive(Benchmark(source_dir), "amazon_x", tmp_path / "T", embedder(), items="catalogue")
    code, out, err = textprefbench(capsys, *mlp, "--tags", tmp_path / "T")
    assert code == 0, err
    flags = "--negatives-from catalogue --heldout-positives --exclude-from-negatives interactions --shuffle-pairs"
    assert out and all(flags in line for line in out.splitlines())
    download = source_dir.parent / "bench"  # the download the directory was made from: no heldout table
    code, _, err = textprefbench(capsys, "tune", "fit", "--data", download, "--dataset", "amazon_x", "--out",
                                 tmp_path / "O3", "--method", "mlp", "--heldout-positives", "--all")
    assert code == 2 and "--heldout-positives reads the table heldout/train" in err

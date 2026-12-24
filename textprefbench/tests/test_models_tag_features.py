"""Tag spaces, binary encodings and the pair features [u * v, |u - v|] (= categorical_mlp.TagFeatures)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import _hf_baselines
import numpy as np
import pandas as pd
import pytest

from textprefbench import data
from textprefbench.errors import InputError
from textprefbench.models import tag_features

pytest.importorskip("scipy")


def test_space_is_sorted_and_skips_missing_lists():
    space = tag_features.TagSpace.build(pd.Series([["zeta", "alpha"], None, []]), pd.Series([["mu"], np.nan]))
    assert space.tags == ("alpha", "mu", "zeta")
    assert dict(space.column) == {"alpha": 0, "mu": 1, "zeta": 2}
    with pytest.raises(TypeError):
        space.column["new"] = 3  # read only


def test_space_with_clusters():
    clusters = {"dark": "gloomy", "grim": "gloomy", "fun": "light"}
    space = tag_features.TagSpace.build(pd.Series([["dark", "fun", "solo"], ["grim"]]), clusters=clusters)
    assert space.tags == ("gloomy", "light", "solo")
    assert dict(space.column) == {"dark": 0, "fun": 1, "grim": 0, "solo": 2}
    encoded = tag_features.encode(["u"], [["dark", "grim"]], space)
    np.testing.assert_array_equal(encoded.matrix.toarray(), [[1, 0, 0]])  # binary, also within a cluster
    with pytest.raises(InputError, match="rename the cluster"):
        tag_features.TagSpace.build(pd.Series([["dark", "gloomy"]]), clusters={"dark": "gloomy"})
    with pytest.raises(InputError, match="cluster names"):
        tag_features.TagSpace.build(pd.Series([["dark", "fun"]]), clusters={"dark": 0})


def test_encode_rows_and_checks():
    space = tag_features.TagSpace.build(pd.Series([["a", "b", "c"]]))
    encoded = tag_features.encode(pd.Series(["x", "y"]), pd.Series([["c", "a", "a", "unseen"], []]), space)
    assert list(encoded.ids) == ["x", "y"]
    np.testing.assert_array_equal(encoded.matrix.toarray(), [[1, 0, 1], [0, 0, 0]])
    assert encoded.matrix.dtype == np.float32 and encoded.matrix.has_sorted_indices
    with pytest.raises(InputError, match="unique"):
        tag_features.encode(["x", "x"], [["a"], ["b"]], space)
    with pytest.raises(InputError, match="one list per id"):
        tag_features.encode(["x"], [["a"], ["b"]], space)
    with pytest.raises(InputError, match="lists of strings"):
        tag_features.encode(["x"], ["a"], space)


def test_pair_features_layout():
    space = tag_features.TagSpace.build(pd.Series([["a", "b", "c"]]))
    users = tag_features.encode(["u1", "u2"], [["a", "b"], ["c"]], space)
    items = tag_features.encode(["i1", "i2"], [["b", "c"], []], space)
    pairs = pd.DataFrame({"user_id": ["u1", "u2", "u1"], "item_id": ["i1", "i1", "i2"]})
    X = tag_features.pair_features(users, items, pairs)
    np.testing.assert_array_equal(X.toarray(), [[0, 1, 0, 1, 0, 1], [0, 0, 1, 0, 1, 0], [0, 0, 0, 1, 1, 0]])
    assert X.format == "csr" and X.dtype == np.float32
    with pytest.raises(InputError, match="unknown item 'i9'"):
        tag_features.pair_features(users, items, pairs.assign(item_id="i9"))


HASHSEED = r'''
import json, sys
import pandas as pd
from textprefbench.models import tag_features
tags = [["tag %d" % ((7 * k + j) % 50) for j in range(5)] for k in range(40)]
space = tag_features.TagSpace.build(pd.Series(tags))
encoded = tag_features.encode(["u%d" % k for k in range(40)], tags, space)
print(json.dumps([list(space.tags), encoded.matrix.indices.tolist()]))
'''


def test_columns_same_under_two_hashseeds():
    """No set order reaches the features."""
    source = str(Path(tag_features.__file__).resolve().parents[2])
    outputs = []
    for seed in ("0", "1"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": source}
        done = subprocess.run([sys.executable, "-c", HASHSEED], capture_output=True, text=True, env=env, timeout=120)
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout))
    assert outputs[0] == outputs[1]


def test_benchmark_features(fake_benchmark):
    bench = data.Benchmark(fake_benchmark)
    space, users, items = tag_features.benchmark_features(bench, "amazon_x", "test")
    profiles = [bench.profiles("amazon_x", split).user_id.tolist() for split in ("train", "test")]
    assert list(users.ids) == profiles[0] + profiles[1]
    assert list(items.ids) == bench.item_tags("amazon_x", "test").index.tolist()
    assert list(space.tags) == sorted(space.tags)
    _, train_users, _ = tag_features.benchmark_features(bench, "amazon_x", "train")
    assert list(train_users.ids) == profiles[0]


def same(ours, theirs):
    """The same CSR arrays, entry order included (it sets the summation order of the MLP)."""
    np.testing.assert_array_equal(ours.indptr, theirs["indptr"])
    np.testing.assert_array_equal(ours.indices, theirs["indices"])
    np.testing.assert_array_equal(ours.data, theirs["data"])
    assert list(ours.shape) == theirs["shape"]


@pytest.mark.benchmark
def test_features_equal_categorical_mlp_script(benchmark_root, fake_benchmark, tmp_path):
    from textprefbench.models import sampling

    code = _hf_baselines.hf_code(benchmark_root)
    bench = data.Benchmark(fake_benchmark)
    jobs = [{"kind": "features", "dataset": ds, "split": split} for ds in bench.datasets for split in ("test", "train")]
    for job, expected in zip(jobs, _hf_baselines.run(code, fake_benchmark, jobs, tmp_path)):
        _, users, items = tag_features.benchmark_features(bench, job["dataset"], job["split"])
        assert list(users.ids) == expected["users"] and list(items.ids) == expected["items"]
        same(users.matrix, expected["U"])
        same(items.matrix, expected["V"])
        pairs = sampling.benchmark_training_pairs(bench, job["dataset"], job["split"], 2, 0)
        X = tag_features.pair_features(users, items, pairs)
        same(X, expected["X"])


def test_benchmark_features_with_own_profiles_and_tags(fake_benchmark_copy, tmp_path):
    import fakes

    from textprefbench import tags
    from textprefbench.llm.profiles import ProfileSet

    bench = data.Benchmark(fake_benchmark_copy, linked=fakes.reference_link_output(fake_benchmark_copy))
    own = ProfileSet(fakes.write_own_profiles(bench, tmp_path / "profiles"))
    embedder = tags.Embedder(fakes.FakeEmbedder(), "fake/embedder")
    tags.derive(bench, "amazon_x", tmp_path / "tags", embedder, profiles=own)
    own_tags = tags.TagSet(tmp_path / "tags")
    space, users, items = tag_features.benchmark_features(bench, "amazon_x", "test", profiles=own, tags=own_tags)
    assert "own taste 0" in space.tags and "theme 05" not in space.tags  # the own vocabulary
    assert set(users.ids) == {*bench.user_order("amazon_x", "train"), *bench.user_order("amazon_x", "test")}
    assert list(items.ids) == own_tags.item_tags("amazon_x", "test").index.tolist()
    with pytest.raises(InputError, match="own profiles need own item tags"):
        tag_features.benchmark_features(bench, "amazon_x", "test", profiles=own)
    with pytest.raises(InputError, match="were derived from other profiles than the published profiles"):
        tag_features.benchmark_features(bench, "amazon_x", "test", tags=own_tags)
    other = ProfileSet(fakes.write_own_profiles(bench, tmp_path / "other", writer="fake/other"))
    with pytest.raises(InputError, match="derived from other profiles than own profiles in"):
        tag_features.benchmark_features(bench, "amazon_x", "test", profiles=other, tags=own_tags)
    # Users without an own profile: refused, or (allow_missing) a row without tags.
    fewer = ProfileSet(fakes.write_own_profiles(bench, tmp_path / "fewer", drop=1))
    with pytest.raises(InputError, match="own profiles cover 11 of 12 users"):
        tag_features.user_tags(bench, "amazon_x", "test", profiles=fewer)
    found = tag_features.user_tags(bench, "amazon_x", "test", profiles=fewer, allow_missing=True)
    assert len(found) == 12 and found[bench.user_order("amazon_x", "test")[-1]] == []

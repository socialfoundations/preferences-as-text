"""Sampling and shards on the real download equal the benchmark's script and the old vLLM runner."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from textprefbench import data, datasets
from textprefbench.errors import InputError

pytestmark = pytest.mark.benchmark
SIZES = (1, 5, 100, None)
# baselines/text_llm.py of the download and the files it imports (fetched if not on disk; checked)
HF_SCRIPTS = ("baselines/text_llm.py", "baselines/common.py", "evaluate.py")
# Runs baselines/text_llm.py, loaded by file path, with canned scores (--stub, no network) for each case, and
# prints the digest of its (user_id, item_id) rows. In a subprocess (no bytecode written into the download): its
# `common` puts the download on sys.path.
HF_SCRIPT = """
import contextlib, hashlib, importlib.util, io, json, sys, tempfile
from pathlib import Path
import pandas as pd
root, cases = Path(sys.argv[1]), json.loads(sys.argv[2])
sys.path.insert(0, str(root / "baselines"))  # its `from common import ...`, as when it runs as a script
spec = importlib.util.spec_from_file_location("_tpb_hf_text_llm", root / "baselines" / "text_llm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = {}
with tempfile.TemporaryDirectory() as folder:
    for k, (dataset, split, n) in enumerate(cases):
        path = Path(folder) / f"{k}.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            module.main([dataset, "--split", split, "--max-users", str(n), "--stub", "--out", str(path)])
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)[["user_id", "item_id"]].values.tolist()
        out[f"{dataset}/{split}/{n}"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
print(json.dumps(out))
"""


@pytest.fixture(scope="module")
def bench(benchmark_root):
    return data.Benchmark(benchmark_root)


def hf_candidates(root, dataset, split, max_users):
    """baselines/text_llm.py: the candidates of the sampled users, in file order."""
    candidates = pd.read_parquet(root / datasets.table_path(dataset, "candidates", split))
    profiles = pd.read_parquet(root / datasets.table_path(dataset, "profiles", split))
    profiles = profiles.set_index("user_id").profile_text  # HF: verify_integrity=True (deprecated in pandas 3)
    assert profiles.index.is_unique
    if max_users is not None:
        users = profiles.index.to_numpy()[np.load(root / datasets.user_order_path(dataset, split), allow_pickle=False)]
        sample = np.random.RandomState(0).permutation(users)[:max_users]
        candidates = candidates[candidates.user_id.isin(sample)]
    return candidates.reset_index(drop=True)


def pairs_digest(frame: pd.DataFrame) -> str:
    rows = [list(map(str, row)) for row in frame.itertuples(index=False)]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def required() -> bool:
    """Whether TEXTPREFBENCH_REQUIRE names the benchmark resource (as tests/conftest.py reads it)."""
    names = {name.strip() for name in os.environ.get("TEXTPREFBENCH_REQUIRE", "").split(",")}
    return bool(names & {"1", "benchmark"})


def test_matches_hf_script(bench, tmp_path):
    """baselines/text_llm.py itself (--stub) picks the pairs of `candidates(max_users=n)`, in the same order."""
    try:
        for rel in HF_SCRIPTS:
            bench.file(rel)
    except InputError as error:
        (pytest.fail if required() else pytest.skip)(f"the benchmark scripts are not available: {error}")
    cases = [(dataset, split, n) for dataset in datasets.DATASETS for split in datasets.SPLITS
             for n in SIZES if n is not None]
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    result = subprocess.run([sys.executable, "-I", "-B", "-c", HF_SCRIPT, str(bench.root), json.dumps(cases)],
                            capture_output=True, text=True, env=env, check=True, cwd=tmp_path, timeout=900)
    hf = json.loads(result.stdout.splitlines()[-1])
    assert len(hf) == len(cases)
    for dataset, split, n in cases:
        ours = bench.candidates(dataset, split, max_users=n)[["user_id", "item_id"]]
        assert pairs_digest(ours) == hf[f"{dataset}/{split}/{n}"], (dataset, split, n)


def test_matches_hf_and_runner(bench, benchmark_root):
    """The sampling of baselines/text_llm.py replayed (labels included, and every user)."""
    for dataset in datasets.DATASETS:
        for split in datasets.SPLITS:
            for n in SIZES:
                ours = bench.candidates(dataset, split, max_users=n)
                pd.testing.assert_frame_equal(ours, hf_candidates(benchmark_root, dataset, split, n))
                assert ours.user_id.nunique() == (n if n is not None else len(bench.profiles(dataset, split)))


@pytest.mark.equivalence
def test_matches_old_runner(bench, benchmark_root, old_code):
    """prefs_bench 0.3.0 (run in a subprocess from the tag): candidates and shards for every size."""
    script = """
import hashlib, json, sys
from prefs_bench.benchmark import Benchmark
b = Benchmark(sys.argv[1])
out = {}
for ds in b.datasets:
    for split in ("test", "train"):
        for n in (1, 5, 100, None):
            pairs = b.pairs(ds, split, n, 3 if n != 1 else 1)
            rows = [list(map(str, r)) for r in pairs.itertuples(index=False)]
            out[f"{ds}/{split}/{n}"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
print(json.dumps(out))
"""
    env = {**os.environ, "PYTHONPATH": str(old_code / "benchmark_runner"), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", script, str(benchmark_root)], capture_output=True, text=True,
                            env=env, check=True, cwd=old_code)
    runner = json.loads(result.stdout)
    assert len(runner) == len(datasets.DATASETS) * 2 * len(SIZES)
    for key, digest in runner.items():
        dataset, split, n = key.split("/")
        max_users = None if n == "None" else int(n)
        ours = bench.pairs(dataset, split, max_users=max_users, shards=3 if max_users != 1 else 1)
        assert pairs_digest(ours) == digest, key


def test_first_100_are_luna_users(bench, benchmark_root):
    for dataset in datasets.DATASETS:
        if not (benchmark_root / f"predictions/{dataset}/luna.parquet").is_file() and bench.revision is None:
            pytest.skip("the download has no baselines part")
        sample = set(bench.sample_users(dataset, "test", 100))
        for name in ("luna", "luna_hub"):
            assert set(bench.predictions(dataset, name).user_id) == sample, (dataset, name)

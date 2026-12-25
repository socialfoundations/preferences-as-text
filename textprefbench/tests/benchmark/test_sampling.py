"""Sampling and shards on the real download equal the benchmark's script and the old vLLM runner."""
import hashlib
import json
import os
import subprocess
import sys

import _hf_baselines
import pandas as pd
import pytest

from textprefbench import datasets

pytestmark = pytest.mark.benchmark
SIZES = (1, 5, 100, None)
# The digest of the (user_id, item_id) rows of baselines/text_llm.py with canned scores (--stub, no network).
STUB_ROWS = """
for dataset, split, n in cases:
    path = folder / f"{dataset}-{split}-{n}.csv"
    with contextlib.redirect_stdout(io.StringIO()):
        module.main([dataset, "--split", split, "--max-users", str(n), "--stub", "--out", str(path)])
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)[["user_id", "item_id"]].values.tolist()
    out[f"{dataset}/{split}/{n}"] = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
"""


def pairs_digest(frame: pd.DataFrame) -> str:
    rows = [list(map(str, row)) for row in frame.itertuples(index=False)]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def test_matches_hf_script(bench, tmp_path):
    """baselines/text_llm.py itself (--stub) picks the pairs of `candidates(max_users=n)`, in the same order."""
    cases = [(dataset, split, n or "all") for dataset in datasets.DATASETS for split in datasets.SPLITS for n in SIZES]
    hf = _hf_baselines.run_text_llm(bench, tmp_path, STUB_ROWS, cases)
    assert len(hf) == len(cases)
    for dataset, split, n in cases:
        ours = bench.candidates(dataset, split, max_users=None if n == "all" else n)[["user_id", "item_id"]]
        assert pairs_digest(ours) == hf[f"{dataset}/{split}/{n}"], (dataset, split, n)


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

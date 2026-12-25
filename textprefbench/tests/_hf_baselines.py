"""Run the benchmark's own baseline scripts (baselines/*.py of a Hugging Face download) on a synthetic download, in
a subprocess: they put their folder on sys.path and their module names (`als`, `common`, `evaluate`) would clash
with ours. Used by the model tests to check the ports output for output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = ("common", "als", "categorical_mlp", "item_als", "simple_baselines")  # imported by SCRIPT
# baselines/text_llm.py of the download and the files it imports (fetched if not on disk; checked)
HF_SCRIPTS = ("baselines/text_llm.py", "baselines/common.py", "evaluate.py")

SCRIPT = r'''
import argparse, json, sys
from pathlib import Path

import numpy as np

code, data, out, jobs = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4])
sys.path.insert(0, str(Path(code) / "baselines"))
import common  # noqa: E402
common.ROOT = str(data)
common.LOCAL_RESULTS = str(out.with_suffix(".results.json"))
import als, categorical_mlp, item_als, simple_baselines  # noqa: E402
for module in (als, categorical_mlp):
    module.ROOT = str(data)


def matrix(m):
    return {"data": m.data.astype(float).tolist(), "indices": m.indices.tolist(), "indptr": m.indptr.tolist(),
            "shape": list(m.shape)}


results = []
for job in jobs:
    kind, ds = job["kind"], job["dataset"]
    if kind == "pairs":
        pairs = categorical_mlp.training_pairs(ds, job["split"], job["npp"], job["seed"])
        results.append({"user_id": pairs.user_id.tolist(), "item_id": pairs.item_id.tolist(),
                        "label": pairs.label.tolist()})
    elif kind == "features":
        features = categorical_mlp.TagFeatures(ds, job["split"])
        pairs = categorical_mlp.training_pairs(ds, job["split"], 2, 0)
        results.append({"users": list(features.users), "items": list(features.items), "U": matrix(features.U),
                        "V": matrix(features.V), "X": matrix(features(pairs))})
    elif kind == "mlp":
        categorical_mlp.DATASETS = list(categorical_mlp.DATASETS) + [ds]
        categorical_mlp.PAPER_SETTINGS[ds] = (job["alpha"], job["npp"])
        candidates, scores, settings = categorical_mlp.fit_and_score(ds, job["split"], seed=job["seed"])
        results.append({"scores": scores.astype(float).tolist(), "settings": settings})
    elif kind == "als":
        candidates = common.read(ds, "candidates", job["split"])
        results.append({"scores": als.score(ds, candidates, job["alpha"]).astype(float).tolist()})
    elif kind == "item_als":
        args = argparse.Namespace(smoke=False, alpha=job["alpha"], seed=job["seed"], threads=job["threads"],
                                  predictions=out.parent / "item_als")
        item_als.run(ds, args)
        method = "item_als" if job["alpha"] == 1 else "item_als_alpha40"
        import pandas as pd
        results.append({split: pd.read_parquet(args.predictions / method / ds / f"{split}.parquet").score.tolist()
                        for split in common.SPLITS})
    elif kind == "simple":
        sys.argv = ["simple_baselines.py", ds]
        simple_baselines.main()
        results.append(json.loads(Path(common.LOCAL_RESULTS).read_text()))
    else:
        raise ValueError(kind)
out.write_text(json.dumps(results))
'''


def hf_code(benchmark_root: Path, scripts: tuple[str, ...] = SCRIPTS) -> Path:
    """The download's evaluate.py and baseline scripts `scripts` (of baselines/), else _unavailable."""
    needed = [benchmark_root / "evaluate.py"] + [benchmark_root / "baselines" / f"{name}.py" for name in scripts]
    if missing := [path.relative_to(benchmark_root).as_posix() for path in needed if not path.is_file()]:
        _unavailable(f"{benchmark_root} has no {', '.join(missing)} to compare with: download them "
                     "(huggingface_hub allow_patterns 'baselines/*.py', 'evaluate.py')")
    return benchmark_root


# The prelude of run_text_llm: loads the download's baselines/text_llm.py as `module` by file path, with its folder
# on sys.path (its `from common import ...`, as when it runs as a script); the body fills `out` from `cases`.
TEXT_LLM = """
import contextlib, hashlib, importlib.util, io, json, sys
from pathlib import Path
import pandas as pd
root, cases, folder = Path(sys.argv[1]), json.loads(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(root / "baselines"))
spec = importlib.util.spec_from_file_location("_tpb_hf_text_llm", root / "baselines" / "text_llm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = {}
"""


def run_text_llm(bench, tmp: Path, body: str, cases: list) -> dict:
    """The `out` that `body` fills after TEXT_LLM, in a subprocess that writes nothing into the download (`-I -B`,
    cwd and TMPDIR `tmp`); _unavailable without HF_SCRIPTS."""
    from textprefbench.errors import InputError

    try:
        for rel in HF_SCRIPTS:
            bench.file(rel)
    except InputError as error:
        _unavailable(f"the benchmark scripts are not available: {error}")
    script = TEXT_LLM + body + "\nprint(json.dumps(out))\n"
    done = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(bench.root), json.dumps(cases), str(tmp)],
                          capture_output=True, text=True, env={**os.environ, "TMPDIR": str(tmp)}, cwd=tmp,
                          timeout=1800)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _unavailable(message: str) -> None:
    """A skip, or a failure when TEXTPREFBENCH_REQUIRE names the benchmark resource (directly or as `1`), as read by
    conftest.required (not imported: pytest may load several conftest modules under that name)."""
    if {name.strip() for name in os.environ.get("TEXTPREFBENCH_REQUIRE", "").split(",")} & {"benchmark", "1"}:
        pytest.fail(message, pytrace=False)
    pytest.skip(message)


def run(code: Path, data: Path, jobs: list[dict], tmp: Path) -> list:
    """Results of the jobs (see SCRIPT) from the scripts of `code` reading the synthetic download `data`."""
    out = tmp / "hf_out.json"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}  # as baselines/item_als.py sets
    done = subprocess.run([sys.executable, "-I", "-c", SCRIPT, str(code), str(data), str(out), json.dumps(jobs)],
                          capture_output=True, text=True, cwd=tmp, timeout=600, env=env)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(out.read_text())

"""On the real download, the scoring prompts equal those of the benchmark's own baselines/text_llm.py (loaded by
file path in a subprocess, nothing written into the download): the PROMPTS table, and `user_message` for every
candidate pair of the 100 sampled users of each dataset and split, built from the download's profiles and item
descriptions."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from textprefbench import data, datasets
from textprefbench.errors import InputError
from textprefbench.text import prompts

pytestmark = pytest.mark.benchmark
USERS = 100
HF_SCRIPTS = ("baselines/text_llm.py", "baselines/common.py", "evaluate.py")
# For each (dataset, split) of the pairs file: the digest of text_llm.user_message over the pairs, in order, from
# its own tables (common.read, load_items); and the PROMPTS table.
HF_SCRIPT = """
import hashlib, importlib.util, json, sys
from pathlib import Path
root, pairs = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
sys.path.insert(0, str(root / "baselines"))  # its `from common import ...`, as when it runs as a script
spec = importlib.util.spec_from_file_location("_tpb_hf_text_llm", root / "baselines" / "text_llm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
out = {"prompts": module.PROMPTS, "messages": {}}
for key, rows in pairs.items():
    dataset, split = key.split("/")
    profiles = module.read(dataset, "profiles", split).set_index("user_id").profile_text
    items = module.load_items(dataset, None)
    digest = hashlib.sha256()
    for user, item in rows:
        digest.update(module.user_message(dataset, profiles[user], items[item]).encode() + b"\\0")
    out["messages"][key] = digest.hexdigest()
print(json.dumps(out))
"""


def required() -> bool:
    """Whether TEXTPREFBENCH_REQUIRE names the benchmark resource (as tests/conftest.py reads it; not imported from
    there: pytest may load several conftest modules under that name)."""
    names = {name.strip() for name in os.environ.get("TEXTPREFBENCH_REQUIRE", "").split(",")}
    return bool(names & {"1", "benchmark"})


@pytest.fixture(scope="module")
def bench(benchmark_root: Path) -> data.Benchmark:
    return data.Benchmark(benchmark_root)


def test_user_message_every_pair_of_100_users(bench: data.Benchmark, tmp_path: Path):
    try:
        for rel in HF_SCRIPTS:
            bench.file(rel)
    except InputError as error:
        (pytest.fail if required() else pytest.skip)(f"the benchmark scripts are not available: {error}")
    pairs, ours = {}, {}
    for dataset in datasets.DATASETS:
        items = bench.item_descriptions(dataset)
        for split in datasets.SPLITS:
            candidates = bench.candidates(dataset, split, max_users=USERS)
            profiles = bench.profiles(dataset, split).set_index("user_id").profile_text
            key = f"{dataset}/{split}"
            pairs[key] = candidates[["user_id", "item_id"]].values.tolist()
            digest = hashlib.sha256()
            for user, item in pairs[key]:
                digest.update(prompts.user_message(dataset, profiles[user], items[item]).encode() + b"\0")
            ours[key] = digest.hexdigest()
            assert candidates.user_id.nunique() == USERS, key
    (tmp_path / "pairs.json").write_text(json.dumps(pairs))
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    found = subprocess.run([sys.executable, "-I", "-B", "-c", HF_SCRIPT, str(bench.root), str(tmp_path / "pairs.json")],
                           capture_output=True, text=True, env=env, check=True, cwd=tmp_path, timeout=900)
    hf = json.loads(found.stdout.strip().splitlines()[-1])
    assert hf["messages"] == ours
    for source, (system, profile_header, item_header, question) in hf["prompts"].items():
        assert prompts.SCORING[source] == prompts.ScoringPrompt(system, profile_header, item_header, question)
    assert sorted(hf["prompts"]) == sorted(prompts.SCORING)

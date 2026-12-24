"""Golden test of the paper's evaluation path on a tiny Goodreads fixture DB.

Builds the dataset directory of the paper protocol (`llms_for_md.protocol.build_dataset`) from the fixture DB of
``tests/_goodreads_fixtures.py``, evaluates collaborative filtering (with and without a cap on the training
interactions) and the popularity baseline with `llms_for_md.pipeline.eval_artifacts.evaluate`, and compares eval
stats, output file names and predictions with the recorded golden.

The golden was regenerated through this path from the paper's golden (tests/golden at the tag paper-reproduction):
every metric, prediction, candidate set, profile count, model setting and matrix shape is unchanged; only the
fields that described the old objects changed (`test_numeric_fields_equal_the_paper_golden` compares the two).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import _goodreads_fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = REPO_ROOT / "tests" / "golden" / "goodreads_eval_default_path.json"
# implicit's ALS runs in float32 through OpenBLAS, and its outputs depend on which CPU kernels OpenBLAS picks
# (AVX-512 or AVX2: scores differ by up to 1e-4 and the tiny fixture's rankings, AUC and cross-entropy shift), not
# on the thread count. The base golden holds the AVX-512 values; the Haswell file holds the AVX2 values of the leaves
# that differ.
GOLDEN_HASWELL_PATH = REPO_ROOT / "tests" / "golden" / "goodreads_eval_default_path.openblas-haswell.json"
GOLDEN_BY_BLAS_KERNEL: dict[tuple[str, str], Path | None] = {
    ("openblas", "SkylakeX"): None,  # the base golden as is
    ("openblas", "Haswell"): GOLDEN_HASWELL_PATH,
    ("openblas", "Zen"): GOLDEN_HASWELL_PATH,  # OpenBLAS runs its Haswell kernels on AMD Zen
}
# Outputs of the CF scenarios that come from the ALS factors (all other leaves are kernel-independent).
ALS_OUTPUTS = {("eval_stats", "eval_metrics"), ("eval_stats", "user_wise_metrics"),
               ("predictions", "score"), ("predictions", "confidence"), ("predictions", "class_pred")}
# The popularity scores are min-max scaled float32 np.log1p values of the item counts, and float32 log1p is not
# the same on every platform (numpy calls libm's log1pf, or its SVML kernel on AVX-512 CPUs). The golden holds the
# values of glibc 2.35, whose log1p(6) is one float32 ulp above the correctly rounded value; other platforms return
# the correctly rounded one, which moves scores by up to 1.8e-7 and the cross-entropy by 7e-9 relative. The leaves
# of the popularity run computed from these scores are therefore compared to 1e-6 (about 8 float32 eps; one ulp on
# each of the fixture's ten log1p values moves a score by at most 5.4e-7 and a per-user cross-entropy by at most
# 8.1e-7; two ulps on each would exceed it). Its rank-based leaves and class_pred stay exact, as do all leaves of
# the other runs.
# What this gives up: a change of the popularity scoring from float32 to float64 (scores move by up to 1.9e-7) is
# not caught for this run. What it does not cover: the first test user has three candidates whose score is
# exactly 0.5 (counts min 3, max 8, candidate 5), so a one-ulp change of log1p(3), log1p(5) or log1p(8) would
# flip class_pred[9, 10, 12] and the accuracy leaves, which are compared exactly.
POPULARITY_LOG1P_OUTPUTS = re.compile(
    r"\.eval_stats\.(eval_metrics|user_wise_metrics\[\d+\])\.(avg_confidence|cross_entropy)$"
    r"|\.predictions\.(score|confidence)\[\d+\]$")
FLOAT32_TOLERANCE = 1e-6
CF = "collaborative_filtering_baseline"
POPULARITY = "review_count_baseline"
DATASET = f"goodreads_{fx.GENRE}"
CF_PARAMS = {**fx.CF_PARAMS, "seed": fx.SPLIT["seed"]}
# The paper's golden scenarios: (name, model, split, cap of the training interactions). The validation candidates
# were drawn after the cap of 150 interactions (the scenario that wrote the paper's eval points), the test
# candidates without a cap.
SCENARIOS = (("cf_val_cap150", CF, "train", 150), ("cf_val_full", CF, "train", None),
             ("pop_test_full", POPULARITY, "test", None), ("cf_test_cap60", CF, "test", 60))
# The leaves of the paper's golden (tests/golden at the tag) that the regenerated golden keeps, per run.
PAPER_NUMERIC = (("eval_stats", "eval_metrics"), ("eval_stats", "user_wise_metrics"),
                 ("eval_stats", "user_num_profile_interactions"), ("eval_stats", "eval_split"), ("predictions",))
PAPER_DETAILS = {"classifier_details": ("class_name", "model_name", "seed", "interactions_matrix_shape",
                                        "popularity_type", "oracle"),
                 "data_details": ("n_eval_samples", "n_invalid_eval_samples", "n_users", "n_test_users",
                                  "n_validation_users", "n_train_interactions", "n_train_interactions_actual",
                                  "n_train_users_actual")}
PAPER_MODEL_KWARGS = ("factors", "regularization", "iterations", "alpha", "random_state")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def assert_same(actual: Any, expected: Any, path: str = "", *, float32_leaves: re.Pattern[str] | None = None) -> None:
    """Equal structure and key order; floats to 1e-9 relative (numpy/pandas versions differ in the last bits),
    or to ``FLOAT32_TOLERANCE`` for the float leaves whose path matches ``float32_leaves``."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert list(actual.keys()) == list(expected.keys()), f"{path}: keys {list(actual)} != {list(expected)}"
        for k in expected:
            assert_same(actual[k], expected[k], f"{path}.{k}", float32_leaves=float32_leaves)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{i}]", float32_leaves=float32_leaves)
    elif isinstance(expected, float) and not isinstance(actual, bool):
        if float32_leaves is not None and float32_leaves.search(path):
            assert actual == pytest.approx(expected, rel=FLOAT32_TOLERANCE, abs=FLOAT32_TOLERANCE), path
        else:
            assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12), path
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def log1p_outputs(run: dict[str, Any]) -> re.Pattern[str] | None:
    """The float32-precision leaves of a collected run: those of the popularity run (see above), else none."""
    is_popularity = run["eval_stats"]["classifier_details"]["class_name"] == "PopularityClassifier"
    return POPULARITY_LOG1P_OUTPUTS if is_popularity else None


def is_cf(run: dict[str, Any]) -> bool:
    return run["eval_stats"]["classifier_details"]["class_name"] == "CollaborativeFilteringClassifier"


def blas_kernels() -> set[tuple[str, str]]:
    """(library, CPU kernel) of every BLAS loaded in this process (numpy's and scipy's OpenBLAS)."""
    from threadpoolctl import threadpool_info

    return {(i.get("internal_api"), i.get("architecture")) for i in threadpool_info() if i.get("user_api") == "blas"}


def kernel_variant(kernels: set[tuple[str, str]]) -> Path | None | str:
    """The override file of these kernels (None: the base golden as is), or "unknown" if not recorded."""
    variants = {GOLDEN_BY_BLAS_KERNEL.get(k, "unknown") for k in kernels}
    return variants.pop() if len(variants) == 1 else "unknown"


def with_overrides(golden: dict[str, Any], variant: Path | None) -> dict[str, Any]:
    """A copy of `golden` with the leaves of a kernel's override file replaced."""
    golden = json.loads(json.dumps(golden))
    if variant is not None:
        for path, value in json.loads(variant.read_text())["overrides"]:
            parent = golden
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
    return golden


def without_als_outputs(run: dict[str, Any]) -> dict[str, Any]:
    """A collected run without the leaves computed from the ALS factors (only CF runs have them)."""
    out = json.loads(json.dumps(run))
    if is_cf(out):
        for section, key in ALS_OUTPUTS:
            out[section].pop(key)
    return out


def paper_view(golden: dict[str, Any]) -> dict[str, Any]:
    """The leaves that the paper's golden and the regenerated one share: PAPER_NUMERIC, PAPER_DETAILS and the
    PAPER_MODEL_KWARGS of CF runs."""
    view = {}
    for name, run in golden.items():
        kept: dict[str, Any] = {}
        for path in PAPER_NUMERIC:
            node = run
            for key in path:
                node = node[key]
            kept[".".join(path)] = node
        for section, keys in PAPER_DETAILS.items():
            details = run["eval_stats"][section]
            kept[section] = {key: details[key] for key in keys if key in details}
        kwargs = run["eval_stats"]["classifier_details"].get("model_kwargs", {})
        kept["model_kwargs"] = {key: kwargs[key] for key in PAPER_MODEL_KWARGS if key in kwargs}
        view[name] = kept
    return view


# ---------------------------------------------------------------------------
# The evaluation path
# ---------------------------------------------------------------------------

def split_config():
    from llms_for_md.protocol import SplitConfig

    return SplitConfig(**fx.SPLIT)


_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")


def normalize(obj: Any, root: str) -> Any:
    """Replace the tmp root and the results-prefix timestamps (key order is kept)."""
    if isinstance(obj, dict):
        return {k: normalize(v, root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize(v, root) for v in obj]
    if isinstance(obj, str):
        return _TIMESTAMP_RE.sub("<TS>", obj.replace(root, "<ROOT>"))
    return obj


def collect_run(results_dir: Path, eval_stats: dict[str, Any], root: Path) -> dict[str, Any]:
    """File names, eval stats and predictions of a run, with the tmp root and the timestamps normalized."""
    preds = pd.read_csv(results_dir / f"{eval_stats['results_file_prefix']}_predictions.csv")
    return {
        "files": sorted(normalize(p.name, str(root)) for p in results_dir.iterdir()),
        "eval_stats": normalize(json.loads(json.dumps(eval_stats)), str(root)),
        "predictions": preds.to_dict(orient="list"),
    }


def run_scenarios(root: Path) -> dict[str, Any]:
    """Build the fixture DB and its dataset directory, run SCENARIOS, return the collected runs."""
    from textprefbench.data import Benchmark

    from llms_for_md import protocol
    from llms_for_md.pipeline import eval_artifacts
    from llms_for_md.sources import goodreads

    db = root / "fixture.db"
    fx.build_fixture_db(db)
    source = goodreads.load(db, fx.GENRE)
    config = split_config()
    directory = protocol.build_dataset(source, DATASET, root / "dataset", split_config=config,
                                       drawn_after_cap={"train": {"n_train_interactions": 150}})
    bench = Benchmark(directory)
    split = protocol.split_users(source, config, np.random.RandomState(config.seed))
    runs = {}
    for name, model, which, cap in SCENARIOS:
        params = dict(CF_PARAMS) if model == CF else {}
        data_details = {}
        if cap is not None:
            params["train_users"] = protocol.train_cap(source, split, config, n_train_interactions=cap)
            data_details["n_train_interactions"] = cap
        results_dir = root / name
        stats = eval_artifacts.evaluate(model, bench, DATASET, which, params, results_dir=results_dir,
                                        data_details=data_details)
        runs[name] = collect_run(results_dir, stats, root)
    return runs


# ---------------------------------------------------------------------------
# Fixtures (module scope: the DB, the dataset directory and the runs are built once)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict[str, Any]:
    return run_scenarios(tmp_path_factory.mktemp("goodreads_eval"))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGolden:
    def test_runs_match_golden(self, runs):
        """Eval stats (key order, details, data_details, hashes), file names and predictions equal the golden for
        the BLAS kernel in use (the popularity run's float32 leaves to ``FLOAT32_TOLERANCE``, the platform's log1p
        being part of them). With a kernel no golden was recorded for, everything except the ALS outputs is
        still compared; the test then fails on GitHub Actions (CI must compare them all) and is skipped
        elsewhere (e.g. Accelerate on macOS)."""
        kernels = blas_kernels()
        variant = kernel_variant(kernels)
        if variant == "unknown":
            base = json.loads(GOLDEN_PATH.read_text())
            assert list(runs) == list(base)
            for name, expected in base.items():
                assert_same(without_als_outputs(runs[name]), without_als_outputs(expected), name,
                            float32_leaves=log1p_outputs(expected))
            msg = (f"no golden ALS outputs for BLAS kernels {sorted(kernels)} (recorded: "
                   f"{sorted(GOLDEN_BY_BLAS_KERNEL)}); all other leaves matched")
            if os.environ.get("GITHUB_ACTIONS") == "true":
                pytest.fail(f"{msg}; record a golden for this kernel (see {GOLDEN_HASWELL_PATH.name})")
            pytest.skip(msg)
        golden = with_overrides(json.loads(GOLDEN_PATH.read_text()), variant)
        assert list(runs) == list(golden)
        for name, expected in golden.items():
            assert_same(runs[name], expected, name, float32_leaves=log1p_outputs(expected))

    def test_log1p_tolerance_covers_only_popularity_float32_leaves(self):
        """The popularity cross-entropy under a correctly rounded float32 log1p matches the golden; a 1e-5 change
        of it does not, nor does the same difference where the pattern is not applied, nor a 1e-7 change of a
        rank-based leaf."""
        golden = json.loads(GOLDEN_PATH.read_text())
        assert [name for name, run in golden.items() if log1p_outputs(run)] == ["pop_test_full"]
        metrics = golden["pop_test_full"]["eval_stats"]["eval_metrics"]
        assert metrics["cross_entropy"] == 4.604462044686079
        correctly_rounded = {**metrics, "cross_entropy": 4.6044620109101135}
        path = "pop_test_full.eval_stats.eval_metrics"
        assert_same(correctly_rounded, metrics, path, float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        with pytest.raises(AssertionError):     # the same difference where the pattern is not applied
            assert_same(correctly_rounded, metrics, path)
        with pytest.raises(AssertionError):
            assert_same({**metrics, "cross_entropy": 4.604462044686079 * (1 + 1e-5)}, metrics, path,
                        float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        for leaf in ("accuracy", "auc", "user_wise_precision_at_10", "user_wise_accuracy", "user_wise_auc"):
            assert not POPULARITY_LOG1P_OUTPUTS.search(f"{path}.{leaf}"), leaf
            with pytest.raises(AssertionError):     # rank-based leaves keep the 1e-9 comparison
                assert_same({**metrics, leaf: metrics[leaf] * (1 + 1e-7)}, metrics, path,
                            float32_leaves=POPULARITY_LOG1P_OUTPUTS)
        assert not POPULARITY_LOG1P_OUTPUTS.search("pop_test_full.predictions.class_pred[0]")
        # The per-user and per-prediction branches of the pattern, on the golden's own leaves: a float32-ulp-sized
        # change is accepted there, a 1e-5 one is not, and without the pattern neither is.
        run = golden["pop_test_full"]
        user = run["eval_stats"]["user_wise_metrics"][0]
        cases = [("pop_test_full.eval_stats.user_wise_metrics[0]", user, "cross_entropy"),
                 ("pop_test_full.eval_stats.user_wise_metrics[0]", user, "avg_confidence"),
                 ("pop_test_full.predictions", run["predictions"], "score"),
                 ("pop_test_full.predictions", run["predictions"], "confidence")]
        for case_path, node, leaf in cases:
            value = node[leaf]
            index = next(i for i, v in enumerate(value) if v) if isinstance(value, list) else None

            def changed(by: float) -> dict[str, Any]:
                if index is None:
                    return {**node, leaf: value + by}
                return {**node, leaf: [v + by if i == index else v for i, v in enumerate(value)]}
            assert_same(changed(2e-7), node, case_path, float32_leaves=POPULARITY_LOG1P_OUTPUTS)
            for by, pattern in ((2e-7, None), (1e-5, POPULARITY_LOG1P_OUTPUTS)):
                with pytest.raises(AssertionError):
                    assert_same(changed(by), node, case_path, float32_leaves=pattern)

    def test_kernel_golden_overrides_only_als_outputs(self):
        """The Haswell golden changes only float ALS outputs of CF scenarios, each to a different value."""
        base = json.loads(GOLDEN_PATH.read_text())
        doc = json.loads(GOLDEN_HASWELL_PATH.read_text())
        assert doc["openblas_cores"] == [k for (_, k), v in GOLDEN_BY_BLAS_KERNEL.items() if v == GOLDEN_HASWELL_PATH]
        assert len(doc["overrides"]) == doc["n_overrides"] > 0
        assert len({json.dumps(p) for p, _ in doc["overrides"]}) == len(doc["overrides"])
        for path, value in doc["overrides"]:
            run = base[path[0]]
            assert is_cf(run), path
            assert tuple(path[1:3]) in ALS_OUTPUTS, path
            old = run
            for key in path[1:]:
                old = old[key]
            assert isinstance(old, float) and isinstance(value, float) and value != old, path

    def test_numeric_fields_equal_the_paper_golden(self):
        """Against the paper's goldens (tests/golden of $TEXTPREFBENCH_OLD_CODE, a checkout of the tag
        paper-reproduction), for the base and the Haswell variant: the metrics, per-user metrics, profile counts,
        split names, predictions (candidate sets in order, scores, labels), model settings, matrix shapes and the
        train-cap counts are the same."""
        old = os.environ.get("TEXTPREFBENCH_OLD_CODE")
        if not old:
            pytest.skip("needs $TEXTPREFBENCH_OLD_CODE, a checkout of the tag paper-reproduction")
        folder = Path(old) / "tests" / "golden"
        paper = json.loads((folder / GOLDEN_PATH.name).read_text())
        new = json.loads(GOLDEN_PATH.read_text())
        assert list(new) == list(paper)
        for variant, paper_variant in ((None, None), (GOLDEN_HASWELL_PATH, folder / GOLDEN_HASWELL_PATH.name)):
            assert paper_view(with_overrides(new, variant)) == paper_view(with_overrides(paper, paper_variant))

    def test_runs_write_two_files_each(self, runs):
        for name, run in runs.items():
            suffixes = sorted(f.split("_validation_")[-1].split("_test_")[-1] for f in run["files"])
            assert suffixes == ["eval_stats.json", "predictions.csv"], name

    def test_train_cap_counts_only_for_capped_runs(self, runs):
        for name, _, _, cap in SCENARIOS:
            details = runs[name]["eval_stats"]["data_details"]
            if cap is None:
                assert not {"n_train_interactions", "n_train_interactions_actual"} & set(details), name
            else:
                assert details["n_train_interactions"] == cap <= details["n_train_interactions_actual"], name


# The paper's evaluation of a subsample of the split's users (`--n-eval-users`), run by the tag's code in a
# subprocess (old and new `llms_for_md` share a name): (name, model, paper split).
SUBSAMPLE_SCENARIOS = (("random_test", "random_baseline", "test"), ("pop_test", POPULARITY, "test"),
                       ("cf_val", CF, "validation"))
N_EVAL_USERS = 3
OLD_SUBSAMPLE = r'''
import json, sys
from pathlib import Path
import pandas as pd
import _goodreads_fixtures as fx
from run_goodreads_interactions_eval import run_evaluation

root, scenarios, n = Path(sys.argv[1]), json.loads(sys.argv[2]), int(sys.argv[3])
inputs = fx.prepare_inputs(root)
out = {}
for name, model, split in scenarios:
    results = root / name
    results.mkdir()
    params = fx.EVAL_PARAMS if model == "collaborative_filtering_baseline" else fx.POPULARITY_EVAL_PARAMS
    stats = run_evaluation(
        model_name=model, db_path=inputs["db_path"], interactions_table=fx.INTERACTIONS_TABLE, users_table=None,
        books_table=fx.BOOKS_TABLE, authors_table="book_authors", n_eval_users=n,
        n_test_users=fx.SPLIT_KWARGS["n_test_users"], n_validation_users=fx.SPLIT_KWARGS["n_validation_users"],
        test_frac=fx.SPLIT_KWARGS["test_frac"], validation_frac=fx.SPLIT_KWARGS["validation_frac"],
        eval_split=split, results_dir=results, user_profiles_path=inputs["profiles_" + split], batch_size=100,
        seed=fx.SPLIT_KWARGS["seed"], eval_params=dict(params), eval_points_path=None)
    preds = pd.read_csv(results / (stats["results_file_prefix"] + "_predictions.csv"),
                        dtype={"user_id": str, "item_id": str})
    out[name] = {"predictions": preds[["user_id", "item_id", "label", "score"]].to_dict(orient="list"),
                 "eval_metrics": stats["eval_metrics"],
                 "shape": stats["classifier_details"].get("interactions_matrix_shape")}
print("RESULT " + json.dumps(out))
'''


def test_n_eval_users_equals_the_paper(tmp_path):
    """`evaluate(..., n_eval_users=3)` scores the same users, candidates (in order) and scores as the paper's
    `--n-eval-users 3` (run_goodreads_interactions_eval.py at the tag, on the same fixture DB): the subsample of the
    users sorted by id, the random baseline's stream over it, CF folded in for the subsample only. The tag's code runs
    with $TEXTPREFBENCH_OLD_PYTHON when set (the tag's pinned libraries: its metrics take NumPy's tie order, which
    NumPy 1.26 changes), else with this Python."""
    import subprocess
    import sys

    from textprefbench.data import Benchmark

    from llms_for_md import protocol
    from llms_for_md.pipeline import eval_artifacts
    from llms_for_md.sources import goodreads

    old = os.environ.get("TEXTPREFBENCH_OLD_CODE")
    if not old:
        pytest.skip("needs $TEXTPREFBENCH_OLD_CODE, a checkout of the tag paper-reproduction")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PYTHONPATH=os.pathsep.join(str(Path(old) / p) for p in ("", "scripts", "tests")),
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    (tmp_path / "old").mkdir()
    python = os.environ.get("TEXTPREFBENCH_OLD_PYTHON") or sys.executable
    done = subprocess.run([python, "-c", OLD_SUBSAMPLE, str(tmp_path / "old"),
                           json.dumps(SUBSAMPLE_SCENARIOS), str(N_EVAL_USERS)],
                          cwd=tmp_path / "old", env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-4000:]
    paper = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("RESULT "))[7:])

    db = tmp_path / "old" / "fixture.db"
    source = goodreads.load(db, fx.GENRE)
    bench = Benchmark(protocol.build_dataset(source, DATASET, tmp_path / "dataset", split_config=split_config()))
    for name, model, which in SUBSAMPLE_SCENARIOS:
        split = "train" if which == "validation" else "test"
        params = dict(CF_PARAMS) if model == CF else {}
        stats = eval_artifacts.evaluate(model, bench, DATASET, split, params, results_dir=tmp_path / name,
                                        n_eval_users=N_EVAL_USERS)
        preds = pd.read_csv(stats["predictions_path"], dtype={"user_id": str, "item_id": str})
        expected = paper[name]["predictions"]
        assert pd.unique(preds.user_id).tolist() == pd.unique(pd.Series(expected["user_id"])).tolist(), name
        assert len(pd.unique(preds.user_id)) == N_EVAL_USERS
        for column in ("user_id", "item_id", "label"):
            assert preds[column].tolist() == expected[column], (name, column)
        assert preds.score.tolist() == pytest.approx(expected["score"], rel=1e-6, abs=1e-6), name
        assert_same(stats["eval_metrics"], paper[name]["eval_metrics"], name,
                    float32_leaves=re.compile(r"avg_confidence|cross_entropy"))
        assert stats["classifier_details"].get("interactions_matrix_shape") == paper[name]["shape"], name
        assert stats["data_details"]["n_eval_users"] == N_EVAL_USERS
        assert stats["data_details"]["eval_users_seed"] == fx.SPLIT["seed"]


def write_golden(root: Path) -> None:
    """Record the base golden from the runs on this machine (`python tests/test_goodreads_eval_golden.py DIR`, in
    the environment of requirements/paper.txt: the golden holds the predictions as pandas 2 reads the CSV back).

    The ALS outputs of the base golden are AVX-512 values: on another recorded kernel, this machine's ALS outputs
    must equal that kernel's overrides, and the base golden's own ALS outputs are kept."""
    runs = run_scenarios(root)
    variant = kernel_variant(blas_kernels())
    if variant == "unknown":
        raise SystemExit(f"no golden is recorded for the BLAS kernels {sorted(blas_kernels())}")
    if variant is not None:
        base = json.loads(GOLDEN_PATH.read_text())
        here = with_overrides(base, variant)
        for name, run in runs.items():
            if is_cf(run):
                for section, key in sorted(ALS_OUTPUTS):
                    assert_same(run[section][key], here[name][section][key], f"{name}.{section}.{key}")
                    run[section][key] = base[name][section][key]
    GOLDEN_PATH.write_text(json.dumps(runs, indent=1) + "\n")


if __name__ == "__main__":
    import sys

    write_golden(Path(sys.argv[1]))

"""Consistency checks of the job files under ``scripts/jobs/``: every job parses with its script's arguments (a dry
run of each expanded combination), and the files of one dataset fit together (one dataset directory, one split,
the train caps and training pairs the evaluations use are those the build and pair jobs write)."""
from __future__ import annotations

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from sklearn.model_selection import ParameterGrid
from submit_htcondor_jobs import extract_cluster_settings
from textprefbench import datasets

from llms_for_md import experiments
from llms_for_md.pipeline import site_config
from llms_for_md.pipeline.htcondor_job import HtcondorJob

ROOT = Path(__file__).resolve().parent.parent
JOBS_DIR = ROOT / "scripts" / "jobs"
DATASET_DIRS = sorted(p for p in JOBS_DIR.iterdir() if p.is_dir())
JOB_FILES = sorted(JOBS_DIR.glob("*/*.json"))
SITE = {"LLMS_FOR_MD_REPO_ROOT": str(ROOT), "LLMS_FOR_MD_DATA_DIR": "/data", "LLMS_FOR_MD_DB_DIR": "/db"}
STEPS = ("0-build-dataset.json", "0-print-eval-data-split-stats.json", "1-generate-user-profiles_validation.json",
         "1-generate-user-profiles_test.json", "1.1-build-dataset-profiled-users.json",
         "1.5-generate-tabular-train-pairs.json", "2-generate-item-tags.json",
         "2-cluster_user_tags_tabular-dataset.json")
# Parameters each model of run_eval.py takes (--param), besides the seed and train caps the script sets.
MODEL_PARAMS = {"random_baseline": {"seed"}, "review_count_baseline": {"train_users"},
                "collaborative_filtering_baseline": set(experiments.CF_DEFAULTS),
                "supervised_tabular_baseline": set(experiments.MLP_DEFAULTS)}


@pytest.fixture(autouse=True)
def site(monkeypatch):
    for name, value in SITE.items():
        monkeypatch.setenv(name, value)


def _load(path: Path) -> list[dict]:
    raw = site_config.load_job_file(path)
    return raw if isinstance(raw, list) else [raw]


def combinations(path: Path) -> Iterator[dict]:
    """The jobs of a file as scripts/submit_htcondor_jobs.py expands them (script_path kept, comments and cluster
    settings dropped)."""
    for entry in _load(path):
        _, kwargs = extract_cluster_settings(entry)
        yield from ParameterGrid({k: (v if isinstance(v, list) else [v]) for k, v in kwargs.items()})


def _script(path: str):
    spec = importlib.util.spec_from_file_location(f"job_script_{Path(path).stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _argv(job: dict) -> list[str]:
    return HtcondorJob(script_path="x", kwargs=job).get_argv()[1:]


def test_six_dataset_directories():
    assert len(DATASET_DIRS) == 6
    for folder in DATASET_DIRS:
        assert all((folder / step).is_file() for step in STEPS), folder.name


@pytest.mark.parametrize("job_file", JOB_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_job_parses(job_file: Path):
    """Each expanded job's command line (with the --results-dir the submit script adds) parses with its script's
    argument parser; run_eval.py jobs name only parameters their model takes."""
    scripts = {}
    n_jobs = 0
    for job in combinations(job_file):
        script_path = job.pop("script_path")
        assert script_path.startswith(f"{ROOT}/scripts/") and Path(script_path).is_file(), script_path
        if script_path not in scripts:
            scripts[script_path] = _script(script_path)
        args = scripts[script_path].build_parser().parse_args(_argv({**job, "results_dir": "/results/x"}))
        datasets.source_of(args.dataset)
        if Path(script_path).name == "run_eval.py":
            allowed = MODEL_PARAMS.get(args.model, set(experiments.LLM_DEFAULTS))
            assert set(args.param or {}) <= allowed, (args.model, sorted(set(args.param or {}) - allowed))
            assert experiments.is_llm(args.model) == (args.run_dir is not None), args.model
        n_jobs += 1
    assert n_jobs > 0


def _values(folder: Path, name: str, key: str) -> set:
    return {job[key] for job in combinations(folder / name)}


@pytest.mark.parametrize("folder", DATASET_DIRS, ids=lambda p: p.name)
def test_one_dataset_and_directory(folder: Path):
    """One dataset per folder; the profile step reads the first build, every later step the second one."""
    (dataset,) = {job["dataset"] for path in folder.glob("*.json") for job in combinations(path)}
    profiling, final = f"/data/datasets/profiling/{dataset}", f"/data/datasets/{dataset}"
    assert _values(folder, "0-build-dataset.json", "out") == {profiling}
    assert _values(folder, "1.1-build-dataset-profiled-users.json", "out") == {final}
    assert _values(folder, "1.1-build-dataset-profiled-users.json", "profiles_from") == {profiling}
    for path in folder.glob("*.json"):
        for job in combinations(path):
            if "dataset_dir" in job:
                expected = profiling if path.name.startswith("1-generate-user-profiles") else final
                assert job["dataset_dir"] == expected, path.name


SPLIT_KEYS = ("test_frac", "validation_frac", "n_test_users", "n_validation_users", "seed")


@pytest.mark.parametrize("folder", DATASET_DIRS, ids=lambda p: p.name)
def test_one_set_of_split_arguments(folder: Path):
    """Both builds and the statistics job use one split (1% fractions, seed 123; at most 1000 users per split,
    except Goodreads mystery_thriller_crime, which the paper left uncapped)."""
    seen = {tuple(job[key] for key in SPLIT_KEYS)
            for name in ("0-build-dataset.json", "1.1-build-dataset-profiled-users.json",
                         "0-print-eval-data-split-stats.json")
            for job in combinations(folder / name)}
    (split,) = seen
    assert split[:2] == (0.01, 0.01) and split[4] == 123
    assert split[2:4] in ((1000, 1000), ("None", "None"))


@pytest.mark.parametrize("folder", DATASET_DIRS, ids=lambda p: p.name)
def test_train_caps_are_built(folder: Path):
    """The train caps of the evaluation jobs are the tables of the second build."""
    (built,) = _values(folder, "1.1-build-dataset-profiled-users.json", "train_cap")
    kind, _, values = built.partition("=")
    used = {job["n_train_interactions"] for path in folder.glob("[34]-*.json") for job in combinations(path)
            if job.get("n_train_interactions") is not None}
    assert kind == "n_train_interactions" and used and used == {int(value) for value in values.split(",")}


@pytest.mark.parametrize("folder", DATASET_DIRS, ids=lambda p: p.name)
def test_mlp_trains_on_the_pairs_of_the_pair_jobs(folder: Path):
    """The MLP jobs train on files the pair jobs write: profile-only validation pairs for the train split,
    validation-and-test pairs for the test split, both without the evaluated split's candidates as negatives."""
    pairs = _script(str(ROOT / "scripts" / "generate_train_tabular_pairs.py"))
    written, table1 = set(), set()
    for job in combinations(folder / "1.5-generate-tabular-train-pairs.json"):
        job.pop("script_path")
        args = pairs.build_parser().parse_args(_argv(job))
        assert args.exclude_eval_candidates
        written.add(str(args.output_path / pairs.pairs_name(args)))
        args.exclude_eval_candidates = False   # the Table 1 pairs (docs/paper_reproduction.md)
        table1.add(str(args.output_path / pairs.pairs_name(args)))
    used = 0
    assert sorted(folder.glob("*unclustered-mlp*.json")) == sorted(folder.glob("[34]-*mlp*.json"))
    for path in folder.glob("*unclustered-mlp*.json"):
        for job in combinations(path):
            train_pairs = job["param"]["train_pairs"]
            name = Path(train_pairs).name
            assert train_pairs in written, train_pairs
            assert train_pairs.replace("_no-eval-candidates", "") in table1   # the documented sed
            assert name.endswith("_no-eval-candidates.parquet")
            if job["split"] == "train":
                assert name.startswith("val_pairs_") and "_profile-only" in name
            else:
                assert name.startswith("val_test_pairs_")
            used += 1
    assert used > 0


def test_llm_runs_have_one_folder_per_model():
    """An API model's answers of one dataset go to a run folder of that model only."""
    folders: dict[str, set[str]] = {}
    for path in JOB_FILES:
        for job in combinations(path):
            if experiments.is_llm(job.get("model", "")) and "run_dir" in job:
                folders.setdefault(job["run_dir"], set()).add(job["model"])
    assert folders and all(len(models) == 1 for models in folders.values())


def test_every_job_file_uses_site_variables_only(monkeypatch):
    """No job file holds an absolute path; with the three path variables set, every job file loads."""
    assert JOB_FILES and set(JOB_FILES) == set(JOBS_DIR.rglob("*.json"))   # none in another folder depth
    for name in ("REPO_ROOT", "DATA_DIR", "DB_DIR"):
        monkeypatch.setenv(f"LLMS_FOR_MD_{name}", f"/site/{name.lower()}")
    for job_file in JOB_FILES:
        raw = json.loads(job_file.read_text())
        for entry in raw if isinstance(raw, list) else [raw]:
            for value in _strings(entry):
                assert not value.startswith(("/", "~")), f"{job_file.name}: absolute path {value!r}"
        assert all("${" not in value for value in _strings(site_config.load_job_file(job_file))), job_file.name


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _strings(item)
    elif isinstance(obj, dict):
        for key, item in obj.items():
            if not (key.startswith("__") and key.endswith("__")):
                yield from _strings(item)

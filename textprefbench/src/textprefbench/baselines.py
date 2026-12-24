"""Reference methods of the leaderboard: their scores, summaries, and checks against the published rows.

Scores read from files (random, popularity, tag overlap, the shipped ALS factors, the published prediction files)
reproduce `reference_results.json` and `matched_results.json` exactly. Refits (`clicks_1m`, and `categorical_mlp`
with `Options.refit`) are equal on the reference platform and within TOLERANCE elsewhere; item ALS has no reference
row and is reported only. The reference platform is software and hardware: Python 3.11, numpy 2.3.5, scikit-learn
1.8.0, implicit 0.7.2 with OpenBLAS, on an AMD EPYC 7662 CPU, where the reference rows were made. The same software
on another CPU (e.g. an Intel Xeon Platinum 8468V) gives clicks_1m means that differ in the third to sixth decimal
(at most 0.0011) and the same MLP means.
A `text_<name>` method of `Options.runs` evaluates a saved run folder (`llm.results.evaluate`).

Fitting methods need the [baselines] extra; without it, `check` skips them. Fits are memoised in the process, so
that scoring both splits, or the full and the matched users, fits once: the MLP refit and item ALS keep their last two
fits, clicks_1m (and `tune`'s CF) its last pool model (`als.benchmark_scores`).
"""
from __future__ import annotations

import collections
import contextlib
import difflib
import io
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from textprefbench import datasets as layout
from textprefbench import fileio, identity
from textprefbench.errors import (
    Incomplete,
    InputError,
    IntegrityError,
    MissingExtra,
    check_int,
    check_seed,
    require,
)
from textprefbench.metrics import summarise
from textprefbench.models import als, item_als, mlp, simple, tag_features
from textprefbench.models.matrix import check_columns

if TYPE_CHECKING:
    from textprefbench.data import Benchmark

PAIR = ["user_id", "item_id"]
# Largest difference of a refit's means from the reference row that counts as "within" (off the reference platform,
# software or CPU): 2 x the largest difference observed on two CPUs, rounded up to 0.001, at least 0.002 (the rule
# and the observations: tests/benchmark/tolerances.json).
TOLERANCE: Mapping[str, float] = MappingProxyType({"categorical_mlp": 0.002, "clicks_1m": 0.003})
# Tuned ALS on about one million pool clicks: the settings the paper selected on its validation users (NDCG@10).
CLICKS_1M: Mapping[str, Mapping] = MappingProxyType({
    dataset: MappingProxyType({"factors": factors, "regularization": 0.01, "alpha": alpha, "iterations": 100,
                               "max_interactions": 1_000_000})
    for dataset, factors, alpha in (("amazon_movies_tv", 25, 1000.0), ("amazon_toys_games", 50, 1000.0),
                                    ("amazon_digital_music", 25, 1000.0), ("goodreads_fantasy_paranormal", 250, 100.0),
                                    ("goodreads_history_biography", 250, 100.0),
                                    ("goodreads_mystery_thriller_crime", 250, 100.0))})
ITEM_ALS: Mapping[str, Any] = MappingProxyType({"factors": 100, "iterations": 15, "regularization": 0.01})
ITEM_ALS_THREADS = 3  # threads of implicit for item ALS, as in the benchmark's run
# Modules of the [baselines] extra each fit imports.
_ALS_MODULES = ("scipy.sparse", "threadpoolctl", "implicit.als")
_MLP_MODULES = ("scipy.sparse", "threadpoolctl", "sklearn.neural_network")
# Settings of a refit that may differ from the reference row off the reference platform (early stopping).
_PLATFORM_SETTINGS = frozenset({"epochs"})
RUN_PREFIX = "text_"  # keys of saved runs (Options.runs) and of the language-model rows
_RUN_KEY = re.compile(r"text_[A-Za-z0-9._-]+")  # a run key is also a folder name of --export
_TEXT_FILES = {"text_gpt-6-luna": "luna", "text_gpt-6-luna_hub": "luna_hub", "text_gpt-6.3-astra_hub": "astra_hub"}
_MEMO_SIZE = 2
_memo: collections.OrderedDict[tuple, object] = collections.OrderedDict()

Status = Literal["exact", "within", "differs", "reported", "skipped"]


@dataclass(frozen=True)
class Options:
    """How methods are scored. `threads`: threads of implicit for clicks_1m (default all cores) and item ALS
    (default 3); the MLP always fits on one thread. `seed`: of the fits (file methods ignore it). `linked`: an
    output of `textprefbench link rebuild`, for clicks_1m. `refit`: fit categorical_mlp instead of reading its
    predictions. `runs`: `text_<name>` -> the --out folder of a `textprefbench run`."""

    threads: int | None = None
    seed: int = 0
    linked: Path | None = None
    refit: bool = False
    runs: Mapping[str, Path] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.threads is not None:
            check_int(self.threads, "threads")
        check_seed(self.seed)
        if not isinstance(self.refit, bool):
            raise InputError(f"refit must be True or False, not {self.refit!r}")
        if self.linked is not None:
            object.__setattr__(self, "linked", Path(self.linked))
        runs = {}
        for key, folder in dict(self.runs).items():
            if not isinstance(key, str) or not _RUN_KEY.fullmatch(key):
                raise InputError(f"run key {key!r} must be text_<name>, the name of letters, digits, '.', '_' and "
                                 "'-', e.g. --runs text_mymodel=DIR")
            if key in METHODS:
                raise InputError(f"{key} is a published method: name the run another key, e.g. {key}_rerun")
            if not Path(folder).is_dir():
                raise InputError(f"--runs {key}={folder} is not a folder: pass the --out folder of "
                                 "`textprefbench run`")
            runs[key] = Path(folder)
        object.__setattr__(self, "runs", MappingProxyType(runs))


@dataclass(frozen=True)
class Method:
    """A reference method. `needs`: "baselines" (the weights and predictions part), "extra" (the [baselines] extra),
    "linked" (a link output) or "run" (a run folder). `interval`: summaries carry ci95. `reference`: has rows in the
    reference results."""

    key: str
    label: str
    needs: frozenset[str]
    kind: Literal["file", "fit", "run"]
    interval: bool = True
    reference: bool = True

    def scores(self, bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame,
               options: Options) -> np.ndarray:
        """float64 scores aligned with the rows of `candidates` (user_id, item_id) of `dataset` and `split`."""
        return self._scored(bench, dataset, split, candidates, options)[0]

    def _scored(self, bench: Benchmark, dataset: str, split: str, candidates: pd.DataFrame,
                options: Options) -> tuple[np.ndarray, dict]:
        """(scores, the settings of the fit or run; {} for a file method)."""
        layout.check_split(split)
        check_columns(candidates, PAIR, "candidates")
        scorer = _run if self.kind == "run" else _SCORERS[self.key]
        scores, settings = scorer(self, bench, dataset, split, candidates[PAIR].reset_index(drop=True), options)
        return np.asarray(scores, dtype=np.float64), settings


@dataclass(frozen=True)
class Scored:
    """One method on one dataset and split: its candidates (file order), the scores aligned with them, the settings
    of the fit or run ({} for a file method), the summary (`metrics.summarise`) and which rows these are (ROWS)."""

    method: str
    dataset: str
    split: str
    candidates: pd.DataFrame
    scores: np.ndarray
    settings: dict
    result: dict
    rows: Rows = "full"


Rows = Literal["full", "matched", "study"]
# What a saved row summarises: `save` never puts one kind where another is (as the benchmark keeps the matched rows
# in their own file).
ROWS: Mapping[str, str] = MappingProxyType({"full": "rows of every user of the split",
                                            "matched": "rows of the matched users (--matched)",
                                            "study": "rows of a tune study"})


@dataclass(frozen=True)
class Check:
    """The outcome of comparing one method on one dataset and split with its reference row."""

    method: str
    dataset: str
    split: str
    status: Status
    detail: str


def method(key: str, options: Options = Options()) -> Method:
    """The method `key`: one of METHODS (categorical_mlp with `options.refit`: a fit) or a run of `options.runs`;
    InputError with close matches otherwise."""
    if key == "categorical_mlp" and options.refit:
        return replace(METHODS[key], needs=_FIT, kind="fit")
    if key in METHODS:
        return METHODS[key]
    if key in options.runs:
        return Method(key, key.removeprefix(RUN_PREFIX), frozenset({"run"}), "run")
    if isinstance(key, str) and key.startswith(RUN_PREFIX):
        raise InputError(f"{key} is scored from a run folder: pass --runs {key}=DIR")
    close = difflib.get_close_matches(str(key), list(METHODS), n=3)
    hint = f"did you mean {', '.join(close)}?" if close else f"use one of {', '.join(METHODS)}"
    raise InputError(f"unknown method {key!r}: {hint}")


def candidates(bench: Benchmark, key: str, dataset: str, split: str, *, matched: bool = False,
               options: Options = Options()) -> pd.DataFrame:
    """The candidates (file order) a method is evaluated on: with `matched`, those of the first 100 sampled test users
    (the leaderboard's GPT-6 rows, the users of matched_results.json), also for the published language-model files;
    for a run, those of the users it sampled; else the whole split."""
    found = method(key, options)
    if matched or found.key in _TEXT_FILES:
        if split != "test":
            what = "the matched users are" if matched else f"{found.key} scored"
            raise InputError(f"{what} test users only: use split test")
        frame = bench.candidates(dataset, split)
        return frame[frame.user_id.isin(matched_users(bench, dataset))].reset_index(drop=True)
    if found.kind == "run":
        return bench.candidates(dataset, split, max_users=_run_sample(bench, options.runs[key], dataset, split))
    return bench.candidates(dataset, split)


def matched_users(bench: Benchmark, dataset: str) -> np.ndarray:
    """The test users of the two GPT-6 Luna prediction files, in sampling order (they are the first sampled test
    users). IntegrityError unless both files hold the same users."""
    users = set(bench.predictions(dataset, "luna").user_id)
    if users != set(bench.predictions(dataset, "luna_hub").user_id):
        raise IntegrityError(f"predictions/{dataset}/luna.parquet and luna_hub.parquet score different users: "
                             "download the baselines part again")
    sample = bench.sample_users(dataset, "test", max(len(users), 1))
    if set(sample) != users:
        raise IntegrityError(f"predictions/{dataset}/luna.parquet does not score the first {len(users)} sampled "
                             "test users: download the baselines part again")
    return sample


def score(bench: Benchmark, key: str, dataset: str, split: str, *, matched: bool = False,
          options: Options = Options()) -> Scored:
    """Score `key` on its candidates (see `candidates`) and summarise it as the reference results do."""
    found = method(key, options)
    frame = candidates(bench, key, dataset, split, matched=matched, options=options)
    scores, settings = found._scored(bench, dataset, split, frame, options)
    return Scored(found.key, dataset, split, frame, scores, settings,
                  summarise(frame, scores, interval=found.interval), "matched" if matched else "full")


def result(bench: Benchmark, key: str, dataset: str, split: str, *, matched: bool = False,
           options: Options = Options()) -> dict:
    """{"n_users", "auc", "ndcg@10", "mrr"} of `key` in the shape of reference_results.json (metrics.summarise)."""
    return score(bench, key, dataset, split, matched=matched, options=options).result


def check(bench: Benchmark, keys: Sequence[str] | None = None, datasets: Sequence[str] | None = None, *,
          matched: bool = False, options: Options = Options()) -> list[Check]:
    """Compare methods with reference_results.json (matched_results.json with `matched`), in the order dataset,
    method, split.

    `keys` default: every method (with `matched`, those with a matched row), the runs of `options.runs`, and the
    reference's other `text_*` rows (skipped without a run folder). Splits: those of the reference row; without a
    row, both (test only for the published files of the test split, and the run's splits for a run). Statuses:

    - exact: the summary equals the reference row;
    - within: a refit whose means are all within TOLERANCE;
    - differs: neither, a refit with other settings (pairs, interactions, tags), or inputs that contradict each
      other or the benchmark (e.g. a prediction file without some users' pairs, a run of another benchmark version);
    - reported: no reference row (every method of a dataset directory without reference files);
    - skipped: an optional input is missing (a link output, a run folder, an unfinished run, the [baselines] extra).

    The detail says which.
    """
    name = "matched_results.json" if matched else "reference_results.json"
    reference = bench.reference_results(matched=matched) if name in bench.manifest["files"] else {}
    full = (bench.reference_results() if matched and "reference_results.json" in bench.manifest["files"]
            else reference)  # settings of the refits: the matched rows have none
    if keys is None:
        keys = [*(key for key in METHODS if not (matched and reference) or key in reference), *options.runs,
                *(key for key in reference if key.startswith(RUN_PREFIX) and key not in METHODS
                  and key not in options.runs)]
    keys, datasets = _names(keys, "keys"), _names(bench.datasets if datasets is None else datasets, "datasets")
    for key in keys:  # unknown keys and datasets fail before any work
        if not (key in reference and key.startswith(RUN_PREFIX)):
            method(key, options)
    if unknown := [dataset for dataset in datasets if dataset not in bench.datasets]:
        close = difflib.get_close_matches(unknown[0], bench.datasets, n=3)
        hint = f"did you mean {', '.join(close)}?" if close else f"present: {', '.join(bench.datasets)}"
        raise InputError(f"{bench.root} has no dataset {unknown[0]!r}: {hint}")
    empty = {key for key in keys if key in options.runs and not any(
        (options.runs[key] / dataset / split).is_dir() for dataset in datasets for split in layout.SPLITS)}
    checks = []
    for dataset in datasets:
        for key in keys:
            expected = reference.get(key, {}).get("results", {}).get(dataset, {})
            if key not in METHODS and key not in options.runs:
                reason = f"scored from a run folder, which the download does not include: pass --runs {key}=DIR"
                checks += [Check(key, dataset, split, "skipped", reason) for split in _splits_of(expected)]
                continue
            found = method(key, options)
            settings = full.get(key, {}).get("settings", {}).get(dataset) if found.reference else None
            splits = _check_splits(found, expected, dataset, matched, options)
            if not splits and key in empty:  # the folder holds none of the datasets asked for: say so
                splits = ["test"]
            for split in splits:
                checks.append(_check_one(bench, found, dataset, split,
                                         expected.get(split) if found.reference else None,
                                         settings if isinstance(settings, dict) else None, matched, options))
    return checks


def save(path: Path, scored: Sequence[Scored], *, bench: Benchmark | None = None) -> None:
    """Add summaries to the JSON file `path` (`merged`), keys sorted."""
    fileio.write_json_atomic(Path(path), merged(path, scored, bench=bench))


def merged(path: Path, scored: Sequence[Scored], *, bench: Benchmark | None = None) -> dict:
    """The results file `path` with the summaries of `scored` added, after every check, so that a refused save
    writes nothing, prediction files included: {method: {"settings": {dataset: settings}, "results": {dataset:
    {split: summary}}}}. This is the shape of the benchmark's baseline_results.json, except that the settings of a fit
    or run are kept per dataset (as reference_results.json does for clicks_1m and the MLP); file methods have none. A
    method's rows of the matched users or of a tune study are marked (`"rows": "matched"` or `"study"`), and rows of
    one kind never replace or join those of another under one method (InputError), nor rows of one split those of
    another split with other settings (the settings are per dataset); the study rows of a file, those saved before
    included, use one tie mode. Refuses a path inside the download or the link output of `bench`. One writer at a
    time: two concurrent saves to one file may lose one's rows."""
    path = Path(path)
    if bench is not None and (folder := _protected(path, bench)) is not None:
        raise InputError(f"--save {path} is inside {folder}: write the results elsewhere")
    saved = _saved(path)
    _check_kinds(path, saved, [(row.method, row.rows) for row in scored])
    for row in scored:
        entry = saved.setdefault(row.method, {"settings": {}, "results": {}})
        if row.rows == "full":
            entry.pop("rows", None)
        else:
            entry["rows"] = row.rows
        settings = entry.setdefault("settings", {})
        new = json.loads(json.dumps(row.settings)) or None
        if (others := [split for split in entry["results"].get(row.dataset, {}) if split != row.split]) and (
                settings.get(row.dataset) != new):  # one settings entry describes all splits of a dataset
            differ = identity.differing(settings.get(row.dataset) or {}, new or {})
            raise InputError(f"--save {path} holds {row.method} on {row.dataset} ({', '.join(others)}) with other "
                             f"settings ({', '.join(differ)} differ) than these {row.split} rows: save them to "
                             "another file")
        if new:
            settings[row.dataset] = new
        else:
            settings.pop(row.dataset, None)
        entry["results"].setdefault(row.dataset, {})[row.split] = row.result
    modes = sorted({str(settings.get("ties")) for entry in saved.values() if entry.get("rows") == "study"
                    for settings in entry["settings"].values() if isinstance(settings, dict)})
    if len(modes) > 1:
        raise InputError(f"--save {path} would hold study rows of the tie modes {', '.join(modes)}: save the study "
                         "rows of each tie mode to another file")
    return json.loads(json.dumps(saved, sort_keys=True))


def check_save(path: Path, methods: Sequence[str], rows: Rows = "full", *, split: str | None = None,
               datasets: Sequence[str] = (), options: Options = Options()) -> None:
    """InputError if `save` would refuse rows of kind `rows` of `methods` in `path` (a file of another shape, rows
    of another kind for one of the methods, or, given `split`, a refitted categorical_mlp, whose settings name the
    split, where `path` holds another split of one of `datasets`): to call before the fits."""
    saved = _saved(Path(path))
    _check_kinds(path, saved, [(method, rows) for method in methods])
    if split is None or "categorical_mlp" not in methods or not options.refit:
        return
    results = saved.get("categorical_mlp", {}).get("results", {})
    for dataset in datasets:
        if others := [held for held in results.get(dataset, {}) if held != split]:
            raise InputError(f"--save {path} holds categorical_mlp on {dataset} ({', '.join(others)}), and a refit "
                             f"on {split} has other settings: save it to another file")


def _check_kinds(path: Path, saved: dict, kinds: Sequence[tuple[str, Rows]]) -> None:
    """InputError if a method's rows of `kinds` ((method, kind of a row) pairs) are of another kind than its rows in
    `saved`, or of two kinds."""
    first: dict[str, str] = {}  # method -> the kind of its first row
    for method, rows in kinds:
        entry = saved.get(method, {})
        held = entry.get("rows", "full") if entry.get("results") else None
        if held is not None and held != rows:
            raise InputError(f"--save {path} holds {ROWS[held]} for {method}, and these are {ROWS[rows]}: "
                             "save them to another file")
        if first.setdefault(method, rows) != rows:
            raise InputError(f"the rows saved to {path} for {method} mix {ROWS[first[method]]} and "
                             f"{ROWS[rows]}: save them to separate files")


def _saved(path: Path) -> dict:
    """The results file `path` as `save` wrote it ({} if it does not exist); InputError for a folder or a file of
    another shape."""
    if path.is_dir():
        raise InputError(f"--save {path} is a folder: pass a JSON file")
    saved = fileio.read_json(path) if path.exists() else {}
    if not isinstance(saved, dict) or not all(
            isinstance(entry, dict) and isinstance(entry.get("settings", {}), dict)
            and isinstance(entry.get("results"), dict) and entry.get("rows", "full") in ROWS
            and all(isinstance(splits, dict) for splits in entry["results"].values()) for entry in saved.values()):
        raise InputError(f"--save {path} is not a results file: pass a new file or one this command wrote")
    return saved


# --- checks ----------------------------------------------------------------------------------------------------


def _names(values: Sequence[str], what: str) -> list[str]:
    """`values` as a list without repeats (first occurrence kept); InputError for a single string."""
    if isinstance(values, (str, bytes)):
        raise InputError(f"{what} must be a list of names, not the string {values!r}: pass [{values!r}]")
    names = list(dict.fromkeys(values))
    if bad := [value for value in names if not isinstance(value, str)]:
        raise InputError(f"{what} must be names (strings), not {bad[0]!r}")
    return names


def _protected(path: Path, bench: Benchmark) -> str | None:
    """The folder of `bench` (its download, link output or Hugging Face cache folder) that `path` would write
    into, or None. The file itself is not resolved: in a Hugging Face cache download, the files are symlinks to
    blobs outside the snapshot folder, and replacing one would change the download."""
    absolute = Path(os.path.abspath(path))
    locations = [absolute.parent.resolve() / absolute.name, absolute.resolve()]
    folders = {"the download": bench.root}
    if bench.linked is not None:
        folders["the link output"] = bench.linked
    if bench.root.parent.name == "snapshots":  # <cache>/datasets--<owner>--<name>/snapshots/<revision>: its blobs
        folders["the Hugging Face cache folder of the download"] = bench.root.parent.parent
    return next((f"{what} {folder}" for what, folder in folders.items()
                 if any(place.is_relative_to(folder) for place in locations)), None)


def _splits_of(expected: Mapping) -> list[str]:
    """The splits of a reference row of one dataset, in SPLITS order."""
    return [split for split in layout.SPLITS if split in expected]


def _check_splits(found: Method, expected: Mapping, dataset: str, matched: bool, options: Options) -> list[str]:
    if matched:
        return ["test"]
    if found.reference and expected:
        return _splits_of(expected)
    if found.kind == "run":
        return [split for split in layout.SPLITS if (options.runs[found.key] / dataset / split).is_dir()]
    return ["test"] if _test_only(found, options) else list(layout.SPLITS)


def _refit(found: Method, options: Options) -> bool:
    """Whether the method is fitted here: a fit, or categorical_mlp with `options.refit`."""
    return found.kind == "fit" or (found.key == "categorical_mlp" and options.refit)


def _test_only(found: Method, options: Options) -> bool:
    """Whether the method reads a published prediction file, which scores the test split only."""
    return found.key in _TEXT_FILES or (found.key == "categorical_mlp" and not options.refit)


def _test_only_reason(found: Method, dataset: str) -> str:
    hint = ": pass refit=True (--refit) to fit it" if found.key == "categorical_mlp" else ""
    return f"predictions/{dataset}/{_TEXT_FILES.get(found.key, 'mlp')}.parquet scores the test split only{hint}"


def _no_clicks_1m_settings(dataset: str) -> str:
    return f"clicks_1m has settings for {', '.join(CLICKS_1M)} only, not {dataset}"


def _check_one(bench: Benchmark, found: Method, dataset: str, split: str, expected: dict | None,
               settings: dict | None, matched: bool, options: Options) -> Check:
    # Missing optional inputs are found by _missing (or raise Incomplete or MissingExtra): "skipped". An error
    # beyond them means inputs that contradict each other or the benchmark: "differs". The other rows go on.
    try:
        if missing := _missing(bench, found, dataset, split, matched, options):
            return Check(found.key, dataset, split, "skipped", missing)
        scored = score(bench, found.key, dataset, split, matched=matched, options=options)
    except (Incomplete, MissingExtra) as reason:
        return Check(found.key, dataset, split, "skipped", str(reason))
    except (InputError, IntegrityError) as reason:
        return Check(found.key, dataset, split, "differs", str(reason))
    actual = scored.result
    if expected is None:
        return Check(found.key, dataset, split, "reported", f"{_means(actual)} (no reference row)")
    refit = _refit(found, options)
    changed, noted = _setting_differences(scored.settings, settings) if refit else ([], [])
    if actual == expected and not changed:
        return Check(found.key, dataset, split, "exact", "; ".join([_means(actual), *noted]))
    deltas = {name: abs(actual[name]["mean"] - value["mean"]) if isinstance(actual.get(name), dict) else np.inf
              for name, value in expected.items() if isinstance(value, dict)}
    largest = max(deltas.values(), default=0.0)
    tolerance = TOLERANCE.get(found.key)
    same_users = actual["n_users"] == expected.get("n_users")
    if refit and not changed and tolerance is not None and same_users and largest <= tolerance:
        return Check(found.key, dataset, split, "within",
                     "; ".join([_means(actual), f"largest difference {largest:.6f} <= {tolerance}", *noted]))
    differences = [] if same_users else [f"n_users {actual['n_users']} (reference {expected.get('n_users')})"]
    differences += [f"{name} {actual[name]['mean'] if name in actual else None} (reference "
                    f"{expected[name]['mean']})" for name in sorted(deltas, key=lambda name: -deltas[name])
                    if deltas[name] > 0]
    if not differences and actual != expected:
        differences.append("the 95% intervals differ")
    return Check(found.key, dataset, split, "differs", "; ".join([*changed, *differences, *noted]))


def _setting_differences(actual: Mapping, reference: Mapping | None) -> tuple[list[str], list[str]]:
    """(settings of a refit that differ from its reference row's, those that may differ off the reference
    platform), as "name value (reference value)"."""
    if not reference:
        return [], []
    actual = json.loads(json.dumps(actual))  # tuples as lists, as in the reference file
    changed: list[str] = []
    noted: list[str] = []
    for name in sorted(set(actual) & set(reference)):
        if actual[name] != reference[name]:
            text = f"{name} {actual[name]} (reference {reference[name]})"
            (noted if name in _PLATFORM_SETTINGS else changed).append(text)
    return changed, noted


def _missing(bench: Benchmark, found: Method, dataset: str, split: str, matched: bool,
             options: Options) -> str | None:
    """Why the method cannot be scored here (a missing optional input, setting or extra), or None."""
    if split != "test" and _test_only(found, options):
        return _test_only_reason(found, dataset)
    for rel in _part_files(found, dataset, matched, options):
        if absent := _absent(bench, rel, "run `textprefbench download --include baselines`"):
            return absent
    if found.kind == "run":
        return _missing_run(bench, options.runs[found.key], dataset, split, matched)
    if _refit(found, options):
        return _missing_fit(bench, found, dataset, split, options)
    return None


def _missing_run(bench: Benchmark, folder: Path, dataset: str, split: str, matched: bool) -> str | None:
    if not (folder / dataset / split).is_dir():
        return f"the run folder {folder} has no {dataset}/{split}: pass the --out folder of `textprefbench run`"
    sample = _run_sample(bench, folder, dataset, split)
    if matched and sample is not None and sample < len(matched_users(bench, dataset)):
        return f"the run {folder} scored {sample} users of {dataset}, fewer than the matched users"
    return None


def _missing_fit(bench: Benchmark, found: Method, dataset: str, split: str, options: Options) -> str | None:
    """Why a fit cannot run: no settings for the dataset, an input table or the [baselines] extra missing."""
    if found.key == "clicks_1m" and dataset not in CLICKS_1M:
        return _no_clicks_1m_settings(dataset)
    if found.key == "categorical_mlp" and dataset not in mlp.PAPER_SETTINGS:
        return f"categorical_mlp has paper settings for {', '.join(mlp.PAPER_SETTINGS)} only, not {dataset}"
    if found.key == "clicks_1m" and (missing := _missing_linked(bench, dataset, options)):
        return missing
    if found.key in ("item_als", "item_als_alpha40"):
        for table, part in (("cooccurrences", "pool"), ("history", "test"), ("history", "train")):
            if absent := _absent(bench, layout.table_path(dataset, table, part), "download it again"):
                return f"item ALS reads {table} ({part}): {absent}"
    for module in _MLP_MODULES if found.key == "categorical_mlp" else _ALS_MODULES:
        try:
            require(module, "baselines")
        except MissingExtra as error:
            return str(error)
    return None


def _missing_linked(bench: Benchmark, dataset: str, options: Options) -> str | None:
    """Why clicks_1m lacks the pool of a link output (interactions/pool), or None."""
    return _linked(bench, options).missing_linked(dataset, "interactions", "pool")


def _absent(bench: Benchmark, rel: str, fix: str) -> str | None:
    """Why the download file `rel` cannot be read (not listed, or not downloaded and not fetchable), or None."""
    if rel not in bench.manifest["files"]:
        return f"the download has no {rel}"
    if not (bench.root / rel).is_file() and (bench.offline or bench.revision is None):
        return f"{rel} is not downloaded: {fix}"
    return None


def _part_files(found: Method, dataset: str, matched: bool, options: Options) -> list[str]:
    """The files of the baselines part (weights, predictions) the method reads."""
    files = [f"predictions/{dataset}/{name}.parquet" for name in ("luna", "luna_hub")] if (
        matched or found.key in _TEXT_FILES) else []
    if found.key in _TEXT_FILES:
        files.append(f"predictions/{dataset}/{_TEXT_FILES[found.key]}.parquet")
    elif found.key in ("als", "als_alpha40"):
        files.append(f"weights/{dataset}/als-{1 if found.key == 'als' else 40}.npz")
    elif found.key == "categorical_mlp" and not options.refit:
        files.append(f"predictions/{dataset}/mlp.parquet")
    return files


def _means(summary: dict) -> str:
    return ", ".join(f"{name} {value['mean']}" for name, value in summary.items() if isinstance(value, dict))


# --- scorers: (method, bench, dataset, split, candidates, options) -> (scores, settings) -----------------------


def _random(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
            options: Options) -> tuple[np.ndarray, dict]:
    """All scores tied: the metrics take the exact expectation over random orders."""
    return simple.random_scores(frame), {}


def _popularity(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
                options: Options) -> tuple[np.ndarray, dict]:
    """The item's number of ratings by pool users (items.rating_count)."""
    return simple.benchmark_popularity(bench, dataset, frame), {}


def _tag_overlap(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
                 options: Options) -> tuple[np.ndarray, dict]:
    """Tags shared by the user's profile and the item's tags of the user's split vocabulary."""
    return tag_features.benchmark_tag_overlap(bench, dataset, split, frame), {}


def _als(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
         options: Options) -> tuple[np.ndarray, dict]:
    """The shipped ALS factors (weights/<ds>/als-{1,40}.npz)."""
    return als.score(als.load_weights(bench, dataset, 1 if found.key == "als" else 40), frame), {}


def _prediction_file(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
                     options: Options) -> tuple[np.ndarray, dict]:
    """A published prediction file of the test split (categorical_mlp with `options.refit`: a fit)."""
    if _refit(found, options):
        return _mlp_refit(bench, dataset, split, frame, options)
    if split != "test":
        raise InputError(_test_only_reason(found, dataset))
    name = _TEXT_FILES.get(found.key, "mlp")
    return _aligned(frame, bench.predictions(dataset, name), f"predictions/{dataset}/{name}.parquet"), {}


def _mlp_refit(bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
               options: Options) -> tuple[np.ndarray, dict]:
    def fit() -> tuple[pd.DataFrame, dict]:
        fitted, scores, settings = mlp.benchmark_mlp(bench, dataset, split, seed=options.seed)
        return fitted[PAIR].assign(score=scores), settings

    predictions, settings = _memoised(("categorical_mlp", *bench.key(), dataset, split, options.seed), fit)
    return _aligned(frame, predictions, f"the MLP fitted on {dataset} ({split})"), dict(settings)


def _clicks_1m(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
               options: Options) -> tuple[np.ndarray, dict]:
    """Tuned ALS fitted on about one million pool clicks (whole pool users in random order, `als.cap_pool`), with
    the profile items of the evaluated users folded in. 0 for an item no kept pool user has, or for a user without
    a profile item the model knows."""
    if dataset not in CLICKS_1M:
        raise InputError(_no_clicks_1m_settings(dataset))
    settings = dict(CLICKS_1M[dataset], seed=options.seed)
    scores, n_interactions = als.benchmark_scores(_linked(bench, options), dataset, split, frame,
                                                  threads=0 if options.threads is None else options.threads,
                                                  **settings)
    return scores, {**settings, "n_interactions": n_interactions}


def _item_als(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
              options: Options) -> tuple[np.ndarray, dict]:
    """Item ALS on pooled co-occurrences and the train and test histories, both splits from one fit."""
    alpha = 1.0 if found.key == "item_als" else 40.0
    threads = ITEM_ALS_THREADS if options.threads is None else options.threads
    settings = {"alpha": alpha, **ITEM_ALS, "seed": options.seed}

    def fit() -> dict[str, pd.DataFrame]:
        scores = item_als.fit_score(bench, dataset, **settings, threads=threads)
        return {part: bench.candidates(dataset, part)[PAIR].assign(score=values) for part, values in scores.items()}

    fitted = _memoised((found.key, *bench.key(), dataset, options.seed, threads), fit)
    return _aligned(frame, fitted[split], f"item ALS on {dataset} ({split})"), settings


def _run(found: Method, bench: Benchmark, dataset: str, split: str, frame: pd.DataFrame,
         options: Options) -> tuple[np.ndarray, dict]:
    """The final scores of a saved run (llm.results.evaluate: the run's inputs checked, unscored pairs 0.5)."""
    from textprefbench.llm import results

    folder = options.runs[found.key]
    printed = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="textprefbench-run-") as export, contextlib.redirect_stdout(printed):
        row = results.evaluate(bench, folder, split, [dataset], export=Path(export)).get(dataset)
        predictions = pd.read_parquet(Path(export) / f"{dataset}.parquet") if row is not None else None
    if row is None or predictions is None:
        raise Incomplete(f"{folder}: {printed.getvalue().strip() or f'{dataset} is not complete'}")
    settings = {"run": str(folder), **{name: row[name] for name in results.COUNTS if name in row}}
    return _aligned(frame, predictions, f"the run {folder} ({dataset}, {split})"), settings


def _run_sample(bench: Benchmark, folder: Path, dataset: str, split: str) -> int | None:
    """The --max-users of a run's dataset and split (None: all users)."""
    from textprefbench.llm import results

    parts = results.load_parts(Path(folder) / dataset / split, bench=bench)
    return next(iter(parts.values())).get("max_users")


_SCORERS: Mapping[str, Callable[..., tuple[np.ndarray, dict]]] = MappingProxyType({
    "random": _random, "popularity": _popularity, "tag_overlap": _tag_overlap, "als": _als, "als_alpha40": _als,
    "categorical_mlp": _prediction_file, **dict.fromkeys(_TEXT_FILES, _prediction_file), "clicks_1m": _clicks_1m,
    "item_als": _item_als, "item_als_alpha40": _item_als})

_FILES, _FIT, _NONE = frozenset({"baselines"}), frozenset({"extra"}), frozenset[str]()
METHODS: Mapping[str, Method] = MappingProxyType({found.key: found for found in (
    Method("random", "Random", _NONE, "file", interval=False),
    Method("popularity", "Popularity", _NONE, "file"),
    Method("tag_overlap", "Tag overlap", _NONE, "file"),
    Method("als", "ALS, default", _FILES, "file"),
    Method("als_alpha40", "ALS, alpha 40", _FILES, "file"),
    Method("categorical_mlp", "Categorical MLP", _FILES, "file"),
    Method("text_gpt-6-luna", "GPT-6 Luna with reviews", _FILES, "file"),
    Method("text_gpt-6-luna_hub", "GPT-6 Luna Hub only", _FILES, "file"),
    Method("text_gpt-6.3-astra_hub", "GPT-6.3 Astra Hub only", _FILES, "file"),
    Method("clicks_1m", "Tuned ALS, 1M clicks", _FIT | {"linked"}, "fit"),
    Method("item_als", "Item ALS", _FIT, "fit", reference=False),
    Method("item_als_alpha40", "Item ALS, alpha 40", _FIT, "fit", reference=False),
)})


# --- helpers ---------------------------------------------------------------------------------------------------


def _aligned(frame: pd.DataFrame, predictions: pd.DataFrame, what: str) -> np.ndarray:
    """The scores of `predictions` (user_id, item_id, score) for the rows of `frame`. For the users of `frame`,
    the predictions must hold exactly its pairs (IntegrityError otherwise)."""
    users = frame.user_id.unique()
    own = predictions[predictions.user_id.isin(users)]
    if absent := len(set(users) - set(own.user_id)):
        raise IntegrityError(f"{what} has no scores for {absent} of the {len(users)} users asked for: it scores "
                             f"{predictions.user_id.nunique()} users")
    if own.duplicated(PAIR).any():
        raise IntegrityError(f"{what} lists a pair twice")
    scores = frame[PAIR].merge(own[[*PAIR, "score"]], on=PAIR, how="left").score.to_numpy(dtype=np.float64)
    missing = int(np.isnan(scores).sum())
    if missing or len(own) != len(frame):
        raise IntegrityError(f"{what} does not score exactly the candidate pairs of its users ({len(own)} scores "
                             f"for {len(frame)} pairs, {missing} pairs without a score)")
    return scores


def _linked(bench: Benchmark, options: Options) -> Benchmark:
    """`bench` with the link output `options.linked`, if given."""
    from textprefbench.data import Benchmark

    if options.linked is None or bench.linked == options.linked.resolve():
        return bench
    linked = Benchmark(bench.root, linked=options.linked)
    linked.offline = bench.offline
    return linked


def _memoised(key: tuple, compute: Callable[[], object]):
    """`compute()`, memoised for the last _MEMO_SIZE keys of this process."""
    if key in _memo:
        _memo.move_to_end(key)
        return _memo[key]
    value = _memo[key] = compute()
    while len(_memo) > _MEMO_SIZE:
        _memo.popitem(last=False)
    return value

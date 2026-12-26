"""Hyperparameter tuning as the paper did it (docs/study.md; [baselines] extra for cf and mlp): `fit` scores one
config of a grid on split train (configs run in parallel), `select` picks the best by mean NDCG@10 (ties: the first
in grid order) and fits it on split test, `collect` gathers the selected test rows (`baselines.save`). Grids are the
paper's (scripts/jobs: `3-*CF_grid-search_*`, `4-*CF_default-hyperparams_*`,
`3-*SupervisedTabular_v2_unclustered-mlp_*`). Files under `out`:

    <out>/<grid>/<dataset>/train/<config id>.json   one per config (+ .parquet with predictions)
    <out>/<grid>/<dataset>/selected.json            the ranking and the chosen config
    <out>/<grid>/<dataset>/test/<config id>.json    the chosen config on split test (+ .parquet)
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import os
import platform
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from textprefbench import datasets, fileio, identity, metrics
from textprefbench._version import __version__
from textprefbench.errors import InputError, IntegrityError, check_int, check_seed
from textprefbench.link.tables import check_locations
from textprefbench.models import als, mlp, sampling, simple, tag_features
from textprefbench.tags import profile_inputs, profiles_digest

if TYPE_CHECKING:
    from textprefbench.baselines import Scored
    from textprefbench.data import Benchmark
    from textprefbench.llm.profiles import ProfileSet
    from textprefbench.tags import TagSet

FORMAT = 1
METHODS = ("cf", "cf_default", "mlp", "popularity", "tag_overlap")
CF_METHODS = ("cf", "cf_default")
TABLE1_CAPS = (100_000, 1_000_000)  # the training caps of CF in the paper's Table 1
PAPER_CAPS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000)  # its scaling figures
CF_AXES: Mapping[str, tuple] = MappingProxyType({
    "factors": (10, 25, 50, 100, 250, 500, 1000), "regularization": (0.01, 0.1),
    "alpha": (0.4, 1.0, 4.0, 10.0, 40.0, 100.0, 400.0, 1000.0, 4000.0, 10000.0, 40000.0), "iterations": (100,)})
CF_DEFAULT: Mapping[str, object] = MappingProxyType({"factors": 100, "regularization": 0.01, "alpha": 1.0,
                                                     "iterations": 15})
MLP_AXES: Mapping[str, tuple] = MappingProxyType({
    "hidden": ((32,), (64,), (128,), (64, 32)), "alpha": (1e-4, 1e-3, 1e-2, 0.1, 1.0),
    "negatives_per_positive": (5, 10, 20, 50), "sampling": ("popularity", "random")})
CF_SETTINGS = ("factors", "regularization", "alpha", "iterations", "max_interactions", "seed")  # of als.pool_model
# method -> the settings each of its grid points sets, in the axes or fixed (popularity and tag_overlap have none)
SETTINGS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "cf": CF_SETTINGS, "cf_default": CF_SETTINGS,
    "mlp": ("hidden", "alpha", "negatives_per_positive", "sampling", "seed")})
# Options, the first four for a dataset directory built from source data, which holds the tables they read: setting
# -> (default, its values, the methods it applies to). A grid records one in its fixed values only when it is not the
# default, so that grids without them keep their config ids and digests.
OPTIONS: Mapping[str, tuple[object, tuple, tuple[str, ...]]] = MappingProxyType({
    "cap_users": ("draw", als.CAP_USERS, CF_METHODS),
    "matrix_order": ("appearance", als.MATRIX_ORDERS, CF_METHODS),
    "negatives_from": ("items", sampling.NEGATIVE_POOLS, ("mlp",)),
    "heldout_positives": (False, (False, True), ("mlp",)),
    "exclude_from_negatives": ("candidates", sampling.EXCLUSIONS, ("mlp",)),
    "shuffle_pairs": (False, (False, True), ("mlp",))})
INPUT_SETTINGS = ("max_interactions", *OPTIONS)  # fixed in a grid: one grid has one set of inputs and options
# method -> the revision of its fitting code, in the inputs of its results from 2 on: raise it when a change alters
# the results of the same settings, so that `fit`, `select` and `collect` refuse the earlier code's results (config
# ids stay; `_read_result`).
# mlp 2: negatives of equal weight drawn uniformly without `p` (`sampling.sample_negatives`).
REVISIONS: Mapping[str, int] = MappingProxyType({"mlp": 2})
SELECTION_METRIC = "ndcg@10"  # the paper's Table 1: user-wise NDCG@10 on the validation users
REPORT_METRICS = ("auc", "ndcg@10", "mrr", "recall@10")  # the columns of Table 1
ALL_USERS = "all"  # the grid name part of an uncapped CF grid


@dataclass(frozen=True)
class Config:
    """One grid point: `values` are the method's settings, the fixed ones (seed, max_interactions) included."""

    method: str
    index: int
    values: Mapping[str, object]

    @property
    def id(self) -> str:
        """f"{method}-" + the first 12 hex digits of the SHA-256 of the canonical JSON of the values."""
        return f"{self.method}-{hashlib.sha256(identity.canonical_json(dict(self.values))).hexdigest()[:12]}"


@dataclass(frozen=True)
class Grid:
    """A method's grid: the product of `axes` (declared order, the last axis fastest), each point with `fixed`."""

    method: str
    axes: Mapping[str, tuple] = field(default_factory=dict)
    fixed: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise InputError(f"unknown method {self.method!r}: use one of {', '.join(METHODS)}")
        object.__setattr__(self, "axes", MappingProxyType({key: tuple(_value(v) for v in values)
                                                           for key, values in dict(self.axes).items()}))
        object.__setattr__(self, "fixed", MappingProxyType({key: _value(v) for key, v in dict(self.fixed).items()}))
        if shared := sorted(set(self.axes) & set(self.fixed)):
            raise InputError(f"grid {self.method}: {', '.join(shared)} is both an axis and fixed")
        if empty := [key for key, values in self.axes.items() if not values]:
            raise InputError(f"grid {self.method}: the axis {empty[0]} has no values")
        if chosen := [key for key in self.axes if key in INPUT_SETTINGS]:
            raise InputError(f"grid {self.method}: {chosen[0]} cannot be an axis (one grid has one set of inputs and "
                             "options): give it as a fixed value, in one grid per value")
        if (expected := SETTINGS.get(self.method)) is not None:
            given = {*self.axes, *self.fixed}
            optional = {name for name, (_, _, methods) in OPTIONS.items() if self.method in methods}
            if unknown := sorted(given - set(expected) - optional):
                raise InputError(f"grid {self.method}: {unknown[0]} is not a setting of {self.method}: use "
                                 f"{', '.join(expected)}")
            if missing := [key for key in expected if key not in given]:
                raise InputError(f"grid {self.method}: the setting {missing[0]} is missing: give it as an axis or "
                                 "fixed")

    @property
    def name(self) -> str:
        """The method, for CF its training cap, and a seed other than 0: "cf-1000000", "cf-all",
        "cf_default-100000", "mlp", "mlp-seed123", ... Grids of other seeds thus keep their own selection."""
        name = self.method
        if self.method in CF_METHODS:
            cap = self.fixed.get("max_interactions")
            name += f"-{ALL_USERS if cap is None else cap}"
        if self.fixed.get("seed", 0) != 0:
            name += f"-seed{self.fixed['seed']}"
        return name

    def configs(self) -> list[Config]:
        keys = list(self.axes)
        return [Config(self.method, index, MappingProxyType({**dict(zip(keys, point)), **self.fixed}))
                for index, point in enumerate(itertools.product(*self.axes.values()))]

    def config(self, config_id: str) -> Config:
        """The config with this id; InputError naming the grid otherwise."""
        for found in self.configs():
            if found.id == config_id:
                return found
        raise InputError(f"grid {self.name} has no config {config_id!r}: list them with `textprefbench tune grid "
                         f"--method {self.method}`")

    def sha256(self) -> str:
        """The grid's identity: its method, fixed values and axes in their order, which sets the grid indices and so
        the winner of a tie."""
        return hashlib.sha256(identity.canonical_json({"method": self.method, "axes": list(self.axes.items()),
                                                       "fixed": dict(self.fixed)})).hexdigest()


def grid(method: str, *, max_interactions: int | None = 1_000_000, seed: int = 0, **options: object) -> Grid:
    """The grid of `method`: cf (154 points), cf_default (1), mlp (160), popularity and tag_overlap (1, no
    settings). `max_interactions`: the training cap of the CF grids (None: the whole pool); ignored otherwise.
    `seed`: of the fits (the benchmark's 0). `options`: OPTIONS, each kept by the methods it applies to and
    recorded only when not its default."""
    seed = check_seed(seed)
    chosen = check_options(options, method)
    if method in CF_METHODS:
        if max_interactions is not None:
            max_interactions = check_int(max_interactions, "max_interactions", minimum=1)
        if chosen.get("cap_users") == "table":
            als.cap_table(max_interactions)  # a train_caps table per cap: refused without one
        fixed = {"max_interactions": max_interactions, "seed": seed, **chosen}
        if method == "cf":
            return Grid(method, CF_AXES, fixed)
        return Grid(method, {}, {**CF_DEFAULT, **fixed})
    if method == "mlp":
        return Grid(method, MLP_AXES, {"seed": seed, **chosen})
    return Grid(method)


def grids(methods: Sequence[str] = METHODS, *, caps: Sequence[int | None] = TABLE1_CAPS, seed: int = 0,
          **options: object) -> list[Grid]:
    """The grids of `methods`, CF ones once per training cap of `caps`, with the OPTIONS `options`."""
    return [grid(method, max_interactions=cap, seed=seed, **options) for method in dict.fromkeys(methods)
            for cap in (caps if method in CF_METHODS else [None])]


def check_options(options: Mapping[str, object], method: str | None = None) -> dict:
    """The OPTIONS of `options` that are not their default and apply to `method` (all methods if None); InputError
    for an unknown option or value."""
    chosen = {}
    for name, value in options.items():
        if name not in OPTIONS:
            raise InputError(f"unknown option {name!r}: use {', '.join(OPTIONS)}")
        default, values, methods = OPTIONS[name]
        if not any(value is allowed or (type(value) is type(allowed) and value == allowed) for allowed in values):
            raise InputError(f"{name} must be one of {', '.join(map(str, values))}, not {value!r}")
        if value != default and (method is None or method in methods):
            chosen[name] = value
    return chosen


# --- scoring ---------------------------------------------------------------------------------------------------


def score(bench: Benchmark, config: Config, dataset: str, split: str, *, profiles: ProfileSet | None = None,
          tags: TagSet | None = None, threads: int = 0, allow_missing: bool = False
          ) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """(the split's candidates in file order, float64 scores aligned with them, fit settings) of one config. cf and
    cf_default take the clicks_1m path (`als.pool_model`, `als.fold_in_scores`); own `profiles` need own `tags` for
    mlp and tag_overlap."""
    datasets.check_split(split)
    values: dict[str, Any] = dict(config.values)
    if config.method == "mlp":  # it reads the candidates itself
        candidates, scores, settings = mlp.benchmark_mlp(
            bench, dataset, split, alpha=values["alpha"], negatives_per_positive=values["negatives_per_positive"],
            hidden=tuple(values["hidden"]), seed=values["seed"], sampling=values["sampling"], profiles=profiles,
            tags=tags, allow_missing=allow_missing, **{name: values[name] for name in OPTIONS if name in values})
        return candidates, scores, {key: settings[key] for key in ("n_pairs", "n_positive", "n_tags", "epochs")}
    candidates = bench.candidates(dataset, split)
    if config.method in CF_METHODS:
        scores, n_interactions = als.benchmark_scores(bench, dataset, split, candidates,
                                                      threads=check_int(threads, "threads"), **values)
        return candidates, scores, {"n_interactions": n_interactions}
    if config.method == "popularity":
        return candidates, simple.benchmark_popularity(bench, dataset, candidates), {}
    return candidates, tag_features.benchmark_tag_overlap(bench, dataset, split, candidates, profiles=profiles,
                                                          tags=tags, allow_missing=allow_missing), {}


def inputs(bench: Benchmark, config: Config, dataset: str, split: str, *, profiles: ProfileSet | None = None,
           tags: TagSet | None = None, allow_missing: bool = False) -> dict:
    """The digests of the tables a config reads on `split`, keyed "<table>/<split>" ("pool", "items" and
    "item_tags/<vocabulary>" otherwise); own profiles as "own:<digest>", own item tags as "own:<digest>". With own
    profiles, "published_profiles/<split>" and "user_order/<split>" define the users they must cover; "code_revision"
    the method's REVISIONS."""
    method = config.method
    found: dict[str, object] = {f"candidates/{split}": bench.input_digest(dataset, "candidates", split),
                                **({"code_revision": REVISIONS[method]} if method in REVISIONS else {})}
    if method in CF_METHODS:
        found[f"history/{split}"] = bench.input_digest(dataset, "history", split)
        found["pool"] = bench.input_digest(dataset, "interactions", "pool")
    elif method == "popularity":
        found["items"] = bench.input_digest(dataset, "items", "items")
    elif method in ("mlp", "tag_overlap"):
        sources = _profile_splits(method, split)
        if method == "mlp":
            found["items"] = bench.input_digest(dataset, "items", "items")
            found["candidates/train"] = bench.input_digest(dataset, "candidates", "train")
        for source in sources:
            found[f"profiles/{source}"] = profiles_digest(bench, dataset, source, profiles)
            if profiles is not None:  # the published profiles and user_order define the users own ones must cover
                found[f"published_profiles/{source}"] = bench.input_digest(dataset, "profiles", source)
            if method == "mlp":
                found[f"history/{source}"] = bench.input_digest(dataset, "history", source)
            if method == "mlp" or profiles is not None:
                found[f"user_order/{source}"] = bench.input_digest(dataset, "user_order", source)
        found[f"item_tags/{split}"] = ("own:" + tags.digest(dataset, split) if tags is not None
                                       else bench.input_digest(dataset, "item_tags", "items"))
        if allow_missing and profiles is not None:
            found["missing_profiles"] = "allowed"  # users without an own profile get no tags
    return dict(sorted({**found, **option_inputs(bench, config, dataset, split)}.items()))


def option_inputs(bench: Benchmark, config: Config, dataset: str, split: str) -> dict:
    """The digests of the tables the OPTIONS of `config` read (train_caps/<cap>, catalogue, heldout/<split>);
    InputError naming the option when the dataset has no such table."""
    values, tables = config.values, []
    if values.get("cap_users") == "table":
        tables.append(("--cap-users table", "train_caps", als.cap_table(values["max_interactions"])))
    if values.get("negatives_from") == "catalogue":
        tables.append(("--negatives-from catalogue", "catalogue", "items"))
    if values.get("heldout_positives"):
        tables += [("--heldout-positives", "heldout", source) for source in _profile_splits(config.method, split)]
    found = {}
    for option, table, part in tables:
        if datasets.table_path(dataset, table, part) not in bench.manifest["files"]:
            raise InputError(f"{option} reads the table {table}/{part}, which {bench.root} has not for {dataset}: "
                             "pass a dataset directory built from source data that holds it, or leave the option out")
        found[f"{table}/{part}" if part != "items" else table] = bench.input_digest(dataset, table, part)
    return found


def _profile_splits(method: str, split: str) -> list[str]:
    """The splits whose profiles a config of `method` reads when it scores `split`."""
    return datasets.training_splits(split) if method == "mlp" else [split]


def _sources(bench: Benchmark, config: Config, dataset: str, split: str, profiles: ProfileSet | None,
             tags: TagSet | None, allow_missing: bool) -> tuple[dict | None, dict | None]:
    """(profiles: {split: {digest, writer_model, missing}}, tags: {digest, embedder, embedder_commit, k,
    batch_size}) of the profiles and item tags a config reads, for people reading a result; None if it reads
    none."""
    if config.method not in ("mlp", "tag_overlap"):
        return None, None
    sources = _profile_splits(config.method, split)
    found_profiles = {}
    for source in sources:
        found = profile_inputs(bench, dataset, source, profiles, allow_missing)
        found_profiles[source] = {"digest": found["profiles"], "writer_model": found["writer_model"],
                                  "missing": found["missing_profiles"]}
    if tags is None:
        found_tags = {"digest": bench.input_digest(dataset, "item_tags", "items"), "published": True}
    else:
        provenance = tags.provenance(dataset, split)
        found_tags = {"digest": "own:" + tags.digest(dataset, split), "folder": str(tags.root.resolve()),
                      **{key: provenance.get(key) for key in ("embedder", "embedder_commit", "k", "batch_size")}}
    return found_profiles, found_tags


# --- fit, select, collect --------------------------------------------------------------------------------------


def result_path(out: Path, grid: Grid, dataset: str, split: str, config: Config) -> Path:
    return Path(out) / grid.name / dataset / split / f"{config.id}.json"


def check_out(bench: Benchmark, out: Path, results: Iterable[Path] = (), *, save_predictions: bool,
              flag: str = "out") -> None:
    """InputError unless `link.tables.check_locations` lets `fit` write the result files `results` it does not keep
    (`_kept`) and, with `save_predictions` (they name users, so private), their predictions under `out`. `fit` checks
    its result before the scores, `tune fit` and `tune grid` all of theirs before anything else."""
    check_locations(bench, out, flag=flag, private=save_predictions,  # predictions name users
                    files=[file for path in results if not _kept(path, save_predictions)
                           for file in (path, *([path.with_suffix(".parquet")] if save_predictions else []))])


def fit(bench: Benchmark, grid: Grid, config: Config, dataset: str, out: Path, *, profiles: ProfileSet | None = None,
        tags: TagSet | None = None, threads: int = 0, ties: metrics.TieMode = "average",
        save_predictions: bool = False, allow_missing: bool = False) -> Path:
    """Score one config on split train and write its result (and predictions with `save_predictions`); returns the
    JSON path. A result of the same config, grid, inputs and tie mode is kept (a rerun resumes); one with other
    values is an InputError ("use another --out")."""
    return _fit_split(bench, grid, config, dataset, "train", out, profiles=profiles, tags=tags, threads=threads,
                      ties=ties, save_predictions=save_predictions, allow_missing=allow_missing)


def select(bench: Benchmark, grid: Grid, dataset: str, out: Path, *, profiles: ProfileSet | None = None,
           tags: TagSet | None = None, metric: str = SELECTION_METRIC, partial: bool = False, threads: int = 0,
           allow_missing: bool = False) -> dict:
    """Pick the config with the highest unrounded mean `metric` on split train (ties: the lowest grid index), fit it
    on split test with the train results' tie mode, and write the test result, its predictions and `selected.json`
    (the last selection; returned). Every config needs its train result unless `partial`; results of another grid,
    tie mode or inputs are an InputError; a test result of the same identity is kept."""
    if metric not in REPORT_METRICS:
        raise InputError(f"unknown selection metric {metric!r}: use one of {', '.join(REPORT_METRICS)}")
    configs = grid.configs()
    current = identity.inputs_sha256(inputs(bench, configs[0], dataset, "train", profiles=profiles, tags=tags,
                                            allow_missing=allow_missing))
    found, missing = [], []
    for config in configs:
        path = result_path(out, grid, dataset, "train", config)
        if not path.is_file():
            missing.append(config.id)
            continue
        saved = _read_result(path)
        if saved.get("grid_sha256") != grid.sha256() or saved.get("config_id") != config.id:
            raise InputError(f"{path} is a result of another grid: use another --out")
        if saved.get("inputs_sha256") != current:
            differ = identity.differing(saved.get("inputs", {}), inputs(bench, config, dataset, "train",
                                                                        profiles=profiles, tags=tags,
                                                                        allow_missing=allow_missing))
            raise InputError(f"{path} was fitted on other inputs ({', '.join(differ)} differ): pass the inputs it "
                             "was fitted on, or fit it again into another --out")
        found.append((config, saved))
    cap = (f", or choose the training caps to select with --max-interactions (this grid's: "
           f"{grid.fixed.get('max_interactions') or 'none'})" if grid.method in CF_METHODS else "")
    if not found and (differ := _other_options(out, grid, dataset)):
        flags = ", ".join("--" + name.replace("_", "-") for name in differ)
        raise InputError(f"the train results of {grid.name} on {dataset} under {out} were fitted with other options "
                         f"({flags} differ): pass the options of their `tune grid`")
    if missing and not partial:
        raise InputError(f"{len(missing)} of {len(configs)} configs of {grid.name} on {dataset} have no train result "
                         f"(first {missing[0]}): run `textprefbench tune fit` for them, or pass --partial{cap}")
    if not found:
        raise InputError(f"no config of {grid.name} on {dataset} has a train result under {out}: run `textprefbench "
                         f"tune fit` first{cap}")
    modes = {saved["ties"] for _, saved in found}
    if len(modes) > 1:
        raise InputError(f"the train results of {grid.name} on {dataset} use different tie modes "
                         f"({', '.join(sorted(modes))}): fit them again with one --ties")
    ties = modes.pop()
    ranking = sorted(({"config_id": config.id, "grid_index": config.index, "value": saved["means"][metric]}
                      for config, saved in found), key=lambda row: (-row["value"], row["grid_index"]))
    best = grid.config(ranking[0]["config_id"])
    train = next(saved for config, saved in found if config.id == best.id)
    test = _fit_split(bench, grid, best, dataset, "test", out, profiles=profiles, tags=tags, threads=threads,
                      ties=ties, save_predictions=True, allow_missing=allow_missing)
    selected = {"format": FORMAT, "kind": "tune-select", "version": __version__, "grid": grid.name,
                "grid_sha256": grid.sha256(), "method": grid.method, "dataset": dataset, "metric": metric,
                "ties": ties, "n_configs": len(configs), "missing": missing, "inputs_sha256": current,
                "ranking": ranking,
                "selected": {"config_id": best.id, "grid_index": best.index, "config": dict(best.values),
                             "train": train["summary"]},
                "test": test.relative_to(Path(out) / grid.name / dataset).as_posix()}
    fileio.write_json_atomic(Path(out) / grid.name / dataset / "selected.json", selected)
    return selected


def _other_options(out: Path, grid: Grid, dataset: str) -> list[str]:
    """The seed and OPTIONS in which a train result of the grid's method under `out` differs from `grid` (empty if
    there is none): a config fitted with other options has another id, so `select` would not find it."""
    folder = Path(out) / grid.name / dataset / "train"
    keys = ("seed", *OPTIONS)
    for path in sorted(folder.glob("*.json")) if fileio.is_dir(folder) else []:
        saved = fileio.read_json(path)
        if isinstance(saved, dict) and saved.get("method") == grid.method and isinstance(saved.get("config"), dict):
            return identity.differing({key: saved["config"].get(key) for key in keys},
                                      {key: grid.fixed.get(key) for key in keys})
    return []


def selection(selected: Mapping[str, Any]) -> dict:
    """How a selected.json chose its config: the selection metric, the grid's number of configs, the ids of those
    without a train result (a `partial` selection), whether it was partial, and the digest of the train inputs."""
    missing = list(selected["missing"])
    return {"metric": selected["metric"], "n_configs": selected["n_configs"], "missing": missing,
            "partial": bool(missing), "inputs_sha256": selected["inputs_sha256"]}


def describe_selection(found: Mapping[str, Any]) -> str:
    """"" for a full selection by SELECTION_METRIC; otherwise its metric and how many configs it ranked, such as
    "by auc" or "partial 3/160"."""
    parts = []
    if found.get("metric") != SELECTION_METRIC:
        parts.append(f"by {found.get('metric')}")
    if found.get("missing"):
        parts.append(f"partial {found['n_configs'] - len(found['missing'])}/{found['n_configs']}")
    return ", ".join(parts)


def collect(bench: Benchmark, out: Path, *, runs: Mapping[str, Path] | None = None) -> list[Scored]:
    """The study rows (`rows="study"`, REPORT_METRICS) of every `<out>/<grid>/<dataset>/selected.json` (method key =
    grid name), each checked against its predictions and the current candidates (IntegrityError), plus the runs of
    `runs` (text_<name> -> folder, `baselines.score`) with the selections' one tie mode. Settings: grid, config,
    inputs, profiles, tags, ties, the train summary and `selection` (`describe_selection`)."""
    from textprefbench import baselines

    rows = [_study_row(bench, path) for path in _selections(Path(out))]
    modes = sorted({row.settings["ties"] for row in rows})
    if len(modes) > 1:
        raise InputError(f"the selections under {out} use different tie modes ({', '.join(modes)}): fit and select "
                         "them again with one --ties")
    ties = modes[0] if modes else "average"
    options = baselines.Options(runs=dict(runs or {}))
    for key, folder in options.runs.items():
        held = [dataset for dataset in bench.datasets if fileio.is_dir(folder / dataset / "test")]
        if not held:
            raise InputError(f"--runs {key}={folder} holds no <dataset>/test folder of a dataset of {bench.root}: "
                             "pass the --out folder of a `textprefbench run` on the test split")
        for dataset in held:
            found = baselines.score(bench, key, dataset, "test", options=options)
            summary = metrics.summarise(found.candidates, found.scores, metrics=REPORT_METRICS, ties=ties)
            rows.append(dataclasses.replace(found, settings={**found.settings, "ties": ties}, result=summary,
                                            rows="study"))
    return rows


def _selections(out: Path) -> list[Path]:
    """The files <out>/<grid>/<dataset>/selected.json, sorted. A folder that cannot be listed or searched is an
    OSError, where Path.glob (and Path.is_dir from Python 3.14) would skip it, and a study its rows."""
    if not fileio.is_dir(out):
        return []
    return [folder / "selected.json" for grid in sorted(out.iterdir()) if fileio.is_dir(grid)
            for folder in sorted(grid.iterdir()) if fileio.is_dir(folder) and "selected.json" in os.listdir(folder)]


def _study_row(bench: Benchmark, path: Path) -> Scored:
    """The selected test row of the selection `path`, checked against its predictions file and the current
    candidates."""
    from textprefbench import baselines

    selected = _read_json(path, "tune-select")
    result_file = path.parent / selected["test"]
    result = _read_result(result_file)
    dataset = selected["dataset"]
    if dataset not in bench.datasets:
        raise InputError(f"{path} is of dataset {dataset}, which {bench.root} does not hold")
    candidates = bench.candidates(dataset, "test")
    if result["inputs"].get("candidates/test") != bench.input_digest(dataset, "candidates", "test"):
        raise IntegrityError(f"{result_file} was scored on other test candidates than {bench.root}'s")
    again = (f"run `textprefbench tune select` for {selected['grid']} on {dataset} again, with the inputs of the "
             "selection (it fits the test split again)")
    if not _predictions_kept(result_file, result):
        raise IntegrityError(f"the predictions of {result_file} are missing or differ from the file the result "
                             f"recorded: {again}")
    predictions_file = result_file.parent / result["predictions"]["file"]
    predictions = metrics.read_predictions(predictions_file)
    summary = metrics.summarise(candidates, predictions, metrics=REPORT_METRICS, ties=result["ties"])
    if summary != result["summary"]:
        raise IntegrityError(f"the predictions {predictions_file} give another summary than {result_file}")
    scores = candidates[["user_id", "item_id"]].merge(predictions, on=["user_id", "item_id"], how="left")
    settings = {"grid": selected["grid"], "config_id": result["config_id"], "config": result["config"],
                "inputs": result["inputs"], "profiles": result.get("profiles"), "tags": result.get("tags"),
                "ties": result["ties"], "train": selected["selected"]["train"], "selection": selection(selected)}
    return baselines.Scored(selected["grid"], dataset, "test", candidates, scores.score.to_numpy(dtype=np.float64),
                            settings, summary, "study")


def _fit_split(bench: Benchmark, grid: Grid, config: Config, dataset: str, split: str, out: Path, *,
               profiles: ProfileSet | None, tags: TagSet | None, threads: int, ties: metrics.TieMode,
               save_predictions: bool, allow_missing: bool) -> Path:
    metrics.check_ties(ties)
    threads = check_int(threads, "threads")
    points = {found.id: found for found in grid.configs()}
    if config.method != grid.method or config.id not in points:
        raise InputError(f"config {config.id} is not a point of grid {grid.name}")
    config = points[config.id]  # the grid's own point: its index and values are recorded
    path = result_path(out, grid, dataset, split, config)
    check_out(bench, out, [path], save_predictions=save_predictions)
    used = inputs(bench, config, dataset, split, profiles=profiles, tags=tags, allow_missing=allow_missing)
    wanted = {"grid_sha256": grid.sha256(), "config_id": config.id, "inputs_sha256": identity.inputs_sha256(used),
              "ties": ties}
    if path.is_file():
        saved = _read_result(path)
        if {key: saved.get(key) for key in wanted} != wanted:
            differ = identity.differing({key: saved.get(key) for key in wanted}, wanted)
            raise InputError(f"{path} holds a result of other inputs or settings ({', '.join(differ)} differ): use "
                             "another --out")
        if _kept(path, save_predictions):
            return path  # a recorded predictions file that is missing or differs is written again with the result
    started = time.monotonic()
    candidates, scores, settings = score(bench, config, dataset, split, profiles=profiles, tags=tags,
                                         threads=threads, allow_missing=allow_missing)
    table = metrics.per_user(candidates, scores, metrics=REPORT_METRICS, ties=ties)
    summary = metrics.summarise(candidates, scores, metrics=REPORT_METRICS, ties=ties)
    predictions = None
    if save_predictions:
        target = path.with_suffix(".parquet")
        frame = candidates[["user_id", "item_id"]].assign(score=np.asarray(scores, dtype=np.float64))
        fileio.write_table_private(datasets.to_arrow(frame, where=str(target)), target, within=out)
        predictions = {"file": target.name, "sha256": fileio.sha256_file(target)}
    found_profiles, found_tags = _sources(bench, config, dataset, split, profiles, tags, allow_missing)
    fileio.write_json_atomic(path, {
        "format": FORMAT, "kind": "tune-result", "version": __version__, "grid": grid.name,
        "grid_sha256": wanted["grid_sha256"], "method": config.method, "dataset": dataset, "split": split,
        "config_id": config.id, "grid_index": config.index, "config": dict(config.values), "inputs": used,
        "inputs_sha256": wanted["inputs_sha256"], "profiles": found_profiles, "tags": found_tags, "ties": ties,
        "means": {name: float(table[name].to_numpy().mean()) for name in REPORT_METRICS},  # unrounded: selection
        "summary": summary, "settings": settings, "predictions": predictions, "platform": _platform(),
        "threads": threads, "seconds": round(time.monotonic() - started, 3)})
    return path


def _kept(path: Path, save_predictions: bool) -> bool:
    """Whether `fit` keeps the result file `path` as it is (if its identity is the current one): it exists and, with
    `save_predictions`, so does the predictions file it records (`_predictions_kept`)."""
    return path.is_file() and (not save_predictions or _predictions_kept(path, _read_result(path)))


def _predictions_kept(path: Path, saved: dict) -> bool:
    """Whether the result at `path` records a predictions file that is there with the recorded SHA-256."""
    recorded = saved.get("predictions")
    if not isinstance(recorded, dict) or not recorded.get("file"):
        return False
    target = path.parent / recorded["file"]
    return target.is_file() and fileio.sha256_file(target) == recorded.get("sha256")


def _read_result(path: Path) -> dict:
    """The tune-result at `path`; one of another revision of its method's fitting code (REVISIONS) is an InputError, so
    that no fit, select or collect mixes it with the current code's results."""
    saved = _read_json(path, "tune-result")
    found = saved.get("inputs")
    if not isinstance(found, dict) or found.get("code_revision") != REVISIONS.get(saved.get("method")):
        raise InputError(f"{path} is not a result of this textprefbench's {saved.get('method')} code (an earlier "
                         "revision gives other results for the same settings): fit and select again into another --out")
    return saved


def _read_json(path: Path, kind: str) -> dict:
    found = fileio.read_json(path)
    if not isinstance(found, dict) or found.get("kind") != kind or found.get("format") != FORMAT:
        raise InputError(f"{path} is not a {kind} file of this textprefbench: use another --out")
    return found


def _value(value: object) -> object:
    """A grid value as JSON-native: tuples as lists, floats as float, numpy scalars as Python ones."""
    if isinstance(value, (tuple, list)):
        return [_value(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if value is None or isinstance(value, str):
        return value
    raise InputError(f"grid values must be numbers, strings, None or lists of them, not {value!r}")


def _platform() -> dict:
    """The software and CPU a fit ran on (fits are exact on one platform only)."""
    found = {"python": platform.python_version(),
             **fileio.package_versions(("numpy", "pandas", "scipy", "scikit-learn", "implicit"))}
    try:
        import threadpoolctl

        blas = [f"{info.get('internal_api')} {info.get('version')} {info.get('architecture')}"
                for info in threadpoolctl.threadpool_info() if info.get("user_api") == "blas"]
        found["blas"] = "; ".join(blas) or None
    except ImportError:
        found["blas"] = None
    found["cpu"] = _cpu()
    return found


def _cpu() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.partition(":")[2].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()

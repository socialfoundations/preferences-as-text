"""Commands `tags` (item tags from own profiles, the categorical representation) and `tune` (hyperparameter
tuning: grid, fit, select, collect)."""
from __future__ import annotations

import argparse
import itertools
import json
import shlex
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import baselines, fileio, metrics
from textprefbench import tags as item_tags
from textprefbench import tune
from textprefbench.cli import _common, data
from textprefbench.datasets import SPLITS
from textprefbench.errors import InputError
from textprefbench.llm import profiles as llm_profiles
from textprefbench.models import mlp, tag_features

if TYPE_CHECKING:
    from textprefbench.data import Benchmark


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the arguments of `tags` or `tune` and set the handler."""
    if command == "tags":
        _configure_tags(parser)
        return
    commands = parser.add_subparsers(dest="tune_command", required=True, metavar="STEP")
    steps = {"grid": ("print one `tune fit` command per config (or per part), for a cluster", _configure_grid),
             "fit": ("fit configs on split train and write one result file each", _configure_fit),
             "select": ("pick the best config on split train, fit it on split test", _configure_select),
             "collect": ("the selected test rows (and text runs) as one table and study file", _configure_collect)}
    for step, (text, configure_step) in steps.items():
        sub = commands.add_parser(step, help=text, description=text[0].upper() + text[1:] + ".")
        _common.add_data(sub)
        configure_step(sub)


# --- tags ------------------------------------------------------------------------------------------------------


def _configure_tags(parser: argparse.ArgumentParser) -> None:
    _common.add_data(parser)
    group = parser.add_argument_group("inputs")
    group.add_argument("--linked", type=Path, metavar="DIR", required=True,
                       help="output of `textprefbench link items` (or rebuild), or the --data dataset directory: the "
                            "item text to embed")
    group.add_argument("--profiles", type=Path, metavar="DIR",
                       help="own profiles (default: the published ones): the vocabularies come from their tags")
    group.add_argument("--allow-missing-profiles", action="store_true",
                       help="accept own profiles that miss users (they add no tags; recorded in the provenance)")
    group = parser.add_argument_group("tags")
    group.add_argument("--out", type=Path, metavar="DIR", required=True,
                       help="folder of the tag set: <DIR>/<dataset>/item_tags-<split>.parquet and .json")
    group.add_argument("--dataset", action="append", metavar="NAME",
                       help="dataset to tag; repeat for several (default: all present; one GPU job each is faster)")
    group.add_argument("--split", action="append", choices=SPLITS, metavar="SPLIT",
                       help="vocabulary to match: test or train; repeat for both (default: both)")
    group.add_argument("--items", choices=item_tags.ITEM_SETS, default="items",
                       help="items to tag: those of the items table (default), or of the catalogue table of a dataset "
                            "directory that has one")
    group.add_argument("--k", type=_common.positive, default=item_tags.K, metavar="N",
                       help=f"tags per item (default: {item_tags.K}, as in the benchmark's item tags)")
    group.add_argument("--embedder", default=item_tags.EMBEDDER, metavar="ID",
                       help="sentence-transformers model, a Hugging Face id or a folder (default: "
                            f"{item_tags.EMBEDDER})")
    group.add_argument("--embedder-revision", metavar="REV",
                       help="revision of --embedder; `none` for the latest (default: for the default embedder the "
                            "one of the benchmark's item tags, else the latest)")
    group.add_argument("--batch-size", type=_common.positive, default=item_tags.BATCH_SIZE, metavar="N",
                       help=f"items per embedding block and tags per batch (default: {item_tags.BATCH_SIZE})")
    group.add_argument("--device", metavar="DEV", help="torch device (default: a GPU when there is one)")
    group.add_argument("--steal-lock", action="store_true",
                       help="take over a dataset folder whose lock names a job that is gone")
    parser.set_defaults(handler=tags_command)


def tags_command(args: argparse.Namespace) -> None:
    """Derive the item tags of each dataset; every input, and the identity of files already there, is checked
    before the embedder loads, and nothing is loaded when every split is already written."""
    bench = data.open_benchmark(args, linked=args.linked)
    profiles = llm_profiles.ProfileSet(args.profiles) if args.profiles is not None else None
    names = data.datasets(bench, args.dataset)
    splits = list(dict.fromkeys(args.split or SPLITS))
    if args.embedder_revision is None:
        revision = item_tags.DEFAULT
    else:
        revision = None if args.embedder_revision in ("none", "") else args.embedder_revision
    embedder = item_tags.describe_embedder(args.embedder, revision=revision)
    todo = [item_tags.pending(bench, dataset, args.out, embedder, profiles=profiles, splits=splits, k=args.k,
                              batch_size=args.batch_size, allow_missing=args.allow_missing_profiles, items=args.items)
            for dataset in names]  # fails before the (long) model load
    if any(todo):
        embedder = item_tags.open_embedder(args.embedder, revision=revision, device=args.device)
    for dataset, left in zip(names, todo):
        found = [item_tags.tags_path(args.out, dataset, split) for split in splits] if not left else item_tags.derive(
            bench, dataset, args.out, embedder, profiles=profiles, splits=splits, k=args.k,
            batch_size=args.batch_size, allow_missing=args.allow_missing_profiles, steal=args.steal_lock,
            items=args.items)
        for path in found:  # a dataset with nothing left to write is not locked: its folder may be read-only
            print(f"{dataset}: item tags in {path}")


# --- tune: options ---------------------------------------------------------------------------------------------


def _max_interactions(text: str) -> int | None:
    if text.lower() == "none":
        return None
    return _common.positive(text)


def _threads(text: str) -> int:
    """An integer >= 0 (0: all cores)."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError("use an integer >= 0 (0: all cores)")
    return int(text)


def _add_inputs(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("inputs")
    group.add_argument("--dataset", action="append", metavar="NAME",
                       help="dataset; repeat for several (default: all present)")
    group.add_argument("--linked", type=Path, metavar="DIR",
                       help="output of `textprefbench link rebuild`, or the --data dataset directory: the pool "
                            "interactions (needed by cf grids)")
    group.add_argument("--profiles", type=Path, metavar="DIR",
                       help="own profiles of both splits (default: the published ones), for mlp and tag_overlap")
    group.add_argument("--tags", type=Path, metavar="DIR",
                       help="own item tags (`textprefbench tags --out`), derived from --profiles; needed with them")
    group.add_argument("--allow-missing-profiles", action="store_true",
                       help="accept own profiles that miss users: those users get no tags (recorded in the inputs)")
    group.add_argument("--out", type=Path, metavar="DIR", required=True,
                       help="folder of the study: <DIR>/<grid>/<dataset>/{train,test}/<config>.json")


def _add_grid_choice(parser: argparse.ArgumentParser, *, many: bool) -> None:
    group = parser.add_argument_group("grid")
    if many:
        group.add_argument("--method", action="append", choices=tune.METHODS, metavar="M",
                           help=f"method: {', '.join(tune.METHODS)}; repeat for several (default: all)")
        group.add_argument("--max-interactions", action="append", type=_max_interactions, metavar="N|none",
                           help="training cap of the cf grids, in pool interactions (`none`: the whole pool); repeat "
                                "for several (default: 100000 and 1000000)")
    else:
        group.add_argument("--method", choices=tune.METHODS, required=True, metavar="M",
                           help=f"method: {', '.join(tune.METHODS)}")
        group.add_argument("--max-interactions", type=_max_interactions, default=1_000_000, metavar="N|none",
                           help="training cap of a cf grid (`none`: the whole pool; default: 1000000)")
    group.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the fits (default: 0)")
    group = parser.add_argument_group("options for a dataset directory built from source data (the tables they read)")
    group.add_argument("--cap-users", choices=tune.OPTIONS["cap_users"][1], default="draw",
                       help="cf: train on the pool users of a seeded draw up to the cap (default), or of the table "
                            "train_caps/n_train_interactions-<cap>")
    group.add_argument("--matrix-order", choices=tune.OPTIONS["matrix_order"][1], default="appearance",
                       help="cf: rows and columns of the matrix in order of first appearance (default) or sorted by "
                            "id; the order sets the random initialisation")
    group.add_argument("--negatives-from", choices=tune.OPTIONS["negatives_from"][1], default="items",
                       help="mlp: draw training negatives from the items table (default) or the catalogue table, "
                            "weighted by its popularity; the item tags must tag them (`tags --items catalogue`)")
    group.add_argument("--heldout-positives", action="store_true",
                       help="mlp: the held-out interactions (table heldout/<split>) are never negatives, and those "
                            "of the train users are positives of the test fit")
    group = parser.add_argument_group("options of the mlp training draw")
    group.add_argument("--exclude-from-negatives", choices=tune.OPTIONS["exclude_from_negatives"][1],
                       default="candidates",
                       help="never draw as a negative the user's interactions and candidates (default), or only its "
                            "positives and, with --heldout-positives, held-out interactions (then a negative can be "
                            "one of its candidates)")
    group.add_argument("--shuffle-pairs", action="store_true",
                       help="shuffle each user's pairs with the generator of the draw, which changes the next "
                            "users' draws (default: positives first)")


def _add_fit_options(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--threads", type=_threads, default=0, metavar="N",
                       help="threads of the cf fits (default: 0, all cores); the MLP fits on one thread")
    group.add_argument("--ties", choices=metrics.TIE_MODES, default="average",
                       help="tie mode of the metrics (default: average, the benchmark's)")
    group.add_argument("--save-predictions", action="store_true",
                       help="also write each train config's scores (<config>.parquet)")


def _configure_grid(parser: argparse.ArgumentParser) -> None:
    _add_inputs(parser)
    _add_grid_choice(parser, many=True)
    group = parser.add_argument_group("commands")
    group.add_argument("--parts", type=_common.positive, metavar="N",
                       help="one command per part of each grid and dataset (configs with index %% N == i) instead "
                            "of one per config")
    group.add_argument("--json", action="store_true",
                       help="one JSON object per line: dataset, grid, argv, and config_id, grid_index and config "
                            "(a part: part)")
    _add_fit_options(group)
    parser.set_defaults(handler=grid_command)


def _configure_fit(parser: argparse.ArgumentParser) -> None:
    _add_inputs(parser)
    _add_grid_choice(parser, many=False)
    group = parser.add_argument_group("configs")
    which = group.add_mutually_exclusive_group(required=True)
    which.add_argument("--config", action="append", metavar="ID", help="config id; repeat for several")
    which.add_argument("--part", type=_common.shard, metavar="i/n", help="the configs with index %% n == i")
    which.add_argument("--all", action="store_true", help="every config of the grid")
    _add_fit_options(group)
    parser.set_defaults(handler=fit_command)


def _configure_select(parser: argparse.ArgumentParser) -> None:
    _add_inputs(parser)
    _add_grid_choice(parser, many=True)
    group = parser.add_argument_group("select")
    group.add_argument("--metric", choices=tune.REPORT_METRICS, default=tune.SELECTION_METRIC,
                       help=f"selection metric, mean over the train users (default: {tune.SELECTION_METRIC})")
    group.add_argument("--partial", action="store_true", help="select among the configs fitted so far")
    group.add_argument("--threads", type=_threads, default=0, metavar="N",
                       help="threads of the cf test fit (default: 0, all cores)")
    parser.set_defaults(handler=select_command)


def _configure_collect(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("collect")
    group.add_argument("--out", type=Path, metavar="DIR", required=True, help="folder of the study (`tune --out`)")
    group.add_argument("--linked", type=Path, metavar="DIR",
                       help="the link output the text runs used (`run --linked`), or the --data dataset directory")
    group.add_argument("--runs", action="append", default=[], type=_common.run_folder, metavar="KEY=DIR",
                       help="add a text run as row KEY (text_<name>), e.g. --runs text_mymodel=runs/study; repeat")
    group.add_argument("--save", type=Path, metavar="FILE",
                       help="write the rows to this JSON file (the shape of reference_results.json)")
    parser.set_defaults(handler=collect_command, read_only=("out",))


# --- tune: handlers --------------------------------------------------------------------------------------------


def grid_command(args: argparse.Namespace) -> None:
    """Print the `tune fit` commands of every dataset and grid; counts per grid on stderr."""
    bench, profiles, tags = _open(args)
    _check_study_out(args.out)
    names = data.datasets(bench, args.dataset)
    counts: Counter[str] = Counter()
    grids = _grids(args)
    _check_results(args, bench, names, [(found, found.configs()) for found in grids])  # as the commands check them
    for found in grids:  # every grid before the first command
        _check_method_inputs(bench, names, found, profiles, tags, args.allow_missing_profiles, ("train",))
    for found in grids:
        configs = found.configs()
        n_parts = min(args.parts or 0, len(configs))
        items = ([(["--part", f"{part}/{n_parts}"], {"part": f"{part}/{n_parts}"}) for part in range(n_parts)]
                 if args.parts else
                 [(["--config", config.id], {"config_id": config.id, "grid_index": config.index,
                                             "config": dict(config.values)}) for config in configs])
        for dataset in names:
            base = _fit_argv(args, bench, dataset, found)
            for extra, fields in items:
                argv = [*base, *extra]
                _emit(args, {"dataset": dataset, "grid": found.name, **fields, "argv": argv})
                counts[found.name] += 1
    for name, count in counts.items():
        print(f"{name}: {count} commands", file=sys.stderr)


def fit_command(args: argparse.Namespace) -> None:
    """Fit the chosen configs of the grid on split train, per dataset."""
    bench, profiles, tags = _open(args)
    _check_study_out(args.out)
    names = data.datasets(bench, args.dataset)
    found = tune.grid(args.method, max_interactions=args.max_interactions, seed=args.seed, **_options(args))
    configs = found.configs()
    if args.config:
        configs = [found.config(config_id) for config_id in dict.fromkeys(args.config)]
    elif args.part is not None:
        index, count = args.part
        configs = [config for config in configs if config.index % count == index]
    _check_results(args, bench, names, [(found, configs)])
    _check_method_inputs(bench, names, found, profiles, tags, args.allow_missing_profiles, ("train",))
    for dataset in names:
        for config in configs:
            path = tune.fit(bench, found, config, dataset, args.out, profiles=profiles, tags=tags,
                            threads=args.threads, ties=args.ties, save_predictions=args.save_predictions,
                            allow_missing=args.allow_missing_profiles)
            means = json.loads(path.read_text(encoding="utf-8"))["means"]
            print(f"{dataset} {found.name} {config.id}: ndcg@10 {means['ndcg@10']:.4f} ({path})")


def _check_study_out(out: Path) -> None:
    """`tune select` writes test predictions, which name users, under --out: `tune grid` and `tune fit` refuse the
    places it would refuse, before the first fit."""
    fileio.check_private(out, fix="`tune select` writes predictions that name users there: choose a folder outside it")


def _check_results(args: argparse.Namespace, bench: Benchmark, names: Sequence[str],
                   fits: Sequence[tuple[tune.Grid, Sequence[tune.Config]]]) -> None:
    """`tune.check_out` of every train result of `fits` on the datasets `names`, before the first fit."""
    tune.check_out(bench, args.out, [tune.result_path(args.out, found, dataset, "train", config)
                                     for found, configs in fits for dataset in names for config in configs],
                   save_predictions=args.save_predictions, flag="--out")


def select_command(args: argparse.Namespace) -> None:
    """Select per dataset and grid; print the chosen config and its train and test means."""
    bench, profiles, tags = _open(args)
    _check_study_out(args.out)
    names = data.datasets(bench, args.dataset)
    grids = _grids(args)
    for found in grids:
        _check_method_inputs(bench, names, found, profiles, tags, args.allow_missing_profiles)
    fitted = {(found.name, dataset): _fitted(args.out, found, dataset)
              for found in grids if found.method in tune.CF_METHODS for dataset in names}
    for found in grids:
        for dataset in names:
            if args.max_interactions is None and _other_cap_only(found, dataset, grids, fitted):
                print(f"{dataset} {found.name}: no train result, skipped (by default both caps, 100000 and "
                      "1000000, are selected; choose caps with --max-interactions)", file=sys.stderr)
                continue
            before = _earlier_selection(args.out / found.name / dataset / "selected.json")
            selected = tune.select(bench, found, dataset, args.out, profiles=profiles, tags=tags, metric=args.metric,
                                   partial=args.partial, threads=args.threads,
                                   allow_missing=args.allow_missing_profiles)
            test = json.loads((args.out / found.name / dataset / selected["test"]).read_text(encoding="utf-8"))
            config = ", ".join(f"{key} {value}" for key, value in selected["selected"]["config"].items())
            missing = f", {len(selected['missing'])} configs missing" if selected["missing"] else ""
            print(f"{dataset} {found.name}: {selected['selected']['config_id']} ({config or 'no settings'}{missing}); "
                  f"{args.metric} train {selected['selected']['train'][args.metric]['mean']:.4f}, test "
                  f"{test['summary'][args.metric]['mean']:.4f}")
            now = tune.selection(selected)
            if before is not None and any(before.get(key) != now[key] for key in ("metric", "missing")):
                print(f"{dataset} {found.name}: this selection ({_ranked(now)}) replaces the earlier one "
                      f"({_ranked(before)}); `tune collect` reports the last one", file=sys.stderr)


def _fitted(out: Path, grid, dataset: str) -> bool:
    """Whether some config of `grid` has a train result on `dataset` under `out`."""
    return any(tune.result_path(out, grid, dataset, "train", config).is_file() for config in grid.configs())


def _other_cap_only(grid, dataset: str, grids: list, fitted: dict) -> bool:
    """Whether `grid`, a cf grid of one cap, has no train result on `dataset` while a grid of the same method and
    another cap has: `tune fit` fits one cap (1000000 by default), `tune select` defaults to both."""
    return (grid.method in tune.CF_METHODS and not fitted[grid.name, dataset]
            and any(other.method == grid.method and fitted[other.name, dataset] for other in grids))


def _earlier_selection(path: Path) -> dict | None:
    """The `tune.selection` of an existing selected.json; None if there is none (or it is not one). InputError if
    it is no file (a named pipe, say), before the fit."""
    try:
        return tune.selection(fileio.read_json(path, "choose another --out"))
    except (KeyError, TypeError):
        return None


def _ranked(found: dict) -> str:
    """"by ndcg@10, 160 of 160 configs"."""
    return f"by {found['metric']}, {found['n_configs'] - len(found['missing'])} of {found['n_configs']} configs"


def collect_command(args: argparse.Namespace) -> int | None:
    """Print the study table and write --save."""
    runs = _common.runs(args.runs)
    bench = data.open_benchmark(args, linked=args.linked)
    if args.save is not None:
        data.outside(bench, args.save, "--save")
    rows = tune.collect(bench, args.out, runs=runs)
    if all(row.method in runs for row in rows):
        print(f"nothing selected under {args.out}: run `textprefbench tune select` first"
              + ("" if not rows else " (only the --runs rows follow)"), file=sys.stderr)
        if not rows:
            return 1
    print(_table(rows, list(bench.datasets)))
    if args.save is not None:
        baselines.save(args.save, rows, bench=bench)
    return None


def _table(rows: list[baselines.Scored], names: list[str]) -> str:
    """One Markdown table per metric: rows by datasets, test means with the train means in brackets; a cell of a
    selection by another metric than SELECTION_METRIC, or among part of the grid (`--partial`), says so in square
    brackets, and a mean over fewer users than the most of its column (a text run made with --max-users) names its
    number of users."""
    def note(row: baselines.Scored) -> str:
        chosen = row.settings.get("selection")
        return tune.describe_selection(chosen) if isinstance(chosen, dict) else ""

    def cell(row: baselines.Scored, metric: str) -> str:
        train = row.settings.get("train")
        text = f"{row.result[metric]['mean']:.4f}"
        text += f" ({train[metric]['mean']:.4f})" if isinstance(train, dict) and metric in train else ""
        return text + (f" [{found}]" if (found := note(row)) else "")

    blocks, fewer = _common.metric_tables(rows, names, tune.REPORT_METRICS,
                                          lambda metric: f"{_common.LABELS[metric]} (test; train in brackets)",
                                          str, cell)
    if any(note(row) for row in rows):
        blocks.append(f"[...]: the config was selected by another metric than {tune.SELECTION_METRIC}, or among the "
                      "configs fitted so far (`tune select --partial`; fitted/all).")
    if fewer:
        blocks.append("(N users): a mean over fewer users than the other rows of its column (a run made with "
                      "--max-users), so not comparable with them.")
    return "\n\n".join(blocks)


# --- helpers ---------------------------------------------------------------------------------------------------


def _open(args: argparse.Namespace) -> tuple[Benchmark, llm_profiles.ProfileSet | None, item_tags.TagSet | None]:
    bench = data.open_benchmark(args, linked=args.linked)
    data.outside(bench, args.out, "--out")
    profiles = llm_profiles.ProfileSet(args.profiles) if args.profiles is not None else None
    tags = item_tags.TagSet(args.tags) if args.tags is not None else None
    if args.allow_missing_profiles and profiles is None:
        raise InputError("--allow-missing-profiles is for own profiles: pass --profiles DIR, or leave it out")
    return bench, profiles, tags


def _check_method_inputs(bench: Benchmark, names: list[str], grid: tune.Grid,
                         profiles: llm_profiles.ProfileSet | None, tags: item_tags.TagSet | None,
                         allow_missing: bool = False, splits: Sequence[str] = SPLITS) -> None:
    """Refuse a grid whose inputs are missing or do not belong together, before any command or fit: the tables of
    its options; for the tag methods, own profiles that miss users and item tags of other profiles, in `splits`
    (train for `tune grid` and `tune fit`, so that train tuning can start before the test profiles exist; both for
    `tune select`, which fits on test), and for mlp the tags of the items negatives are drawn from; for cf, the pool
    interactions (not read)."""
    method = grid.method
    for dataset, split in itertools.product(names, splits):
        tune.option_inputs(bench, grid.configs()[0], dataset, split)
    if method in ("mlp", "tag_overlap"):
        if profiles is not None and tags is None:
            raise InputError(f"{method} with own profiles needs own item tags from them: run `textprefbench tags "
                             "--profiles DIR --out TAGS` and pass --tags TAGS")
        for dataset, split in itertools.product(names, splits):
            if profiles is not None:
                llm_profiles.check_users(profiles, bench, dataset, split, allow_missing=allow_missing)
            tag_features.check_item_tags(bench, dataset, split, profiles=profiles, tags=tags)
            if method == "mlp":
                mlp.check_pool_tags(bench, dataset, split, grid.fixed.get("negatives_from", "items"),
                                    bench.item_tags(dataset, split, own=tags).index)
    if method not in tune.CF_METHODS:
        return
    for dataset in names:
        if (missing := bench.missing_linked(dataset, "interactions", "pool")) is not None:
            raise InputError(f"{method} fits on the pool: {missing}, or choose other methods with --method")


def _grids(args: argparse.Namespace) -> list:
    caps = args.max_interactions or list(tune.TABLE1_CAPS)
    return tune.grids(args.method or tune.METHODS, caps=list(dict.fromkeys(caps)), seed=args.seed, **_options(args))


def _options(args: argparse.Namespace) -> dict:
    """The tune.OPTIONS of the command line."""
    return {name: getattr(args, name, default) for name, (default, _, _) in tune.OPTIONS.items()}


def _fit_argv(args: argparse.Namespace, bench: Benchmark, dataset: str, found) -> list[str]:
    """The `textprefbench tune fit` arguments of one dataset and grid, with absolute paths."""
    argv = ["textprefbench", "tune", "fit", "--data", str(bench.root)]
    if args.revision is not None:  # its commit: the folder's, which also holds offline and after a branch moves
        argv += ["--revision", bench.revision or args.revision]
    if args.offline:
        argv.append("--offline")
    for flag, value in (("--linked", args.linked), ("--profiles", args.profiles), ("--tags", args.tags),
                        ("--out", args.out)):
        if value is not None:
            argv += [flag, str(Path(value).resolve())]
    if args.allow_missing_profiles:
        argv.append("--allow-missing-profiles")
    argv += ["--dataset", dataset, "--method", found.method]
    if found.method in tune.CF_METHODS:
        cap = found.fixed["max_interactions"]
        argv += ["--max-interactions", "none" if cap is None else str(cap)]
    argv += ["--seed", str(args.seed), *_option_argv(args, found.method)]
    if args.threads:
        argv += ["--threads", str(args.threads)]
    if args.ties != "average":
        argv += ["--ties", args.ties]
    if args.save_predictions:
        argv.append("--save-predictions")
    return argv


def _option_argv(args: argparse.Namespace, method: str) -> list[str]:
    """The flags of the options of `method` that are not their default, as `tune fit` takes them."""
    argv = []
    for name, value in tune.check_options(_options(args), method).items():
        flag = "--" + name.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return argv


def _emit(args: argparse.Namespace, row: dict) -> None:
    print(json.dumps(row) if args.json else shlex.join(row["argv"]))

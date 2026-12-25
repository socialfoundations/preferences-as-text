"""Command `baselines`: score the reference methods of the leaderboard, or check them against the published rows."""
from __future__ import annotations

import argparse
import itertools
import sys
import typing
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, fileio
from textprefbench.cli import _common, data
from textprefbench.datasets import SPLITS
from textprefbench.errors import Incomplete, InputError, MissingExtra

if TYPE_CHECKING:
    from textprefbench.baselines import Check, Options, Scored
    from textprefbench.data import Benchmark

PAIR = ["user_id", "item_id"]
METRICS = ("ndcg@10", "auc", "mrr")  # the summaries of the reference rows, in leaderboard order
LABELS = {"ndcg@10": "NDCG@10", "auc": "AUC", "mrr": "MRR"}


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the arguments of `baselines` and set its handler."""
    parser.add_argument("methods", nargs="*", metavar="METHOD",
                        help="methods to score (see --list; default: those read from files, clicks_1m with "
                             "--linked, and the runs of --runs; with --check, every method)")
    _common.add_data(parser)
    group = parser.add_argument_group("select")
    group.add_argument("--dataset", action="append", metavar="NAME",
                       help="dataset to use; repeat for several (default: all present)")
    group.add_argument("--split", choices=SPLITS,
                       help="split of users (default: test; --check takes the splits of the reference rows)")
    group.add_argument("--matched", action="store_true",
                       help="the first 100 sampled test users (the leaderboard's GPT-6 rows), as matched_results.json")
    group = parser.add_argument_group("baselines")
    group.add_argument("--list", action="store_true", help="list the methods and what they need")
    group.add_argument("--check", action="store_true",
                       help="compare with reference_results.json (matched_results.json with --matched); exit 1 if a "
                            "method differs")
    group.add_argument("--refit", action="store_true",
                       help="fit categorical_mlp instead of reading its published predictions")
    group.add_argument("--linked", type=Path, metavar="DIR",
                       help="an output of `textprefbench link rebuild`, for clicks_1m")
    group.add_argument("--runs", action="append", default=[], type=_common.run_folder, metavar="KEY=DIR",
                       help="score a saved run as method KEY (text_<name>), e.g. --runs text_mymodel=runs/mymodel; "
                            "repeat for several")
    group.add_argument("--threads", type=_common.positive, metavar="N",
                       help="threads of the ALS fits (default: all cores for clicks_1m, 3 for item ALS)")
    group.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the fits (default: 0)")
    group.add_argument("--save", type=Path, metavar="FILE",
                       help="add the summaries to this JSON file (the shape of reference_results.json)")
    group.add_argument("--export", type=Path, metavar="DIR",
                       help="also write the scores, <DIR>/<method>/<split>/<dataset>.parquet")
    parser.set_defaults(handler=baselines)


def baselines(args: argparse.Namespace) -> int | None:
    from textprefbench import baselines as methods

    keys = list(dict.fromkeys(args.methods))
    options = methods.Options(threads=args.threads, seed=args.seed, linked=args.linked, refit=args.refit,
                              runs=_common.runs(args.runs))
    for key in keys:  # unknown names fail before any work
        methods.method(key, options)
    if args.list:
        print(_methods_table(keys or [*methods.METHODS, *options.runs], options))
        return None
    if args.check:
        for flag, value in (("--split", args.split), ("--save", args.save), ("--export", args.export)):
            if value is not None:
                raise InputError(f"--check compares every split of the reference rows and writes nothing: leave out "
                                 f"{flag}, or score without --check")
        return _check(args, keys, options)
    return _score(args, keys, options)


def _methods_table(keys: list[str], options: Options) -> str:
    from textprefbench import baselines as methods

    needs = {"baselines": "the baselines part", "extra": "the baselines extra", "linked": "--linked", "run": "--runs"}
    lines = ["| Method | Name | Kind | Needs | Reference row |", "|---|---|---|---|---|"]
    for key in keys:
        found = methods.method(key, options)
        wants = ", ".join(needs[name] for name in sorted(found.needs)) or "-"
        row = "if published" if found.kind == "run" else "yes" if found.reference else "no"  # --list reads no data
        lines.append(f"| {key} | {found.label} | {found.kind} | {wants} | {row} |")
    return "\n".join(lines)


def _check(args: argparse.Namespace, keys: list[str], options: Options) -> int:
    from textprefbench import baselines as methods

    bench = data.open_benchmark(args, linked=args.linked)
    names = data.datasets(bench, args.dataset) if args.dataset else None
    checks = methods.check(bench, keys or None, names, matched=args.matched, options=options)
    skipped: dict[tuple[str, str], list[Check]] = {}
    for found in checks:
        if found.status == "skipped":  # a reason names its dataset: grouped with the name left out
            skipped.setdefault((found.method, found.detail.replace(found.dataset, "<dataset>")), []).append(found)
        else:
            print(f"{found.status:8} {found.dataset} {found.method} {found.split}: {found.detail}")
    for (key, detail), group in skipped.items():  # after the others, one line per method and reason
        where = list(dict.fromkeys(found.dataset for found in group))
        splits = ", ".join(dict.fromkeys(found.split for found in group))
        where, detail = (where[0], group[0].detail) if len(where) == 1 else (f"{len(where)} datasets", detail)
        print(f"{'skipped':8} {where} {key} {splits}: {detail}")
    counts = Counter(found.status for found in checks)
    print(", ".join(f"{counts[status]} {status}" for status in typing.get_args(methods.Status) if counts[status])
          or "nothing to check")
    return 1 if counts["differs"] else 0


def _score(args: argparse.Namespace, keys: list[str], options: Options) -> None:
    """Score each method on each dataset and print the tables; write --export and --save."""
    from textprefbench import baselines as methods

    split = args.split or "test"
    if args.matched and split != "test":
        raise InputError("the matched users are test users: leave out --split train")
    bench = data.open_benchmark(args, linked=args.linked)
    for flag, value in (("--save", args.save), ("--export", args.export)):
        if value is not None:
            data.outside(bench, value, flag, linked=args.linked)  # the link output travels in options
    names = data.datasets(bench, args.dataset)
    chosen = keys or [*(key for key, found in methods.METHODS.items() if found.kind == "file"),
                      *(["clicks_1m"] if args.linked is not None else []), *options.runs]
    rows = "matched" if args.matched else "full"
    if args.export is not None:
        _check_export(args, bench, chosen, split, rows, names)
    if args.save is not None:  # a file save would refuse fails before the fits
        methods.check_save(args.save, chosen, rows, split=split, datasets=names, options=options)
    scored = _scored(args, bench, names, chosen, split, options, skip=not keys)
    if not scored:
        print("Nothing scored", file=sys.stderr)
        return
    print(_table(scored, names, options))
    summary = None if args.save is None else methods.merged(args.save, scored, bench=bench)  # refused before exports
    if args.export is not None:
        for row in scored:  # each file whole or not at all, also on SIGTERM
            path = _export_path(args.export, row.method, row.split, row.rows, row.dataset)
            frame = row.candidates[PAIR].assign(score=row.scores)
            fileio.write_table_private(datasets.to_arrow(frame, where=str(path)), path, within=args.export)
    if summary is not None:
        fileio.write_json_atomic(args.save, summary)


def _export_path(export: Path, method: str, split: str, rows: str, dataset: str) -> Path:
    """The --export file of a method's scores; matched scores apart."""
    return export / method / (split if rows == "full" else f"{split}-{rows}") / f"{dataset}.parquet"


def _check_export(args: argparse.Namespace, bench: Benchmark, keys: list[str], split: str, rows: str,
                  names: list[str]) -> None:
    """`fileio.check_private` of --export and of each file it will hold, before the fits: the scores name users,
    which in a dataset directory are source ids. InputError if a file is inside a protected folder (`data.outside`;
    one may be inside --export), if two of them are one file through a link (the later would replace the earlier), or
    if --save is one of these files or a folder that holds one, also through a link: the summary is written after the
    exports."""
    export, save = args.export, args.save
    fileio.check_private(export, "--export", "write it elsewhere")
    files = [_export_path(export, key, split, rows, dataset) for key, dataset in itertools.product(keys, names)]
    taken = {fileio.resolved(export)}
    written: dict[Path, Path] = {}  # where a write lands -> the file of --export written there
    for path in files:
        fileio.check_private(path, "", "write it elsewhere", file=True, within=export)
        data.outside(bench, path, "--export", linked=args.linked)
        for place in fileio.destinations(path):
            if (other := written.setdefault(place, path)) != path:
                raise InputError(f"--export {export} writes {other} and {path} to one file through a link ({place}): "
                                 "remove the link, or export elsewhere")
        taken.update(place for found in fileio.destinations(path) for place in (found, *found.parents)
                     if place.is_relative_to(fileio.resolved(export)))
    if save is not None and not taken.isdisjoint(fileio.destinations(save, "--save")):
        raise InputError(f"--save {save} is a file or folder that --export {export} writes: save the summary "
                         "elsewhere")


def _scored(args: argparse.Namespace, bench: Benchmark, names: list[str], keys: list[str], split: str,
            options: Options, *, skip: bool) -> list[Scored]:
    """The methods `keys` on each dataset. With `skip` (the default methods: those read from files, clicks_1m with
    --linked, and the runs), a method is skipped, with the reason, where an optional input is missing; otherwise
    that stops."""
    from textprefbench import baselines as methods

    scored = []
    for dataset in names:
        for key in keys:
            try:
                scored.append(methods.score(bench, key, dataset, split, matched=args.matched, options=options))
            except (InputError, Incomplete, MissingExtra) as reason:
                if not skip:
                    raise
                print(f"{dataset} {key}: skipped: {reason}", file=sys.stderr)
    return scored


def _table(scored: list[Scored], names: list[str], options: Options) -> str:
    """One Markdown table per metric: methods by datasets, means of the summaries. A mean over fewer users than the
    most of its column (such as the first 100 sampled test users of the leaderboard's GPT-6 rows) names its number of
    users, and a note says so."""
    from textprefbench import baselines as methods

    means = {(row.method, row.dataset): row.result for row in scored}
    keys = list(dict.fromkeys(row.method for row in scored))
    columns = [name for name in names if any((key, name) in means for key in keys)]
    most = {name: max(means[key, name]["n_users"] for key in keys if (key, name) in means) for name in columns}

    def cell(key: str, name: str, metric: str) -> str:
        if (key, name) not in means:
            return ""
        found = means[key, name]
        users = f" ({found['n_users']} users)" if found["n_users"] < most[name] else ""
        return f"{found[metric]['mean']:.4f}{users}"

    blocks = []
    for metric in METRICS:
        lines = [LABELS[metric], "| Method | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
        for key in keys:
            values = [cell(key, name, metric) for name in columns]
            lines.append(f"| {methods.method(key, options).label} | " + " | ".join(values) + " |")
        blocks.append("\n".join(lines))
    if any(row.result["n_users"] < most[row.dataset] for row in scored):
        blocks.append("(N users): a mean over fewer users than the other rows of its column, so not comparable with "
                      "them; --matched scores every method on the first 100 sampled test users (the leaderboard's "
                      "GPT-6 rows).")
    return "\n\n".join(blocks)

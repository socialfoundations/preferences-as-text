#!/usr/bin/env python3
"""Add the paper's own profiles and item tags (the files written by the code of the tag paper-reproduction) to a
dataset directory, instead of generating new ones (no API calls, no GPU).

    python scripts/import_paper_profiles.py --dataset-dir data/datasets/profiling/goodreads_history_biography \\
        --dataset goodreads_history_biography \\
        --profiles train=<run files>/user_profiles_..._azure_gpt_5_mini_validation_<hash>.json \\
        --profiles test=<run files>/user_profiles_..._azure_gpt_5_test_<hash>.json

Profiles files map user ids to {"text_profile", "tags", ...}; item-tag files (`--item-tags SPLIT=PATH`, e.g.
book_to_tags.qwen_qwen3_embedding_8b.test.json) map item ids to their tags. Profiles are written as they are
(the paper's text and tags, writer_model = the file name), users in the order of the split's profiler inputs; a
user of a file without profiler input is refused (the file belongs to another split). Item tags are written for
every catalogue item of the directory (the catalogue table, a superset of the items table: the paper tagged the
whole catalogue, and the MLP's training pairs draw from it), both vocabularies in one table (an item missing from a
file gets no tags).

The files must be keyed by the source's user and item ids, as the runs wrote them. The copies in the public
archive `paper-inputs.tar.gz` are not: their ids are dataset-specific aliases, which no public table maps back to
the source, so they cannot be imported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from textprefbench import datasets
from textprefbench.errors import InputError, RunStopped, TextPrefBenchError, counted

ALIASES = "the files of paper-inputs.tar.gz use aliases and cannot be imported"


def _split_path(text: str) -> tuple[str, Path]:
    split, sep, path = text.partition("=")
    if not sep or split not in datasets.SPLITS:
        raise argparse.ArgumentTypeError(f"expected train=PATH or test=PATH, not {text!r}")
    return split, Path(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="dataset directory of build_dataset.py")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_history_biography")
    parser.add_argument("--profiles", type=_split_path, action="append", default=[], metavar="SPLIT=PATH",
                        help="the paper's profiles file of a split (repeatable)")
    parser.add_argument("--item-tags", type=_split_path, action="append", default=[], metavar="SPLIT=PATH",
                        help="the paper's item-tag file of a split's vocabulary (both splits, or none)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")
    return parser


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InputError(f"cannot read {path}: {error}") from None
    if not isinstance(data, dict):
        raise InputError(f"{path} is not a JSON object of ids: pass a file of the paper's profile or tag step")
    return data


def _tags(value, what: str) -> list[str]:
    """`value` as a list of tags: a list of strings, or none for a missing or null value."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(tag, str) for tag in value):
        raise InputError(f"the tags of {what} are not a list of strings: pass the paper's file")
    return list(value)


def profiles_table(bench, dataset: str, split: str, path: Path) -> pd.DataFrame:
    """user_id, profile_text, tags, writer_model of a paper profiles file, users in profiler-input order."""
    data = _read(path)
    order = bench.profiler_inputs(dataset, split).index.astype(str).tolist()
    if data and not set(map(str, data)) & set(order):
        raise InputError(f"none of the {len(data)} users of {path.name} has a profiler input in {dataset} ({split}): "
                         f"pass the file of this dataset and split, keyed by the source's user ids ({ALIASES})")
    # Counts and entry positions only: the ids are the source's
    if foreign := len(set(map(str, data)) - set(order)):
        raise InputError(f"{path.name} profiles {counted(foreign, 'user')} without a profiler input in {dataset} "
                         f"({split}): pass the file of this dataset and split")
    if wrong := [n for n, user in enumerate(data) if not isinstance(data[user], dict)][:1]:
        raise InputError(f"{path.name}: entry {wrong[0]} (from 0) is not an object with text_profile and tags")
    users = [user for user in order if user in data and data[user].get("text_profile")]
    if not users:
        raise InputError(f"{path.name} holds no profile text of a user of {dataset} ({split}): a table is written "
                         "once, so an empty one is refused; pass the paper's profiles file of this split")
    entry = {user: n for n, user in enumerate(data)}
    if wrong := [entry[user] for user in users if not isinstance(data[user]["text_profile"], str)][:1]:
        raise InputError(f"{path.name}: the text_profile of entry {wrong[0]} (from 0) is not text: pass the paper's "
                         "file")
    tags = [_tags(data[user].get("tags"), f"entry {entry[user]} (from 0) in {path.name}") for user in users]
    return pd.DataFrame({"user_id": pd.Series(users, dtype=object),
                         "profile_text": pd.Series([data[u]["text_profile"] for u in users], dtype=object),
                         "tags": pd.Series(tags, dtype=object),
                         "writer_model": pd.Series([path.stem] * len(users), dtype=object)})


def item_tags_table(bench, dataset: str, files: dict[str, Path]) -> pd.DataFrame:
    """item_id, vocabulary, tags: every catalogue item of the directory (the items of the items table first, in its
    order, then the other catalogue items in catalogue order) per vocabulary (train first)."""
    items = bench.items(dataset).item_id.astype(str).tolist()
    known = set(items)
    if datasets.table_path(dataset, "catalogue", "items") in bench.manifest["files"]:
        catalogue = bench.table(dataset, "catalogue", "items", columns=["item_id"]).item_id.astype(str)
        items += [item for item in catalogue if item not in known]
    frames = []
    for split in sorted(files, key=("train", "test").index):
        data = {str(k): v for k, v in _read(files[split]).items()}
        if not known & set(data):
            raise InputError(f"{files[split].name} tags none of the items of {dataset}: pass the file of this dataset, "
                             f"keyed by the source's item ids ({ALIASES})")
        frames.append(pd.DataFrame({"item_id": items, "vocabulary": split,
                                    "tags": pd.Series([_tags(data.get(i), f"item {i} in {files[split].name}")
                                                       for i in items], dtype=object)}))
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from textprefbench.data import Benchmark

    try:
        profiles, tag_files = dict(args.profiles), dict(args.item_tags)
        if len(profiles) != len(args.profiles) or len(tag_files) != len(args.item_tags):
            raise InputError("give each split at most once per option")
        if tag_files and set(tag_files) != set(datasets.SPLITS):
            raise InputError("--item-tags needs both vocabularies (train and test): the table is written once")
        if not profiles and not tag_files:
            raise InputError("nothing to import: pass --profiles and/or --item-tags")
        bench = Benchmark(args.dataset_dir)
        tables = {("profiles", split): profiles_table(bench, args.dataset, split, path)
                  for split, path in profiles.items()}
        if tag_files:
            tables["item_tags", "items"] = item_tags_table(bench, args.dataset, tag_files)
        datasets.write_dataset(args.dataset_dir, args.dataset, tables)
    except TextPrefBenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, RunStopped) else 2  # 3: a full disk or quota
    for (table, split), frame in sorted(tables.items()):
        print(f"Wrote {table} ({split}) of {args.dataset}: {len(frame)} rows")
    if ("item_tags", "items") in tables:
        frame = tables["item_tags", "items"]
        for split in sorted(tag_files, key=("train", "test").index):
            rows = frame[frame.vocabulary == split]
            print(f"  {split}: {int((rows.tags.map(len) == 0).sum())} of {len(rows)} items have no tags in "
                  f"{tag_files[split].name} (they get zero features in the MLP)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Write the training pairs of the categorical MLP (`supervised_tabular_baseline`) from a dataset directory.

    python scripts/generate_train_tabular_pairs.py --dataset-dir data/datasets/goodreads_fantasy_paranormal \\
        --dataset goodreads_fantasy_paranormal --user-source validation --no-eval-interactions \\
        --neg-pos-ratio 10 --sampling-strategy popularity_weighted --exclude-eval-candidates \\
        --output-path data/goodreads/train_tabular/fantasy_paranormal/

User sources (users with a profile, in split order), as in the paper:
- `validation`: the train split's users (the paper's validation users); positives = their profile items, plus every
  item they rated outside the profile (the heldout table: the positive candidates and the held-out interactions not
  drawn as candidates) unless --no-eval-interactions. With --no-eval-interactions the pairs (profile-only) train for
  the train split; without it, for the test split (no test user in the pairs: the paper's full val_pairs_*).
- `validation_test`: the train split's users with their profile items and every held-out interaction, then the test
  users with their profile items only (the pairs of a test evaluation).

Negatives: per user, ceil(ratio * positives) items drawn without replacement from the source's whole catalogue (the
catalogue table, as the paper's sampler: not only the dataset's items) by `textprefbench.models.sampling`
(`popularity_weighted`: weights (catalogue popularity + eps) ** (1 / temperature); `random`: uniform), never an
item the user interacted with (the profile items and every held-out interaction), nor, with
--exclude-eval-candidates, any candidate of a user of the evaluated split (train for the profile-only `validation`
pairs, test for `validation_test`; refused for the full `validation` pairs, which hold no user of the evaluated
split). One RandomState(seed) for all users; each user's pairs are shuffled with it, as the paper's. The pairs
(user_id, item_id, label) go to a Parquet file named as the paper's (e.g.
val_pairs_popularity_weighted_10x_profile-only_no-eval-candidates.parquet) when --output-path is a folder, with a
record of how they were made in its metadata (`read_record`); pairs already there need --overwrite. Runs that write
to one folder hold its lock in turn.

Pairs made without --exclude-eval-candidates are the paper's row for row, popularity-weighted or uniform, up to the
first user whose pool of items left runs out (the paper took that pool in order, without a draw) or whose items left
all have the same nonzero popularity (the paper drew those with weights); the later users' draws differ too.
Excluded candidates (never drawn here; the paper replaced them by a second draw) give the paper's counts but other
draws (docs/paper_reproduction.md). The job files pass --exclude-eval-candidates; the paper's Table 1 MLP runs
trained on pairs made without it. The MLP gives the pairs' items their tags when the item_tags table covers the
catalogue, as the paper's did (scripts/generate_item_tags.py --catalogue on a directory built with --catalogue-texts,
or the paper's tag files through scripts/import_paper_profiles.py); otherwise the items outside the dataset's items
get zero features. The record counts them (n_items_outside_items_table).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from textprefbench import datasets, fileio
from textprefbench.errors import InputError, TextPrefBenchError, unwritable
from textprefbench.models import sampling

from llms_for_md import experiments
from llms_for_md.pipeline.commons import add_job_options, failed, script_parser

SOURCES = {"validation": "val", "validation_test": "val_test"}  # user source -> file-name prefix


def evaluated_split(args: argparse.Namespace) -> str:
    """The split the pairs train for: train for the profile-only validation pairs, else test (the full validation
    pairs take the train users' positive candidates, so they cannot evaluate the train split)."""
    return "train" if args.user_source == "validation" and args.no_eval_interactions else "test"


def build_parser() -> argparse.ArgumentParser:
    parser = script_parser(__doc__, "dataset directory with profiles and tags")
    parser.add_argument("--user-source", required=True, choices=tuple(SOURCES), help="see above")
    parser.add_argument("--no-eval-interactions", action="store_true",
                        help="validation: profile items only as positives (pairs for evaluating the train split)")
    parser.add_argument("--neg-pos-ratio", type=float, default=4.0, help="negatives per positive (default 4)")
    parser.add_argument("--sampling-strategy", default="popularity_weighted", choices=("random", "popularity_weighted"))
    parser.add_argument("--popularity-weighted-temperature", type=float, default=sampling.TEMPERATURE)
    parser.add_argument("--exclude-eval-candidates", action="store_true",
                        help="never draw a candidate of a user of the evaluated split as a negative")
    parser.add_argument("--seed", type=int, default=experiments.PAPER_SEED)
    parser.add_argument("--output-path", type=Path, required=True, help="a .parquet file, or a folder")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing pairs file")
    add_job_options(parser, log_level=None)
    return parser


def pairs_name(args: argparse.Namespace) -> str:
    """The paper's file name of the pairs, with the .parquet suffix."""
    ratio = args.neg_pos_ratio
    suffix = "_profile-only" if args.no_eval_interactions and args.user_source == "validation" else ""
    suffix += "_no-eval-candidates" if args.exclude_eval_candidates else ""
    ratio_text = f"{int(ratio)}x" if ratio == int(ratio) else f"{ratio}x"
    return f"{SOURCES[args.user_source]}_pairs_{args.sampling_strategy}_{ratio_text}{suffix}.parquet"


def profiled(bench, dataset: str, split: str) -> pd.Index:
    """The split's users with a profile that has tags, in the order of its histories (split order)."""
    profiles = bench.table(dataset, "profiles", split, columns=["user_id", "tags"])
    tagged = set(profiles.user_id[[len(tags) > 0 for tags in profiles.tags]].astype(str))
    history = bench.history(dataset, split).user_id.astype(str)
    return pd.Index([user for user in pd.unique(history) if user in tagged], dtype=object)


def split_parts(bench, dataset: str, split: str, *, with_heldout: bool, exclude_candidates: bool
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(positives, items never drawn as negatives) of a split: profile items (+ every held-out interaction, as the
    paper's eval users); blocked are the profile items and the held-out interactions (+ every candidate)."""
    history = bench.history(dataset, split)[["user_id", "item_id"]].astype(str)
    heldout = bench.table(dataset, "heldout", split, columns=["user_id", "item_id"]).astype(str)
    positives = pd.concat([history, heldout], ignore_index=True) if with_heldout else history
    blocked = [history, heldout]
    if exclude_candidates:
        blocked.append(bench.table(dataset, "candidates", split, columns=["user_id", "item_id"]).astype(str))
    return positives, pd.concat(blocked, ignore_index=True)


def check_heldout(bench, dataset: str, splits: list[str]) -> None:
    """Refuse a directory without the heldout table of a split (a paper-only table of scripts/build_dataset.py)."""
    if missing := [split for split in splits
                   if datasets.table_path(dataset, "heldout", split) not in bench.manifest["files"]]:
        raise InputError(f"{dataset} has no heldout table of {', '.join(missing)} (the items each user rated outside "
                         "the profile, never drawn as negatives): run the directory's scripts/build_dataset.py "
                         "command again, with the same arguments; it adds the table and keeps the others")


def make_pairs(bench, args: argparse.Namespace) -> pd.DataFrame:
    """The training pairs: one sampler draw per user, users of the train split first."""
    if args.no_eval_interactions and args.user_source != "validation":
        raise InputError("--no-eval-interactions applies to --user-source validation only")
    evaluated = evaluated_split(args)
    if args.exclude_eval_candidates and args.user_source == "validation" and evaluated == "test":
        raise InputError("--exclude-eval-candidates has no effect on the full validation pairs: they hold no user of "
                         "the evaluated split (test); pass --no-eval-interactions for the train split's pairs")
    check_heldout(bench, args.dataset, ["train", "test"] if args.user_source == "validation_test" else ["train"])
    catalogue = bench.table(args.dataset, "catalogue", "items", columns=["item_id", "popularity"])
    items = pd.Index(catalogue.item_id.astype(str).to_numpy(dtype=object), dtype=object)
    if not items.is_unique:
        raise InputError(f"{args.dataset}: the catalogue table lists an item twice: rebuild the dataset directory")
    temperature = math.inf if args.sampling_strategy == "random" else args.popularity_weighted_temperature
    weights = sampling.popularity_weights(catalogue.popularity.to_numpy(dtype=float), temperature)
    rng = np.random.RandomState(args.seed)
    parts = [("train", not args.no_eval_interactions)]
    if args.user_source == "validation_test":
        parts.append(("test", False))
    frames = []
    for split, with_heldout in parts:
        exclude = args.exclude_eval_candidates and split == evaluated
        positives, blocked = split_parts(bench, args.dataset, split, with_heldout=with_heldout,
                                         exclude_candidates=exclude)
        users = profiled(bench, args.dataset, split)
        positives = positives[positives.user_id.isin(users)]
        frames.append(sampling.training_pairs(positives, blocked, items, weights,
                                              negatives_per_positive=args.neg_pos_ratio, users=users, rng=rng,
                                              shuffle=True))
    pairs = pd.concat(frames, ignore_index=True)
    experiments.check_pairs_against_candidates(
        pairs, bench.table(args.dataset, "candidates", evaluated, columns=["user_id", "item_id", "label"]),
        pairs_name(args))
    return pairs


RECORD = b"textprefbench"  # the Parquet metadata key of the record of how the pairs were made


def read_record(path: Path) -> dict:
    """The record of how the pairs file `path` was made (`write`)."""
    import pyarrow.parquet as pq

    return json.loads(pq.read_schema(path).metadata[RECORD])


def check_destination(path: Path, *, overwrite: bool) -> None:
    """The checks before the draw, and again before the write: the pairs and the folder's lock can be written there
    (`fileio.check_private`; the pairs name users), each is a regular file if it exists (a reader would block on a
    named pipe), and without `overwrite` the pairs are not there."""
    for place in (path, path.parent / datasets.LOCK):
        fileio.check_private(place, "--output-path" if place == path else "", "write it elsewhere", file=True)
        if fileio.exists(place) and not os.path.isfile(place):
            raise InputError(f"{place} is not a file: move it away, or write the pairs elsewhere")
    if not overwrite and fileio.exists(path):
        raise InputError(f"{path} exists: pass --overwrite to replace it")


def write(pairs: pd.DataFrame, path: Path, record: dict, *, overwrite: bool) -> None:
    """The pairs as Parquet with `record` in its metadata (`read_record`), so that the record always describes the
    pairs it is with, written by `fileio.write_table_private` (a failed write keeps the old file and is
    `errors.unwritable`) under the lock of the folder (`datasets.manifest_lock`): of two runs that write the same
    pairs file, one writes it and the other then finds it."""
    try:
        fileio.make_private_dirs(path.parent)
    except OSError as error:
        raise unwritable(error, f"cannot create {path.parent}", "write the pairs elsewhere") from None
    arrow = pa.Table.from_pandas(pairs, preserve_index=False)
    with datasets.manifest_lock(path.parent, waiting="Waiting for another run that writes pairs there"):
        check_destination(path, overwrite=overwrite)  # again: another run may have written there since
        fileio.write_table_private(arrow.replace_schema_metadata({RECORD: json.dumps(record)}), path)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from textprefbench.data import Benchmark

    try:
        bench = Benchmark(args.dataset_dir)
        path = args.output_path if args.output_path.suffix == ".parquet" else args.output_path / pairs_name(args)
        check_destination(path, overwrite=args.overwrite)
        pairs = make_pairs(bench, args)
        n_positive = int(pairs.label.sum())
        record = {"dataset": args.dataset, "dataset_manifest_sha256": bench.manifest_sha256(),
                  "user_source": args.user_source, "no_eval_interactions": args.no_eval_interactions,
                  "sampling_strategy": args.sampling_strategy, "neg_pos_ratio": args.neg_pos_ratio,
                  "temperature": args.popularity_weighted_temperature, "seed": args.seed,
                  "exclude_eval_candidates": args.exclude_eval_candidates, "n_users": int(pairs.user_id.nunique()),
                  "n_positive": n_positive, "n_negative": len(pairs) - n_positive,
                  "n_items_outside_items_table": int((~pd.Index(pairs.item_id.unique()).isin(
                      bench.items(args.dataset).item_id.astype(str))).sum())}
        write(pairs, path, record, overwrite=args.overwrite)
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    print(f"Wrote {len(pairs)} pairs of {record['n_users']} users to {path} ({n_positive} positive)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

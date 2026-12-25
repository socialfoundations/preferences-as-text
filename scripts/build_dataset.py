#!/usr/bin/env python3
"""Build a dataset directory from a paper source database with the paper's protocol (`llms_for_md.protocol`).

    python scripts/build_dataset.py --db-path "$LLMS_FOR_MD_DB_DIR/goodreads/goodreads.db" \\
        --category fantasy_paranormal --dataset goodreads_fantasy_paranormal \\
        --out data/datasets/goodreads_fantasy_paranormal --use-tmp-dir

The directory opens as a `textprefbench.Benchmark`: candidates, histories, profile interactions and profiler inputs
of the train (the paper's validation) and test users, the pool's interactions, the items and their texts. The
profile step (scripts/generate_profiles.py) and the tag step (scripts/generate_item_tags.py) add their tables later.

The paper drew candidates only for users with a profile. When the profile step leaves some users without one,
build again into a new directory with `--profiles-from <first directory>`: the candidates are then drawn for the
profiled users, as in the paper, and the profiles are copied over. The first directory must hold the same profiler
inputs as the new build (same database, split arguments and seed) and profiles of both splits (a split without
them needs --allow-missing-split; it then gets no profile filter). `--train-cap n_train_interactions=N` writes
the pool users of a CF ablation cap (`protocol.train_cap`) as the table train_caps/n_train_interactions-N, which
scripts/run_eval.py reads with `--n-train-interactions N` (several caps: `n_train_interactions=1000,3000`).

`--catalogue-texts` writes item_text and item_metadata for every catalogue item, not only the items of the
candidates and histories, so that scripts/generate_item_tags.py --catalogue tags the whole catalogue as the paper did
(the MLP's training negatives come from it); the job files of step 1.1 set it.

Paper only: the table heldout/<split> (user_id, item_id) holds every interaction the split held out of the profile
(`Split.eval`, whose rated items the positive candidates are drawn from) of the users with candidates, in split
order. The MLP's training pairs never take these items as negatives and, for the validation users, take them as
positives of the full validation and validation_test pairs (scripts/generate_train_tabular_pairs.py).
Running the command again on a directory without the heldout tables adds them and keeps the other tables.
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from textprefbench import datasets
from textprefbench.errors import InputError, TextPrefBenchError, counted

from llms_for_md import protocol
from llms_for_md.pipeline.commons import failed


def _optional_int(text: str) -> int | None:
    return None if text.lower() in ("none", "null", "") else int(text)


def _caps(text: str) -> list[tuple[str, int]]:
    """`KIND=N[,N...]` -> [(KIND, N), ...]."""
    kind, sep, values = text.partition("=")
    if not sep or kind not in protocol.CAP_ARGUMENTS:
        raise argparse.ArgumentTypeError(f"expected {' or '.join(protocol.CAP_ARGUMENTS)}=N[,N...], not {text!r}")
    try:
        return [(kind, int(value)) for value in values.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"the caps of {text!r} must be integers") from None


def add_source_arguments(parser: argparse.ArgumentParser) -> None:
    """The source database, category, dataset name and user-split options (shared with print_split_stats.py)."""
    split = protocol.SplitConfig()
    parser.add_argument("--db-path", type=Path, required=True, help="source database (Goodreads SQLite, Amazon DuckDB)")
    parser.add_argument("--category", required=True,
                        help="Goodreads table suffix (fantasy_paranormal) or Amazon main_category ('Movies & TV')")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_fantasy_paranormal")
    parser.add_argument("--use-tmp-dir", action="store_true",
                        help="copy the database to the temporary folder first (TMPDIR; file systems without locks)")
    parser.add_argument("--refresh-tmp-copy", action="store_true",
                        help="with --use-tmp-dir: copy the database again even when its copy looks current")
    group = parser.add_argument_group("user split (defaults: the paper's job files)")
    group.add_argument("--test-frac", type=float, default=split.test_frac)
    group.add_argument("--validation-frac", type=float, default=split.validation_frac)
    group.add_argument("--n-test-users", type=_optional_int, default=split.n_test_users, help="None: no cap")
    group.add_argument("--n-validation-users", type=_optional_int, default=split.n_validation_users,
                       help="None: no cap")
    group.add_argument("--min-profile-reviews", type=int, default=split.min_profile_reviews)
    group.add_argument("--min-profile-review-len", type=int, default=split.min_profile_review_len)
    group.add_argument("--min-eval-nonreview-ratings", type=int, default=split.min_eval_nonreview_ratings)
    group.add_argument("--seed", type=int, default=split.seed)
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))


def build_parser() -> argparse.ArgumentParser:
    candidates = protocol.CandidateConfig()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_arguments(parser)
    parser.add_argument("--out", type=Path, required=True, help="dataset directory to write")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")
    group = parser.add_argument_group("candidates")
    group.add_argument("--n-users", type=_optional_int, default=None,
                       help="users with candidates per split (default None: all, as the paper)")
    group.add_argument("--prevalence", type=float, default=candidates.prevalence)
    group.add_argument("--temperature", type=float, default=candidates.temperature)
    group.add_argument("--n-profile-users", type=_optional_int, default=1000,
                       help="users per split whose profiler inputs are written (the paper profiled 1000)")
    group.add_argument("--profiles-from", type=Path, default=None,
                       help="dataset directory whose profiles decide the users with candidates (copied over)")
    group.add_argument("--allow-missing-split", action="store_true",
                       help="with --profiles-from: accept a directory with the profiles of one split only")
    group.add_argument("--catalogue-texts", action="store_true",
                       help="item texts of every catalogue item (for scripts/generate_item_tags.py --catalogue)")
    group.add_argument("--train-cap", type=_caps, action="extend", default=[], metavar="KIND=N[,N...]",
                       help=f"write the pool users of train caps ({' or '.join(protocol.CAP_ARGUMENTS)}; repeatable)")
    return parser


def load_source(args: argparse.Namespace):
    """The source tables of the dataset's source (from its name) and category, read from a copy in the temporary
    folder with --use-tmp-dir."""
    from llms_for_md.sources import amazon, goodreads

    loader = {"goodreads": goodreads, "amazon": amazon}[datasets.source_of(args.dataset)]
    return loader.load(args.db_path, args.category, tmp_dir=tempfile.gettempdir() if args.use_tmp_dir else None,
                       refresh_copy=args.refresh_tmp_copy)


def split_config(args: argparse.Namespace) -> protocol.SplitConfig:
    return protocol.SplitConfig(
        test_frac=args.test_frac, validation_frac=args.validation_frac, n_test_users=args.n_test_users,
        n_validation_users=args.n_validation_users, min_profile_reviews=args.min_profile_reviews,
        min_profile_review_len=args.min_profile_review_len,
        min_eval_nonreview_ratings=args.min_eval_nonreview_ratings, seed=args.seed)


def earlier_profiles(root: Path, dataset: str, *, allow_missing_split: bool = False) -> dict[str, pd.DataFrame]:
    """The profiles tables (per split) of an earlier dataset directory: both splits (one with
    `allow_missing_split`), none of them empty."""
    from textprefbench.data import Benchmark

    bench = Benchmark(root)
    found = {which: bench.table(dataset, "profiles", which) for which in protocol.WHICH
             if datasets.table_path(dataset, "profiles", which) in bench.manifest["files"]}
    if not found:
        raise InputError(f"{root} has no profiles of {dataset}: run scripts/generate_profiles.py on it first")
    if (missing := [which for which in protocol.WHICH if which not in found]) and not allow_missing_split:
        raise InputError(f"{root} has no profiles of {dataset} ({missing[0]}): profile that split first, or pass "
                         "--allow-missing-split to draw its candidates without a profile filter")
    if empty := [which for which, frame in found.items() if not len(frame)]:
        raise InputError(f"{root} has an empty profiles table of {dataset} ({empty[0]}): no user would get "
                         "candidates; profile the split again in a new directory")
    return found


def check_earlier_inputs(root: Path, dataset: str, profiles: dict[str, pd.DataFrame], source,
                         split: protocol.Split, n_profile_users: int | None) -> None:
    """Refuse profiles of another split: the earlier directory's profiler inputs of each split with profiles must
    equal those of the new build (same users in the same order, same texts), and every profiled user must be one
    of them."""
    from textprefbench.data import Benchmark

    bench = Benchmark(root)
    for which, frame in profiles.items():
        earlier = bench.profiler_inputs(dataset, which)
        users = protocol.profile_users(split, which, n_profile_users, split.config.seed)
        new = protocol.profiler_inputs(source, split, which, users=users)
        same = (earlier.index.astype(str).tolist() == new.index.astype(str).tolist()
                and earlier.astype(str).tolist() == new.astype(str).tolist())
        if not same:
            raise InputError(f"{root} was built from other profiler inputs of {dataset} ({which}) than this build: "
                             "pass the database, split arguments, seed and --n-profile-users of its build")
        if foreign := len(set(frame.user_id.astype(str)) - set(new.index.astype(str))):  # counted: source ids
            raise InputError(f"{root} profiles {counted(foreign, 'user')} of {dataset} ({which}) without a profiler "
                             "input in this build")


def heldout_tables(split: protocol.Split, tables: dict[tuple[str, str], pd.DataFrame]
                   ) -> dict[tuple[str, str], pd.DataFrame]:
    """heldout/<which>: the held-out interactions (user_id, item_id, each pair once) of the users with candidates
    in `tables`, in split order."""
    heldout = {}
    for which in protocol.WHICH:
        drawn = tables["candidates", which].user_id.astype(str)
        rows = split.eval[["user_id", "item_id"]].astype(str)
        rows = rows[rows.user_id.isin(set(drawn))].drop_duplicates()
        heldout["heldout", which] = pd.DataFrame({"user_id": pd.array(rows.user_id, dtype="string"),
                                                  "item_id": pd.array(rows.item_id, dtype="string")})
    return heldout


def train_cap_tables(source, split: protocol.Split, state: tuple, caps: list[tuple[str, int]]
                     ) -> dict[tuple[str, str], pd.DataFrame]:
    """One table train_caps/<kind>-<N> (user_id, in source order) per cap; each draw starts from the generator
    state just after the split (`state`), as in the paper."""
    tables = {}
    for kind, value in dict.fromkeys(caps):
        draw = np.random.RandomState()
        draw.set_state(state)
        users = protocol.train_cap(source, split, split.config, **{kind: value}, rng=draw)
        tables["train_caps", protocol.cap_table(kind, value)] = pd.DataFrame(
            {"user_id": pd.array(users, dtype="string")})
        logging.info("train cap %s=%d: %d of %d pool users", kind, value, len(users), len(split.pool))
    return tables


def planned_keys(args: argparse.Namespace, profiles: Mapping[str, pd.DataFrame]) -> list[tuple[str, str]]:
    """The (table, split) keys of the tables `main` writes (`protocol.dataset_tables`, heldout, train caps and the
    copied `profiles`), for the destination checks before the source loads."""
    per_split = ("candidates", "history", "profile_interactions", "profiler_inputs", "heldout")
    return [*((table, which) for which in protocol.WHICH for table in per_split), ("interactions", "pool"),
            *((table, "items") for table in ("items", "item_text", "item_metadata", "catalogue")),
            *(("train_caps", protocol.cap_table(kind, value)) for kind, value in dict.fromkeys(args.train_cap)),
            *(("profiles", which) for which in profiles)]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    try:
        datasets.source_of(args.dataset)
        config = split_config(args)
        candidates = protocol.CandidateConfig(n_users=args.n_users, prevalence=args.prevalence,
                                              temperature=args.temperature)
        if args.allow_missing_split and not args.profiles_from:
            raise InputError("--allow-missing-split applies to --profiles-from only")
        if args.out.resolve() == (args.profiles_from.resolve() if args.profiles_from else None):
            raise InputError("--profiles-from needs another directory than --out: build into a new one")
        profiles = (earlier_profiles(args.profiles_from, args.dataset, allow_missing_split=args.allow_missing_split)
                    if args.profiles_from else {})
        datasets.check_destination(args.out, args.dataset, planned_keys(args, profiles), flag="--out")  # before loading
        source = load_source(args)
        rng = np.random.RandomState(config.seed)
        split = protocol.split_users(source, config, rng)
        if profiles:
            check_earlier_inputs(args.profiles_from, args.dataset, profiles, source, split, args.n_profile_users)
        with_profiles = {which: frame.user_id.astype(str).tolist() for which, frame in profiles.items()}
        state = rng.get_state()
        tables = protocol.dataset_tables(source, split, state, args.dataset, candidate_config=candidates,
                                         n_profile_users=args.n_profile_users, with_profiles=with_profiles or None,
                                         catalogue_texts=args.catalogue_texts)
        tables.update({("profiles", which): frame for which, frame in profiles.items()})
        tables.update(heldout_tables(split, tables))
        tables.update(train_cap_tables(source, split, state, args.train_cap))
        datasets.write_dataset(args.out, args.dataset, tables)
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    print(f"Wrote {args.dataset} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

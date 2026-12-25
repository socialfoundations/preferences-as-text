#!/usr/bin/env python3
"""Print the summary of the paper's user split of a source database (`llms_for_md.stats`), and optionally write the
appendix statistics.

    python scripts/print_split_stats.py --db-path "$LLMS_FOR_MD_DB_DIR/goodreads/goodreads.db" \\
        --category fantasy_paranormal --dataset goodreads_fantasy_paranormal \\
        --appendix-stats --results-dir results/goodreads_fantasy_paranormal/step0

The split options are those of scripts/build_dataset.py (defaults: the paper's job files). `--appendix-stats`
writes <results-dir>/appendix_stats.json: per split, and per profile and eval view of the train and test users,
the counts and the binned distributions of interactions per user and item and of review lengths;
`--appendix-include-dataset` adds those of the whole database (slow).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from build_dataset import add_source_arguments, load_source, split_config
from textprefbench.errors import InputError, TextPrefBenchError

from llms_for_md import protocol, stats
from llms_for_md.pipeline.commons import failed, make_results_dir, write_appendix_statistics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_arguments(parser)
    parser.add_argument("--appendix-stats", action="store_true", help="write <results-dir>/appendix_stats.json")
    parser.add_argument("--appendix-include-dataset", action="store_true",
                        help="with --appendix-stats: also the distributions over the whole database")
    parser.add_argument("--results-dir", type=Path, default=None, help="folder of appendix_stats.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.appendix_stats and args.results_dir is None:
            raise InputError("--appendix-stats needs --results-dir, the folder of appendix_stats.json")
        config = split_config(args)
        if args.appendix_stats:
            make_results_dir(args.results_dir)  # before the database loads
        source = load_source(args)
        split = protocol.split_users(source, config, np.random.RandomState(config.seed))
        summary = stats.split_summary(source, split)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        if args.appendix_stats:
            path = write_appendix_statistics(source, split, results_dir=args.results_dir,
                                             basic_summary=summary, include_dataset=args.appendix_include_dataset)
            print(f"Wrote {path}", file=sys.stderr)  # stdout holds only the summary: step-0 logs are read as JSON
    except (TextPrefBenchError, OSError) as error:
        return failed(error)
    return 0


if __name__ == "__main__":
    sys.exit(main())

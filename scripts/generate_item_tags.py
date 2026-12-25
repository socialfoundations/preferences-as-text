#!/usr/bin/env python3
"""Tag the items of a dataset directory with the users' profile tags (the paper's step 2; a GPU job).

    python scripts/generate_item_tags.py --dataset-dir data/datasets/goodreads_fantasy_paranormal \\
        --dataset goodreads_fantasy_paranormal

The text of each item is the one the paper embedded (`textprefbench.text.render.tag_text`): Goodreads the item text
with up to five community reviews, Amazon the concise text (item_metadata) with three. Items are embedded once with
an instruction prompt, in blocks of --batch-size items, and each split's vocabulary (the sorted tags of its
profiles) without one; an item gets the k tags of a vocabulary most similar by cosine, most similar first
(`textprefbench.tags.item_tag_table`). The item_tags table (item_id, vocabulary, tags) is written with the rows of
every vocabulary at once, so both splits need their profiles first (scripts/generate_profiles.py). It is written
once: when the directory already holds it, the script stops before it loads the model.

`--catalogue` tags every catalogue item, as the paper did, instead of the items of the candidates and histories: the
MLP's training pairs (scripts/generate_train_tabular_pairs.py) draw their negatives from the whole catalogue and take
every held-out item as a positive, and an item without tags gets zero features. It needs a directory built with
scripts/build_dataset.py --catalogue-texts; the step-2 job files set it.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from textprefbench import datasets, tags
from textprefbench.errors import InputError, RunStopped, TextPrefBenchError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="dataset directory of build_dataset.py")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_fantasy_paranormal")
    parser.add_argument("--vocabulary", nargs="+", choices=datasets.SPLITS, default=["train", "test"],
                        help="splits whose profile tags are matched (default: both)")
    parser.add_argument("--model", default=tags.EMBEDDER, help=f"sentence-transformers model (default {tags.EMBEDDER})")
    parser.add_argument("--revision", default=None,
                        help="model revision (default: for the default model the one of the release's item tags, "
                             "else the latest)")
    parser.add_argument("--device", default=None, help="torch device (default: a GPU when there is one)")
    parser.add_argument("--k", type=int, default=tags.K, help=f"tags per item (default {tags.K}, as the paper)")
    parser.add_argument("--batch-size", type=int, default=tags.BATCH_SIZE,
                        help=f"items per embedding block and tags per batch (default {tags.BATCH_SIZE}; the paper "
                             "used 10 for goodreads_mystery_thriller_crime)")
    parser.add_argument("--catalogue", action="store_true",
                        help="tag every catalogue item (needs build_dataset.py --catalogue-texts), as the paper")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")
    return parser


def catalogue_items(bench, dataset: str) -> list[str]:
    """Every catalogue item, in catalogue order; refused when the directory has no item text for some of them."""
    catalogue = bench.table(dataset, "catalogue", "items", columns=["item_id"]).item_id.astype(str).tolist()
    texts = set(bench.table(dataset, "item_text", "items", columns=["item_id"]).item_id.astype(str))
    if missing := sum(item not in texts for item in catalogue):
        raise InputError(f"{dataset}: {missing} of the {len(catalogue)} catalogue items have no item text: build the "
                         "directory with scripts/build_dataset.py --catalogue-texts to tag the whole catalogue")
    return catalogue


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    from textprefbench.data import Benchmark

    try:
        bench = Benchmark(args.dataset_dir)
        datasets.check_destination(args.dataset_dir, args.dataset, [("item_tags", "items")],
                                   flag="--dataset-dir")  # before the model
        if datasets.table_path(args.dataset, "item_tags", "items") in bench.manifest["files"]:  # before the model
            raise InputError(f"{args.dataset_dir} already holds the item tags of {args.dataset}, which are written "
                             "once: build a new directory with scripts/build_dataset.py --profiles-from to tag again")
        for split in args.vocabulary:  # fails before the model loads
            tags.vocabulary(bench.profiles(args.dataset, split), where=f"{args.dataset} ({split})")
        items = catalogue_items(bench, args.dataset) if args.catalogue else None
        tags.tag_texts(bench, args.dataset, items)
        revision = tags.default_revision(args.model) if args.revision is None else args.revision
        embedder = tags.open_embedder(args.model, revision=revision, device=args.device)
        tables = tags.item_tag_table(bench, args.dataset, embedder, splits=args.vocabulary, k=args.k,
                                     batch_size=args.batch_size, items=items)
        table = pd.concat(tables.values(), ignore_index=True).sort_values(["item_id", "vocabulary"],
                                                                          ignore_index=True)
        datasets.write_dataset(args.dataset_dir, args.dataset, {("item_tags", "items"): table})
    except TextPrefBenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, RunStopped) else 2  # 3: a full disk or quota
    print(f"Wrote the tags of {table.item_id.nunique()} items of {args.dataset} ({', '.join(args.vocabulary)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

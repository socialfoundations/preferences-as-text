#!/usr/bin/env python3
"""Cluster the profile tags of a dataset directory: fit on the train split (the paper's validation users), assign
the test tags to the nearest cluster centroid (a GPU job; a tested and unused ablation of the paper).

    python scripts/cluster_user_tags_validation_fit.py --dataset-dir data/datasets/goodreads_fantasy_paranormal \\
        --dataset goodreads_fantasy_paranormal --n-clusters 50 --out-dir data/tag_clusters/goodreads_fantasy_paranormal

The unique tags of each split's profiles (sorted) are embedded with the paper's tag prompt; SpectralClustering
(precomputed cosine affinity, random_state 42, k-means labels) is fitted on the train tags, and each test tag goes
to the most similar normalised centroid of the train clusters. Writes <out-dir>/tag_clusters.<model>.<k>.json:
{"train": {tag: cluster}, "test": {tag: cluster}, "merged": {tag: cluster}} (train labels win in "merged"). The
reported categorical models use the tags themselves, not the clusters.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from textprefbench import datasets, fileio, tags
from textprefbench.errors import RunStopped, TextPrefBenchError, require
from textprefbench.text import prompts

from llms_for_md.pipeline.commons import sanitize_name

# The paper's queries for the tag embeddings of the clustering (Goodreads: a reading-preference instruction).
CLUSTER_PROMPT = {
    "goodreads": ("Instruct: Given self-reported reading preferences, retrieve relevant fine-grained book tags that "
                  "match the user's reading preferences.\nReading preference:"),
    "amazon": prompts.TAG_QUERY["amazon"],
}
FIT_SEED = 42


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True, help="dataset directory with both profiles tables")
    parser.add_argument("--dataset", required=True, help="dataset name, e.g. goodreads_fantasy_paranormal")
    parser.add_argument("--n-clusters", type=int, required=True, help="clusters of the train tags")
    parser.add_argument("--out-dir", type=Path, required=True, help="folder of the cluster files")
    parser.add_argument("--model", default=tags.EMBEDDER, help=f"sentence-transformers model (default {tags.EMBEDDER})")
    parser.add_argument("--revision", default=None,
                        help="model revision (default: for the default model the one of the release's item tags, "
                             "else the latest)")
    parser.add_argument("--batch-size", type=int, default=100, help="tags per embedding batch (default 100)")
    parser.add_argument("--device", default=None, help="torch device (default: a GPU when there is one)")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="job folder of scripts/submit_htcondor_jobs.py (its scheduler logs hold the output)")
    return parser


def split_tags(bench, dataset: str, split: str) -> list[str]:
    """The sorted unique tags of the split's profiles."""
    return sorted({tag for row in bench.table(dataset, "profiles", split, columns=["tags"]).tags for tag in row})


def cluster(train: np.ndarray, test: np.ndarray, n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
    """(train labels, test labels) for unit-norm embeddings: spectral clustering of the train rows, nearest
    normalised centroid for the test rows (a centroid of an empty cluster is zero)."""
    cluster_module = require("sklearn.cluster", "baselines")
    spectral = cluster_module.SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                                                 random_state=FIT_SEED, assign_labels="kmeans")
    labels = spectral.fit_predict(train @ train.T)
    centroids = np.zeros((n_clusters, train.shape[1]), dtype=train.dtype)
    for k in range(n_clusters):
        if (members := labels == k).any():
            vector = train[members].mean(axis=0)
            centroids[k] = vector / (np.linalg.norm(vector) + 1e-12)
    return labels, np.argmax(test @ centroids.T, axis=1)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(message)s")
    from textprefbench.data import Benchmark

    try:
        bench = Benchmark(args.dataset_dir)
        fileio.check_private(args.out_dir, "--out-dir", "write it elsewhere")  # before the model: tags of profiles
        found = {split: split_tags(bench, args.dataset, split) for split in ("train", "test")}
        prompt = CLUSTER_PROMPT[datasets.source_of(args.dataset)]
        revision = tags.default_revision(args.model) if args.revision is None else args.revision
        model = tags.load_embedder(args.model, revision=revision, device=args.device)
        vectors = {split: tags.embed(model, words, prompt=prompt, batch_size=args.batch_size)
                   for split, words in found.items()}
        train_labels, test_labels = cluster(vectors["train"], vectors["test"], args.n_clusters)
    except TextPrefBenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    assigned = {"train": dict(zip(found["train"], map(int, train_labels))),
                "test": dict(zip(found["test"], map(int, test_labels)))}
    assigned["merged"] = dict(sorted({**assigned["test"], **assigned["train"]}.items()))
    path = args.out_dir / f"tag_clusters.{sanitize_name(args.model)}.{args.n_clusters}.json"
    try:
        fileio.write_private(path, lambda temporary: temporary.write_text(json.dumps(assigned, indent=1) + "\n",
                                                                          encoding="utf-8"), within=args.out_dir)
    except TextPrefBenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3 if isinstance(error, RunStopped) else 2  # 3: a full disk or quota
    print(f"Wrote {path}: {len(found['train'])} train and {len(found['test'])} test tags in {args.n_clusters} clusters")
    return 0


if __name__ == "__main__":
    sys.exit(main())

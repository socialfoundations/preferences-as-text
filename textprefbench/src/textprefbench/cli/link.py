"""Command `link`: rebuild the original item text, reviews and profiler inputs from the upstream Goodreads and Amazon
files, and verify the outputs. The outputs are for local use only."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench.cli import _common, data
from textprefbench.datasets import SPLITS
from textprefbench.errors import InputError, counted
from textprefbench.sources import MIRRORS, TASKS

if TYPE_CHECKING:
    from textprefbench.data import Benchmark
    from textprefbench.sources import SourceFile, Sources

# task: (help, what it writes)
WRITES = {"items": ("the items' original text with community reviews",
                    "item_metadata and item_text: the items' original text with up to five community reviews"),
          "reviews": ("the original reviews behind the profiles",
                      "<out>/<dataset>-<split|both>-reviews.parquet: the original reviews behind the profiles, with "
                      "their public ids"),
          "profiler-inputs": ("the input of `textprefbench profile`",
                              "users, profile_interactions and profiler_inputs (and the items, if --out lacks them): "
                              "the input of `textprefbench profile`"),
          "rebuild": ("the full local benchmark", "all 16 tables of the full local benchmark per dataset, then "
                      "verify them")}


def configure(command: str, parser: argparse.ArgumentParser) -> None:
    """Add the link tasks as subcommands and set their handlers."""
    tasks = parser.add_subparsers(dest="task", required=True, metavar="TASK")
    sources = tasks.add_parser("sources", help="the upstream files a task reads: URLs and sizes, no download",
                               description="Print the URLs of the upstream files a task reads (sizes on stderr); "
                                           "nothing is downloaded.")
    sources.add_argument("dataset", nargs="?", default="all", metavar="DATASET|all",
                         help="a dataset of the benchmark, or all (default)")
    sources.add_argument("--task", choices=TASKS, default="rebuild", help="the task (default: rebuild)")
    sources.add_argument("--split", choices=SPLITS, help="reviews and profiler-inputs: one split only")
    sources.add_argument("--mirror", choices=MIRRORS, default="ucsd",
                         help="ucsd: the publishers' archives (default); hub: the Amazon files on the Hugging Face "
                              "mirror")
    _common.add_data(sources)
    sources.set_defaults(handler=list_sources)
    for name in TASKS:
        short, writes = WRITES[name]
        task = tasks.add_parser(name, help=short, description=f"Write {writes}.")
        task.add_argument("dataset", metavar="DATASET|all", help="a dataset of the benchmark, or all")
        task.add_argument("--raw", type=Path, required=True, metavar="DIR",
                          help="folder of the upstream files, with amazon/ and goodreads/ inside")
        task.add_argument("--out", type=Path, required=True, metavar="DIR",
                          help="output folder (created private); outside the download")
        task.add_argument("--download", action="store_true", help="download missing upstream files")
        task.add_argument("--mirror", choices=MIRRORS, default="ucsd",
                          help="where --download gets Amazon files: ucsd (default) or hub")
        task.add_argument("--recheck", action="store_true",
                          help="hash the upstream files again instead of trusting the record of an earlier check")
        task.add_argument("--strict", action="store_true",
                          help="also compare file SHA-256s (needs the pinned environment of linking/requirements.txt)")
        if name in ("reviews", "profiler-inputs"):
            task.add_argument("--split", choices=SPLITS, help="one split only (default: both)")
        _common.add_data(task)
        task.set_defaults(handler=link)
    verify = tasks.add_parser("verify", help="check a link output against the reference",
                              description="Check the linked tables under --out by content digest (with --strict "
                                          "also by SHA-256).")
    verify.add_argument("dataset", nargs="?", default="all", metavar="DATASET|all",
                        help="a dataset of the benchmark, or all (default)")
    verify.add_argument("--out", type=Path, required=True, metavar="DIR", help="the link output")
    verify.add_argument("--strict", action="store_true",
                        help="also compare file SHA-256s (needs the pinned environment of linking/requirements.txt)")
    _common.add_data(verify)
    verify.set_defaults(handler=verify_output, read_only=("out",))


def _datasets(bench: Benchmark, found: Sources, name: str) -> list[str]:
    """The datasets of DATASET|all that the download links, in benchmark order."""
    linked = [dataset for dataset in bench.datasets if dataset in found.datasets]
    return linked if name == "all" else data.select([name], linked, f"{bench.root} (linking/sources.json)")


def list_sources(args: argparse.Namespace) -> None:
    """URLs of the upstream files a task reads, one per line; their sizes on stderr."""
    from textprefbench.sources import Sources

    bench = data.open_benchmark(args)
    found = Sources(bench)
    files: dict[str, SourceFile] = {}
    for dataset in _datasets(bench, found, args.dataset):
        files |= {f.name: f for f in found.files_for(dataset, args.task, args.split)}
    for name in sorted(files):
        print(found.url(files[name], args.mirror))
    fetched = sum(f.bytes if args.mirror == "hub" and f.hub_path else f.gzip_bytes for f in files.values())
    sys.stdout.flush()  # the URLs first, then the sizes
    uncompressed = sum(f.bytes for f in files.values())
    print(f"{counted(len(files), 'file')}: {data.size(fetched)} to download, {data.size(uncompressed)} uncompressed",
          file=sys.stderr)


def link(args: argparse.Namespace) -> None:
    """Prepare the upstream files of each dataset (downloaded with --download, checked by SHA-256), then write its
    tables. Every check that reads no upstream file comes first, including (without --download) that the files of
    every dataset are there."""
    from textprefbench.link import rebuild, tables
    from textprefbench.sources import Sources

    if args.download:
        data.refuse_offline(args, "--download fetches the upstream files")
    if args.task == "rebuild":
        rebuild.require_extra()
    bench = data.open_benchmark(args)
    if args.strict:
        tables.require_strict_environment(bench)
    found = Sources(bench)
    names = _datasets(bench, found, args.dataset)
    split = getattr(args, "split", None)
    reference = tables.reference(bench)
    for dataset in names:  # a reference for every output, before any download
        rebuild.check_references(reference, dataset, args.task, split, args.strict)
    tables.open_out(bench, args.out, reference, raw=args.raw)
    task = {"items": rebuild.items, "reviews": rebuild.reviews, "profiler-inputs": rebuild.profiler_inputs,
            "rebuild": rebuild.rebuild}[args.task]
    options = {"split": split} if args.task in ("reviews", "profiler-inputs") else {}
    needed = {dataset: _needed(found, dataset, args.task, split, args.out) for dataset in names}
    if not args.download:  # every dataset's files, before the first one is linked
        _refuse_missing(found, args.raw, needed)
    prepared: set[str] = set()
    for dataset in names:
        for f in needed[dataset]:
            if f.name not in prepared:
                found.prepare(args.raw, f, download=args.download, mirror=args.mirror, recheck=args.recheck)
                prepared.add(f.name)
        task(bench, dataset, args.raw, args.out, strict=args.strict, **options)


def _refuse_missing(found: Sources, raw: Path, needed: dict[str, list[SourceFile]]) -> None:
    """InputError naming the upstream files (`needed`: per dataset) that are not in `raw`, neither uncompressed nor
    as archives."""
    if missing := found.missing(raw, list({f.name: f for files in needed.values() for f in files}.values())):
        shown = ", ".join(path.relative_to(raw).as_posix() for path in missing[:5])
        more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
        raise InputError(f"{counted(len(missing), 'upstream file')} {'is' if len(missing) == 1 else 'are'} missing "
                         f"from {raw}: {shown}{more}; supply them (or their .gz archives), or rerun with --download "
                         "(`textprefbench link sources` lists them)")


def _needed(found: Sources, dataset: str, task: str, split: str | None, out: Path) -> list[SourceFile]:
    """The upstream files a task reads; profiler-inputs reads no item file when `out` holds the items already."""
    from textprefbench.link import rebuild

    if task == "profiler-inputs" and rebuild.has_items(out, dataset):
        return found.files_for(dataset, "reviews", split)
    return found.files_for(dataset, task, split)


def verify_output(args: argparse.Namespace) -> None:
    """Check every linked table present under --out; say which are missing."""
    from textprefbench.link import rebuild

    bench = data.open_benchmark(args)
    if args.dataset != "all":
        data.select([args.dataset], bench.datasets, bench.root)
    counts = rebuild.verify(bench, args.out, args.dataset, strict=args.strict, partial=True)
    how = "content digest and SHA-256" if args.strict else "content digest"
    print(f"Verified {counted(counts['tables'], 'table')} ({counts['rows']:,} rows) by {how}.")
    if missing := counts["missing"]:
        print(f"{counted(len(missing), 'linked table')} {'is' if len(missing) == 1 else 'are'} not in {args.out} "
              f"(first {missing[0]}): `textprefbench link rebuild` writes all of them")

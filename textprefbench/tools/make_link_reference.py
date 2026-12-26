"""Rebuild src/textprefbench/resources/link_reference.json: the reference of `textprefbench link` outputs.

For the 96 tables of a release it records the row count and content digest (`identity.table_digest`), which hold
under any pandas, pyarrow or zstd version; link checks compare against it when the download's
linking/local/MANIFEST.json.in has the recorded SHA-256. Each table of the private full benchmark (`--v2`) is first
checked against MANIFEST.json.in by size and SHA-256, so the digests are those of the released files. `--reviews`
adds the digests of `link reviews` outputs written in the pinned environment (`<ds>-<split|both>-reviews.parquet`),
which guard against library drift; earlier ones are kept while MANIFEST.json.in stays the same. The folder must be
a link output of this download and this textprefbench version (its LINKED.json), the tool must run in the pinned
environment of `--strict`, and each file must have been written by that environment's pyarrow.

    python textprefbench/tools/make_link_reference.py --data BENCH --v2 V2              # writes the resource
    python textprefbench/tools/make_link_reference.py --data BENCH --reviews DIR        # adds review digests
    python textprefbench/tools/make_link_reference.py --data BENCH --v2 V2 --check      # exit 1 if out of date

Prints counts and digests only, never table contents.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from textprefbench import data, datasets, fileio, identity
from textprefbench._version import __version__
from textprefbench.link import tables

RESOURCE = Path(__file__).resolve().parents[1] / "src/textprefbench/resources/link_reference.json"
REVIEWS = re.compile(r"(?P<dataset>[a-z0-9_]+)-(?P<part>train|test|both)-reviews\.parquet")


def table_entries(v2: Path, manifest_in: dict) -> dict[str, dict]:
    """Table path -> {rows, digest} of every table MANIFEST.json.in lists, after checking each file's size and
    SHA-256."""
    entries = {}
    for rel, entry in sorted(manifest_in["files"].items()):
        if not rel.endswith(".parquet"):
            continue
        path = v2 / rel
        if not path.is_file() or path.stat().st_size != entry["bytes"] or fileio.sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"{rel} under {v2} differs from {tables.MANIFEST_IN}: pass the full rebuild of this "
                             "benchmark revision")
        entries[rel] = {"rows": _rows(path), "digest": identity.table_digest(path)}
        if entries[rel]["rows"] != entry.get("rows", entries[rel]["rows"]):
            raise SystemExit(f"{rel}: row count differs from {tables.MANIFEST_IN}")
    return entries


def check_provenance(bench: data.Benchmark, folder: Path, manifest_in_sha256: str) -> None:
    """SystemExit unless `folder` is a link output of `bench` (LINKED.json with the download's MANIFEST.json.in
    SHA-256) written by this textprefbench version, and this tool runs in the pinned environment of `--strict`."""
    try:
        linked = json.loads((folder / tables.LINKED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        linked = None
    if not isinstance(linked, dict):
        raise SystemExit(f"{folder} holds no readable {tables.LINKED}: pass the --out of `textprefbench link reviews`")
    if linked.get("manifest_in_sha256") != manifest_in_sha256:
        raise SystemExit(f"{folder} was linked from another benchmark revision than {bench.root}: link the reviews "
                         "of this download again")
    if linked.get("version") != __version__:
        raise SystemExit(f"{folder} was written by textprefbench {linked.get('version')}, not {__version__}: link "
                         "the reviews again with this version")
    if problems := tables.check_strict_environment(bench):
        raise SystemExit(f"--reviews needs the pinned environment of `link reviews --strict` ({'; '.join(problems)}):"
                         " link the reviews and run this tool there")


def derived_entries(folder: Path) -> dict[str, dict]:
    """"<ds>/reviews/<split|both>" -> {rows, digest} of the `link reviews` outputs in `folder`, each written by the
    pyarrow of this environment (the pinned one: `check_provenance`)."""
    import pyarrow
    import pyarrow.parquet as pq

    writer = f"parquet-cpp-arrow version {pyarrow.__version__}"
    entries = {}
    for path in sorted(folder.glob(tables.REVIEWS.format(dataset="*", part="*"))):
        if match := REVIEWS.fullmatch(path.name):
            datasets.source_of(match["dataset"])
            if (created_by := pq.ParquetFile(path).metadata.created_by) != writer:
                raise SystemExit(f"{path.name} was written by {created_by!r}, not the pinned {writer!r}: link the "
                                 "reviews again in the pinned environment")
            entries[f"{match['dataset']}/reviews/{match['part']}"] = {"rows": _rows(path),
                                                                      "digest": identity.table_digest(path)}
    if not entries:
        raise SystemExit(f"{folder} holds no `link reviews` outputs")
    return entries


def build(bench: data.Benchmark, v2: Path | None, reviews: Path | None, current: dict) -> dict:
    """The resource for `bench`; tables from `v2`, else kept from `current` when it is for the same download."""
    manifest_in_path = bench.file(tables.MANIFEST_IN)
    sha256 = fileio.sha256_file(manifest_in_path)
    same = current.get("manifest_in_sha256") == sha256
    if v2 is not None:
        table_part = table_entries(v2, json.loads(manifest_in_path.read_text(encoding="utf-8")))
    elif same and current.get("tables"):
        table_part = current["tables"]
    else:
        raise SystemExit("--v2 is needed: the resource has no tables for this download")
    derived = dict(current.get("derived", {})) if same else {}
    if reviews is not None:
        check_provenance(bench, reviews, sha256)
        derived |= derived_entries(reviews)
    revision = tables._revision(bench)  # also for a plain copy, through the known manifests
    if revision is None:
        raise SystemExit(f"{bench.root} is no Hub download and its MANIFEST.json is not a known one: pass a download "
                         "made by `textprefbench download`")
    return {"format": 1, "benchmark_revision": revision, "manifest_in_sha256": sha256,
            "tables": dict(sorted(table_part.items())), "derived": dict(sorted(derived.items()))}


def _rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--data", type=Path, required=True, help="the benchmark download (with the linking part)")
    parser.add_argument("--v2", type=Path, help="the authors' private full benchmark of that revision")
    parser.add_argument("--reviews", type=Path, help="a folder of `link reviews` outputs from the pinned environment")
    parser.add_argument("--check", action="store_true", help="compare with the resource instead of writing it")
    args = parser.parse_args(argv)
    current = json.loads(RESOURCE.read_text(encoding="utf-8"))
    resource = build(data.Benchmark(args.data), args.v2, args.reviews, current)
    rows = sum(entry["rows"] for entry in resource["tables"].values())
    print(f"{len(resource['tables'])} tables ({rows:,} rows), {len(resource['derived'])} review outputs; "
          f"MANIFEST.json.in {resource['manifest_in_sha256'][:12]}")
    if args.check:
        if resource != current:
            print(f"{RESOURCE} is out of date: rerun without --check", file=sys.stderr)
            return 1
        return 0
    fileio.write_json_atomic(RESOURCE, resource)
    print(f"wrote {RESOURCE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

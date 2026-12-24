"""The link tasks: items, reviews, profiler inputs, a full rebuild of a dataset's 16 tables, and verify.

Each task writes under `out` the full benchmark's layout (`data/<layer>/<dataset>/<table>/<split>.parquet`; reviews as
`<dataset>-<split|both>-reviews.parquet`) and `LINKED.json`, reading the upstream files of `raw` (`<raw>/amazon/`,
`<raw>/goodreads/`, checked by SHA-256) and the download's keys. Every table is checked against the reference before
it takes its place (`link.tables`); the reviews are checked against the public profile histories. Progress goes to
stderr; no review text, profile text or source id is printed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets, identity
from textprefbench._version import __version__
from textprefbench.errors import Incomplete, InputError, IntegrityError, require
from textprefbench.link import items as item_tables
from textprefbench.link import keys, pools, profiles
from textprefbench.link import reviews as review_tables
from textprefbench.link import tables

if TYPE_CHECKING:
    import pyarrow as pa

    from textprefbench.data import Benchmark

PRIVATE = "Local use only: keep the reconstructed files private."
ITEMS = (("item_metadata", "items"), ("item_text", "items"))
PROFILE = ("users", "profile_interactions", "profiler_inputs")  # per split
TABLES = (*ITEMS, ("item_tags", "items"), ("item_source_ids", "items"), ("interactions", "pool"), ("items", "items"),
          *((table, split) for split in datasets.SPLITS
            for table in (*PROFILE, "profiles", "candidates")))  # the 16 tables of a dataset in the full benchmark
_said_private = False


def items(bench: Benchmark, dataset: str, raw: Path, out: Path, *, strict: bool = False) -> None:
    """item_metadata and item_text (original item text with up to five community reviews)."""
    reference = _start(bench, dataset, raw, out, "items", None, strict=strict)
    _items(bench, dataset, raw, out, reference, strict)
    _say(f"Verified the catalogue and community reviews for {dataset}.")


def reviews(bench: Benchmark, dataset: str, raw: Path, out: Path, *, split: str | None = None,
            strict: bool = False) -> Path:
    """`<out>/<dataset>-<split|both>-reviews.parquet`: the original profile reviews with their public ids
    (`link.reviews.profile_reviews`), checked against the profile histories and the package reference's digest.
    Without such a reference (another benchmark revision) only `strict` runs, on the membership check in the pinned
    environment. Returns the path."""
    if split is not None:
        datasets.check_split(split)
    part = split or "both"
    reference = _start(bench, dataset, raw, out, "reviews", split, strict=strict)
    path = Path(out) / tables.REVIEWS.format(dataset=dataset, part=part)
    # read an existing output first, so a damaged one fails before the upstream files are read
    existing = _reviews_digest(path)[1] if path.exists() else None
    table = review_tables.profile_reviews(bench, dataset, raw, split)
    expected = reference.derived.get(f"{dataset}/reviews/{part}")
    digest = identity.table_digest(table)
    if expected and (table.num_rows != expected.get("rows") or digest != expected.get("digest")):
        raise IntegrityError(f"the linked reviews of {dataset} ({part}) differ from the reference: check the upstream "
                             "files with --recheck")
    written = tables.write_new(path, table, compression_level=None, row_group_size=None)  # pyarrow defaults
    if not written and (existing or _reviews_digest(path)[1]) != digest:
        raise IntegrityError(f"{path} holds other reviews: delete it, or choose a new --out")
    tables.record(out, reference)
    _say(f"{table.num_rows:,} reviews in {path}")
    return path


def profiler_inputs(bench: Benchmark, dataset: str, raw: Path, out: Path, *, split: str | None = None,
                    strict: bool = False) -> None:
    """users, profile_interactions and profiler_inputs of `split` (both if None), plus item_metadata and item_text
    unless `out` holds them already."""
    import pyarrow.parquet as pq

    if split is not None:
        datasets.check_split(split)
    reference = _start(bench, dataset, raw, out, "profiler-inputs", split, strict=strict)
    if has_items(out, dataset):
        rel = datasets.table_path(dataset, "item_metadata", "items")
        tables.check(Path(out) / rel, rel, strict=strict, reference=reference)
        metadata = pq.read_table(Path(out) / rel, columns=list(profiles.ITEM_FIELDS))
    else:
        metadata = _items(bench, dataset, raw, out, reference, strict)[0]
    _profiles(bench, dataset, raw, out, reference, strict, metadata, split)
    _say(f"Verified the profiler inputs for {dataset} ({split or 'train and test'}).")


def rebuild(bench: Benchmark, dataset: str, raw: Path, out: Path, *, strict: bool = False) -> None:
    """All 16 tables of the dataset, then `verify`. The [link] extra is checked first: the pool needs it."""
    import pyarrow.parquet as pq

    require_extra()
    reference = _start(bench, dataset, raw, out, "rebuild", None, strict=strict)
    metadata, source_ids = _items(bench, dataset, raw, out, reference, strict)
    _save(out, dataset, "item_tags", "items", pq.read_table(_public(bench, dataset, "item_tags", "items")),
          reference, strict)
    _say(f"{dataset}: profiles and candidates")
    users = _profiles(bench, dataset, raw, out, reference, strict, metadata, None)
    del metadata
    for split in datasets.SPLITS:
        _v2_profiles_and_candidates(bench, dataset, out, reference, strict, split, users[split])
    _say(f"{dataset}: interactions")
    _pool(bench, dataset, raw, out, reference, strict, source_ids)
    counts = verify(bench, out, dataset, strict=strict)
    _say(f"Verified {counts['tables']} tables of {dataset} ({counts['rows']:,} rows) by content digest"
         f"{' and SHA-256' if strict else ''}.")


def outputs(task: str, split: str | None = None) -> tuple[tuple[str, str], ...]:
    """The (table, split) pairs a link task writes per dataset (reviews: none of the 16 tables)."""
    splits = [split] if split else list(datasets.SPLITS)
    return {"items": ITEMS, "reviews": (), "rebuild": TABLES,
            "profiler-inputs": (*ITEMS, *((table, part) for part in splits for table in PROFILE))}[task]


def check_references(reference: tables.Reference, dataset: str, task: str, split: str | None, strict: bool) -> None:
    """InputError unless the reference covers every output of `task` for `dataset` (and, for rebuild, no other
    table)."""
    if task == "reviews":
        reference.derived_entry(f"{dataset}/reviews/{split or 'both'}", strict=strict)
    for rel in tables.rels(dataset, outputs(task, split)):
        reference.entry(rel, strict=strict)
    if task == "rebuild" and reference.of(dataset) != sorted(tables.rels(dataset, TABLES)):
        raise InputError(f"this benchmark revision links other tables of {dataset} than textprefbench "
                         f"{__version__} rebuilds: upgrade the package")


def has_items(out: Path, dataset: str) -> bool:
    """Whether `out` holds the dataset's item_metadata and item_text."""
    return all((Path(out) / rel).is_file() for rel in tables.rels(dataset, ITEMS))


def require_extra() -> None:
    """MissingExtra unless the [link] extra (DuckDB, which reads the pool) is installed."""
    require("duckdb", "link")


def verify(bench: Benchmark, out: Path, dataset: str = "all", *, strict: bool = False, partial: bool = False
           ) -> dict:
    """Check the linked tables of `dataset` (all datasets if "all") under `out` against the reference: rows and
    content digest, with `strict` also size and SHA-256. IntegrityError on the first difference; Incomplete if a
    table is missing, unless `partial` (outputs of `items` or `profiler_inputs`: only the present tables are checked).
    The outputs of `link reviews` present are checked too, by rows and content digest (the reference records no
    SHA-256 for them). Returns {"tables", "rows", "missing"} (missing: the table paths not under `out`, empty unless
    `partial`)."""
    import pyarrow.parquet as pq

    if strict:
        tables.require_strict_environment(bench)
    reference = tables.reference(bench)
    names = reference.dataset_names()
    if dataset != "all" and dataset not in names:
        raise InputError(f"the benchmark links no dataset {dataset!r}: use one of {', '.join(names)} or all")
    marker = Path(out) / tables.LINKED
    if marker.exists():
        tables.open_out(bench, out, reference)  # refuses an output of another benchmark revision
    checked, rows, missing = 0, 0, []
    for name in names if dataset == "all" else [dataset]:
        for rel in reference.of(name):
            path = Path(out) / rel
            if not path.is_file():
                missing.append(rel)
                continue
            tables.check(path, rel, strict=strict, reference=reference)
            checked += 1
            rows += pq.ParquetFile(path).metadata.num_rows
        found = _verify_reviews(out, name, reference, strict)
        checked, rows = checked + len(found), rows + sum(found)
    if not checked:
        raise InputError(f"{out} holds no linked tables of {dataset}: write them with `textprefbench link`")
    if missing and not partial:
        raise Incomplete(f"{out} lacks {len(missing)} of the linked tables of {dataset} (first {missing[0]}): "
                         f"complete it with `textprefbench link rebuild`")
    return {"tables": checked, "rows": rows, "missing": missing}


def _verify_reviews(out: Path, dataset: str, reference: tables.Reference, strict: bool) -> list[int]:
    """The rows of each `link reviews` output of `dataset` under `out`, each checked against its reference (under
    --strict a file without a reference is left out: there is nothing to compare it with)."""
    found = []
    for part in (*datasets.SPLITS, "both"):
        path = Path(out) / tables.REVIEWS.format(dataset=dataset, part=part)
        entry = reference.derived_entry(f"{dataset}/reviews/{part}", strict=strict) if path.is_file() else None
        if entry is None:
            continue
        rows, digest = _reviews_digest(path)
        if rows != entry.get("rows") or digest != entry.get("digest"):
            raise IntegrityError(f"{path} differs from the reference (rows or content digest): delete it and rerun "
                                 "`textprefbench link reviews`")
        found.append(rows)
    return found


def _reviews_digest(path: Path) -> tuple[int, str]:
    """(rows, content digest) of a `link reviews` output; IntegrityError if it cannot be read (e.g. cut short)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        return pq.ParquetFile(path).metadata.num_rows, identity.table_digest(path)
    except (OSError, pa.ArrowException, TypeError) as error:
        raise IntegrityError(f"{path} is not a readable table ({error}): delete it and rerun `textprefbench link "
                             "reviews`") from None


# --- steps -------------------------------------------------------------------------------------------------------


def _start(bench: Benchmark, dataset: str, raw: Path, out: Path, task: str, split: str | None, *,
           strict: bool) -> tables.Reference:
    """Checks before any work: the pinned environment (strict), a reference for every output of `task`
    (`check_references`), the folders."""
    datasets.source_of(dataset)
    if dataset not in bench.datasets:
        raise InputError(f"{bench.root} has no dataset {dataset!r}: use one of {', '.join(bench.datasets)}")
    if strict:
        tables.require_strict_environment(bench)
    reference = tables.reference(bench)
    check_references(reference, dataset, task, split, strict)
    tables.open_out(bench, out, reference, raw=raw)
    global _said_private
    if not _said_private:
        _say(PRIVATE)
        _said_private = True
    return reference


def _items(bench: Benchmark, dataset: str, raw: Path, out: Path, reference: tables.Reference, strict: bool
           ) -> tuple[pa.Table, pa.Table]:
    """Writes item_metadata and item_text; returns (item_metadata, item_source_ids)."""
    _say(f"{dataset}: items and reviews")
    metadata, text, source_ids = item_tables.restore(bench, dataset, raw)
    _save(out, dataset, "item_metadata", "items", metadata, reference, strict)
    _save(out, dataset, "item_text", "items", text, reference, strict)
    return metadata, source_ids


def _profiles(bench: Benchmark, dataset: str, raw: Path, out: Path, reference: tables.Reference, strict: bool,
              metadata: pa.Table, split: str | None) -> dict[str, pa.ChunkedArray]:
    """Writes users, profile_interactions and profiler_inputs; returns split -> the users' source ids (in the full
    benchmark's order)."""
    restored = profiles.restore(bench, dataset, raw, metadata, split)
    for split_name in [split] if split else datasets.SPLITS:
        if ("users", split_name) not in restored:
            raise IntegrityError(f"the linking keys of {dataset} select no profile reviews of {split_name}: download "
                                 "the linking part again")
    for (table, split_name), data in sorted(restored.items()):
        _save(out, dataset, table, split_name, data, reference, strict)
    return {split_name: data.column("user_id") for (table, split_name), data in restored.items() if table == "users"}


def _v2_profiles_and_candidates(bench: Benchmark, dataset: str, out: Path, reference: tables.Reference, strict: bool,
                                split: str, source_ids: pa.ChunkedArray) -> None:
    """The full benchmark's profiles and candidates of a split: the public tables with source user ids (row k is
    the public user `user_order[k]`), candidates sorted by user and item."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    public = pa.array(bench.user_order(dataset, split).tolist(), pa.string())
    source_ids = source_ids.combine_chunks()
    if len(public) != len(source_ids):
        raise IntegrityError(f"{dataset} {split}: {len(source_ids)} linked users for {len(public)} profiles: "
                             "download the linking part again")
    profile_table = pq.read_table(_public(bench, dataset, "profiles", split))
    order = pc.index_in(public, value_set=profile_table.column("user_id").combine_chunks())
    v2 = profile_table.take(order)
    _save(out, dataset, "profiles", split, v2.set_column(v2.schema.get_field_index("user_id"), "user_id", source_ids),
          reference, strict)
    candidates = pq.read_table(_public(bench, dataset, "candidates", split))
    rows = pc.index_in(candidates.column("user_id"), value_set=public)
    if rows.null_count:
        raise IntegrityError(f"candidates of {dataset} ({split}) name users without a profile: download the "
                             "benchmark again")
    candidates = candidates.set_column(candidates.schema.get_field_index("user_id"), "user_id", source_ids.take(rows))
    _save(out, dataset, "candidates", split,
          candidates.sort_by([("user_id", "ascending"), ("item_id", "ascending")]), reference, strict)


def _pool(bench: Benchmark, dataset: str, raw: Path, out: Path, reference: tables.Reference, strict: bool,
          source_ids: pa.Table) -> None:
    """item_source_ids (catalogue and pool-only items), interactions/pool and items with rating_mean."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pool = pools.restore(bench, dataset, raw)
    catalogue = dict(zip(source_ids.column("item_id").to_pylist(), source_ids.column("source_item_id").to_pylist()))
    # Pool-only items get benchmark ids too: the saved permutation applied to the union of source ids, sorted.
    union = sorted(set(catalogue.values()) | set(pc.unique(pool.column("source_item_id")).to_pylist()))
    numbers = np.load(bench.file(keys.key_path(dataset, "item_order.npy")), allow_pickle=False)
    if numbers.ndim != 1 or len(numbers) != len(union):
        raise IntegrityError(f"item_order of {dataset} holds {len(numbers)} items, the upstream catalogue "
                             f"{len(union)}: download the linking part again")
    prefix = datasets.source_of(dataset)[0]
    mapped = [f"{prefix}{int(n):07d}" for n in numbers.tolist()]
    position = {sid: k for k, sid in enumerate(union)}
    if any(mapped[position[sid]] != item for item, sid in catalogue.items()):
        raise IntegrityError(f"item_order of {dataset} does not give the catalogue its public ids: download the "
                             "linking part again")
    mapped_ids, union_ids = pa.array(mapped, pa.string()), pa.array(union, pa.string())
    _save(out, dataset, "item_source_ids", "items",
          pa.table({"item_id": mapped_ids, "source_item_id": union_ids}).sort_by("item_id"), reference, strict)
    pool = pa.table({"user_id": pool.column("user_id"),
                     "item_id": mapped_ids.take(pc.index_in(pool.column("source_item_id"), value_set=union_ids)),
                     "rating": pool.column("rating")}).sort_by([("user_id", "ascending"), ("item_id", "ascending")])
    _save(out, dataset, "interactions", "pool", pool, reference, strict)
    stats = pool.group_by("item_id").aggregate([("rating", "mean"), ("rating", "count")])
    public = pq.read_table(_public(bench, dataset, "items", "items"))
    index = pc.index_in(public.column("item_id"), value_set=stats.column("item_id").combine_chunks())
    counts = pc.fill_null(stats.column("rating_count").take(index), 0).cast(pa.int32())
    if not np.array_equal(counts.to_numpy(), public.column("rating_count").to_numpy()):
        raise IntegrityError(f"the rebuilt pool of {dataset} gives other rating counts than the benchmark: check the "
                             "upstream files with --recheck")
    means = stats.column("rating_mean").take(index).cast(pa.float64())
    _save(out, dataset, "items", "items", public.add_column(1, "rating_mean", means), reference, strict)


def _save(out: Path, dataset: str, table: str, split: str, data: pa.Table, reference: tables.Reference,
          strict: bool) -> None:
    tables.save(out, datasets.table_path(dataset, table, split), data, strict=strict, reference=reference)
    tables.record(out, reference)


def _public(bench: Benchmark, dataset: str, table: str, split: str) -> Path:
    """A public table file of the download, checked against MANIFEST.json."""
    return bench.file(datasets.table_path(dataset, table, split))


def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)

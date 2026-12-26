"""Interactions of the pool users from the upstream files ([link] extra: DuckDB).

`pool.json` lists, per upstream file, its size, its number of records and a zlib-compressed bitmap (`pool-<i>.bin`)
with one bit per record, most significant bit first, marking the pool's records; padding bits are zero.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from textprefbench import datasets
from textprefbench.errors import IntegrityError, require
from textprefbench.link import keys
from textprefbench.link.reviews import ITEM_FIELD
from textprefbench.sources import Sources

if TYPE_CHECKING:
    import numpy as np
    import pyarrow as pa

    from textprefbench.data import Benchmark

BATCH_ROWS = 131_072


def restore(bench: Benchmark, dataset: str, raw: Path) -> pa.Table:
    """user_id (source), source_item_id, rating (float32) of the pool, sorted by user and source item id."""
    import pyarrow as pa

    duckdb = require("duckdb", "link")
    sources = Sources(bench)
    parts, total = _spec(bench, dataset, sources)
    item = ITEM_FIELD[datasets.source_of(dataset)]
    sql = (f"SELECT user_id, {item} AS source_item_id, rating FROM read_json(?, format='newline_delimited', "
           f"compression='uncompressed', columns={{user_id: 'VARCHAR', {item}: 'VARCHAR', rating: 'FLOAT'}})")
    batches = []
    # The mask is applied before sorting; one file at a time and one thread keep record positions independent of
    # scheduling.
    with duckdb.connect(config={"threads": 1, "preserve_insertion_order": True}) as db:
        for name, mask_name, rows, selected in parts:
            path = sources.path(raw, name)
            mask = _mask(bench, dataset, name, mask_name, rows, selected)
            offset = 0
            relation = db.sql(sql, params=[str(path)])
            reader = getattr(relation, "to_arrow_reader", None) or relation.fetch_arrow_reader  # duckdb 2 / 1
            for batch in reader(BATCH_ROWS):
                chosen = mask[offset:offset + batch.num_rows]
                if chosen.any():
                    batches.append(batch.filter(pa.array(chosen)))
                offset += batch.num_rows
            if offset != rows:
                raise IntegrityError(f"{name} has {offset:,} records, the pool key {rows:,}: check it with --recheck")
    schema = pa.schema([("user_id", pa.string()), ("source_item_id", pa.string()), ("rating", pa.float32())])
    table = pa.Table.from_batches([batch.cast(schema) for batch in batches], schema=schema)
    if table.num_rows != total:
        raise IntegrityError(f"the pool of {dataset} has {table.num_rows:,} rows, its key {total:,}: download the "
                             "linking part again")
    return table.sort_by([("user_id", "ascending"), ("source_item_id", "ascending")])


def _spec(bench: Benchmark, dataset: str, sources: Sources) -> tuple[list[tuple[str, str, int, int]], int]:
    """([(file name, bitmap name, records, selected)], pool rows) of pool.json, checked against sources.json."""
    rel = keys.key_path(dataset, "pool.json")
    try:
        spec = json.loads(bench.file(rel).read_text(encoding="utf-8"))
        parts = [(str(p["name"]), str(p["mask"]), int(p["rows"]), int(p["selected"]), p.get("sha256"))
                 for p in spec["files"]]
        total = int(spec["rows"])
    except (KeyError, TypeError, ValueError):
        raise IntegrityError(f"{rel} is not a pool key: download the linking part again") from None
    if spec.get("dataset") != dataset or any(
            Path(mask).name != mask or name not in sources.files or sha256 not in (None, sources.files[name].sha256)
            for name, mask, _, _, sha256 in parts):
        raise IntegrityError(f"{rel} does not match {dataset} and linking/sources.json: download the linking part "
                             "again")
    return [part[:4] for part in parts], total


def _mask(bench: Benchmark, dataset: str, name: str, mask_name: str, rows: int, selected: int) -> np.ndarray:
    """The pool's records of one file, one bool per record."""
    import numpy as np

    packed = zlib.decompress(bench.file(keys.key_path(dataset, mask_name)).read_bytes())
    if len(packed) != (rows + 7) // 8:
        raise IntegrityError(f"the pool bitmap of {name} has the wrong size: download the linking part again")
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).view(np.bool_)
    if mask.sum() != selected or mask[rows:].any():
        raise IntegrityError(f"the pool bitmap of {name} selects the wrong count: download the linking part again")
    return mask

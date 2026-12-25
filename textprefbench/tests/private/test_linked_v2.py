"""Linked reads from the private full rebuild (V2) used as a link output. Counts and booleans only: never print its
text or ids."""
import json

import pytest

from textprefbench import data, datasets
from textprefbench.link.tables import MANIFEST_IN

pytestmark = [pytest.mark.benchmark, pytest.mark.private]


@pytest.mark.parametrize("dataset", ["amazon_digital_music", "goodreads_history_biography"])
def test_linked_tables_map_to_public_users(benchmark_root, v2_root, dataset):
    bench = data.Benchmark(benchmark_root, linked=v2_root)
    rows = {rel: entry["rows"] for rel, entry in
            json.loads((benchmark_root / MANIFEST_IN).read_text())["files"].items() if "rows" in entry}
    text = bench.item_text(dataset)
    assert len(text) == rows[datasets.table_path(dataset, "item_text", "items")]
    assert text.index.isin(bench.items(dataset).item_id).all()
    for split in datasets.SPLITS:
        inputs = bench.profiler_inputs(dataset, split)
        assert list(inputs.index) == list(bench.user_order(dataset, split))
        assert inputs.str.len().gt(0).all()
        interactions = bench.profile_interactions(dataset, split)
        pairs = set(map(tuple, interactions[["user_id", "item_id"]].to_numpy()))
        assert pairs == set(map(tuple, bench.history(dataset, split).to_numpy()))
    assert len(bench.pool(dataset)) == rows[datasets.table_path(dataset, "interactions", "pool")]

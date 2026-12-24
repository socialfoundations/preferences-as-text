"""Every profiler input of the private full rebuild V2 splits into its parts and joins back byte for byte
(`text.fit`), with one entry per profile item. Needs $TEXTPREFBENCH_V2; reports counts only, never text or ids."""
from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from textprefbench.datasets import DATASETS, SPLITS, source_of, table_path
from textprefbench.errors import IntegrityError
from textprefbench.text import fit

pytestmark = pytest.mark.private


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_profiler_input_splits_into_its_parts(dataset: str, v2_root: Path) -> None:
    source = source_of(dataset)
    for split in SPLITS:
        inputs = pq.read_table(v2_root / table_path(dataset, "profiler_inputs", split)).column("profiler_input")
        items = pq.read_table(v2_root / table_path(dataset, "profile_interactions", split),
                              columns=["user_id"]).column("user_id").value_counts()
        n_bad = n_entries = 0
        for text in inputs.to_pylist():
            try:
                n_entries += len(fit.split_input(source, text)[1])
            except IntegrityError:
                n_bad += 1
        assert n_bad == 0, f"{dataset} {split}: {n_bad} of {len(inputs)} profiler inputs do not split"
        assert n_entries == sum(count.as_py() for count in items.field("counts")), f"{dataset} {split}: entries"

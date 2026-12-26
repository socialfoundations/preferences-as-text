"""The synthetic Amazon fixture (tests/data/amazon, scripts/tools/synthesize_amazon_test_data.py) as a dataset
directory of scripts/build_dataset.py."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

DATASET = "amazon_all_beauty"
FIXTURE_DIR = Path(__file__).parent / "data" / "amazon"
SPLIT_ARGS = ["--test-frac", "0.3", "--validation-frac", "0.3", "--n-test-users", "None",
              "--n-validation-users", "None", "--min-profile-reviews", "3", "--min-profile-review-len", "100",
              "--min-eval-nonreview-ratings", "2", "--seed", "123"]


def amazon_dataset(root: Path, *extra: str) -> Path:
    """Ingest the fixture into root/amazon.db and build root/dataset from its copy in root/tmp (--use-tmp-dir),
    with the build_dataset.py flags `extra`; skips without duckdb."""
    pytest.importorskip("duckdb")
    import build_dataset
    from ingest_amazon_data import ingest

    (root / "tmp").mkdir()
    ingest(FIXTURE_DIR, root / "amazon.db")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(root / "tmp"))   # --use-tmp-dir copies the database here
        assert build_dataset.main(["--db-path", str(root / "amazon.db"), "--category", "All Beauty", "--dataset",
                                   DATASET, "--out", str(root / "dataset"), "--use-tmp-dir", *SPLIT_ARGS,
                                   "--log-level", "WARNING", *extra]) == 0
    return root / "dataset"

"""Metrics against the paper's code at the tag paper-reproduction (run in a subprocess): per-user file metrics
(utils/user_wise_metrics.py, `numpy-2.3.5-negated`), the tables' notebook metrics (notebooks/utils/metrics.py,
`numpy-2.3.5`), the pooled eval-stats metrics (metrics.compute_metrics) and argsort_numpy_2_3_5, on 1,000 seeded tied
and untied lists (equivalence_cases.metric_list): bit for bit, through the package and through the paper's wrappers."""
from __future__ import annotations

from pathlib import Path

import equivalence_cases as cases
import pytest

pytestmark = pytest.mark.equivalence


@pytest.fixture(scope="module")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("metrics")


def test_thousand_lists_bit_for_bit(old_code: Path, workdir: Path):
    old = cases.old_metrics(old_code, workdir, cases.LISTS)
    new = cases.new_metrics(cases.LISTS)
    assert cases.compare_metrics(new, old, rel=cases.live_rel()) == []
    two_class = sum(not cases.one_class(labels) for labels, _ in cases.metric_lists(cases.LISTS))
    assert sum(v is not None for v in new["package"]["user_wise"]["auc"]) == two_class


def test_golden_is_the_old_outcome(old_code: Path, workdir: Path):
    """goldens/metrics.json still holds what the old code computes (else: tools/make_equivalence_goldens.py)."""
    old = cases.old_metrics(old_code, workdir, cases.GOLDEN_LISTS)
    assert cases.first_difference(old, cases.read_golden("metrics"), rel=cases.REL) is None

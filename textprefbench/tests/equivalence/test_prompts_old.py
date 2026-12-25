"""The paper's scoring prompts against the tag paper-reproduction (in a subprocess), on the fixture DBs of the paper
tests: every (system, user) message of both splits is equal byte for byte, Amazon item lines included, up to the
whitelist of `cases.compare_prompts` (the empty-reviews line, and the rewrites of `cases.EXPECTED_CHANGES`)."""
from __future__ import annotations

from pathlib import Path

import equivalence_cases as cases
import pytest

pytestmark = [pytest.mark.equivalence, pytest.mark.paper]


@pytest.fixture(scope="module")
def outcomes(old_code: Path, tmp_path_factory) -> tuple[dict, dict]:
    workdir = tmp_path_factory.mktemp("prompts")
    return cases.old_prompts(old_code, workdir), cases.new_prompts(workdir)


def test_prompts_within_the_whitelist(outcomes):
    old, new = outcomes
    assert cases.compare_prompts(new, old) == []


def test_golden_is_the_old_outcome(outcomes):
    """goldens/prompts.json still holds the old outcome (else: tools/make_equivalence_goldens.py)."""
    old, _ = outcomes
    assert cases.summarise_prompts(old) == cases.read_golden("prompts")

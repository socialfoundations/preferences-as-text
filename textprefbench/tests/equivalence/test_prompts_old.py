"""The paper's scoring prompts against the tag paper-reproduction (run in a subprocess): on the fixture DBs of the
paper tests, every (system, user) message that the old `UserItemInteractionEvalPoint.get_prompt` builds for the
candidates of both splits equals the chat of `experiments.run_llm` on the dataset directory of
`protocol.build_dataset`, up to a whitelist: the empty-reviews line is left out, and the messages of
`cases.EXPECTED_CHANGES` differ by their rewrite (a price with one decimal is written with two). Everything else,
Amazon item lines included, is equal byte for byte."""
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


def test_goodreads_messages_equal_up_to_the_empty_reviews_line(outcomes):
    old, new = outcomes
    for which in cases.WHICH.values():
        ours, theirs = new["goodreads"]["splits"][which], old["goodreads"]["splits"][which]
        assert [[u, [[i, y, m] for i, y, m in pairs]] for u, pairs in ours] == [
            [u, [[i, y, m.replace(cases.NO_REVIEWS, "")] for i, y, m in pairs]] for u, pairs in theirs], which


def test_the_empty_reviews_line_occurs(outcomes):
    """The fixture exercises the empty-reviews rule: some old Goodreads messages have the line, no new one."""
    old, new = outcomes
    for source in cases.EMPTY_REVIEWS_SOURCES:
        assert any(cases.NO_REVIEWS in m for rows in old[source]["splits"].values() for _, pairs in rows
                   for _, _, m in pairs), source
    assert not any("no reviews found" in m for found in new.values() for rows in found["splits"].values()
                   for _, pairs in rows for _, _, m in pairs)


def test_messages_differ_only_by_the_expected_changes(outcomes):
    """A message differs (beyond the empty-reviews line) only if it is in EXPECTED_CHANGES, and its rewrite gives
    the new message exactly; every expected change occurs."""
    old, new = outcomes
    differing = set()
    for source in cases.PROMPT_SOURCES:
        for which in cases.WHICH.values():
            for (user, ours), (_, theirs) in zip(new[source]["splits"][which], old[source]["splits"][which]):
                for (item, _, a), (_, _, b) in zip(ours, theirs):
                    b = b.replace(cases.NO_REVIEWS, "")
                    if a != b:
                        differing.add((source, user, item))
                        rule = cases.EXPECTED_CHANGES.get((source, user, item))
                        assert rule and cases.REWRITES[rule][0](b) == a, (source, user, item)
    assert differing == set(cases.EXPECTED_CHANGES)


def test_golden_is_the_old_outcome(outcomes):
    """goldens/prompts.json still holds the old outcome (else: tools/make_equivalence_goldens.py)."""
    old, _ = outcomes
    assert cases.summarise_prompts(old) == cases.read_golden("prompts")

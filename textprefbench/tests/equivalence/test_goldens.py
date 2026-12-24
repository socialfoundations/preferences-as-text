"""The new code against the frozen outcomes of the old code (tests/goldens, written by
tools/make_equivalence_goldens.py): the unit-test half of the equivalence checks, without the old code.

The metrics case needs only the package (the paper's wrappers are checked too when llms_for_md is importable); the
prompts case needs the paper layer and its test fixtures (marker `paper`), so it is skipped in a package-only
install, and fails without them when the equivalence resource is required.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import equivalence_cases as cases
import pytest


@pytest.fixture(scope="module")
def metrics_golden() -> dict:
    return cases.read_golden("metrics")


def test_metrics_equal_the_golden(metrics_golden):
    new = cases.new_metrics(cases.GOLDEN_LISTS)
    assert metrics_golden["lists"] == cases.GOLDEN_LISTS
    assert cases.compare_metrics(new, metrics_golden, rel=cases.REL) == []


def test_metrics_golden_covers_the_cases(metrics_golden):
    """The frozen lists hold tied 50-item lists, one-class lists, other sizes and an infinity."""
    lists = cases.metric_lists(cases.GOLDEN_LISTS)
    assert sum(cases.one_class(labels) for labels, _ in lists) >= 10
    assert {len(scores) for _, scores in lists} > {50}
    assert any(len(set(scores)) < len(scores) for _, scores in lists if len(scores) == 50)
    assert any(float("inf") in scores for _, scores in lists)
    assert all(len(values) == cases.GOLDEN_LISTS for values in metrics_golden["user_wise"].values())


def test_comparison_names_a_changed_value(metrics_golden):
    """A last-digit change of one tied list's value is found, as is a changed tie order."""
    new = cases.new_metrics(cases.GOLDEN_LISTS, paper=False)
    changed = copy.deepcopy(metrics_golden)
    changed["user_wise"]["ndcg@10"][0] *= 1 + 1e-9
    found = cases.compare_metrics(new, changed, rel=cases.REL)
    assert len(found) == 1 and found[0].startswith("package.user_wise.ndcg@10[0]: "), found
    changed = {**metrics_golden, "argsort": "0" * 16}
    assert cases.compare_metrics(new, changed) == ["paper_argsort orders differ"]
    assert "inputs differ" in cases.compare_metrics(new, {**metrics_golden, "inputs": "x"})[0]


@pytest.mark.paper
def test_prompts_equal_the_golden(tmp_path: Path):
    golden = cases.read_golden("prompts")
    assert cases.compare_prompts(cases.new_prompts(tmp_path), golden) == []
    assert all(golden[source]["splits"][which] for source in cases.PROMPT_SOURCES for which in cases.WHICH.values())


def _as_new(golden: dict) -> dict:
    """A golden summary as the new code's would be: no rewritten message, no empty-reviews line."""
    found = copy.deepcopy(golden)
    for source in found.values():
        source["empty_reviews"] = 0
        for users in source["splits"].values():
            for user in users:
                user["rewritten"] = []
    return found


@pytest.mark.paper
def test_prompt_comparison_keeps_the_whitelist():
    """No part of a message may differ, Amazon item lines included; the whitelist entries must be used."""
    golden = cases.read_golden("prompts")
    new = _as_new(golden)
    assert cases.compare_prompts(new, golden) == []
    for source in cases.PROMPT_SOURCES:
        for part in cases.PARTS:
            changed = copy.deepcopy(golden)
            changed[source]["splits"]["test"][0][part] = "0" * 16
            assert cases.compare_prompts(new, changed) == [
                f"{source} test user {golden[source]['splits']['test'][0]['user']}: {part} differ"], (source, part)
    changed = copy.deepcopy(golden)
    changed["goodreads"]["system"] = "0" * 16
    assert cases.compare_prompts(new, changed) == ["goodreads: the system prompt differs"]


@pytest.mark.paper
def test_prompt_comparison_needs_the_whitelist_used():
    """The golden exercises the empty-reviews rule and every expected change; a stale entry, an unexercised rule, a new
    message with the empty-reviews line or one that a rewrite still changes is a problem."""
    golden = cases.read_golden("prompts")
    new = _as_new(golden)
    for source in cases.EMPTY_REVIEWS_SOURCES:
        assert golden[source]["empty_reviews"] > 0
    rewritten = {(source, user["user"], item) for source, found in golden.items()
                 for users in found["splits"].values() for user in users for item in user["rewritten"]}
    assert rewritten == set(cases.EXPECTED_CHANGES)
    unused = copy.deepcopy(golden)
    for users in unused["amazon"]["splits"].values():
        for user in users:
            user["rewritten"] = []
    assert [p for p in cases.compare_prompts(new, unused) if "does not occur" in p] != []
    unused["goodreads"]["empty_reviews"] = 0
    assert any("the rule is not exercised" in p for p in cases.compare_prompts(new, unused))
    assert any("new messages have the empty-reviews line" in p for p in cases.compare_prompts(golden, golden))
    assert any("a rewrite changes the new message" in p for p in cases.compare_prompts(golden, golden))


def test_price_rewrite():
    rewrite, _ = cases.REWRITES["price"]
    assert rewrite("- Title: A;\n- Price: $26.5;\n- Category: B;") == "- Title: A;\n- Price: $26.50;\n- Category: B;"
    for same in ("- Title: A;\n- Price: $26.50;", "- Title: A;\n- Price: $26;", "- Title: Price: $2.5;"):
        assert rewrite(same) == same


def test_prompt_view_drops_only_the_empty_reviews_line():
    from textprefbench.text import prompts

    message = prompts.user_message("goodreads", "Likes maps.", "- Title: A;\n- Author: B;")
    assert cases.prompt_view("goodreads", message.replace("B;", "B;" + cases.NO_REVIEWS)) == cases.prompt_view(
        "goodreads", message)
    assert cases.prompt_view("goodreads", message.replace("maps", "hats")) != cases.prompt_view("goodreads", message)
    reviewed = prompts.user_message("goodreads", "Likes maps.", "- Title: A;\nCommunity User Reviews:\n\t1. Good.")
    view, other = (cases.prompt_view("goodreads", m) for m in (reviewed, reviewed.replace("Good", "Bad")))
    assert view["reviews"] != other["reviews"] and view["item"] == other["item"] and view["frame"] == other["frame"]


@pytest.mark.parametrize("require, required", [("", False), ("benchmark", False), ("equivalence", True),
                                               ("benchmark, equivalence", True), ("1", True), ("0", False)])
def test_paper_required_with_the_equivalence_resource(require, required):
    assert cases.paper_required({"TEXTPREFBENCH_REQUIRE": require}) is required


def test_missing_paper_layer_skips_or_fails(monkeypatch):
    """Without the paper layer a `paper` test is skipped, and fails when the equivalence resource is required."""
    monkeypatch.setattr(cases, "paper_layer_missing", lambda: "needs the paper layer: test")
    with pytest.raises(pytest.skip.Exception, match="needs the paper layer: test"):
        cases.check_paper_layer({})
    with pytest.raises(pytest.fail.Exception, match="TEXTPREFBENCH_REQUIRE requires it"):
        cases.check_paper_layer({"TEXTPREFBENCH_REQUIRE": "equivalence"})
    monkeypatch.setattr(cases, "paper_layer_missing", lambda: None)
    cases.check_paper_layer({"TEXTPREFBENCH_REQUIRE": "equivalence"})


@pytest.mark.parametrize("names, found", [("PAPER_MODULES", "llms_for_md_no_such_module does not import"),
                                          ("PAPER_NEEDS", "(missing: llms_for_md_no_such_module)")])
def test_paper_layer_check_names_the_module(monkeypatch, names, found):
    """A paper module that does not import is named, not skipped silently as a missing package. A package the
    paper layer imports only when called is checked too, so that its tests skip rather than fail without it."""
    monkeypatch.setattr(cases, names, ("llms_for_md_no_such_module",))
    cases.paper_layer_missing.cache_clear()
    try:
        reason = cases.paper_layer_missing()
    finally:
        cases.paper_layer_missing.cache_clear()
    if not (cases.REPO_ROOT / "tests" / "_goodreads_fixtures.py").is_file():
        pytest.skip("no paper repository around the package")
    if names == "PAPER_NEEDS" and reason and "does not import" in reason:
        pytest.skip("the paper layer does not import here")
    assert reason and found in reason and reason.endswith(cases.INSTALL_PAPER)


def test_old_python(tmp_path):
    """The old code runs with TEXTPREFBENCH_OLD_PYTHON when set; a path that is not an executable is refused."""
    assert cases.old_python({}) == sys.executable
    assert cases.old_python({"TEXTPREFBENCH_OLD_PYTHON": ""}) == sys.executable
    assert cases.old_python({"TEXTPREFBENCH_OLD_PYTHON": sys.executable}) == sys.executable
    for bad in (tmp_path, tmp_path / "missing"):
        with pytest.raises(RuntimeError, match="is not an executable file"):
            cases.old_python({"TEXTPREFBENCH_OLD_PYTHON": str(bad)})


def test_fixture_db_storage_version_is_the_older_duckdb():
    """The Amazon fixture DB is written in the storage version of the older of the two DuckDBs (this one, or the old
    code's), which both read: duckdb 1.1 knows no v1.4.0."""
    assert cases._minor_version("1.4.2") == (1, 4) and cases._minor_version("1.5.0.dev12") == (1, 5)
    assert cases._minor_version("0.10.3") == (0, 10)
    assert min(cases._minor_version("1.1.0"), cases._minor_version("1.4.2")) == (1, 1)

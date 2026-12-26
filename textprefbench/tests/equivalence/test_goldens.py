"""The new code against the frozen old outcomes (tests/goldens, from tools/make_equivalence_goldens.py), without
the old code. The prompts case needs the paper layer (marker `paper`): skipped in a package-only install, failed
without it when the equivalence resource is required."""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import _hf_baselines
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
    assert cases.compare_metrics(new, changed) == ["argsort_numpy_2_3_5 orders differ"]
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
    """No message may differ, Amazon item lines included; the whitelist entries must be used."""
    golden = cases.read_golden("prompts")
    new = _as_new(golden)
    assert cases.compare_prompts(new, golden) == []
    for source in cases.PROMPT_SOURCES:
        changed = copy.deepcopy(golden)
        changed[source]["splits"]["test"][0]["messages"] = "0" * 16
        assert cases.compare_prompts(new, changed) == [
            f"{source} test user {golden[source]['splits']['test'][0]['user']}: messages differ"], source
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


def _paper_layer(names):
    """check_paper_layer with a module of `names` (PAPER_MODULES or PAPER_NEEDS) that does not exist."""
    def setup(monkeypatch, tmp_path):
        if not (cases.REPO_ROOT / "tests" / "_goodreads_fixtures.py").is_file():
            pytest.skip("no paper repository around the package")
        if names == "PAPER_NEEDS" and cases.paper_layer_missing():
            pytest.skip("the paper layer does not import here")
        monkeypatch.setattr(cases, names, ("llms_for_md_no_such_module",))
        cases.paper_layer_missing.cache_clear()
        found = {"PAPER_MODULES": "llms_for_md_no_such_module does not import",
                 "PAPER_NEEDS": "(missing: llms_for_md_no_such_module)"}[names]
        return cases.check_paper_layer, re.escape(found) + ".*" + re.escape(cases.INSTALL_PAPER)
    return setup


def _benchmark_scripts(monkeypatch, tmp_path):
    return lambda: _hf_baselines.hf_code(tmp_path), "baselines/common.py"


@pytest.mark.parametrize("setup, require, outcome", [
    *[(_paper_layer("PAPER_MODULES"), require, outcome) for require, outcome in (
        ("", "skip"), ("benchmark", "skip"), ("equivalence", "fail"), ("benchmark, equivalence", "fail"),
        ("1", "fail"), ("0", "skip"))],
    (_paper_layer("PAPER_NEEDS"), "equivalence", "fail"),
    *[(_benchmark_scripts, require, outcome) for require, outcome in (
        ("", "skip"), ("benchmark", "fail"), ("1", "fail"), ("equivalence, benchmark", "fail"),
        ("equivalence", "skip"))]])
def test_a_missing_resource_skips_or_fails_when_required(monkeypatch, tmp_path, setup, require, outcome):
    """A missing resource skips its tests, and fails them when TEXTPREFBENCH_REQUIRE names it, so that CI never skips
    a required check silently; the message names what is missing (a module that does not import is no package)."""
    monkeypatch.setenv("TEXTPREFBENCH_REQUIRE", require)
    try:
        call, message = setup(monkeypatch, tmp_path)
        with pytest.raises({"skip": pytest.skip.Exception, "fail": pytest.fail.Exception}[outcome], match=message):
            call()
    finally:
        cases.paper_layer_missing.cache_clear()


def test_old_python(tmp_path):
    """The old code runs with TEXTPREFBENCH_OLD_PYTHON when set; a path that is not an executable is refused."""
    for value in (None, "", sys.executable):
        assert cases.old_python({} if value is None else {"TEXTPREFBENCH_OLD_PYTHON": value}) == sys.executable
    for bad in (tmp_path, tmp_path / "missing"):
        with pytest.raises(RuntimeError, match="is not an executable file"):
            cases.old_python({"TEXTPREFBENCH_OLD_PYTHON": str(bad)})


@pytest.mark.parametrize("version, minor", [("1.4.2", (1, 4)), ("1.5.0.dev12", (1, 5)), ("0.10.3", (0, 10))])
def test_fixture_db_storage_version_is_the_older_duckdb(version, minor):
    """The Amazon fixture DB is written in the storage version of the older of the two DuckDBs (this one, or the old
    code's), which both read: duckdb 1.1 knows no v1.4.0. Versions compare as numbers: 0.10 is newer than 0.9."""
    assert cases._minor_version(version) == minor

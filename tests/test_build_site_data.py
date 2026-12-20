"""Tests for the leaderboard data of the website (scripts/tools/build_site_data.py)."""

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("build_site_data", ROOT / "scripts" / "tools" / "build_site_data.py")
site = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(site)

DATASETS = [
    {"key": "a", "label": "A", "source": "Amazon", "test_pairs": 600},
    {"key": "b", "label": "B", "source": "Goodreads", "test_pairs": 400},
]


def entry(**settings) -> dict:
    score = {"mean": 0.5, "ci95": [0.4, 0.6]}
    test = {"n_users": 10, "ndcg@10": score, "auc": score, "mrr": score}
    return {"results": {d["key"]: {"test": test} for d in DATASETS}, "settings": settings}


def row(settings: dict, **method) -> dict:
    return site.summarise({"key": "m", "name": "M", "kind": "llm", **method}, entry(**settings), DATASETS)


def test_full_run_has_peak_and_off_peak_cost():
    out = row({"n_pairs": {"a": 600, "b": 400}}, cost_usd=2.0, cost_off_peak_usd=1.0, cost_note="Peak price.")
    assert "subsample" not in out
    assert out["cost_note"] == "Peak price."
    assert out["cost"] == {
        "run_usd": 2.0, "n_scored": 1000, "per_thousand_usd": 2, "benchmark_usd": 2, "off_peak_per_thousand_usd": 1,
    }


def test_costs_are_rounded_only_at_the_end():
    cost = row({"n_pairs": {"a": 600, "b": 400}}, cost_usd=1.23456789, cost_off_peak_usd=0.61728394)["cost"]
    assert (cost["run_usd"], cost["per_thousand_usd"], cost["off_peak_per_thousand_usd"]) == (1.23, 1.2345679, 0.6172839)


def test_subsample_is_marked_and_priced_per_scored_pair():
    out = row({"n_pairs": {"a": 60, "b": 40}}, cost_usd=2.0)
    assert out["subsample"] == 0.1
    assert out["cost"]["per_thousand_usd"] == 20
    assert "off_peak_per_thousand_usd" not in out["cost"]


def test_missing_price_keeps_its_note():
    out = row({}, cost_usd=None, cost_note="No list price.")
    assert out["cost"] is None and out["cost_note"] == "No list price." and "subsample" not in out


def test_model_details_are_copied_and_missing_ones_left_out():
    facts = {"params_b": 125, "active_b": 6, "released": "2026-08-27", "precision": "NVFP4",
             "reasoning": "High (default)"}
    assert facts.items() <= row({}, **facts).items()
    assert not facts.keys() & row({}).keys()


def test_model_details_on_the_page():
    models = [m for m in json.loads((site.SITE_DATA / "leaderboard.json").read_text())["methods"] if m["kind"] == "llm"]
    for model in models:
        wanted = {"released", "reasoning", "cost_note"} | ({"params_b", "precision"} if "hf_id" in model else set())
        assert wanted <= model.keys(), model["name"]
        date.fromisoformat(model["released"])


def test_agreement_is_also_given_for_the_language_models_alone():
    data = json.loads((site.SITE_DATA / "leaderboard.json").read_text())
    models = [m for m in data["methods"] if m["kind"] == "llm"]
    assert data["agreement"] == site.rank_agreement(data["methods"], data["datasets"])
    assert data["agreement_llms"] == site.rank_agreement(models, data["datasets"])


@pytest.mark.parametrize("name", ["leaderboard.json", "paperfigs-data.js"])
def test_published_data_lists_every_method(name):
    methods = json.loads(site.METHODS.read_text())["methods"]
    text = (site.SITE_DATA / name).read_text()
    data = json.loads(text) if name.endswith(".json") else json.loads(text.split(" = ", 1)[1][:-2])["leaderboard"]
    assert [m["key"] for m in data["methods"]] == [m["key"] for m in methods]


def test_every_model_has_a_logo_with_a_source():
    logos, sources = ((ROOT / "site" / "js" / name).read_text() for name in ("logos.js", "logos.md"))
    makers = {m["maker"] for m in json.loads(site.METHODS.read_text())["methods"] if m["kind"] == "llm"}
    for maker in makers:
        line = next((line for line in logos.splitlines() if line.startswith(f"    {maker}: {{")), None)
        assert line, f"no logo for {maker}"
        assert "<script" not in line and "href" not in line
        assert line.split("name: '")[1].split("'")[0] in sources

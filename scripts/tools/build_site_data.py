#!/usr/bin/env python3
"""Build the website's data: the TextPrefBench leaderboard and the packed figure data.

Writes ``site/data/leaderboard.json`` from benchmark results and ``textprefbench_methods.json`` (names, makers,
descriptions, costs), then packs every ``site/data/*.json`` into ``site/data/paperfigs-data.js``.

Extra example users for the landing page go in ``site/data/example-users.json`` (optional, checked by
``check_users``). To add a model, append an entry to ``textprefbench_methods.json`` and pass its results in the schema of the
benchmark's ``reference_results.json``. ``--results`` can be repeated; each takes a path or a URL::

    python scripts/tools/build_site_data.py --results reference_results.json --results new_model.json

Set ``cost_usd`` to the cost of the run, as scored and not rounded. The page shows the price per 1,000 recommendations, so runs
on a subsample compare directly with full runs. Their scores do not: the page marks these rows and gives them no rank.
Without ``--results`` the script uses the public reference results. ``--pack-only`` only repacks the figure data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import urllib.request
from pathlib import Path

REFERENCE_RESULTS = "https://huggingface.co/datasets/acruz/TextPrefBench/resolve/main/reference_results.json"
METHODS = Path(__file__).with_name("textprefbench_methods.json")
EXAMPLE_DATASETS = ("MOV", "MUS", "TOY", "MYS", "FAN", "HIS")
SITE_DATA = Path(__file__).resolve().parents[2] / "site" / "data"
METRICS = {"ndcg@10": ("ndcg10", "NDCG@10"), "auc": ("auc", "AUC"), "mrr": ("mrr", "MRR")}


def load_results(source: str) -> dict:
    """Read one results file from a path or a URL."""
    if source.startswith("https://"):
        with urllib.request.urlopen(source) as response:
            return json.load(response)
    return json.loads(Path(source).read_text())


def listed_scores(method: dict, datasets: list[dict]) -> dict:
    """Convert scores written in the methods file to the schema of ``reference_results.json``."""
    results: dict = {}
    for i, dataset in enumerate(datasets):
        test: dict = {"n_users": method["n_users"][i]}
        for metric, values in method["scores"].items():
            mean, half = values["mean"][i], values["half_width"][i]
            test[metric] = {"mean": mean, "ci95": [mean - half, mean + half]}
        results[dataset["key"]] = {"test": test}
    return {"results": results}


def summarise(method: dict, entry: dict, datasets: list[dict]) -> dict:
    """Per-dataset scores, their mean over datasets and the run's cost for one method."""
    tests = {d["key"]: entry["results"][d["key"]]["test"] for d in datasets}
    scores: dict = {}
    for metric, (key, _) in METRICS.items():
        cells, half_widths = [], []
        for d in datasets:
            value = tests[d["key"]][metric]
            cell = {"mean": round(value["mean"], 6)}
            if "ci95" in value:
                low, high = value["ci95"]
                cell["ci95"] = [round(low, 6), round(high, 6)]
                half_widths.append((high - low) / 2)
            cells.append(cell)
        overall = {"mean": round(sum(tests[d["key"]][metric]["mean"] for d in datasets) / len(datasets), 6)}
        if len(half_widths) == len(datasets):  # the six means are independent estimates
            half = math.sqrt(sum(h * h for h in half_widths)) / len(datasets)
            overall["ci95"] = [round(overall["mean"] - half, 6), round(overall["mean"] + half, 6)]
        scores[key] = {"overall": overall, "datasets": {d["key"]: c for d, c in zip(datasets, cells)}}

    kept = ("key", "name", "hf_id", "subtitle", "kind", "maker", "glyph", "description", "details", "footnote",
            "cost_note")
    out = {k: method[k] for k in kept if method.get(k) is not None}
    out["n_users"] = [tests[d["key"]]["n_users"] for d in datasets]
    out["scores"] = scores
    if method["kind"] == "llm":
        out["cost"] = cost(method, entry, datasets)
    if pairs_scored(entry, datasets) < sum(d["test_pairs"] for d in datasets):
        out["subsample"] = True
    return out


def pairs_scored(entry: dict, datasets: list[dict]) -> int:
    """Number of scored pairs; without ``settings.n_pairs`` the run covers the full test set."""
    pairs = entry.get("settings", {}).get("n_pairs")
    return sum(pairs[d["key"]] if pairs else d["test_pairs"] for d in datasets)


def cost(method: dict, entry: dict, datasets: list[dict]) -> dict | None:
    """Price per 1,000 recommendations (scored pairs), and of scoring every test pair at that price."""
    if method.get("cost_usd") is None:
        return None
    full = sum(d["test_pairs"] for d in datasets)
    scored = pairs_scored(entry, datasets)
    per_pair = method["cost_usd"] / scored
    out = {
        "run_usd": round(method["cost_usd"], 2),
        "n_scored": scored,
        "per_thousand_usd": round(per_pair * 1000, 7),
        "benchmark_usd": round(per_pair * full, 4),
    }
    if method.get("cost_off_peak_usd") is not None:
        out["off_peak_per_thousand_usd"] = round(method["cost_off_peak_usd"] / scored * 1000, 7)
    return out


def rank_agreement(rows: list[dict], datasets: list[dict]) -> dict:
    """Range of Spearman correlations between datasets in how they order the methods, by NDCG@10."""

    def ranks(dataset: str) -> list[int]:
        scores = [row["scores"]["ndcg10"]["datasets"][dataset]["mean"] for row in rows]
        return [sorted(scores).index(score) for score in scores]

    found: dict = {"within": [], "across": []}
    for a, b in itertools.combinations(datasets, 2):
        gaps = sum((x - y) ** 2 for x, y in zip(ranks(a["key"]), ranks(b["key"])))
        found["within" if a["source"] == b["source"] else "across"].append(1 - 6 * gaps / (len(rows) ** 3 - len(rows)))
    return {pairs: [round(min(values), 3), round(max(values), 3)] for pairs, values in found.items()}


def check_users(path: Path) -> None:
    """Check the extra example users: ``{"MOV": [user, ...], "MUS": ..., "TOY", "MYS", "FAN", "HIS"}``.

    A user has ``history`` (``id``, ``title``, ``tip`` and, for music, ``artist``), ``tags``, ``profile`` (a list of
    paragraphs), ``dislikes`` (tags or exact passages of the profile) and 20 ``candidates``. A candidate has
    ``title``, ``tip``, ``artist`` for music, ``picked`` (true for the 10 real picks) and ``ranks``: its rank by
    Text, Tags and Interactions, each from 1 to 20. The users already on the page stay first.
    """
    for dataset, users in json.loads(path.read_text()).items():
        for i, user in enumerate(users):
            name, candidates = f"{path.name}: {dataset} user {i + 1}", user["candidates"]
            if dataset not in EXAMPLE_DATASETS:
                raise SystemExit(f"{name}: unknown dataset")
            if len(candidates) != 20 or sum(c.get("picked", False) for c in candidates) != 10:
                raise SystemExit(f"{name}: needs 20 candidates, 10 of them picked")
            if any(sorted(ranks) != list(range(1, 21)) for ranks in zip(*(c["ranks"] for c in candidates))):
                raise SystemExit(f"{name}: each model must rank the candidates from 1 to 20")
            for dislike in user.get("dislikes", []):
                if dislike not in user["tags"] and not any(dislike in text for text in user["profile"]):
                    raise SystemExit(f"{name}: dislike not found in the tags or profile: {dislike!r}")


def build_leaderboard(methods: dict, results: dict) -> dict:
    """Combine the methods file with the results; every listed method must have scores."""
    datasets = methods["datasets"]
    rows = []
    for method in methods["methods"]:
        entry = listed_scores(method, datasets) if "scores" in method else results.get(method["key"])
        if entry is None:
            raise SystemExit(f"No results for {method['key']!r}. Pass its file with --results.")
        rows.append(summarise(method, entry, datasets))
    unlisted = sorted(set(results) - {m["key"] for m in methods["methods"]})
    if unlisted:
        print("Not on the leaderboard (add them to the methods file):", ", ".join(unlisted))
    return {
        "id": "leaderboard",
        "title": "TextPrefBench leaderboard, mean score over six datasets",
        "default_metric": "ndcg10",
        "metrics": [{"key": key, "label": label} for key, label in METRICS.values()],
        "datasets": datasets,
        "n_pairs": sum(d["test_pairs"] for d in datasets),
        "agreement": rank_agreement(rows, datasets),
        "agreement_ranked": rank_agreement([r for r in rows if r["kind"] == "llm" and not r.get("subsample")], datasets),
        "methods": rows,
    }


def pack(site_data: Path) -> None:
    """Pack the JSON files into one script, so that the pages also work from a local file."""
    data = {path.stem: json.loads(path.read_text()) for path in sorted(site_data.glob("*.json"))}
    (site_data / "paperfigs-data.js").write_text(
        "/* generated by scripts/tools/build_site_data.py from data/*.json; do not edit */\nwindow.PAPERFIGS_DATA = "
        + json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        + ";\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", action="append", help="results file: a path or an https URL (repeatable)")
    parser.add_argument("--methods", type=Path, default=METHODS, help="names, makers, descriptions and costs")
    parser.add_argument("--site-data", type=Path, default=SITE_DATA, help="folder with the website's JSON files")
    parser.add_argument("--pack-only", action="store_true", help="only repack the figure data")
    args = parser.parse_args()

    if not args.pack_only:
        results: dict = {}
        for source in args.results or [REFERENCE_RESULTS]:
            results.update(load_results(source))
        leaderboard = build_leaderboard(json.loads(args.methods.read_text()), results)
        text = json.dumps(leaderboard, indent=1, ensure_ascii=False)
        (args.site_data / "leaderboard.json").write_text(text + "\n")
    users = args.site_data / "example-users.json"
    if users.exists():
        check_users(users)
    pack(args.site_data)


if __name__ == "__main__":
    main()

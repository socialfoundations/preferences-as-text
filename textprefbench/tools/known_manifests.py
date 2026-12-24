"""Rebuild src/textprefbench/resources/known_manifests.json from the commits of the benchmark on the Hugging Face Hub.

A run made by prefs-bench 0.1-0.3 records only the SHA-256 of the MANIFEST.json it ran with. This file maps each
MANIFEST.json the Hub ever served to the commit that introduced it (`revision`, `date`), every commit that holds it
(`revisions`, oldest first: a commit may leave MANIFEST.json unchanged) and the SHA-256 of the files that fix a
run's inputs (candidates, profiles, item descriptions and user orders), so such runs keep evaluating after the Hub
moves on. Copies that were never a Hub commit (such as a pre-release copy) are added once with `--add-local` and
kept on every rebuild, with revision and date null and no revisions.
Refresh the file at each release, together with hub.TESTED_REVISION:

    python textprefbench/tools/known_manifests.py                          # writes the package resource
    python textprefbench/tools/known_manifests.py --add-local COPY/MANIFEST.json
    python textprefbench/tools/known_manifests.py --check                  # exit 1 if the resource is out of date

Downloads one MANIFEST.json per commit (about 50 KB each) into the Hugging Face cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from textprefbench import datasets, hub

RESOURCE = Path(__file__).resolve().parents[1] / "src/textprefbench/resources/known_manifests.json"
RUN_TABLES = (("candidates", "test"), ("candidates", "train"), ("profiles", "test"), ("profiles", "train"),
              ("item_descriptions", "items"))


def run_files(files: dict) -> dict[str, str]:
    """SHA-256 of the run-relevant files a MANIFEST.json lists, by path, sorted."""
    paths = []
    for dataset in sorted({rel.split("/")[2] for rel in files if rel.startswith("data/core/")}):
        paths += [datasets.table_path(dataset, table, split) for table, split in RUN_TABLES]
        paths += [datasets.user_order_path(dataset, split) for split in datasets.SPLITS]
    return {rel: files[rel]["sha256"] for rel in sorted(paths) if rel in files}


def hub_commits() -> list[tuple[str, str, bytes | None]]:
    """(commit, ISO date, MANIFEST.json bytes or None if it has none) of every Hub commit, oldest first."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    commits = []
    for commit in reversed(HfApi().list_repo_commits(hub.REPO_ID, repo_type="dataset")):  # oldest first
        try:
            data = Path(hf_hub_download(hub.REPO_ID, "MANIFEST.json", repo_type="dataset",
                                        revision=commit.commit_id)).read_bytes()
        except EntryNotFoundError:
            data = None
        commits.append((commit.commit_id, commit.created_at.isoformat(), data))
    return commits


def build(commits: list[tuple[str, str, bytes | None]], local: dict[str, dict]) -> dict:
    """The resource from `commits` (oldest first, as `hub_commits`): one entry per distinct MANIFEST.json, keyed by
    its SHA-256, with the oldest commit holding it and all of them, plus the `local` entries that no commit holds."""
    manifests: dict[str, dict] = {}
    for commit, date, data in commits:
        if data is None:
            continue
        sha256 = hashlib.sha256(data).hexdigest()
        if sha256 not in manifests:
            manifests[sha256] = {"revision": commit, "date": date, "revisions": [],
                                 "files": run_files(json.loads(data)["files"])}
        manifests[sha256]["revisions"].append(commit)
    if not any(hub.TESTED_REVISION in entry["revisions"] for entry in manifests.values()):
        raise SystemExit(f"hub.TESTED_REVISION {hub.TESTED_REVISION} is not a commit of {hub.REPO_ID} with a "
                         "MANIFEST.json")
    manifests = {sha256: entry for sha256, entry in local.items() if sha256 not in manifests} | manifests
    return {"format": 1, "repo": hub.REPO_ID, "manifests": dict(sorted(manifests.items()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=RESOURCE, help="file to write (default: the package resource)")
    parser.add_argument("--add-local", type=Path, action="append", default=[], metavar="MANIFEST",
                        help="MANIFEST.json of a copy that was never a Hub commit (repeat)")
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = parser.parse_args(argv)
    saved = json.loads(args.out.read_text(encoding="utf-8"))["manifests"] if args.out.is_file() else {}
    files = {sha256: entry["files"] for sha256, entry in saved.items() if entry["revision"] is None}
    for path in args.add_local:
        data = path.read_bytes()
        files[hashlib.sha256(data).hexdigest()] = run_files(json.loads(data)["files"])
    local = {sha256: {"revision": None, "date": None, "revisions": [], "files": found}
             for sha256, found in files.items()}
    resource = build(hub_commits(), local)
    text = json.dumps(resource, indent=1) + "\n"
    if args.check:
        same = args.out.is_file() and args.out.read_text(encoding="utf-8") == text
        print(f"{args.out}: {'up to date' if same else 'out of date: rerun without --check'}")
        return 0 if same else 1
    args.out.write_text(text, encoding="utf-8")
    print(f"{args.out}: {len(resource['manifests'])} manifests")
    return 0


if __name__ == "__main__":
    sys.exit(main())

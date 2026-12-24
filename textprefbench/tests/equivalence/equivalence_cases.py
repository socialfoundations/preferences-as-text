"""Equivalence cases: the code of the tag paper-reproduction and the new code on the same inputs.

The old code runs in a subprocess with `PYTHONPATH=$TEXTPREFBENCH_OLD_CODE` (old and new `llms_for_md` share a name)
and prints its outcome as one JSON line. The subprocess's Python is $TEXTPREFBENCH_OLD_PYTHON, else the one running
the tests: CI points it to a venv of the tag's requirements/paper.txt (the paper's pinned numpy, pandas, scikit-learn
and implicit, plus pyarrow for the runner), so that the old outcome does not move with new library releases.

Each case has an `old_*` function (the old outcome) and a `new_*` function (the same shape from the new code), and a
`compare_*` function that names the first difference. The cases frozen in
tests/goldens (`GOLDEN_CASES`) keep the comparison in the unit tests, where no old code is at hand;
tools/make_equivalence_goldens.py writes them, and the equivalence tests check that they are still the old outcome.

Not frozen: collaborative filtering (its float32 factors depend on the OpenBLAS kernels: the paper's golden test,
tests/test_goodreads_eval_golden.py, keeps one golden per kernel) and the runner (it needs the benchmark download).
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

GOLDENS = Path(__file__).resolve().parents[1] / "goldens"
REPO_ROOT = Path(__file__).resolve().parents[3]  # the paper repository (holds llms_for_md, scripts, tests)
GOLDEN_FORMAT = 1
REL = 1e-12  # golden floats were computed on another machine: last-bit differences of libm and SIMD are allowed

# ---------------------------------------------------------------------------------------------------------------
# Running the old code
# ---------------------------------------------------------------------------------------------------------------


def old_env(old_code: Path, *paths: Path) -> dict[str, str]:
    """The environment of an old-code subprocess: only `old_code` and `paths` on the path, no bytecode written."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(PYTHONPATH=os.pathsep.join(map(str, (old_code, *paths))), PYTHONHASHSEED="0",
               PYTHONDONTWRITEBYTECODE="1")
    return env


def old_python(environ: Mapping[str, str] = os.environ) -> str:
    """The Python of the old-code subprocesses: $TEXTPREFBENCH_OLD_PYTHON, else the one running the tests."""
    value = environ.get("TEXTPREFBENCH_OLD_PYTHON")
    if not value:
        return sys.executable
    if not (Path(value).is_file() and os.access(value, os.X_OK)):
        raise RuntimeError(f"TEXTPREFBENCH_OLD_PYTHON={value} is not an executable file: point it to the python of "
                           "a venv with the tag's requirements/paper.txt, or unset it")
    return value


def run_old(old_code: Path, script: str, *args: str, cwd: Path, paths: tuple[str, ...] = (),
            timeout: int = 900) -> Any:
    """Run `script` (python -c, with `old_python()`) with the old code; the JSON of its last output line. `paths`:
    folders of the old checkout to add to the path (e.g. "scripts")."""
    env = old_env(Path(old_code), *(Path(old_code) / p for p in paths))
    done = subprocess.run([old_python(), "-c", script, *args], cwd=cwd, env=env, capture_output=True, text=True,
                          timeout=timeout)
    if done.returncode != 0:
        raise AssertionError(f"the old code failed:\n{done.stderr[-4000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


# The modules of the new paper layer that the tests of this folder (test_protocol.py included) import.
PAPER_MODULES = ("llms_for_md.experiments", "llms_for_md.pipeline.eval_artifacts", "llms_for_md.protocol",
                 "llms_for_md.sources.amazon", "llms_for_md.sources.goodreads", "llms_for_md.stats")
# What these modules import only when called (the baselines and link extras of requirements/light.txt).
PAPER_NEEDS = ("sklearn", "duckdb")
INSTALL_PAPER = "install it from the repository root with `pip install -r requirements/light.txt`"


@functools.cache
def paper_layer_missing() -> str | None:
    """Why the new paper layer (PAPER_MODULES and the paper's test fixtures) is not usable here, or None."""
    fixtures = REPO_ROOT / "tests" / "_goodreads_fixtures.py"
    if not fixtures.is_file():
        return f"needs the paper layer: the paper's test fixtures {fixtures} are missing (run from the repository)"
    for name in PAPER_MODULES:
        try:
            importlib.import_module(name)
        except ImportError as error:
            return f"needs the paper layer: {name} does not import ({error}); {INSTALL_PAPER}"
    if missing := [name for name in PAPER_NEEDS if importlib.util.find_spec(name) is None]:
        return f"needs the paper layer (missing: {', '.join(missing)}); {INSTALL_PAPER}"
    return None


def has_paper_layer() -> bool:
    """Whether the new paper layer (llms_for_md and the paper's test fixtures) is usable here."""
    return paper_layer_missing() is None


def paper_required(environ: Mapping[str, str] = os.environ) -> bool:
    """Whether a missing paper layer fails the tests marked `paper` instead of skipping them: when
    TEXTPREFBENCH_REQUIRE names the equivalence resource (`equivalence`, or `1`). A run that requires the checks
    against the tag requires those of the paper layer too."""
    names = {name.strip() for name in environ.get("TEXTPREFBENCH_REQUIRE", "").split(",")}
    return bool(names & {"equivalence", "1"})


def check_paper_layer(environ: Mapping[str, str] = os.environ) -> None:
    """Skip the calling test without the paper layer, or fail it if the paper layer is required."""
    import pytest

    if reason := paper_layer_missing():
        if paper_required(environ):
            pytest.fail(f"{reason} (TEXTPREFBENCH_REQUIRE requires it)", pytrace=False)
        pytest.skip(reason)


def repo_module(rel: str, name: str) -> ModuleType:
    """A module of the paper repository loaded by file path under a unique name (no sys.path change)."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------------------------------------------


def nan_to_none(value: Any) -> Any:
    """JSON-ready: NaN -> None, numpy scalars -> Python numbers."""
    if isinstance(value, (list, tuple)):
        return [nan_to_none(v) for v in value]
    if isinstance(value, dict):
        return {k: nan_to_none(v) for k, v in value.items()}
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def first_difference(actual: Any, expected: Any, *, rel: float = 0.0, path: str = "") -> str | None:
    """Where `actual` differs from `expected` (equal structure and key order; floats within `rel`), or None."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or list(actual) != list(expected):
            return f"{path}: keys {list(actual) if isinstance(actual, dict) else actual!r} != {list(expected)}"
        for key in expected:
            if found := first_difference(actual[key], expected[key], rel=rel, path=f"{path}.{key}"):
                return found
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return f"{path}: length {len(actual) if isinstance(actual, list) else actual!r} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            if found := first_difference(a, e, rel=rel, path=f"{path}[{i}]"):
                return found
        return None
    if isinstance(expected, float) and isinstance(actual, float):
        same = actual == expected or (rel > 0 and math.isclose(actual, expected, rel_tol=rel, abs_tol=0.0))
        return None if same else f"{path}: {actual!r} != {expected!r}"
    return None if actual == expected and type(actual) is type(expected) else f"{path}: {actual!r} != {expected!r}"


def digest(value: Any) -> str:
    """sha256 (16 hex) of the canonical JSON of `value`."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------
# Case 1: per-user and pooled metrics (old: utils/user_wise_metrics.py, notebooks/utils/metrics.py, metrics.py)
# ---------------------------------------------------------------------------------------------------------------

METRICS = ("auc", "ndcg@10", "mrr", "precision@10", "recall@10")
POOLED = ("accuracy", "auc", "avg_confidence", "cross_entropy", "precision_at_10")
LISTS = 1000        # lists of the live comparison
GOLDEN_LISTS = 200  # the first lists, frozen in goldens/metrics.json
OTHER_SIZES = (7, 20, 37, 100)


def metric_list(i: int) -> tuple[list[int], list[float]]:
    """(labels, scores) of list i, from RandomState(i): mostly 50 items (the paper's candidate lists, whose ties
    paper_argsort replays) with the score kinds of the paper's models; every tenth list has one class only (the
    paper's wrappers keep a value for it, the package refuses it), and every tenth other size has distinct scores
    (the old code ranks ties of other sizes in the installed NumPy's order, which depends on the CPU)."""
    rng = np.random.RandomState(i)
    kind = i % 10
    n = int(rng.choice(OTHER_SIZES)) if kind == 7 else 50
    n_pos = int(rng.randint(1, n)) if kind in (6, 7) else 10
    labels = np.zeros(n, dtype=np.int64)
    labels[rng.choice(n, n_pos, replace=False)] = 1
    if kind == 9:
        labels[:] = i // 10 % 2
    if kind in (0, 6, 9):
        scores = rng.randint(0, 11, n) / 10.0                           # LLM scores k/10
    elif kind == 1:
        scores = rng.randint(0, 4, n) / 3.0                             # a few levels
    elif kind in (2, 7):
        scores = rng.permutation(n) / n + rng.random_sample() / (4 * n)  # distinct
    elif kind == 3:
        scores = np.round(rng.random_sample(n), 2)                      # some ties
    elif kind == 4:
        scores = np.full(n, 0.5)                                        # all tied
    elif kind == 5:
        scores = np.clip(rng.randint(0, 9, n) + 3 * labels, 0, 10) / 10.0  # informative, tied
    else:
        scores = np.minimum(rng.poisson(3.0, n), 20) / 20.0             # popularity-like counts
    if kind == 2 and i % 20 == 2:
        scores[int(rng.randint(n))] = np.inf                            # distinct, with an infinity
    return labels.tolist(), scores.tolist()


def metric_lists(n: int) -> list[tuple[list[int], list[float]]]:
    return [metric_list(i) for i in range(n)]


def one_class(labels: list[int]) -> bool:
    return min(labels) == max(labels)


OLD_METRICS = r'''
import json, sys
import numpy as np, pandas as pd
from llms_for_md.utils import user_wise_metrics as uw
from llms_for_md.metrics import compute_metrics
from utils import metrics as nb
from sklearn.metrics import roc_auc_score

def value(f):
    try:
        v = float(f())
    except ValueError:            # roc_auc_score of one class
        return None
    return None if v != v else v

lists = json.load(open(sys.argv[1]))
per_user = {"auc": uw._user_auc, "ndcg@10": uw._ndcg_at_k, "mrr": uw._reciprocal_rank,
            "precision@10": uw._precision_at_k, "recall@10": uw._recall_at_k}
notebook = {"auc": lambda df: roc_auc_score(df["label"], df["score"]), "ndcg@10": nb.ndcg_at_k,
            "mrr": nb.mean_reciprocal_rank, "precision@10": nb.precision_at_k, "recall@10": nb.recall_at_k}
out = {"user_wise": {m: [] for m in per_user}, "notebook": {m: [] for m in notebook}, "pooled": {}, "argsort": []}
pooled = []
with np.errstate(all="ignore"):
    for labels, scores in lists:
        y, s = np.asarray(labels), np.asarray(scores)
        for m, f in per_user.items():
            out["user_wise"][m].append(value(lambda: f(y.astype(float), s.astype(float))))
        df = pd.DataFrame({"score": s, "label": y})
        for m, f in notebook.items():
            out["notebook"][m].append(value(lambda: f(df)))
        pooled.append(compute_metrics(np.c_[1 - y, y], np.c_[1 - s, s], precision_at_k=10)
                      if np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1 else None)
        if s.size == 50:
            out["argsort"].append([uw.paper_argsort(s).tolist(), uw.paper_argsort(-s).tolist()])
keys = ("accuracy", "auc", "avg_confidence", "cross_entropy", "precision_at_10")
out["pooled"] = {k: [None if p is None or p[k] != p[k] else p[k] for p in pooled] for k in keys}
print(json.dumps(out))
'''


def _metric_inputs(lists: list) -> dict:
    return {"lists": len(lists), "inputs": digest(lists)}


def old_metrics(old_code: Path, workdir: Path, n: int = LISTS) -> dict:
    """The old functions on `metric_lists(n)`: per-user file metrics (`user_wise`, ties of paper_argsort(-s)), the
    notebook metrics of the tables (`notebook`), the pooled eval-stats metrics on [1-p, p] (`pooled`, lists with
    scores in [0, 1]) and the digest of both paper_argsort orders of every 50-item list (`argsort`)."""
    lists = metric_lists(n)
    path = Path(workdir) / f"metric_lists_{n}.json"
    path.write_text(json.dumps(lists))
    found = run_old(old_code, OLD_METRICS, str(path), cwd=Path(workdir), paths=("notebooks",))
    return {**_metric_inputs(lists), **found, "argsort": digest(found["argsort"])}


def new_metrics(n: int = LISTS, *, paper: bool | None = None) -> dict:
    """`old_metrics` from the new code. `package`: textprefbench.metrics.user_metrics in the modes
    numpy-2.3.5-negated (user_wise) and numpy-2.3.5 (notebook), None for one-class lists; `paper` (when the paper
    layer is importable, or `paper=True`): the paper's wrappers, every list."""
    from textprefbench import metrics

    lists = metric_lists(n)
    out: dict[str, Any] = {**_metric_inputs(lists), "package": {}, "paper": None}
    for group, ties in (("user_wise", "numpy-2.3.5-negated"), ("notebook", "numpy-2.3.5")):
        values = [None if one_class(y) else metrics.user_metrics(y, s, metrics=METRICS, ties=ties) for y, s in lists]
        out["package"][group] = {m: [None if v is None else v[m] for v in values] for m in METRICS}
    orders = [[metrics.paper_argsort(np.asarray(s)).tolist(), metrics.paper_argsort(-np.asarray(s)).tolist()]
              for _, s in lists if len(s) == 50]
    out["package"]["argsort"] = digest(orders)
    if paper if paper is not None else has_paper_layer():
        out["paper"] = _paper_metrics(lists)
    return nan_to_none(out)


def _paper_metrics(lists: list) -> dict:
    """The paper's wrappers: per-user files (compute_per_user_metric_from_df), figures (get_metric_fn) and the
    pooled eval-stats metrics (compute_metrics)."""
    import pandas as pd

    from llms_for_md.figures.metrics import get_metric_fn
    from llms_for_md.metrics import compute_metrics
    from llms_for_md.utils.user_wise_metrics import compute_per_user_metric_from_df

    frame = pd.DataFrame([(k, y, s) for k, (labels, scores) in enumerate(lists) for y, s in zip(labels, scores)],
                         columns=["user_id", "label", "score"])
    files = {"auc": "user_wise_auc", "ndcg@10": "user_wise_ndcg_at_10", "mrr": "user_wise_mrr",
             "precision@10": "user_wise_precision_at_10", "recall@10": "user_wise_recall_at_10"}
    figures = {"auc": "roc_auc", "ndcg@10": "ndcg_at_10", "mrr": "mean_reciprocal_rank",
               "precision@10": "precision_at_10", "recall@10": "recall_at_10"}
    users = [group for _, group in frame.groupby("user_id", sort=False)]
    out = {"user_wise": {m: compute_per_user_metric_from_df(frame, name).tolist() for m, name in files.items()},
           "notebook": {m: [get_metric_fn(name)(group) for group in users] for m, name in figures.items()}}
    pooled = []
    for labels, scores in lists:
        y, s = np.asarray(labels), np.asarray(scores)
        inside = np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
        pooled.append(compute_metrics(np.c_[1 - y, y], np.c_[1 - s, s], precision_at_k=10) if inside else None)
    out["pooled"] = {k: [None if p is None else p[k] for p in pooled] for k in POOLED}
    return out


def compare_metrics(new: dict, old: dict, *, rel: float = 0.0) -> list[str]:
    """Differences of `new_metrics` from `old_metrics`. The package equals the old values on every two-class
    list (and gives None on the others); the paper's wrappers equal them on every list."""
    if (new["lists"], new["inputs"]) != (old["lists"], old["inputs"]):
        return [f"inputs differ: {new['inputs']} ({new['lists']} lists) vs {old['inputs']} ({old['lists']})"]
    problems = [] if new["package"]["argsort"] == old["argsort"] else ["paper_argsort orders differ"]
    one = [one_class(labels) for labels, _ in metric_lists(new["lists"])]
    problems += _compare_ranking("package", new["package"], old, one, rel)
    if new["paper"]:
        problems += _compare_ranking("paper", new["paper"], old, None, rel)
        problems += [found for k in POOLED if (found := first_difference(
            new["paper"]["pooled"][k], old["pooled"][k], rel=rel, path=f"paper.pooled.{k}"))]
    return problems


def _compare_ranking(name: str, view: dict, old: dict, one: list[bool] | None, rel: float) -> list[str]:
    """The user_wise and notebook values of one view against the old ones; `one`: the lists the view leaves out
    (None). AUC of the notebook is scikit-learn's roc_auc_score (the trapezoid rule) and the package's the
    Mann-Whitney value: compared to 1e-12, where scikit-learn gave one (it refuses an infinity)."""
    problems = []
    for group in ("user_wise", "notebook"):
        for m in METRICS:
            expected = old[group][m] if one is None else [None if o else e for o, e in zip(one, old[group][m])]
            tolerance = rel
            if (group, m) == ("notebook", "auc"):
                tolerance = max(rel, 1e-12)
                expected = [v if e is None else e for v, e in zip(view[group][m], expected)]
            if found := first_difference(view[group][m], expected, rel=tolerance, path=f"{name}.{group}.{m}"):
                problems.append(found)
    return problems


# ---------------------------------------------------------------------------------------------------------------
# Case 2: the scoring prompts of the paper (old: UserItemInteractionEvalPoint.get_prompt)
# ---------------------------------------------------------------------------------------------------------------

NO_REVIEWS = "\n- Community User Reviews: N/A (no reviews found).;"  # left out on main (the empty-reviews rule)
# Sources whose fixture must exercise the empty-reviews rule: an old message with the empty-reviews line. The old code
# writes it for an item whose community reviews are all filtered out: the one reviewer of this Goodreads fixture item
# (shown to two evaluated users; a pool user) loses the dates of all their rows, and the paper shows only dated reviews.
EMPTY_REVIEWS_SOURCES = ("goodreads",)
UNDATED_REVIEW_ITEM = "11770"
# The other expected differences, per message: (source, user, item) -> the rewrite that turns the old message into
# the new one. Each must change its old message (no stale entry), and no other message may differ.
_ONE_DECIMAL_PRICE = re.compile(r"(\n- Price: \$\d+\.\d);")
REWRITES: dict[str, tuple[Callable[[str], str], str]] = {
    "price": (lambda message: _ONE_DECIMAL_PRICE.sub(r"\g<1>0;", message),
              "a price with one decimal is written with two (text.render._price, text.clean.ONE_DECIMAL_PRICE)"),
}
EXPECTED_CHANGES = {("amazon", "TESTUSER0006", "TESTITEM0063"): "price"}
GOODREADS_SPLIT = dict(test_frac=0.1, validation_frac=0.1, n_test_users=4, n_validation_users=4,
                       min_profile_reviews=2, min_profile_review_len=20, min_eval_nonreview_ratings=3, seed=123)
AMAZON_SPLIT = dict(test_frac=0.2, validation_frac=0.2, n_test_users=None, n_validation_users=None,
                    min_profile_reviews=2, min_profile_review_len=100, min_eval_nonreview_ratings=2, seed=7)
# The paper's Amazon datasets use the "product" wording; the fixture's category (All Beauty) would select the
# beauty variant, which no dataset uses and which was not ported, so the style is set explicitly.
PROMPT_SOURCES = {"goodreads": ("test_genre", GOODREADS_SPLIT, "book"),
                  "amazon": ("All Beauty", AMAZON_SPLIT, "product")}
WHICH = {"test": "test", "train": "validation"}  # package split -> the paper's name


def profile_text(user: str) -> str:
    """The synthetic text profile of a user (the same in the old and the new run)."""
    return f"Profile of {user}: reads widely.\n[tag one, tag two]"


def prompt_databases(workdir: Path) -> dict[str, Path]:
    """The fixture DBs of the paper tests, built by this repository's code: the Goodreads DB of the golden test
    (tests/_goodreads_fixtures.py, the reviewer of UNDATED_REVIEW_ITEM without dates) and tests/data/amazon
    ingested by scripts/tools/ingest_amazon_data.py."""
    workdir = Path(workdir)
    fixtures = repo_module("tests/_goodreads_fixtures.py", "_tpb_goodreads_fixtures")
    ingest = repo_module("scripts/tools/ingest_amazon_data.py", "_tpb_ingest_amazon_data")
    dbs = {"goodreads": workdir / "goodreads.db", "amazon": workdir / "amazon.db"}
    if not dbs["goodreads"].exists():
        fixtures.build_fixture_db(dbs["goodreads"])
        _undate_reviewers(dbs["goodreads"], fixtures.INTERACTIONS_TABLE, UNDATED_REVIEW_ITEM)
    if not dbs["amazon"].exists():
        import duckdb

        # A file both DuckDBs read (the older one's storage version): the ingest adds to it.
        oldest = min(_minor_version(duckdb.__version__), _minor_version(old_duckdb_version()))
        duckdb.connect(str(dbs["amazon"]),
                       config={"storage_compatibility_version": "v{}.{}.0".format(*oldest)}).close()
        with contextlib.redirect_stdout(io.StringIO()):  # the ingest prints the table schemas
            ingest.ingest(REPO_ROOT / "tests" / "data" / "amazon", dbs["amazon"])
    return dbs


@functools.cache
def old_numpy_version() -> str:
    """The NumPy version of old_python()."""
    done = subprocess.run([old_python(), "-I", "-c", "import numpy; print(numpy.__version__)"],
                          capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise AssertionError(f"the old code's Python has no NumPy:\n{done.stderr[-2000:]}")
    return done.stdout.strip()


def live_rel() -> float:
    """The float tolerance of a live comparison with the old code: 0 (bit for bit) when old_python() has this NumPy,
    else REL. NumPy's SIMD log and exp can differ in the last bit between versions (NumPy 1.26 against 2.3.5 on
    AVX-512 CPUs: the cross-entropy of a run)."""
    import numpy as np

    return 0.0 if old_numpy_version() == np.__version__ else REL


def _minor_version(version: str) -> tuple[int, int]:
    """(major, minor) of a DuckDB version string such as 1.4.2 or 1.5.0.dev12."""
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


@functools.cache
def old_duckdb_version() -> str:
    """The DuckDB version of old_python()."""
    done = subprocess.run([old_python(), "-I", "-c", "import duckdb; print(duckdb.__version__)"],
                          capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        raise AssertionError(f"the old code's Python has no DuckDB:\n{done.stderr[-2000:]}")
    return done.stdout.strip()


def _undate_reviewers(db: Path, table: str, item: str) -> None:
    """Clear every date of the users with a community review of `item` (a text of more than 10 characters, as the
    old code links): all of a user's dates, since the old code cannot order a user's dated and undated rows."""
    with contextlib.closing(sqlite3.connect(db)) as connection, connection:
        users = [user for (user,) in connection.execute(
            f"SELECT DISTINCT user_id FROM {table} WHERE book_id = ? AND length(trim(review_text)) > 10", (item,))]
        if not users:
            raise AssertionError(f"the Goodreads fixture has no community review of item {item}: pick another item")
        connection.executemany(f"UPDATE {table} SET date_added = NULL, date_updated = NULL, read_at = NULL, "
                               "started_at = NULL, date_added_dt = NULL, date_updated_dt = NULL, read_at_dt = NULL, "
                               "started_at_dt = NULL WHERE user_id = ?", [(user,) for user in users])


OLD_PROMPTS = r'''
import json, sys
spec = json.loads(sys.argv[1])
from llms_for_md.eval_data.eval_data_split import UserInteractionsEvalDataSplit

def database():
    if spec["source"] == "goodreads":
        from llms_for_md.goodreads_data.db import GoodreadsDB
        db = GoodreadsDB(spec["db"], interactions_table="reviews_and_interactions_" + spec["category"],
                         books_table="books_" + spec["category"], authors_table="book_authors")
    else:
        from llms_for_md.amazon_data.db import AmazonDB
        db = AmazonDB(spec["db"], category=spec["category"])
    db.initialize()
    return db

if spec["source"] == "goodreads":
    from llms_for_md.goodreads_data.prompts import BOOK_USER_INTERACTION_SYSTEM_PROMPT as system
else:
    from llms_for_md.amazon_data.prompts import PRODUCT_USER_INTERACTION_SYSTEM_PROMPT as system
out = {"system": system, "splits": {}}
for which in ("test", "validation"):
    s = UserInteractionsEvalDataSplit(db=database(), **spec["split"], prompting_params={"prompt_style": spec["style"]})
    s.initialize_users_split()
    for user in s.test_users_profile_data + s.val_users_profile_data:
        user.set_text_profile(spec["profile"].format(user=user.get_user_id()), interactions_used_for_text_profile=[])
    points = s.generate_evaluation_data_points(
        n_users=1000, shuffle_users=True, label_prevalence=0.2, sampling_strategy="popularity_weighted",
        popularity_weighted_temperature=1.2, filter_users_without_profiles=True, eval_split=which)
    out["splits"][which] = [[p.user_profile.get_user_id(), [[i.item.get_item_id(), int(i.label), i.get_prompt()]
                                                            for i in p.construct_item_wise_eval_points()]]
                            for p in points]
print(json.dumps(out))
'''


def old_prompts(old_code: Path, workdir: Path) -> dict:
    """{source: {"system", "splits": {paper split: [[user, [[item, label, user message], ...]], ...]}}} of the old
    code on the fixture DBs, every evaluated user with `profile_text`."""
    out = {}
    for source, db in prompt_databases(workdir).items():
        category, split, style = PROMPT_SOURCES[source]
        spec = {"source": source, "db": str(db), "category": category, "split": split, "style": style,
                "profile": profile_text("{user}")}
        out[source] = run_old(old_code, OLD_PROMPTS, json.dumps(spec), cwd=Path(workdir))
    return out


def _recording_backend(chats: dict) -> Callable[[], Any]:
    """A StubBackend class that also records the chat of every request in `chats` (key -> chat)."""
    from textprefbench.llm.backends import StubBackend

    class Recording(StubBackend):
        def submit(self, requests):
            chats.update((request.key, request.chat) for request in requests)
            super().submit(requests)
    return Recording


def new_prompts(workdir: Path) -> dict:
    """`old_prompts` from the paper's path: `protocol.build_dataset` of each fixture DB, the profiles written into
    the dataset directory, and `experiments.run_llm` with a recording backend (the chats it would send)."""
    import pandas as pd
    from textprefbench import datasets
    from textprefbench.data import Benchmark

    from llms_for_md import experiments, protocol
    from llms_for_md.sources import amazon, goodreads

    workdir = Path(workdir)
    out = {}
    for source, db in prompt_databases(workdir).items():
        category, split, _ = PROMPT_SOURCES[source]
        loaded = (goodreads if source == "goodreads" else amazon).load(db, category)
        dataset = f"{source}_fixture"
        root = protocol.build_dataset(loaded, dataset, workdir / f"{source}-dataset",
                                      split_config=protocol.SplitConfig(**split))
        bench = Benchmark(root)
        tables = {}
        for which in WHICH:
            users = pd.unique(bench.candidates(dataset, which).user_id)
            tables["profiles", which] = pd.DataFrame({
                "user_id": users, "profile_text": [profile_text(u) for u in users],
                "tags": [["tag one", "tag two"]] * len(users), "writer_model": "fixture"})
        bench = Benchmark(datasets.write_dataset(root, dataset, tables))
        system, splits = None, {}
        for which, paper_name in WHICH.items():
            chats: dict = {}
            with contextlib.redirect_stdout(io.StringIO()):  # the runner's progress lines
                experiments.run_llm("openai/fixture", bench, dataset, which, workdir / f"{source}-run",
                                    {"attempts": 1}, backend_factory=_recording_backend(chats))
            candidates = bench.candidates(dataset, which)
            rows = []
            for user, group in candidates.groupby("user_id", sort=False):
                pairs = []
                for item, label in zip(group.item_id, group.label):
                    chat = chats[(user, item)]
                    system = chat[0]["content"]
                    pairs.append([item, int(label), chat[1]["content"]])
                rows.append([user, pairs])
            splits[paper_name] = rows
        out[source] = {"system": system, "splits": splits}
    return out


def prompt_view(source: str, message: str) -> dict[str, str]:
    """The parts of one user message, as digests: `frame` (headers, profile and question), `reviews` (the numbered
    community-review lines of the item) and `item` (the item's other lines). The old message is first stripped of
    the empty-reviews line."""
    from textprefbench.text import prompts

    template = prompts.SCORING[source]
    message = message.replace(NO_REVIEWS, "")
    head, separator, rest = message.partition(f"\n\n{template.item_header}\n")
    item, ending = rest.rpartition(f"\n\n{template.question}\n")[0], f"{template.question}\n"
    if not separator or not message.endswith(ending) or not head.startswith(template.profile_header + "\n"):
        return {"frame": digest(message), "item": "", "reviews": ""}
    lines = item.splitlines()
    return {"frame": digest([head, template.item_header, template.question]),
            "item": digest([line for line in lines if not line.startswith("\t")]),
            "reviews": digest([line for line in lines if line.startswith("\t")])}


PARTS = ("frame", "item", "reviews")


def summarise_prompts(found: dict) -> dict:
    """The golden shape of an `old_prompts`/`new_prompts` outcome: per source the system prompt's digest, the number
    of messages with the empty-reviews line (`empty_reviews`) and, per split and user in order, the digests of the
    item ids, labels and every part of the user messages, after the rewrites of EXPECTED_CHANGES; `rewritten` lists
    the items whose message a rewrite changed."""
    out = {}
    for source, outcome in found.items():
        splits, empty = {}, 0
        for which, rows in outcome["splits"].items():
            users = []
            for user, pairs in rows:
                views, rewritten = [], []
                for item, _, message in pairs:
                    empty += NO_REVIEWS in message
                    if rule := EXPECTED_CHANGES.get((source, user, item)):
                        if (changed := REWRITES[rule][0](message)) != message:
                            message = changed
                            rewritten.append(item)
                    views.append(prompt_view(source, message))
                users.append({"user": user, "items": digest([p[0] for p in pairs]),
                              "labels": digest([p[1] for p in pairs]),
                              **{part: digest([v[part] for v in views]) for part in PARTS}, "rewritten": rewritten})
            splits[which] = users
        out[source] = {"system": digest(outcome["system"]), "empty_reviews": empty, "splits": splits}
    return out


def compare_prompts(new: dict, old: dict) -> list[str]:
    """Differences of the new prompts from the old ones (either both full outcomes or both summaries) beyond the
    whitelist: the empty-reviews line and EXPECTED_CHANGES. Also a problem: an expected change that
    no longer occurs, a new message that a rewrite still changes or that has the empty-reviews line, and a fixture
    of EMPTY_REVIEWS_SOURCES without the empty-reviews line (the rule is not exercised)."""
    new, old = (found if "user" in _first_user(found) else summarise_prompts(found) for found in (new, old))
    problems: list[str] = []
    rewritten: set[tuple[str, str, str]] = set()
    for source in PROMPT_SOURCES:
        if new[source]["system"] != old[source]["system"]:
            problems.append(f"{source}: the system prompt differs")
        if new[source]["empty_reviews"]:
            problems.append(f"{source}: {new[source]['empty_reviews']} new messages have the empty-reviews line")
        if source in EMPTY_REVIEWS_SOURCES and not old[source]["empty_reviews"]:
            problems.append(f"{source}: no old message has the empty-reviews line (the rule is not exercised)")
        for which in WHICH.values():
            problems += _compare_users(f"{source} {which}", new[source]["splits"][which],
                                       old[source]["splits"][which])
            rewritten |= {(source, user["user"], item) for user in old[source]["splits"][which]
                          for item in user["rewritten"]}
    for key in sorted(set(EXPECTED_CHANGES) - rewritten):
        problems.append(f"{' '.join(key)}: the expected change {EXPECTED_CHANGES[key]!r} does not occur: remove it "
                        "from EXPECTED_CHANGES")
    return problems


def _compare_users(where: str, ours: list[dict], theirs: list[dict]) -> list[str]:
    """Differences of the per-user summaries of one source and split."""
    if [u["user"] for u in ours] != [u["user"] for u in theirs]:
        return [f"{where}: the users differ"]
    problems = []
    for a, b in zip(ours, theirs):
        problems += [f"{where} user {a['user']}: {part} differ" for part in ("items", "labels", *PARTS)
                     if a[part] != b[part]]
        if a["rewritten"]:
            problems.append(f"{where} user {a['user']}: a rewrite changes the new message of "
                            f"{', '.join(a['rewritten'])}")
    return problems


def _first_user(found: dict) -> dict:
    """The first user entry of a prompts outcome: a dict in a summary, a [user, pairs] list in a full outcome."""
    rows = next(iter(next(iter(found.values()))["splits"].values()))
    return rows[0] if rows and isinstance(rows[0], dict) else {}


# ---------------------------------------------------------------------------------------------------------------
# Goldens
# ---------------------------------------------------------------------------------------------------------------

def _old_metrics_golden(old_code: Path, workdir: Path) -> dict:
    return old_metrics(old_code, workdir, GOLDEN_LISTS)


def _old_prompts_golden(old_code: Path, workdir: Path) -> dict:
    return summarise_prompts(old_prompts(old_code, workdir))


GOLDEN_CASES: dict[str, Callable[[Path, Path], dict]] = {"metrics": _old_metrics_golden,
                                                         "prompts": _old_prompts_golden}


def golden_path(name: str) -> Path:
    return GOLDENS / f"{name}.json"


def golden_document(name: str, outcome: dict) -> dict:
    return {"format": GOLDEN_FORMAT, "case": name,
            "source": "tag paper-reproduction (tests/equivalence/equivalence_cases.py)", "outcome": outcome}


def read_golden(name: str) -> dict:
    """The frozen old outcome of case `name`."""
    document = json.loads(golden_path(name).read_text(encoding="utf-8"))
    if document.get("format") != GOLDEN_FORMAT or document.get("case") != name:
        raise ValueError(f"{golden_path(name)} is not a format-{GOLDEN_FORMAT} golden of case {name}: regenerate it "
                         "with tools/make_equivalence_goldens.py")
    return document["outcome"]


def golden_text(name: str, outcome: dict) -> str:
    """The file content of a golden: indented JSON (one value per line, so that a diff names the value)."""
    return json.dumps(golden_document(name, outcome), indent=1, ensure_ascii=False) + "\n"


def iter_cases(names: list[str] | None) -> Iterator[tuple[str, Callable[[Path, Path], dict]]]:
    for name in names or GOLDEN_CASES:
        if name not in GOLDEN_CASES:
            raise ValueError(f"unknown case {name!r}: use {', '.join(GOLDEN_CASES)}")
        yield name, GOLDEN_CASES[name]

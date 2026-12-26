"""Site configuration: every machine-specific setting comes from an ``LLMS_FOR_MD_*`` environment variable.

Paths
    LLMS_FOR_MD_REPO_ROOT            checkout that holds ``scripts/`` (default: the checkout, see below)
    LLMS_FOR_MD_DATA_DIR             profiles, tags, eval points, training pairs (script default: ``<checkout>/data``)
    LLMS_FOR_MD_RESULTS_DIR          run directories (script default: ``<checkout>/results``)
    LLMS_FOR_MD_DB_DIR               directory that holds ``amazon/amazon.db`` and ``goodreads/goodreads.db``
    LLMS_FOR_MD_LOGS_DIR             scheduler log files (default: next to each run's results)

HTCondor (all optional; an unset variable leaves the setting out of the submit description)
    LLMS_FOR_MD_CONDOR_ENVIRONMENT        environment string passed to every job, e.g. ``PATH=... LD_LIBRARY_PATH=...``
    LLMS_FOR_MD_CONDOR_NOTIFY_USER        e-mail address for error notifications
    LLMS_FOR_MD_CONDOR_EXCLUDED_NODES     comma-separated node names that jobs must avoid
    LLMS_FOR_MD_CONDOR_CONCURRENCY_LIMITS value of the ``concurrency_limits`` submit command

Job files under ``scripts/jobs/`` refer to the path variables as ``${LLMS_FOR_MD_...}``. :func:`load_job_file`
expands them and fails on a variable that is not set (only ``LLMS_FOR_MD_REPO_ROOT`` has a default), so a job never
runs with a path that was not chosen. ``site.example.env`` at the repository root lists all variables; the submit
script loads a ``.env`` file from the repository root if there is one.

The checkout (:func:`find_checkout`) is never an installed copy in site-packages; outside a checkout,
:func:`repo_root` and the defaults of :func:`data_dir` and :func:`results_dir` raise :class:`UnsetSiteVariableError`.
A checkout holds ``CHECKOUT_MARKERS``.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

PREFIX = "LLMS_FOR_MD_"
CHECKOUT_MARKERS = ("pyproject.toml", "llms_for_md", "scripts/submit_htcondor_jobs.py")
_PLACEHOLDER = re.compile(r"\$\{(" + PREFIX + r"[A-Z0-9_]+)\}")


class UnsetSiteVariableError(KeyError):
    """A job file refers to a site variable that is not set."""


def get(name: str, default: str | None = None) -> str | None:
    """Value of the site variable ``name`` (with or without the ``LLMS_FOR_MD_`` prefix); empty counts as unset."""
    full_name = name if name.startswith(PREFIX) else PREFIX + name
    value = os.environ.get(full_name, "").strip()
    return value or default


def get_list(name: str) -> tuple[str, ...]:
    """A comma-separated site variable as a tuple (deduplicated, order kept)."""
    items = [item.strip() for item in (get(name) or "").split(",")]
    return tuple(dict.fromkeys(item for item in items if item))


def is_checkout(path: str | Path) -> bool:
    """Whether ``path`` is a checkout of this repository (it holds every one of ``CHECKOUT_MARKERS``)."""
    path = Path(path)
    return all((path / marker).exists() for marker in CHECKOUT_MARKERS)


def _source_checkout() -> Path | None:
    """The checkout this package was imported from, or None for an installed copy (site-packages)."""
    root = Path(__file__).resolve().parents[2]
    return root if is_checkout(root) else None


CHECKOUT_ROOT: Path | None = _source_checkout()   # None when the package is installed rather than run from source


def _running_script() -> Path | None:
    """The folder of the script Python runs (``sys.argv[0]``), if it is a file."""
    script = Path(sys.argv[0]) if sys.argv and sys.argv[0] not in ("", "-c", "-m") else None
    return script.resolve().parent if script is not None and script.is_file() else None


def find_checkout(start: str | Path | None = None) -> Path | None:
    """The first checkout among ``start`` and its parents. Without ``start``: the checkout of this package's
    source, else the first checkout above the running script (``scripts/x.py`` of a checkout), else above the
    working directory, else None."""
    if start is None and CHECKOUT_ROOT is not None:
        return CHECKOUT_ROOT
    for here in ([Path(start)] if start is not None else [p for p in (_running_script(), Path.cwd()) if p]):
        here = here.expanduser().resolve()
        if found := next((folder for folder in (here, *here.parents) if is_checkout(folder)), None):
            return found
    return None


def repo_root() -> Path:
    """``LLMS_FOR_MD_REPO_ROOT``, else the checkout (:func:`find_checkout`); outside a checkout an
    :class:`UnsetSiteVariableError`, so that no job gets a script path inside site-packages."""
    value = get("REPO_ROOT")
    if value is not None:
        return Path(value).expanduser()
    found = find_checkout()
    if found is None:
        raise UnsetSiteVariableError(
            f"Site variable {PREFIX}REPO_ROOT is not set, and neither this copy of llms_for_md "
            f"({Path(__file__).resolve().parents[1]}) nor the running script or the working directory ({Path.cwd()}) "
            "is in a checkout of the repository. Set it to the checkout "
            "that holds scripts/, run from inside the checkout, or install the package in editable mode "
            "(pip install -e .)."
        )
    return found


def _checkout_default(name: str, subfolder: str) -> Path:
    value = get(name)
    if value is not None:
        return Path(value).expanduser()
    try:
        return repo_root() / subfolder
    except UnsetSiteVariableError as error:
        raise UnsetSiteVariableError(f"Site variable {PREFIX}{name} is not set and there is no checkout to default "
                                     f"to <checkout>/{subfolder}: {error.args[0]}") from None


def data_dir() -> Path:
    return _checkout_default("DATA_DIR", "data")


def results_dir() -> Path:
    return _checkout_default("RESULTS_DIR", "results")


def logs_dir() -> Path | None:
    value = get("LOGS_DIR")
    return Path(value).expanduser() if value else None


def expand(value: str, *, source: Any = None) -> str:
    """Replace every ``${LLMS_FOR_MD_X}`` in ``value``; raise :class:`UnsetSiteVariableError` if one is not set."""
    def _replace(match: re.Match) -> str:
        name = match.group(1)
        resolved = repo_root().as_posix() if name == PREFIX + "REPO_ROOT" else get(name)
        if resolved is None:
            where = f" (in {source})" if source else ""
            raise UnsetSiteVariableError(
                f"Site variable {name} is not set{where}. Set it in the environment or in a .env file at the "
                "repository root; site.example.env lists all variables."
            )
        return resolved

    return _PLACEHOLDER.sub(_replace, value)


def expand_all(obj: Any, *, source: Any = None) -> Any:
    """:func:`expand` applied to every string value of a JSON-like object (keys are left alone)."""
    if isinstance(obj, str):
        return expand(obj, source=source)
    if isinstance(obj, list):
        return [expand_all(item, source=source) for item in obj]
    if isinstance(obj, dict):
        return {key: expand_all(item, source=source) for key, item in obj.items()}
    return obj


def load_job_file(path: str | Path) -> dict | list:
    """Load a job file (JSON) and expand its site variables. Fails on an unset variable."""
    with open(path, "r") as fh:
        return expand_all(json.load(fh), source=Path(path).name)

"""Freeze the old code's outcome of the equivalence cases into textprefbench/tests/goldens/<case>.json.

The cases live in tests/equivalence/equivalence_cases.py: the per-user and pooled metrics of the paper on seeded
tied and untied lists (`metrics`), and the paper's scoring prompts on the fixture DBs of the paper tests
(`prompts`). The old code is a checkout of the tag paper-reproduction; it runs in subprocesses. The unit test
tests/equivalence/test_goldens.py compares the new code with these files; the equivalence tests check that they
are still the old outcome. Run from the repository root (the prompts case needs the paper layer):

    python textprefbench/tools/make_equivalence_goldens.py --old-code OLD          # writes the goldens
    python textprefbench/tools/make_equivalence_goldens.py --old-code OLD --check  # exit 1 if one is out of date

--check allows differences of 1e-12 (relative) in floats: libm and SIMD kernels differ in the last bit between
machines.

OLD defaults to $TEXTPREFBENCH_OLD_CODE (e.g. `git worktree add ../old paper-reproduction`). The old code runs with
$TEXTPREFBENCH_OLD_PYTHON if set (a venv of the tag's requirements/paper.txt, as in CI), else with this Python.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

CASES_FILE = Path(__file__).resolve().parents[1] / "tests" / "equivalence" / "equivalence_cases.py"


def load_cases():
    """tests/equivalence/equivalence_cases.py, loaded by file path (the tests folder is not a package)."""
    spec = importlib.util.spec_from_file_location("_textprefbench_equivalence_cases", CASES_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    cases = load_cases()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old-code", type=Path, default=os.environ.get("TEXTPREFBENCH_OLD_CODE"),
                        help="checkout of the tag paper-reproduction (default: $TEXTPREFBENCH_OLD_CODE)")
    parser.add_argument("--case", action="append", choices=list(cases.GOLDEN_CASES),
                        help="case to freeze (repeat; default: all)")
    parser.add_argument("--check", action="store_true", help="compare with the goldens instead of writing them")
    args = parser.parse_args(argv)
    if args.old_code is None or not (args.old_code / "llms_for_md").is_dir():
        parser.error("--old-code (or $TEXTPREFBENCH_OLD_CODE) must be a checkout of the tag paper-reproduction")
    if "prompts" in (args.case or cases.GOLDEN_CASES) and (reason := cases.paper_layer_missing()):
        parser.error(f"the prompts case {reason}")
    try:
        cases.old_python()
    except RuntimeError as error:
        parser.error(str(error))
    stale = []
    with tempfile.TemporaryDirectory() as folder:
        for name, old in cases.iter_cases(args.case):
            path, outcome = cases.golden_path(name), old(args.old_code.resolve(), Path(folder))
            if args.check:
                found = (cases.first_difference(outcome, cases.read_golden(name), rel=cases.REL)
                         if path.is_file() else "missing")
                stale += [name] if found else []
                print(f"{path}: {f'out of date ({found}): rerun without --check' if found else 'up to date'}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(cases.golden_text(name, outcome), encoding="utf-8")
                print(f"{path}: written")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())

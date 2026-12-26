"""The README's Python example runs as written, on the synthetic benchmark."""
from __future__ import annotations

from pathlib import Path

import numpy as np

README = Path(__file__).resolve().parents[1] / "README.md"


def python_blocks() -> list[str]:
    return [block.split("```", 1)[0] for block in README.read_text(encoding="utf-8").split("```python\n")[1:]]


def test_own_scores_example_runs_and_keeps_labels_from_the_model(fake_benchmark, monkeypatch):
    (block,) = [b for b in python_blocks() if "textprefbench.evaluate(" in b]
    seen = []

    def my_model(pairs):
        seen.append(list(pairs.columns))
        return np.arange(len(pairs), dtype=float)

    monkeypatch.setenv("TEXTPREFBENCH_DATA", str(fake_benchmark))
    namespace = {"my_model": my_model}
    exec(compile(block.replace("amazon_movies_tv", "amazon_x"), str(README), "exec"), namespace)
    assert seen == [["user_id", "item_id"]]  # the model never sees the labels
    per_user, means = namespace["per_user"], namespace["means"]
    assert len(per_user) == namespace["candidates"].user_id.nunique() and means


def test_no_install_command_takes_the_name_from_pypi():
    """textprefbench is not on PyPI yet: a bare `pip install textprefbench` (in the docs or a message) would install
    whatever another account uploads under that name. Until the first release, every command installs the folder."""
    import re

    package = README.parent
    files = [README, *(package / "docs").glob("*.md"), *(package / "src").rglob("*.py")]
    bare = re.compile(r"""pip install (-\S+ )*["']?textprefbench\b""")
    found = [f"{path.relative_to(package)}:{number}" for path in files
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if bare.search(line)]
    assert not found, found


def test_docs_name_the_paper_on_one_page_only(monkeypatch):
    """The package's docs describe the package: the paper is named only in the README's citation line, on the page
    "Reproduce the paper's results" and in the test setup of development.md (the tag the equivalence tests compare
    with), never in another page or in the help of a command (the generated command-line reference)."""
    import argparse

    from textprefbench.cli import COMMANDS, build_parser

    allowed = {"reproduce-paper.md", "development.md"}
    found = [f"{path.name}:{number}" for path in [README, *sorted((README.parent / "docs").glob("*.md"))]
             if path.name not in allowed
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if "paper" in line.lower() and not (path == README and line.startswith("[Paper](https://arxiv.org/"))]
    monkeypatch.setenv("COLUMNS", "100")  # as the command-line reference is generated
    for name in COMMANDS:
        top = next(a for a in build_parser(name)._actions if isinstance(a, argparse._SubParsersAction))
        command = top.choices[name]
        parsers = [(name, command)] + [(f"{name} {task}", parser) for action in command._actions
                                       if isinstance(action, argparse._SubParsersAction)
                                       for task, parser in action.choices.items()]
        found += [f"{label} --help" for label, parser in parsers if "paper" in parser.format_help().lower()]
    assert not found, found

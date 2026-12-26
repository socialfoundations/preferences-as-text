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
    """The package's docs describe the package: the paper (or its arXiv entry) is named only on the page "Reproduce
    the paper's results", which holds the citation, never in the text of the README, another page or the help of a
    command (the generated command-line reference). Link targets do not count: other pages may link to that page."""
    import argparse
    import re

    from textprefbench.cli import COMMANDS, build_parser

    named = re.compile(r"paper|arxiv", re.IGNORECASE)
    found = [f"{path.name}:{number}" for path in [README, *sorted((README.parent / "docs").glob("*.md"))]
             if path.name != "reproduce-paper.md"
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if named.search(re.sub(r"\]\([^)]*\)", "]", line))]
    monkeypatch.setenv("COLUMNS", "100")  # as the command-line reference is generated
    for name in COMMANDS:
        top = next(a for a in build_parser(name)._actions if isinstance(a, argparse._SubParsersAction))
        command = top.choices[name]
        parsers = [(name, command)] + [(f"{name} {task}", parser) for action in command._actions
                                       if isinstance(action, argparse._SubParsersAction)
                                       for task, parser in action.choices.items()]
        found += [f"{label} --help" for label, parser in parsers if named.search(parser.format_help())]
    assert not found, found

"""MkDocs hooks of the documentation site (mkdocs.yml): the pages are docs/*.md as they are, the home page is
README.md (the PyPI page) and the command-line reference is generated from the parsers, so no text is copied.

Links: the README links to pages of the site (it is also shown on PyPI, where relative links break), and the pages
link up to `../README.md` and to other files of the repository. On the site, links to its own pages become relative
links to their Markdown files (so that MkDocs checks them and their anchors), `../README.md` becomes the home page,
and another `../` target becomes a link to the file on GitHub; one that does not exist is a warning, which fails a
`--strict` build.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path

from mkdocs.structure.files import File

SITE = "https://socialfoundations.github.io/preferences-as-text/textprefbench/"
REPOSITORY = "https://github.com/socialfoundations/preferences-as-text/blob/main/textprefbench/"
LINK = re.compile(r"\]\(([^)\s]+)\)")
log = logging.getLogger("mkdocs.plugins.textprefbench")


def on_files(files, config):
    """Add the home page (README.md) and the command-line reference (cli.md), both generated."""
    root = Path(config.config_file_path).parent
    files.append(File.generated(config, "index.md", content=(root / "README.md").read_text(encoding="utf-8")))
    files.append(File.generated(config, "cli.md", content=command_line()))
    return files


def command_line() -> str:
    """`--help` of every command and of its tasks or steps (`link`, `tune`), at a width of 100 columns."""
    from textprefbench.cli import COMMANDS, build_parser

    before = os.environ.get("COLUMNS")
    os.environ["COLUMNS"] = "100"
    try:
        parts = ["# Command line\n", "The `--help` of every command, as `textprefbench COMMAND --help` prints it.\n"]
        for name in COMMANDS:
            command = _subparsers(build_parser(name))[0].choices[name]
            parts.append(f"## {name}\n\n```text\n{command.format_help()}```\n")
            for nested in _subparsers(command):
                for task, parser in nested.choices.items():
                    parts.append(f"### {name} {task}\n\n```text\n{parser.format_help()}```\n")
    finally:
        if before is None:
            os.environ.pop("COLUMNS", None)
        else:
            os.environ["COLUMNS"] = before
    return "\n".join(parts)


def _subparsers(parser: argparse.ArgumentParser) -> list:
    return [action for action in parser._actions if isinstance(action, argparse._SubParsersAction)]


def on_page_markdown(markdown, page, config, files):
    """Rewrite the links that leave docs/ or name the site (module docstring)."""
    root = Path(config.config_file_path).parent

    def fix(match: re.Match) -> str:
        url = match.group(1)
        if url.startswith(SITE):
            path, _, anchor = url[len(SITE):].partition("#")
            path = path.strip("/")
            target = f"{path}.md" if path else "index.md"
            return f"]({target}{'#' + anchor if anchor else ''})"
        if url.startswith("../") and page.file.src_uri != "index.md":
            path, _, anchor = url[3:].partition("#")
            if path == "README.md":
                return f"](index.md{'#' + anchor if anchor else ''})"
            if not (root / path).exists():
                log.warning("%s links to ../%s, which does not exist", page.file.src_uri, path)
            return f"]({REPOSITORY}{url[3:]})"
        return match.group(0)

    return LINK.sub(fix, markdown)

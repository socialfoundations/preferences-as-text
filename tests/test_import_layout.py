"""The helpers of scripts/ and notebooks/ were two top-level `utils` packages, and which one `import utils` loaded
depended on sys.path order. They are llms_for_md.pipeline and llms_for_md.figures now: no paper code imports a
top-level `utils` (or `evaluate`, the benchmark script that clashed with the Hugging Face library of that name)."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("llms_for_md", "scripts", "notebooks", "tests")


def _sources():
    for folder in FOLDERS:
        for path in sorted((ROOT / folder).rglob("*.py")):
            yield path, path.read_text(encoding="utf-8")
        for path in sorted((ROOT / folder).rglob("*.ipynb")):
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
            lines = [line for cell in cells if cell["cell_type"] == "code"
                     for line in "".join(cell["source"]).splitlines()]
            yield path, "\n".join(line for line in lines if not line.startswith(("!", "%")))  # no shell lines


def _top_level_imports(source: str) -> set[str]:
    tops = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            tops |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            tops.add(node.module.split(".")[0])
    return tops


def test_no_top_level_utils_or_evaluate_import():
    found = {str(path.relative_to(ROOT)): sorted(names) for path, source in _sources()
             if (names := _top_level_imports(source) & {"utils", "evaluate"})}
    assert found == {}


def test_no_utils_package_outside_llms_for_md():
    assert [str(p.relative_to(ROOT)) for folder in FOLDERS[1:] for p in (ROOT / folder).rglob("utils/*.py")] == []

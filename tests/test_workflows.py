from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = sorted((Path(__file__).resolve().parents[1] / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_files_parse(path):
    """GitHub runs no job of a workflow file that is not valid YAML (e.g. a step name with an unquoted ': ')."""
    assert yaml.safe_load(path.read_text())["jobs"]

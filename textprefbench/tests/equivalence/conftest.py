"""The `paper` marker of this folder: a test that needs the new paper layer (llms_for_md and the paper's test
fixtures, at the repository root, outside the package). Without it the test is skipped, or fails when
TEXTPREFBENCH_REQUIRE names the equivalence resource (`equivalence` or `1`): see
`equivalence_cases.check_paper_layer`."""
from __future__ import annotations

import equivalence_cases as cases
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "paper: needs the new paper layer (llms_for_md and the paper's tests/); "
                                       "required with the equivalence resource")


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("paper"):
        cases.check_paper_layer()

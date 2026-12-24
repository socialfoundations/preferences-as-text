"""clicks_1m refitted from the private full rebuild (V2) used as a link output: the reference rows of one Amazon
dataset (about three minutes). Statuses and means only: never print its ids."""
import importlib.metadata
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from textprefbench import baselines
from textprefbench.data import Benchmark

pytestmark = [pytest.mark.benchmark, pytest.mark.private]

# The CPU the reference rows were made on. With the same software, an Intel Xeon Platinum 8468V gave clicks_1m
# means up to 0.001071 away from the reference rows (goodreads_history_biography test; 0.000018 here).
REFERENCE_CPU = "AMD EPYC 7662"


def cpu_model() -> str:
    """The CPU's model name (Linux /proc/cpuinfo; elsewhere platform.processor())."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return platform.processor()
    return next((line.partition(":")[2].strip() for line in lines if line.startswith("model name")), "")


def reference_platform() -> bool:
    """Python 3.11, numpy 2.3.5 and implicit 0.7.2 on the reference CPU: the refit equals the reference row. The
    same software on another CPU gives means within TOLERANCE."""
    return sys.version_info[:2] == (3, 11) and np.__version__ == "2.3.5" and importlib.metadata.version(
        "implicit") == "0.7.2" and REFERENCE_CPU in cpu_model()


def test_clicks_1m_reproduces_its_reference_rows(benchmark_root, v2_root):
    pytest.importorskip("implicit")
    options = baselines.Options(linked=v2_root, threads=4)
    checks = baselines.check(Benchmark(benchmark_root), ["clicks_1m"], ["amazon_movies_tv"], options=options)
    assert [c.split for c in checks] == ["test", "train"]
    print(f"cpu {cpu_model()!r}, reference platform {reference_platform()}")
    for c in checks:  # statuses and means; "within" names the largest difference (for tests/benchmark/tolerances)
        print(f"clicks_1m {c.dataset} {c.split}: {c.status}; {c.detail}")
    allowed = ("exact",) if reference_platform() else ("exact", "within")
    assert all(c.status in allowed for c in checks), [(c.split, c.status, c.detail) for c in checks]
    scored = baselines.score(Benchmark(benchmark_root), "clicks_1m", "amazon_movies_tv", "test", options=options)
    assert scored.settings["n_interactions"] == 1_000_000

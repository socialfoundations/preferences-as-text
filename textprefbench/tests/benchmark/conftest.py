"""The fixture of the tests on the real download."""
import pytest

from textprefbench import data


@pytest.fixture(scope="module")
def bench(benchmark_root):
    """The real download (read only)."""
    return data.Benchmark(benchmark_root)

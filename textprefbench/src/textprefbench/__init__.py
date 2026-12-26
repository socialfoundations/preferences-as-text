"""TextPrefBench: download the benchmark, score models of user preferences, and evaluate them.

`import textprefbench` is light: the data layer and the metrics load on first use of their names.
"""
from textprefbench._version import __version__
from textprefbench.datasets import DATASETS, SPLITS

_LAZY = {"load": "textprefbench.data", "Benchmark": "textprefbench.data",
         "evaluate": "textprefbench.metrics", "summarise": "textprefbench.metrics"}
__all__ = ["__version__", "DATASETS", "SPLITS", *_LAZY]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module 'textprefbench' has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(_LAZY[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))

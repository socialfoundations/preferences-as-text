"""Import paths of the paper tests.

The entry points under scripts/ (and its results/, analysis/ and tools/ folders) are scripts, not a package: their
folders go on sys.path so that a test can import one by its file name, as Python does when it runs the script.
"""
import sys
from pathlib import Path

_SCRIPTS_ROOT = Path(__file__).resolve().parent.parent / "scripts"
for _path in [_SCRIPTS_ROOT] + [_SCRIPTS_ROOT / sub for sub in ("results", "analysis", "tools")]:
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

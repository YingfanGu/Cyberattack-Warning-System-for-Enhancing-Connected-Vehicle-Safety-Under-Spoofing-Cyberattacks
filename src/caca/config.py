"""Configuration helpers for locating data and outputs.

Set `CACA_DATA_DIR` and `CACA_OUTPUT_DIR` environment variables to point to
your datasets and output folders. Functions return platform-correct paths
for joining with relative paths.
"""

import os
from pathlib import Path


def data_file(relpath: str) -> str:
    base = os.environ.get("CACA_DATA_DIR", ".")
    return str(Path(base) / relpath)


def out_file(relpath: str) -> str:
    base = os.environ.get("CACA_OUTPUT_DIR", ".")
    return str(Path(base) / relpath)


__all__ = ["data_file", "out_file"]

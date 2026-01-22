"""Programmatic wrapper to run the legacy `2. data_preprocessing.py` script.

This module provides `run_legacy()` which invokes the legacy script as a
subprocess. Importing this module does not execute the legacy code.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Iterable, Optional


def run_legacy(
    script_path: Optional[str] = None,
    python: Optional[str] = None,
    args: Optional[Iterable[str]] = None,
) -> int:
    """Run the legacy `2. data_preprocessing.py` script and return its exit code.

    - `script_path`: path to the legacy script. If not provided, the function
      assumes it lives at the repository root as `2. data_preprocessing.py`.
    - `python`: Python interpreter to use (defaults to `sys.executable`).
    - `args`: iterable of additional CLI args to forward to the legacy script.
    """
    if script_path is None:
        repo_root = os.path.dirname(os.path.dirname(__file__))
        script_path = os.path.join(repo_root, "2. data_preprocessing.py")

    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Legacy script not found: {script_path}")

    python = python or sys.executable
    cmd = [python, script_path]
    if args:
        cmd.extend(list(args))

    env = os.environ.copy()
    env.setdefault("CACA_DATA_DIR", env.get("CACA_DATA_DIR", "."))
    env.setdefault("CACA_OUTPUT_DIR", env.get("CACA_OUTPUT_DIR", "."))

    proc = subprocess.run(cmd, env=env)
    return proc.returncode


__all__ = ["run_legacy"]

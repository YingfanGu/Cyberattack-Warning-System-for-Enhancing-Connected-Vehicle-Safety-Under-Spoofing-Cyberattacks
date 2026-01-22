"""Run the legacy `2. data_preprocessing.py` script as a subprocess.

This helper lets you execute the original script without importing it, so
heavy top-level code doesn't run during imports. It forwards `CACA_DATA_DIR`
and `CACA_OUTPUT_DIR` environment variables to the subprocess.

Usage:
  python scripts/run_legacy_data_preprocessing.py --args "--my-flag value"

The optional `--python` flag can be used to select the interpreter.
"""

import os
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Run legacy 2. data_preprocessing.py script"
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Python interpreter to use"
    )
    parser.add_argument(
        "--args",
        default="",
        help="Additional arguments to forward to the legacy script",
    )
    args = parser.parse_args()

    script_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "2. data_preprocessing.py"
    )
    if not os.path.exists(script_path):
        print("Legacy script not found at", script_path)
        sys.exit(2)

    env = os.environ.copy()
    # Ensure data/output env vars exist (defaults to repo root)
    env.setdefault("CACA_DATA_DIR", env.get("CACA_DATA_DIR", "."))
    env.setdefault("CACA_OUTPUT_DIR", env.get("CACA_OUTPUT_DIR", "."))

    cmd = [args.python, script_path]
    if args.args:
        cmd.extend(args.args.split())

    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, env=env)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()

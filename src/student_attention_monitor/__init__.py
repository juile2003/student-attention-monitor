"""Package entrypoint for running the Student Attention Monitor dashboard."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Launch the Streamlit dashboard application."""
    root_dir = Path(__file__).resolve().parents[2]
    app_path = root_dir / "app.py"
    if not app_path.exists():
        raise FileNotFoundError(f"Could not find Streamlit app entrypoint at {app_path}")

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, cwd=str(root_dir), env=env))

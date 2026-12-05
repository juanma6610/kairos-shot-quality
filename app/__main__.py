"""One command from a clean clone with the kairoskit cache built:

    uv run --group app python -m app

Builds the app's tables if they are missing, then launches Streamlit.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from app.build import Build, build
from app.data import app_dir, missing
from kairoskit.load import season
from kairoskit.paths import cache as locate_cache


def main() -> int:
    if missing():
        s = season(locate_cache())
        build(Build(season=s, out=app_dir()))
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(Path(__file__).with_name("main.py")),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())

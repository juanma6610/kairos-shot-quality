"""Cold start: fetch the dataset if it is not on disk, build the cache, then build the figures.

uv run python scripts/run_all.py
"""

import logging
import runpy
import sys
from pathlib import Path

from kairoskit.convert import convert
from kairoskit.fetch import fetch
from kairoskit.paths import DataNotFoundError, cache, source


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        src = source()
    except DataNotFoundError:
        src = fetch()
    out = cache()
    convert(src, out)
    print(f"cache ready at {out.root}")
    for script in ("shot_selection.py",):
        runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
    # the scripts that import each other run as modules, from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    for module in (
        "shooting_grades",
        "shot_quality_model",
        "shot_creation",
        "points_lost",
        "drive_chain",
        "quality_looks",
    ):
        runpy.run_module(f"scripts.{module}", run_name="__main__")


if __name__ == "__main__":
    main()

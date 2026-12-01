"""Cold start: fetch the dataset if it is not on disk, build the cache, then build the figures.

uv run python scripts/run_all.py
"""

import logging
import runpy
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
    runpy.run_path(
        str(Path(__file__).with_name("shot_selection.py")), run_name="__main__"
    )


if __name__ == "__main__":
    main()

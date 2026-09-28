"""Cold start: fetch the dataset if it is not on disk, then build the cache.

    uv run python scripts/run_all.py
"""

import logging

from acbkit.convert import convert
from acbkit.fetch import fetch
from acbkit.paths import DataNotFoundError, cache, source


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        src = source()
    except DataNotFoundError:
        src = fetch()
    out = cache()
    convert(src, out)
    print(f"cache ready at {out.root}")


if __name__ == "__main__":
    main()

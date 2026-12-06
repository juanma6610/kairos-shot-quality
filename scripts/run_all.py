"""Cold start: fetch the dataset if it is not on disk, build the cache, then run the submission notebook.

The notebook is executed in place, so its saved outputs and the README figures it writes
(`app/assets/figures/`) come from this run.

uv run python scripts/run_all.py
"""

import logging
import subprocess
import sys
from pathlib import Path

from kairoskit.convert import convert
from kairoskit.fetch import fetch
from kairoskit.paths import DataNotFoundError, cache, source

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "submission.ipynb"
log = logging.getLogger("run_all")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        src = source()
    except DataNotFoundError:
        src = fetch()
    out = cache()
    convert(src, out)
    log.info("cache ready at %s", out.root)
    if not NOTEBOOK.exists():
        raise FileNotFoundError(f"no notebook to run: {NOTEBOOK} is missing")
    # from the repo root, so the notebook can `import scripts.*`; no cell timeout, the bootstraps are slow
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=-1",
            str(NOTEBOOK),
        ],
        cwd=ROOT,
        check=True,
    )
    log.info("notebook run: %s", NOTEBOOK)


if __name__ == "__main__":
    main()

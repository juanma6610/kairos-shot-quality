"""Check that the data is what we expect.

Validation, not testing: it needs the real 344 MB and runs inside the pipeline,
where a test runs on fixtures in CI. Returns a report so `fetch` can raise on it
and a test can assert on it.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from acbkit.paths import SourceLayout

__all__ = ["SourceReport", "check_source"]

_LFS_MAGIC = b"version https://git-lfs"
_FRAME_KEYS = {"frameIdx", "gameClock", "period", "homePlayers", "awayPlayers", "ball"}


@dataclass(frozen=True)
class SourceReport:
    root: Path
    games: list[int]
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        if self.ok:
            return f"{len(self.games)} game(s) complete at {self.root}"
        return "; ".join(self.problems)


def is_pointer(path: Path) -> bool:
    """True if this is a 133-byte LFS stub rather than the real file."""
    try:
        with open(path, "rb") as fh:
            return fh.read(len(_LFS_MAGIC)) == _LFS_MAGIC
    except OSError:
        return False


def check_source(layout: SourceLayout, *, games: list[int] | None = None) -> SourceReport:
    """Inspect a checkout without loading it."""
    present = layout.game_ids()
    wanted = sorted(set(games) & set(present)) if games else present
    problems: list[str] = []

    stubs = [g for g in wanted if is_pointer(layout.tracking(g))]
    if stubs:
        problems.append(
            f"{len(stubs)} tracking file(s) are LFS stubs {stubs} — "
            f"run `python -m acbkit.fetch --force`"
        )

    for name, get in (("tracking", layout.tracking), ("events", layout.events),
                      ("metadata", layout.meta)):
        if missing := [g for g in wanted if not get(g).exists()]:
            problems.append(f"{name} missing for {missing}")

    shared = [layout.matches_index(), layout.player_aliases(),
              *(layout.aggregates(k) for k in ("shots", "drives", "picks"))]
    if absent := [p.name for p in shared if not p.exists()]:
        problems.append(f"missing: {', '.join(absent)}")

    usable = [g for g in wanted if g not in stubs and layout.tracking(g).exists()]
    if usable and (problem := _probe(layout.tracking(min(usable)))):
        problems.append(problem)

    return SourceReport(layout.root, wanted, problems)


def _probe(path: Path) -> str | None:
    """Read one frame to catch a format change before the converter does."""
    try:
        with gzip.open(path, "rt") as fh:
            frame = json.loads(fh.readline())
    except (OSError, ValueError) as exc:
        return f"{path.name}: unreadable ({exc})"
    if missing := sorted(_FRAME_KEYS - set(frame)):
        return f"{path.name}: frame missing keys {missing}"
    return None

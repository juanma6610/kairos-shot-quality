"""Check that the data is what we expect.

Validation, not testing: it needs the real 344 MB and runs inside the pipeline,
where a test runs on fixtures in CI. Returns a report so `fetch` can raise on it
and a test can assert on it.

`check_source` inspects the raw checkout before `convert`; `check_cache` inspects
what `convert` wrote, before anything reads it.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from acbkit.load import Tracked
from acbkit.paths import AGGREGATES, CACHE_VERSION, Cache, Source
from acbkit.teamstats import box_score

__all__ = ["CacheReport", "SourceReport", "check_cache", "check_source"]

_LFS_MAGIC = b"version https://git-lfs"
_FRAME_KEYS = {"frameIdx", "gameClock", "period", "homePlayers", "awayPlayers", "ball"}
#: Event tables the library reads back: `convert` stamps frames from the first
#: five, `load` and `teamstats` read the rest.
_EVENT_TABLES = ["possessions", "chances", "touches", "passes", "matchups", "shots", "free_throws",
                 "rebounds", "turnovers", "fouls", "picks"]
#: Columns `convert` stamps that the library relies on. Listed here, not imported:
#: `convert` calls `check_cache`, so this module must not import it.
_FRAME_COLUMNS = ["gameId", "period", "frameIdx", "gameClock", "inPlay", "offTeamId",
                  "possessionId", "chanceId", "ballHandlerId", "ballState", "x", "y"]
_PLAYER_COLUMNS = [*_FRAME_COLUMNS, "teamId", "playerId", "guardingId"]
_BALL_COLUMNS = [*_FRAME_COLUMNS, "z"]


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


def check_source(layout: Source, *, games: list[int] | None = None) -> SourceReport:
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
              *(layout.aggregates(k) for k in AGGREGATES)]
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


@dataclass(frozen=True)
class CacheReport(SourceReport):
    """What `check_cache` found: `ok` when `problems` is empty."""


def check_cache(cache: Cache, *, games: list[int] | None = None) -> CacheReport:
    """Inspect a built cache without loading its tracking.

    `games` limits the per-game file checks to those ids, for a cache built with
    ``convert(games=...)``; the pooled tables are always checked whole.

    Reads file listings, parquet schemas and the small tables only, then checks
    two facts that tie the tables together: each team's points from `shots` and
    `free_throws` equal the final score in `games`, and in every game-half the
    two teams carry opposite orientation signs.
    """
    try:
        found = int(cache.version_file().read_text().strip())
    except (OSError, ValueError):
        return CacheReport(cache.root, [], [
            f"no usable cache at {cache.root} — run `python -m acbkit.convert`"])
    if found != CACHE_VERSION:
        return CacheReport(cache.root, [], [
            f"cache is version {found}, need {CACHE_VERSION} — run `python -m acbkit.convert --force`"])

    shared = [cache.games(), cache.rosters(), cache.players(), cache.orientation(),
              *(cache.aggregates(k) for k in AGGREGATES)]
    if absent := [p.name for p in shared if not p.exists()]:
        return CacheReport(cache.root, [], [
            f"missing: {', '.join(absent)} — run `python -m acbkit.convert --force`"])

    table = pl.read_parquet(cache.games())
    present = table["gameId"].to_list()
    ids = sorted(set(games) & set(present)) if games else sorted(present)
    problems: list[str] = []

    for name, get, columns in (("tracking", cache.tracking, _PLAYER_COLUMNS),
                               ("ball", cache.ball, _BALL_COLUMNS)):
        if missing := [g for g in ids if not get(g).exists()]:
            problems.append(f"{name} missing for {missing}")
        for g in ids:
            if get(g).exists() and (gone := sorted(
                    set(columns) - set(pl.scan_parquet(get(g)).collect_schema().names()))):
                problems.append(f"{name} {g}: columns missing {gone}")
                break                                   # one game names the problem

    if absent := sorted(set(_EVENT_TABLES) - set(cache.event_tables())):
        problems.append(f"event tables missing: {absent}")
        return CacheReport(cache.root, ids, problems)

    if problem := _scores(cache, table):
        problems.append(problem)
    halves = (pl.read_parquet(cache.orientation())
                .group_by("gameId", "period").agg(pl.col("sign").sum()))
    if (bad := halves.filter(pl.col("sign") != 0)).height:
        problems.append(f"orientation: teams share a sign in {bad.height} game-period(s)")

    return CacheReport(cache.root, ids, problems)


def _scores(cache: Cache, games: pl.DataFrame) -> str | None:
    """Points from the events against the final score, or None if all agree."""
    box = box_score(Tracked(cache=cache)).join(games, on="gameId")
    final = (pl.when(pl.col("teamId") == pl.col("homeTeamId"))
               .then("homeScore").otherwise("awayScore"))
    wrong = box.filter(pl.col("pts") != final)["gameId"].unique().sort().to_list()
    if len(box) != 2 * len(games) or wrong:
        return f"points from shots and free throws differ from the final score in games {wrong}"
    return None

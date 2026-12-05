"""Check that the data is what we expect.

Validation, not testing: it needs the real dataset and runs inside the pipeline,
where a test runs on fixtures in CI. Returns a report so `fetch` can raise on it
and a test can assert on it.

`check_source` inspects the raw checkout before `convert`; `check_cache` inspects
what `convert` wrote, against `kairoskit.schema`, before anything reads it.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from kairoskit import schema
from kairoskit.paths import AGGREGATES, CACHE_VERSION, Cache, Source

__all__ = ["CacheReport", "SourceReport", "check_cache", "check_source"]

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
    """True if this is an LFS pointer stub rather than the real file."""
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
            f"run `python -m kairoskit.fetch --force`"
        )

    for name, get in (
        ("tracking", layout.tracking),
        ("events", layout.events),
        ("metadata", layout.meta),
    ):
        if missing := [g for g in wanted if not get(g).exists()]:
            problems.append(f"{name} missing for {missing}")

    shared = [
        layout.matches_index(),
        layout.player_aliases(),
        *(layout.aggregates(k) for k in AGGREGATES),
    ]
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

    Reads file listings, parquet schemas and the small tables only: every table
    must carry the columns the library reads, with the types `convert` writes.
    Then it checks facts that tie the data together: five players a side on every
    frame of the first game present, each team's points from `shots` and `free_throws`
    equal the final score in `games`, and in every game-half the two teams carry
    opposite orientation signs.
    """
    found = cache.version()
    if found is None:
        return CacheReport(
            cache.root,
            [],
            [f"no usable cache at {cache.root} — run `python -m kairoskit.convert`"],
        )
    if found != CACHE_VERSION:
        return CacheReport(
            cache.root,
            [],
            [
                f"cache is version {found}, need {CACHE_VERSION} — run `python -m kairoskit.convert --force`"
            ],
        )

    shared = [
        cache.games(),
        cache.rosters(),
        cache.players(),
        cache.orientation(),
        *(cache.aggregates(k) for k in AGGREGATES),
    ]
    if absent := [p.name for p in shared if not p.exists()]:
        return CacheReport(
            cache.root,
            [],
            [
                f"missing: {', '.join(absent)} — run `python -m kairoskit.convert --force`"
            ],
        )

    table = pl.read_parquet(cache.games())
    present = table["gameId"].to_list()
    ids = sorted(set(games) & set(present)) if games else sorted(present)
    problems: list[str] = []

    for name, path, columns in (
        ("games", cache.games(), schema.GAMES),
        ("rosters", cache.rosters(), schema.ROSTERS),
        ("players", cache.players(), schema.PLAYERS),
        ("orientation", cache.orientation(), schema.ORIENTATION),
    ):
        problems += _schema_problems(name, path, columns)

    for name, get, columns in (
        ("tracking", cache.tracking, schema.PLAYER_FRAMES),
        ("ball", cache.ball, schema.BALL_FRAMES),
    ):
        if missing := [g for g in ids if not get(g).exists()]:
            problems.append(f"{name} missing for {missing}")
        for g in ids:
            if get(g).exists() and (
                found := _schema_problems(f"{name} {g}", get(g), columns)
            ):
                problems += found
                break  # one game names the problem

    if absent := sorted(set(schema.EVENT_TABLES) - set(cache.event_tables())):
        problems.append(f"event tables missing: {absent}")
        return CacheReport(cache.root, ids, problems)
    events = [
        p
        for name, columns in schema.EVENTS.items()
        for p in _schema_problems(name, cache.events(name), columns)
    ]
    if events or any("columns missing" in p or "expected" in p for p in problems):
        return CacheReport(
            cache.root, ids, problems + events
        )  # the checks below read them

    if (first := [g for g in ids if cache.tracking(g).exists()][:1]) and (
        problem := _players_per_side(cache.tracking(first[0]))
    ):
        problems.append(problem)

    if problem := _scores(cache, table):
        problems.append(problem)
    halves = (
        pl.read_parquet(cache.orientation())
        .group_by("gameId", "period")
        .agg(pl.col("sign").sum())
    )
    if (bad := halves.filter(pl.col("sign") != 0)).height:
        problems.append(
            f"orientation: teams share a sign in {bad.height} game-period(s)"
        )

    return CacheReport(cache.root, ids, problems)


def _schema_problems(
    name: str, path: Path, columns: dict[str, pl.DataType]
) -> list[str]:
    """`columns` missing from the parquet at `path`, or of another type.
    Reads the footer only."""
    found = pl.scan_parquet(path).collect_schema()
    problems = []
    if missing := sorted(set(columns) - set(found)):
        problems.append(f"{name}: columns missing {missing}")
    if wrong := [
        f"{c} is {found[c]}, expected {t}"
        for c, t in columns.items()
        if c in found and found[c] != t
    ]:
        problems.append(
            f"{name}: {'; '.join(wrong)} — run `python -m kairoskit.convert --force`"
        )
    return problems


def _players_per_side(path: Path) -> str | None:
    """None if every frame with players has `schema.PER_SIDE` a side."""
    bad = (
        pl.scan_parquet(path)
        .group_by("period", "frameIdx", "teamId")
        .len()
        .filter(pl.col("len") != schema.PER_SIDE)
        .select(pl.len())
        .collect()
        .item()
    )
    return (
        f"{path.name}: {bad} team-frame(s) without {schema.PER_SIDE} players"
        if bad
        else None
    )


def _scores(cache: Cache, games: pl.DataFrame) -> str | None:
    """Points from the events against the final score, or None if all agree."""
    made = pl.col("outcome")
    points = (
        pl.concat(
            [
                pl.scan_parquet(cache.events("shots")).select(
                    "gameId", "offTeamId", pts=made * (2 + pl.col("three"))
                ),
                pl.scan_parquet(cache.events("free_throws")).select(
                    "gameId", "offTeamId", pts=made.cast(pl.Int64)
                ),
            ],
            how="vertical_relaxed",
        )
        .group_by("gameId", teamId="offTeamId")
        .agg(pl.sum("pts"))
    )
    box = points.collect().join(games, on="gameId")
    final = (
        pl.when(pl.col("teamId") == pl.col("homeTeamId"))
        .then("homeScore")
        .otherwise("awayScore")
    )
    wrong = box.filter(pl.col("pts") != final)["gameId"].unique().sort().to_list()
    if len(box) != 2 * len(games) or wrong:
        return f"points from shots and free throws differ from the final score in games {wrong}"
    return None

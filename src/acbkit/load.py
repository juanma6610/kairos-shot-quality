"""Handles over the Parquet cache.

`Season` is an index: it constructs handles, it does not hold them. `Game` is a
handle, not a container — small and always-wanted is eager, big and
always sliced stays lazy. No analysis lives here; that belongs in free functions
that take frames.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import polars as pl

from acbkit.paths import Cache
from acbkit.paths import cache as locate_cache
from acbkit.window import (
    WindowError,
    clock_seconds,
    orient,
    period_seconds,
    window,
    windows,
)

__all__ = ["Aggregates", "Game", "Season", "Tracked", "load_game", "season"]


def _event_path(cache: Cache, table: str):
    """The parquet for one event table, or a KeyError naming the ones that exist."""
    path = cache.events(table)
    if not path.exists():
        raise KeyError(
            f"no event table {table!r}. Available: {cache.event_tables()}")
    return path


def _table_of(cache: Cache, event_id: str) -> str:
    """The table an event id belongs to. Ids are ``{type}-{gameId}-{period}-{n}``."""
    head = event_id.split("-", 1)[0]
    tables = cache.event_tables()
    for candidate in (head + "s", head + "es", head):   # pass->passes, touch->touches
        if candidate in tables:
            return candidate
    raise KeyError(f"unknown event id {event_id!r}. Tables: {tables}")


@dataclass(frozen=True)
class Game:
    """One tracked game.

    `tracking` and `ball` are `LazyFrame`s: a game is 830k player rows and you
    always want a slice. `shots` and `roster` are small and always wanted, so
    they are read eagerly and cached.
    """

    game_id: int
    cache: Cache = field(repr=False)

    # ---------------------------------------------------------------- events

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Every shot event, as delivered.

        Includes attempts where the shooter was fouled and missed, which FIBA
        box scores exclude. See `field_goal_attempts` for the box-score subset.
        """
        return self.events("shots")
    @cached_property
    def field_goal_attempts(self) -> pl.DataFrame:
        """Shots under the FIBA box-score convention: `fouled` attempts removed."""
        return self.shots.filter(~pl.col("fouled"))

    def events(self, table: str) -> pl.DataFrame:
        """Every event of one kind in this game, e.g. ``events("picks")``."""
        return (pl.scan_parquet(_event_path(self.cache, table))
                  .filter(pl.col("gameId") == self.game_id)
                  .collect())

    def event(self, event_id: str) -> dict:
        """One event, as a dict. The id names its own table, so nothing else is needed.

        Ids are ``{type}-{gameId}-{period}-{n}`` and unique across all 20 tables.
        """
        rows = (pl.scan_parquet(_event_path(self.cache, _table_of(self.cache, event_id)))
                  .filter(pl.col("id") == event_id, pl.col("gameId") == self.game_id)
                  .collect())
        if rows.is_empty():
            raise KeyError(f"no event {event_id!r} in game {self.game_id}")
        return rows.row(0, named=True)

    # -------------------------------------------------------------- tracking

    @property
    def tracking(self) -> pl.LazyFrame:
        """One row per player per live frame. Lazy: slice before collecting.
        Attach the ball to player frames: `ballX`, `ballY`, `ballZ`, `ballSpeed`."""
        return pl.scan_parquet(self.cache.tracking(self.game_id)).join(
            pl.scan_parquet(self.cache.ball(self.game_id)).select(
                "gameId", "period", "frameIdx",
                ballX="x", ballY="y", ballZ="z", ballSpeed="speed",
            ),
            on=["gameId", "period", "frameIdx"],
            how="left",
        )
    
    @property
    def ball(self) -> pl.LazyFrame:
        """One row per live frame. Never detected — every position is extrapolated."""
        return pl.scan_parquet(self.cache.ball(self.game_id))

    def event_window(self, event_id: str, *, before: float = 0.0, after: float = 0.0) -> pl.LazyFrame:
        """The frames spanning one event, **oriented**, padded by `before`/`after` seconds.

        Frames carry the attacking team of the possession they fall in; for an event
        that names its own, that one wins. Frames at a period's edge belong to no
        possession and are dropped by `orient`.
        """
        event = self.event(event_id)
        frames = window(self.tracking, event, before=before, after=after)
        if event.get("offTeamId") is not None:
            # The event's own attacking team overrides the frame's, which comes from
            # the possession and is wrong on the frame that ends one.
            frames = frames.with_columns(
                offTeamId=pl.lit(event["offTeamId"], dtype=pl.Int32))
        return orient(frames, self.signs)

    def event_windows(self, events: pl.DataFrame, *, before: float = 0.0,
                      after: float = 0.0, frame: str = "startFrame") -> pl.LazyFrame:
        """The frames around N events of this game, **oriented**, padded by
        `before`/`after` seconds.

        The frames are returned oriented. For the raw camera frame, call
        `acbkit.window.windows` on `tracking` directly.

        Works for every event table. The 16 that carry `offTeamId` use their own;
        the four that do not (`rebounds`, `matchups`, `chance_players`, `timeouts`)
        fall back to the attacking team stamped on each frame at build time.
        """
        return orient(
            windows(self.tracking, events, before=before, after=after, frame=frame),
            self.signs,
        )

    def clock_window(self, period: int, start: str | float,
                     end: str | float) -> pl.LazyFrame:
        """Every frame of `period` between two clock readings, oriented.

        `clock_window(3, "2:30", "1:10")` is the interval from 2:30 to 1:10
        remaining in the third quarter. Readings are as shown on the clock — time
        remaining — so `start` is the larger number; passing them the other way
        round names the same interval and is accepted.

        The frame count is not proportional to the interval. The clock stops on
        27.5% of live frames and up to 1,745 frames share a single `gameClock`
        value, so one clock second can be 25 frames or a few thousand.

        Frames belonging to no possession cannot be oriented and are dropped, which
        hits the edges of a period hard: 93% of frames in the last second of the
        fourth quarter go, and 59% in the first. A clutch window ending at 0:00
        comes back nearly empty. To keep those frames, orient them yourself over
        `window.fill_attacking_team`, which hands each one the nearest possession's
        team — a convention, and explicit at the call site for that reason:

        >>> orient(fill_attacking_team(g.tracking).filter(...), g.signs)

        Raises
        ------
        WindowError
            If a reading is unparseable, or falls outside the period's clock —
            600 s in a quarter, 300 s in an overtime.
        """
        lo, hi = sorted((clock_seconds(start), clock_seconds(end)))
        limit = period_seconds(period)
        if lo < 0.0 or hi > limit:
            raise WindowError(
                f"clock {start!r}..{end!r} reads {lo}..{hi} s, outside period "
                f"{period}, whose clock runs 0..{limit:g} s.")
        return orient(
            self.tracking.filter(pl.col("period") == period,
                                 pl.col("gameClock").is_between(lo, hi)),
            self.signs,
        )

    @cached_property
    def signs(self) -> pl.DataFrame:
        """This game's sign per period per team: two rows per period, always opposite.

        The sign maps tracking's fixed camera frame onto the event frame, where the
        attacked hoop is always at negative x. Derived at build time by
        `acbkit.orientation.build_orientation`; pass it to `acbkit.window.orient`.
        """
        return (pl.scan_parquet(self.cache.orientation())
                  .filter(pl.col("gameId") == self.game_id)
                  .collect())

    # ------------------------------------------------------------------ meta

    @cached_property
    def meta(self) -> dict:
        """The row from `games.parquet`: teams, scores, date."""
        rows = (pl.scan_parquet(self.cache.games())
                  .filter(pl.col("gameId") == self.game_id)
                  .collect())
        if rows.is_empty():
            raise KeyError(f"game {self.game_id} is not in the cache")
        return rows.row(0, named=True)

    @cached_property
    def roster(self) -> pl.DataFrame:
        """Both teams' players, with side and jersey."""
        return (pl.scan_parquet(self.cache.rosters())
                  .filter(pl.col("gameId") == self.game_id)
                  .collect())


@dataclass(frozen=True)
class Tracked:
    """The ten tracked games, pooled — one sample, not ten.

    The point of this handle is the window methods: `event_windows` takes events
    from any of the ten games and returns the frames around all of them in one
    pass, so a modelling table is built once instead of looped over games and
    concatenated. 

    Events are eager — all 20 tables together are 72k rows. `tracking` stays lazy
    at 8.3M player rows.
    """

    cache: Cache = field(repr=False)

    # ---------------------------------------------------------------- events

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Every shot in the ten tracked games, as delivered.

        Includes attempts where the shooter was fouled and missed, which FIBA box
        scores exclude. See `field_goal_attempts` for the box-score subset.
        """
        return self.events("shots")

    @cached_property
    def field_goal_attempts(self) -> pl.DataFrame:
        """Shots under the FIBA box-score convention: `fouled` attempts removed."""
        return self.shots.filter(~pl.col("fouled"))

    def events(self, table: str) -> pl.DataFrame:
        """One event table across all ten games, e.g. ``events("picks")``."""
        return pl.read_parquet(_event_path(self.cache, table))

    # -------------------------------------------------------------- tracking

    @property
    def tracking(self) -> pl.LazyFrame:
        """Every game's player frames, with the ball attached. Lazy: slice first.

        `frameIdx` restarts each period of each game, so it identifies a frame only
        together with `gameId` and `period`. Every join here carries all three.
        """
        return pl.scan_parquet(self.cache.tracking_all()).join(
            pl.scan_parquet(self.cache.ball_all()).select(
                "gameId", "period", "frameIdx",
                ballX="x", ballY="y", ballZ="z", ballSpeed="speed",
            ),
            on=["gameId", "period", "frameIdx"],
            how="left",
        )

    @property
    def ball(self) -> pl.LazyFrame:
        """Every game's ball frames. Never detected — every position is extrapolated."""
        return pl.scan_parquet(self.cache.ball_all())

    # --------------------------------------------------------------- windows

    def event_windows(self, events: pl.DataFrame, *, before: float = 0.0,
                      after: float = 0.0, frame: str = "startFrame") -> pl.LazyFrame:
        """The frames around N events drawn from any of the ten games, **oriented**.

        `events` may mix games freely; both the window join and the sign join key
        on `gameId`, so neither crosses a game boundary.
        """
        return orient(
            windows(self.tracking, events, before=before, after=after, frame=frame),
            self.signs,
        )

    def clock_window(self, period: int, start: str | float,
                     end: str | float) -> pl.LazyFrame:
        """Every frame of `period` between two clock readings, oriented.

        Pooled: the same stretch of clock in all ten games at once, which is
        what a clutch split needs. A clock reading means nothing across games on
        its own, so `period` is required here too.

        `clock_window(3, "2:30", "1:10")` is the interval from 2:30 to 1:10
        remaining in the third quarter. Readings are as shown on the clock — time
        remaining — so `start` is the larger number; passing them the other way
        round names the same interval and is accepted.

        The frame count is not proportional to the interval. The clock stops on
        27.5% of live frames and up to 1,745 frames share a single `gameClock`
        value, so one clock second can be 25 frames or a few thousand.

        Frames belonging to no possession cannot be oriented and are dropped, which
        hits the edges of a period hard: 93% of frames in the last second of the
        fourth quarter go, and 59% in the first. A clutch window ending at 0:00
        comes back nearly empty. To keep those frames, orient them yourself over
        `window.fill_attacking_team`, which hands each one the nearest possession's
        team — a convention, and explicit at the call site for that reason:

        >>> orient(fill_attacking_team(g.tracking).filter(...), g.signs)

        Raises
        ------
        WindowError
            If a reading is unparseable, or falls outside the period's clock —
            600 s in a quarter, 300 s in an overtime.
        """
        lo, hi = sorted((clock_seconds(start), clock_seconds(end)))
        limit = period_seconds(period)
        if lo < 0.0 or hi > limit:
            raise WindowError(
                f"clock {start!r}..{end!r} reads {lo}..{hi} s, outside period "
                f"{period}, whose clock runs 0..{limit:g} s.")
        return orient(
            self.tracking.filter(pl.col("period") == period,
                                 pl.col("gameClock").is_between(lo, hi)),
            self.signs,
        )

    @cached_property
    def signs(self) -> pl.DataFrame:
        """Every game's sign per period per team: two rows per period, always opposite.

        The sign maps tracking's fixed camera frame onto the event frame, where the
        attacked hoop is always at negative x. Pass it to `acbkit.window.orient`,
        which keys on `gameId` and so handles pooled and single-game frames alike.
        """
        return pl.read_parquet(self.cache.orientation())


@dataclass(frozen=True)
class Aggregates:
    """Player-season roll-ups over the 293 games that carry aggregates.

    Eager, unlike `Game.tracking` — each table is a few hundred rows and callers
    always want all of it. Ids are as delivered: the nine aliased players hold a
    row under each of their ids, so resolve against `Season.players` before
    totalling a player. Rows with `team_name == "total"` are season totals for the
    five traded players and double-count if summed alongside their per-team rows.
    """

    cache: Cache = field(repr=False)

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Attempts, makes and points by zone, contest level and shot type.

        `attempts` follows the FIBA box score and excludes attempts missed while
        the shooter was fouled, so it will not reconcile against a count of
        `shots` event rows.
        """
        return pl.read_parquet(self.cache.aggregates("shots"))

    @cached_property
    def drives(self) -> pl.DataFrame:
        """Drive volume and outcomes by category, end type, direction and origin
        zone. `points` excludes free throws, which are broken out separately."""
        return pl.read_parquet(self.cache.aggregates("drives"))

    @cached_property
    def picks(self) -> pl.DataFrame:
        """Pick production as ball-handler and as screener, split by defensive
        coverage and screen location.

        Counts `direct == true` picks only — 22,080 of 42,156 pick events — so a
        raw count of `picks` event rows is roughly double `handler_total_picks`.
        """
        return pl.read_parquet(self.cache.aggregates("picks"))



@dataclass(frozen=True)
class Season:
    """An index over the cache. Constructs handles on demand; holds none."""

    cache: Cache = field(repr=False)

    def __post_init__(self) -> None:
        self.cache.require_current()

    @cached_property
    def games(self) -> pl.DataFrame:
        """One row per tracked game."""
        return pl.read_parquet(self.cache.games())

    @property
    def game_ids(self) -> list[int]:
        return sorted(self.games["gameId"].to_list())

    def game(self, game_id: int) -> Game:
        if game_id not in set(self.game_ids):
            raise KeyError(f"game {game_id} is not tracked. Have: {self.game_ids}")
        return Game(game_id, self.cache)

    @cached_property
    def players(self) -> pl.DataFrame:
        """Every player in the season, tracked or not, with aliases resolved."""
        return pl.read_parquet(self.cache.players())

    @cached_property
    def tracked(self) -> Tracked:
        """The ten tracked games, pooled. A handle, not a frame. See `Tracked`."""
        return Tracked(self.cache)

    @cached_property
    def aggregates(self) -> Aggregates:
        """The player-season roll-ups. A handle, not a frame.

        Named for its coverage: `season.aggregates.shots` is the whole season,
        `season.game(id).shots` is one tracked game. 
        """
        return Aggregates(self.cache)


def season(cache: Cache | None = None) -> Season:
    """The default index: `$ACBKIT_CACHE`, else `./cache`."""
    return Season(cache or locate_cache())


def load_game(game_id: int, cache: Cache | None = None) -> Game:
    """One game, without going through `Season` first."""
    return season(cache).game(game_id)

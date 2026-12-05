"""Handles over the Parquet cache.

`Season` is an index: it constructs handles, it does not hold them. `Game`
is a handle, not a container: small and always wanted is eager, big and
always sliced stays lazy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import polars as pl

from kairoskit.paths import Cache
from kairoskit.paths import cache as locate_cache
from kairoskit.window import (
    FPS,
    WindowError,
    clock_seconds,
    orient,
    period_seconds,
    window,
    windows,
)

__all__ = [
    "TIMELINE_TYPES",
    "Aggregates",
    "Game",
    "Season",
    "Tracked",
    "load_game",
    "season",
]

#: Event tables in `Tracked.timeline`, each with its type and the column naming its
#: main actor. Also the tie order for events starting on the same frame. Left out:
#: touches and dribbles (clutter), possessions and chances (the containers),
#: chance_players (no frame), matchups (assignments, stamped as `guardingId`).
_TIMELINE = {
    "picks": ("pick", "ballhandlerId"),
    "handoffs": ("handoff", "setterId"),
    "off_ball_screens": ("off_ball_screen", "cutterId"),
    "isolations": ("isolation", "ballhandlerId"),
    "posts": ("post", "ballhandlerId"),
    "drives": ("drive", "ballhandlerId"),
    "closeouts": ("closeout", "ballhandlerId"),
    "passes": ("pass", "passerId"),
    "shots": ("shot", "shooterId"),
    "fouls": ("foul", "foulerId"),
    "free_throws": ("free_throw", "shooterId"),
    "rebounds": ("rebound", "rebounderId"),
    "turnovers": ("turnover", "turnedOverId"),
    "timeouts": ("timeout", None),
}
#: The values of `Tracked.timeline`'s `type`, in tie order.
TIMELINE_TYPES = tuple(kind for kind, _ in _TIMELINE.values())
#: Frames an event may start outside its shipped possession or chance and keep it:
#: 10 s. Inbound passes start up to 5 s before theirs (clock stopped), rebounds and
#: timeouts up to 5 s after; the wrong markings sit over 30 s away. Nothing in between.
_ID_SLACK = 10 * FPS


def _event_path(cache: Cache, table: str):
    """The parquet for one event table, or a KeyError naming the ones that exist."""
    path = cache.events(table)
    if not path.exists():
        raise KeyError(f"no event table {table!r}. Available: {cache.event_tables()}")
    return path


def _table_of(cache: Cache, event_id: str) -> str:
    """The table an event id belongs to. Ids are ``{type}-{gameId}-{period}-{n}``."""
    head = event_id.split("-", 1)[0]
    tables = cache.event_tables()
    for typeAction in (head + "s", head + "es", head):  # pass->passes, touch->touches
        if typeAction in tables:
            return typeAction
    raise KeyError(f"unknown event id {event_id!r}. Tables: {tables}")


@dataclass(frozen=True, kw_only=True)
class Tracked:
    """The tracked games, pooled, `Game` narrows it down to one.

    The objective of this handle is to be able to model
    simulataneously all tracked games instead of looping over games and
    concatenating.

    Events are eager. `tracking` stays lazy.
    """

    cache: Cache = field(repr=False)

    def _scope(self, frames: pl.LazyFrame) -> pl.LazyFrame:
        """Narrow any table to the games this handle covers: all of them here."""
        return frames

    # ---------------------------------------------------------------- events

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Every shot in the games this handle covers, as delivered.

        Includes attempts where the shooter was fouled and missed, which FIBA box
        scores exclude. See `field_goal_attempts` for the box-score subset.
        """
        return self.events("shots")

    @cached_property
    def field_goal_attempts(self) -> pl.DataFrame:
        """Shots under the FIBA box-score convention: `fouled` missed attempts removed."""
        return self.shots.filter(~pl.col("fouled") | pl.col("outcome"))

    def events(self, table: str) -> pl.DataFrame:
        """One event table across the games this handle covers, e.g. ``events("picks")``."""
        return self._scope(pl.scan_parquet(_event_path(self.cache, table))).collect()

    @cached_property
    def timeline(self) -> pl.DataFrame:
        """Every event in the games this handle covers, in the order it happened.

        One row per event: `id`, `type` (an Enum of `TIMELINE_TYPES`), `gameId`,
        `period`, `startFrame`, `endFrame`, `playerId` (the main actor: shooter,
        passer, ball handler...; null for timeouts), `possessionId`, `chanceId` and
        `offTeamId`. Details stay in each table, one join on `id` away:
        ``timeline.join(game.events("picks"), on="id")``.

        Built from whichever of those tables the cache holds. Ordered by frame,
        which events and tracking share at 25 Hz; ties go by
        `TIMELINE_TYPES` (a shot before its foul, a foul before its free throws),
        then `endFrame`.

        `possessionId` and `chanceId` are the shipped ones unless the event starts
        more than `_ID_SLACK` outside its shipped possession; then both are the ones
        tracking carries on its frame (the chance null if the frame lies between
        chances). `offTeamId` is the possession's.
        """
        keys = ["gameId", "period"]
        available = self.cache.event_tables()
        rows = pl.concat(
            [
                self.events(table).select(
                    "id",
                    "gameId",
                    "period",
                    "startFrame",
                    "endFrame",
                    type=pl.lit(kind, dtype=pl.Enum(TIMELINE_TYPES)),
                    playerId=pl.col(actor) if actor else pl.lit(None, pl.Int32),
                    shippedPossession="possessionId",
                    shippedChance="chanceId",
                )
                for table, (kind, actor) in _TIMELINE.items()
                if table in available
            ]
        )
        frames = (
            self._scope(pl.scan_parquet(self.cache.ball_all()))
            .select(
                *keys,
                startFrame="frameIdx",
                framePossession="possessionId",
                frameChance="chanceId",
                frameTeam="offTeamId",
            )
            .collect()
        )
        possessions = self.events("possessions").select(
            shippedPossession="id",
            pStart="startFrame",
            pEnd="endFrame",
            shippedTeam="offTeamId",
        )
        moved = ~pl.col("startFrame").is_between(
            pl.col("pStart") - _ID_SLACK, pl.col("pEnd") + _ID_SLACK
        )
        return (
            rows.join(frames, on=[*keys, "startFrame"], how="left")
            .join(possessions, on="shippedPossession", how="left")
            .with_columns(
                possessionId=pl.when(moved)
                .then("framePossession")
                .otherwise("shippedPossession"),
                chanceId=pl.when(moved).then("frameChance").otherwise("shippedChance"),
                offTeamId=pl.when(moved).then("frameTeam").otherwise("shippedTeam"),
            )
            .select(
                "id",
                "type",
                *keys,
                "startFrame",
                "endFrame",
                "playerId",
                "possessionId",
                "chanceId",
                "offTeamId",
            )
            .sort(*keys, "startFrame", "type", "endFrame", "id")
        )

    # -------------------------------------------------------------- tracking

    @property
    def tracking(self) -> pl.LazyFrame:
        """Player frames, one row per player per court frame, with the ball attached
        as `ballX`, `ballY`, `ballZ`, `ballSpeed`. Lazy: slice first.

        `frameIdx` restarts each period of each game, so it identifies a frame only
        together with `gameId` and `period`. Every join here carries all three.
        """
        return self._scope(pl.scan_parquet(self.cache.tracking_all())).join(
            self.ball.select(
                "gameId",
                "period",
                "frameIdx",
                ballX="x",
                ballY="y",
                ballZ="z",
                ballSpeed="speed",
            ),
            on=["gameId", "period", "frameIdx"],
            how="left",
        )

    @property
    def ball(self) -> pl.LazyFrame:
        """Ball frames, one row per court frame. Never detected — every position
        is extrapolated."""
        return self._scope(pl.scan_parquet(self.cache.ball_all()))

    # --------------------------------------------------------------- windows

    def event_windows(
        self,
        events: pl.DataFrame,
        *,
        before: float = 0.0,
        after: float = 0.0,
        frame: str | None = "startFrame",
    ) -> pl.LazyFrame:
        """The frames around N events from the games this handle covers, **oriented**.

        `events` may mix games freely; both the window join and the sign join key
        on `gameId`, so neither crosses a game boundary. Frames in no possession,
        at a period's edges, are dropped by `orient`; its docstring says how to
        keep them.
        """
        return orient(
            windows(self.tracking, events, before=before, after=after, frame=frame),
            self.signs,
        )

    def clock_window(
        self, period: int, start: str | float, end: str | float
    ) -> pl.LazyFrame:
        """Every frame of `period` between two clock readings, oriented.

        On the pooled handle, the same stretch of clock in every game at once,
        which is what a clutch split needs. A clock reading means nothing without
        its period, so `period` is always required.

        `clock_window(3, "2:30", "1:10")` is the interval from 2:30 to 1:10
        remaining in the third quarter. Readings are as shown on the clock — time
        remaining — so `start` is the larger number; passing them the other way
        round names the same interval and is accepted. Frames in no possession,
        at a period's edges, are dropped by `orient` — nearly all of a quarter's
        last second; its docstring says how to keep them.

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
                f"{period}, whose clock runs 0..{limit:g} s."
            )
        return orient(
            self.tracking.filter(
                pl.col("period") == period, pl.col("gameClock").is_between(lo, hi)
            ),
            self.signs,
        )

    @cached_property
    def signs(self) -> pl.DataFrame:
        """Each game's sign per period per team: two rows per period, always opposite.

        The sign maps tracking's fixed camera frame onto the event frame, where the
        attacked hoop is always at negative x. Pass it to `kairoskit.window.orient`,
        which keys on `gameId` and so handles pooled and single-game frames alike.
        """
        return self._scope(pl.scan_parquet(self.cache.orientation())).collect()


@dataclass(frozen=True, kw_only=True)
class Game(Tracked):
    """One tracked game: `Tracked` narrowed to `game_id`, plus what only a single
    game has — one event by id, its metadata and roster.

    `tracking` and `ball` are `LazyFrame`s: a game is hundreds of thousands of player rows and you
    always want a slice. `shots` and `roster` are small and always wanted, so
    they are read eagerly and cached.
    """

    game_id: int

    def _scope(self, frames: pl.LazyFrame) -> pl.LazyFrame:
        return frames.filter(pl.col("gameId") == self.game_id)

    def event(self, event_id: str) -> dict:
        """One event, as a dict. The id names its own table, so nothing else is needed.

        Ids are ``{type}-{gameId}-{period}-{n}`` and unique across tables.
        """
        path = _event_path(self.cache, _table_of(self.cache, event_id))
        rows = (
            self._scope(pl.scan_parquet(path))
            .filter(pl.col("id") == event_id)
            .collect()
        )
        if rows.is_empty():
            raise KeyError(f"no event {event_id!r} in game {self.game_id}")
        return rows.row(0, named=True)

    def event_window(
        self, event_id: str, *, before: float = 0.0, after: float = 0.0
    ) -> pl.LazyFrame:
        """The frames spanning one event, **oriented**, padded by `before`/`after` seconds.

        Frames carry the attacking team of the possession they fall in; for an event
        that names its own, that one wins. Frames at a period's edge belong to no
        possession and are dropped by `orient`; its docstring says how to keep them.
        """
        return orient(
            window(self.tracking, self.event(event_id), before=before, after=after),
            self.signs,
        )

    # ------------------------------------------------------------------ meta

    @cached_property
    def meta(self) -> dict:
        """The row from `games.parquet`: teams, scores, date."""
        rows = self._scope(pl.scan_parquet(self.cache.games())).collect()
        if rows.is_empty():
            raise KeyError(f"game {self.game_id} is not in the cache")
        return rows.row(0, named=True)

    @cached_property
    def roster(self) -> pl.DataFrame:
        """Both teams' players, with side and jersey."""
        return self._scope(pl.scan_parquet(self.cache.rosters())).collect()


@dataclass(frozen=True)
class Aggregates:
    """Player season roll-ups over the games that carry aggregates.

    Eager, unlike `Game.tracking` — each table is a few hundred rows and callers
    always want all of it. Ids are as delivered: an aliased player holds a
    row under each of their ids, so resolve against `Season.players` before
    totalling a player. Rows with `team_name == "total"` are season totals for
    traded players and double-count if summed alongside their per-team rows.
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

        Counts `direct == true` picks only, so it will not reconcile against a raw
        count of `picks` event rows, which includes the indirect ones.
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
        return Game(game_id=game_id, cache=self.cache)

    @cached_property
    def players(self) -> pl.DataFrame:
        """Every player in the season, tracked or not, with aliases resolved."""
        return pl.read_parquet(self.cache.players())

    @cached_property
    def tracked(self) -> Tracked:
        """The tracked games, pooled. A handle, not a frame. See `Tracked`."""
        return Tracked(cache=self.cache)

    @cached_property
    def aggregates(self) -> Aggregates:
        """The player-season roll-ups. A handle, not a frame.

        Named for its coverage: `season.aggregates.shots` is the whole season,
        `season.game(id).shots` is one tracked game.
        """
        return Aggregates(self.cache)


def season(cache: Cache | None = None) -> Season:
    """The default index: `$KAIROSKIT_CACHE`, else `./cache`."""
    return Season(cache or locate_cache())


def load_game(game_id: int, cache: Cache | None = None) -> Game:
    """One game, without going through `Season` first."""
    return season(cache).game(game_id)

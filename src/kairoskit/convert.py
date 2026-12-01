"""Build the Parquet cache from the downloaded dataset. `python -m kairoskit.convert`."""

import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from kairoskit.orientation import build_orientation
from kairoskit.paths import AGGREGATES, CACHE_VERSION, Cache, CacheError, Source
from kairoskit.schema import BALL_STATES
from kairoskit.validate import check_cache
from kairoskit.window import stamp_spans

# Raw tracking JSON, one line per frame: x/y/z for every player and the ball.
BALL = pl.Struct(
    {
        "xyz": pl.List(pl.Float64),
        "speed": pl.Float64,
        "isDetected": pl.Float64,
        "predError": pl.Float64,
    }
)
PLAYER = pl.Struct(
    {
        "xyz": pl.List(pl.Float64),
        "speed": pl.Float64,
        "jersey": pl.String,
        "playerId": pl.Int64,
        "isDetected": pl.Int64,
        "predError": pl.Float64,
    }
)

RAW_TRACKING_SCHEMA = {
    "shotClock": pl.Float64,
    "gameClock": pl.Float64,
    "ball": BALL,
    "homePlayers": pl.List(PLAYER),
    "awayPlayers": pl.List(PLAYER),
}

FRAME_COLUMNS = [
    "period",
    "frameIdx",
    "wallClock",
    "gameClock",
    "shotClock",
    "gameClockStopped",
    "inPlay",
    "offTeamId",
    "possessionId",
    "chanceId",
    "ballHandlerId",
    "ballDefenderId",
    "ballState",
]


def convert(
    source: Source, cache: Cache, *, games=None, force=False, verify=True
) -> None:
    """Build the cache from `source`, rebuilding only what is stale.

    Events, games, rosters, players and orientation are pooled over every game,
    so they are always rebuilt. Tracking is rebuilt for `games` (default: all)
    when older than its source files, aggregates likewise; `force` rebuilds both
    regardless, as does a cache stamped with another `CACHE_VERSION`.

    `verify` runs `check_cache` on the result and raises `CacheError` if it fails,
    removing the version stamp so nothing reads the cache until it is rebuilt."""
    cache.ensure()
    rebuild = (
        force or cache.version() != CACHE_VERSION
    )  # None: no cache yet, or a bad stamp
    all_ids = source.game_ids()
    _convert_events(source, cache, all_ids)
    for game_id in games or all_ids:
        out = cache.tracking(game_id)
        if (
            rebuild
            or _stale(out, source.tracking(game_id))
            or _stale(out, source.events(game_id))
        ):
            _convert_tracking(source, cache, game_id)
    _convert_meta(source, cache, all_ids)
    _convert_aggregates(source, cache, force=rebuild)
    build_orientation(cache)
    cache.version_file().write_text(str(CACHE_VERSION))
    if verify and not (report := check_cache(cache, games=games)).ok:
        cache.version_file().unlink()
        raise CacheError(f"{report} — run `python -m kairoskit.convert --force`")


def _convert_tracking(source: Source, cache: Cache, game_id: int) -> None:
    """Write one game's tracking as two Parquet tables.

    `tracking/{id}.parquet` holds one row per player per live frame;
    `ball/{id}.parquet` holds one row per live frame for the ball.
    """
    live = pl.scan_ndjson(
        source.tracking(game_id), schema_overrides=RAW_TRACKING_SCHEMA
    ).filter(pl.col("homePlayers").list.len() > 0)  # frames with no players on court
    live = live.with_columns(
        period=pl.col("period").cast(pl.Int8),
        frameIdx=pl.col("frameIdx").cast(pl.Int32),
    )
    live = _with_in_play(live)
    live = _with_attacking_team(live, cache, game_id)
    live = _with_chance(live, cache, game_id)
    live = _with_ball_handler(live, cache, game_id)
    live = _with_ball_state(live, cache, game_id)
    # Parsed and stamped once, then shared: two sinks over the lazy plan would
    # each re-read the JSON and redo every join.
    live = live.sort("period", "frameIdx").collect().lazy()
    frame = _frame_columns(game_id)
    # `side` is home/away; `teamId` is what events speak in. Carrying both makes
    # a tracking row self-describing, so nothing downstream needs the roster to
    # tell offence from defence.
    meta = json.loads(source.meta(game_id).read_text())
    home_id, away_id = meta["homeTeam"]["teamId"], meta["awayTeam"]["teamId"]

    players = (
        live.unpivot(
            index=FRAME_COLUMNS,
            on=["homePlayers", "awayPlayers"],
            variable_name="side",
            value_name="player",
        )
        .with_columns(
            side=pl.col("side").replace_strict(
                {"homePlayers": "home", "awayPlayers": "away"},
                return_dtype=pl.Categorical,
            )
        )
        .explode("player", empty_as_null=False)
        .unnest("player")
        .select(
            **frame,
            side=pl.col("side"),
            teamId=pl.when(pl.col("side") == "home")
            .then(pl.lit(home_id))
            .otherwise(pl.lit(away_id))
            .cast(pl.Int32),
            playerId=pl.col("playerId").cast(pl.Int32),
            jersey=pl.col("jersey").cast(pl.Categorical),
            x=pl.col("xyz").list.get(0).cast(pl.Float32),
            y=pl.col("xyz").list.get(1).cast(pl.Float32),
            speed=pl.col("speed").cast(pl.Float32),
            isDetected=pl.col("isDetected").cast(pl.Boolean),
            predError=pl.col("predError").cast(pl.Float32),
        )
    )
    players = _with_guarding(players, cache, game_id).sort(
        "period", "frameIdx", "side", "playerId"
    )

    field = pl.col("ball").struct.field
    xyz = field("xyz")
    ball = live.select(
        **frame,
        x=xyz.list.get(0).cast(pl.Float32),
        y=xyz.list.get(1).cast(pl.Float32),
        z=xyz.list.get(2).cast(pl.Float32),
        speed=field("speed").cast(pl.Float32),
        isDetected=field("isDetected").cast(pl.Boolean),
        predError=field("predError").cast(pl.Float32),
    ).sort("period", "frameIdx")

    players.sink_parquet(cache.tracking(game_id), compression="zstd", statistics=True)
    ball.sink_parquet(cache.ball(game_id), compression="zstd", statistics=True)


def _with_in_play(frames: pl.LazyFrame) -> pl.LazyFrame:
    """Add `inPlay`: the game clock ticked into this frame, so the ball is live.

    The first frame after a gap has no tick to read, so it is not in play.
    """
    return frames.sort("period", "frameIdx").with_columns(
        inPlay=((pl.col("gameClock").diff() != 0) & (pl.col("frameIdx").diff() == 1))
        .over("period")
        .fill_null(False)
    )


def _with_attacking_team(
    frames: pl.LazyFrame, cache: Cache, game_id: int
) -> pl.LazyFrame:
    """Add `offTeamId` and `possessionId`: which team was attacking on each frame,
    and in which possession, null where none was.

    Orientation is a property of a possession, not of a frame, so the sign can only
    be applied once a frame knows its possession. Stamping it here means
    `kairoskit.window.orient` works on raw tracking and every event table can be
    windowed.

    Possessions are contiguous within a period and `endFrame` is the next
    possession's `startFrame`, so the span is half-open: a boundary frame belongs
    to the possession that begins there. Frames before a period's first
    possession and after its last come back null — no team is attacking.
    """
    possessions = _game_spans(
        cache, "possessions", game_id, offTeamId="offTeamId", possessionId="id"
    )
    return stamp_spans(frames, possessions, closed="left")


def _with_chance(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `chanceId`: the chance each frame falls in, null between chances.

    Half-open like possessions, but not contiguous. A frame's chance always
    belongs to its possession.
    """
    chances = _game_spans(cache, "chances", game_id, chanceId="id")
    return stamp_spans(frames, chances, closed="left")


def _with_ball_handler(
    frames: pl.LazyFrame, cache: Cache, game_id: int
) -> pl.LazyFrame:
    """Add `ballHandlerId` and `ballDefenderId`: who held the ball, and who guarded
    them, on each frame — null while the ball is in the air.

    From SkillCorner's `touches`, not from the player nearest the ball.
    Touches never overlap and a touch's `endFrame` is
    its last held frame.
    """
    touches = _game_spans(
        cache, "touches", game_id, ballHandlerId="playerId", ballDefenderId="defenderId"
    )
    return stamp_spans(frames, touches, closed="both")


def _with_ball_state(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `ballState`, one of `BALL_STATES`: `held` while someone holds it
    (`ballHandlerId`), else `pass` or `shot` while one is in the air, else `loose`
    — loose balls, and a dead ball while the clock is stopped.

    Passes and shots span release to arrival; passes never overlap each other,
    shots can (tip-ins), and the later start wins. A held frame inside a pass or
    shot span (at release and catch) is held.
    Needs `ballHandlerId`, so runs after `_with_ball_handler`.
    """
    in_air = pl.concat(
        [
            _game_spans(cache, table, game_id, inAir=pl.lit(state)).filter(
                pl.col("endFrame").is_not_null()
            )
            for table, state in (("passes", "pass"), ("shots", "shot"))
        ]
    )
    return (
        stamp_spans(frames, in_air, closed="both")
        .with_columns(
            ballState=pl.when(pl.col("ballHandlerId").is_not_null())
            .then(pl.lit("held"))
            .otherwise(pl.col("inAir").fill_null("loose"))
            .cast(pl.Enum(BALL_STATES))
        )
        .drop("inAir")
    )


def _with_guarding(players: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `guardingId`: the attacker a defender is assigned to, from `matchups`.

    A fact about one player, not one frame, so it is stamped on the player rows.
    Only defenders get one: a defender guards one attacker at a time, while an
    attacker can have two defenders. Group by `guardingId` for the attacker's side.

    Spans are closed. At a switch the next matchup often starts on the frame the
    last one ends, and some overlap it briefly, onto a different attacker. The
    as-of join takes the latest span to start, so the new assignment wins: a
    switch takes effect when its matchup begins. Defender-frames with no matchup
    stay null.

    A matchup can outlast its possession by a few frames, which would give an
    attacker a `guardingId`. The frame's own `offTeamId` decides, so those are
    blanked.
    """
    matchups = _game_spans(
        cache, "matchups", game_id, playerId="defPlayerId", guardingId="offPlayerId"
    )
    return stamp_spans(
        players, matchups, closed="both", by=("period", "playerId")
    ).with_columns(
        guardingId=pl.when(pl.col("teamId") == pl.col("offTeamId"))
        .then(None)
        .otherwise(pl.col("guardingId"))
    )


def _game_spans(
    cache: Cache, table: str, game_id: int, **columns: str | pl.Expr
) -> pl.LazyFrame:
    """One game's spans from a cached event table, ready for `stamp_spans`:
    `period`, `startFrame`, `endFrame` and `columns` (new name -> source column).
    """
    return (
        pl.scan_parquet(cache.events(table))
        .filter(pl.col("gameId") == game_id)
        .select("period", "startFrame", "endFrame", **columns)
    )


def _convert_events(source: Source, cache: Cache, ids: list[int]) -> None:
    """Write one Parquet file per event table, pooling every game's rows
    (`events/shots.parquet`, `events/fouls.parquet`, ...)."""
    tables: dict[str, list[pl.DataFrame]] = defaultdict(list)
    for game_id in ids:
        game_events = json.loads(source.events(game_id).read_text())
        for name, rows in game_events.items():
            if rows:  # some games have no posts/timeouts
                tables[name].append(
                    pl.DataFrame(rows, infer_schema_length=None, strict=False)
                )
    event_tables = {
        name: _typed_keys(_normalise_frames(pl.concat(frames, how="diagonal_relaxed")))
        for name, frames in tables.items()
    }
    event_tables["possessions"] = _extend_empty_possessions(
        event_tables["possessions"], event_tables["chances"]
    )
    for name, df in event_tables.items():
        df.write_parquet(cache.events(name), compression="zstd", statistics=True)


def _extend_empty_possessions(
    possessions: pl.DataFrame, chances: pl.DataFrame
) -> pl.DataFrame:
    """End a zero-length possession where its last chance ends.

    Some possessions ship ``startFrame == endFrame``, mostly a period's last,
    yet their chances run on: frames, shots included, that half-open stamping
    would leave with no attacking team. The possession's own `offTeamId`
    is known, so stamping it is data, not the `fill_attacking_team` convention.
    Capped at the next possession's `startFrame` so possessions stay contiguous and
    never overlap; one whose chances are zero-length too stays as shipped.
    """
    last_chance = chances.group_by("possessionId").agg(
        chanceEnd=pl.col("endFrame").max()
    )
    next_start = (
        pl.col("startFrame")
        .shift(-1)
        .over("gameId", "period", order_by=["startFrame", "endFrame"])
    )
    return (
        possessions.join(last_chance, left_on="id", right_on="possessionId", how="left")
        .with_columns(
            endFrame=pl.when(pl.col("startFrame") == pl.col("endFrame"))
            .then(pl.max_horizontal("endFrame", "chanceEnd"))
            .otherwise("endFrame")
        )
        .with_columns(endFrame=pl.min_horizontal("endFrame", next_start))
        .drop("chanceEnd")
    )


def _normalise_frames(df: pl.DataFrame) -> pl.DataFrame:
    """Give every event table the same span: `startFrame` and `endFrame`.

    Instantaneous events ship a single `frame` and get ``startFrame == endFrame``;
    padding one is the caller's choice, not the cache's. Extended events already
    carry the span. A third frame (`touchFrame`, `frontcourtFrame`) is an
    annotation inside the span, not a competing one, so it is left as delivered.
    `chance_players` ships no frame at all — a dimension table, not an event —
    and passes through untouched.
    """
    if "frame" in df.columns:
        df = df.with_columns(startFrame="frame", endFrame="frame").drop("frame")
    if "startFrame" not in df.columns:
        return df
    return df.with_columns(pl.col("startFrame", "endFrame").cast(pl.Int32))


def _typed_keys[F: (pl.DataFrame, pl.LazyFrame)](df: F) -> F:
    """One type per key across the cache, as tracking stores them, so joins never
    widen: every integer `…Id` (`gameId` included) Int32, `period` Int8. The
    strict cast raises rather than wrap if an id ever won't fit."""
    schema = df.collect_schema()
    ids = [c for c, t in schema.items() if c.endswith("Id") and t.is_integer()]
    return df.with_columns(
        *(pl.col(c).cast(pl.Int32) for c in ids),
        *([pl.col("period").cast(pl.Int8)] if "period" in schema else []),
    )


def _convert_meta(source: Source, cache: Cache, ids: list[int]) -> None:
    """Write `games`, `rosters` (tracked games) and `players` (everyone in the
    tracked games or the season aggregates, aliases merged)."""
    games = (
        pl.read_json(source.matches_index())
        .filter(pl.col("id").is_in(ids))
        .select(  # matches.json ships snake_case
            gameId="id",
            dateTime="date_time",
            homeTeamId=pl.col("home_team").struct.field("id"),
            homeTeamName=pl.col("home_team").struct.field("name"),
            awayTeamId=pl.col("away_team").struct.field("id"),
            awayTeamName=pl.col("away_team").struct.field("name"),
            homeScore="home_score",
            awayScore="away_score",
            competitionId="competition_id",
            competitionName="competition_name",
            competitionEditionId="competition_edition_id",
            seasonId="season_id",
            season="season",
            status="status",
        )
    )

    rosters = (
        pl.scan_ndjson([source.meta(g) for g in ids])
        .unpivot(
            index="gameId",
            on=["homeTeam", "awayTeam"],
            variable_name="side",
            value_name="team",
        )
        .with_columns(side=pl.col("side").str.replace("Team", ""))
        .unnest("team")
        .explode("players", empty_as_null=False)
        .unnest("players")
        .select(
            gameId=pl.col("gameId"),
            side=pl.col("side"),
            teamId=pl.col("teamId"),
            playerId=pl.col("playerId"),
            jersey=pl.col("jersey"),
            name=pl.concat_str(["firstName", "lastName"], separator=" "),
        )
    )

    from_rosters = rosters.select("playerId", "name", tracked=pl.lit(True))

    from_aggs = pl.concat(
        [
            pl.scan_csv(p, infer_schema_length=None).select(
                playerId=pl.col("player_id"),
                name=pl.col("player_name"),
                tracked=pl.lit(False),
            )
            for p in (source.aggregates(k) for k in AGGREGATES)
        ]
    )

    aliases = pl.scan_csv(source.player_aliases()).select(
        playerId=pl.col("player_id"),
        canonicalId=pl.col("canonical_player_id"),
        canonicalName=pl.col("canonical_player_name"),
    )

    players = (
        pl.concat([from_rosters, from_aggs])
        .group_by("playerId")
        .agg(
            name=pl.col("name").first(),
            tracked=pl.col("tracked").any(),  # True wins, whatever the order
        )
        .join(aliases, on="playerId", how="left")
        .select(
            "playerId",
            "tracked",
            canonicalId=pl.coalesce("canonicalId", "playerId"),
            name=pl.coalesce("canonicalName", "name"),
        )
    )

    _typed_keys(games).write_parquet(cache.games(), compression="zstd")
    _typed_keys(rosters).sink_parquet(cache.rosters(), compression="zstd")
    _typed_keys(players).sink_parquet(cache.players(), compression="zstd")


def _convert_aggregates(source: Source, cache: Cache, *, force: bool = False) -> None:
    """Write the season aggregates (shots, drives, picks) as separate Parquet files."""
    for kind in AGGREGATES:
        out = cache.aggregates(kind)
        if not force and not _stale(out, source.aggregates(kind)):
            continue
        pl.scan_csv(source.aggregates(kind)).sink_parquet(
            out, compression="zstd", statistics=True
        )


def _stale(cache_path: Path, source_path: Path) -> bool:
    """True if the cache file is missing or older than the file it came from."""
    return (
        not cache_path.exists()
        or cache_path.stat().st_mtime < source_path.stat().st_mtime
    )


def _frame_columns(game_id: int) -> dict[str, pl.Expr]:
    """One value per frame, shared by every row of it: identity, clocks and the
    stamped frame facts. Both tracking tables carry them."""
    return {
        "gameId": pl.lit(game_id, dtype=pl.Int32),
        **{c: pl.col(c) for c in FRAME_COLUMNS},
        "wallClock": pl.col("wallClock").cast(pl.Int32),
        "gameClock": pl.col("gameClock").cast(pl.Float32),
        "shotClock": pl.col("shotClock").cast(pl.Float32),
    }


def main(argv: list[str] | None = None) -> int:
    """Thin CLI: parse, call the library, print. `python -m kairoskit.convert`."""
    import argparse

    from kairoskit.paths import DataNotFoundError, cache, source

    parser = argparse.ArgumentParser(
        description="Convert the ACB open dataset to Parquet."
    )
    parser.add_argument(
        "--source", help="opendata-basketball checkout; default: auto-locate"
    )
    parser.add_argument(
        "--cache", help="cache directory; default: $kairoskit_CACHE or ./cache"
    )
    parser.add_argument("--games", nargs="*", type=int)
    parser.add_argument(
        "--force", action="store_true", help="rewrite tracking even if fresh"
    )
    args = parser.parse_args(argv)

    try:
        src = source(args.source)
    except DataNotFoundError as exc:
        print(f"error: {exc}")
        return 1
    dest = cache(args.cache)
    convert(src, dest, games=args.games, force=args.force)
    print(dest.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

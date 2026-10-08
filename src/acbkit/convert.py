"""Converts the downloaded files into parquet format and has them in the cache ready for fast reads"""

import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from acbkit.orientation import build_orientation
from acbkit.paths import AGGREGATES, CACHE_VERSION, Cache, CacheError, Source
from acbkit.validate import check_cache

##Schema of the tracking data, x/y/z coordinates for every player and the ball, frame by frame.
F = pl.Float64
BALL   = pl.Struct({"xyz": pl.List(F), "speed": F, "isDetected": F, "predError": F})
PLAYER = pl.Struct({"xyz": pl.List(F), "speed": F, "jersey": pl.String,
                    "playerId": pl.Int64, "isDetected": pl.Int64, "predError": F})

SCHEMA = {"shotClock": F, "gameClock": F, "ball": BALL,
          "homePlayers": pl.List(PLAYER), "awayPlayers": pl.List(PLAYER)}

FRAME_COLUMNS = ["frameIdx", "period", "wallClock", "gameClock", "shotClock", "gameClockStopped",
          "inPlay", "offTeamId", "possessionId", "chanceId", "ballHandlerId", "ballDefenderId",
          "ballState"]

#: What the ball is doing on a frame, stamped as `ballState`.
BALL_STATES = ("held", "pass", "shot", "loose")

def convert(source: Source, cache: Cache, *, games=None, force=False, verify=True) -> None:
    """Converts data into parquet schema, you can pass specific games to convert
    or if not it converts all, force makes tracking get processed.

    `verify` runs `check_cache` on the result and raises `CacheError` if it fails,
    removing the version stamp so nothing reads the cache until it is rebuilt."""
    cache.ensure()
    # A cache built by another version is rebuilt fully.
    try:
        force = force or int(cache.version_file().read_text()) != CACHE_VERSION
    except (OSError, ValueError):                         # no cache yet, or a bad stamp
        force = True
    all_ids =source.game_ids()
    # Events first: `_convert_tracking` reads events tables from cache to stamp frames with
    # `offTeamId`, `possessionId`, `chanceId`, `ballHandlerId`, `ballDefenderId`, `ballState`, `guardingId`.
    _convert_events(source, cache, all_ids)               # pooled, per table
    for game_id in games or all_ids:
        out = cache.tracking(game_id)
        if (force or _stale(out, source.tracking(game_id))
                  or _stale(out, source.events(game_id))):
            _convert_tracking(source, cache, game_id)
    _convert_meta(source, cache, all_ids)
    _convert_aggregates(source, cache, force=force)
    build_orientation(cache)
    cache.version_file().write_text(str(CACHE_VERSION))
    if verify and not (report := check_cache(cache, games=games)).ok:
        cache.version_file().unlink()
        raise CacheError(f"{report} — run `python -m acbkit.convert --force`")


def _convert_tracking(source: Source, cache: Cache, game_id: int) -> None:
    """Write one game's tracking as two Parquet tables.
 
    `tracking/{id}.parquet` holds one row per player per live frame;
    `ball/{id}.parquet` holds one row per live frame for the ball. 
    """
    live = (pl.scan_ndjson(source.tracking(game_id), schema_overrides=SCHEMA)
              .filter(pl.col("homePlayers").list.len() > 0)) #Remove dead ball situations
    # Facts about a frame, the same for all ten players and the ball: stamped once
    # per frame, before the players are split out, so both tables carry them.
    live = live.with_columns(period=pl.col("period").cast(pl.Int8),
                             frameIdx=pl.col("frameIdx").cast(pl.Int32))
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
        live.unpivot(index=FRAME_COLUMNS, on=["homePlayers", "awayPlayers"],
                     variable_name="side", value_name="p")
            .with_columns(side=pl.col("side").replace_strict({"homePlayers": "home", "awayPlayers": "away"}, return_dtype=pl.Categorical))
            .explode("p")
            .unnest("p")
            .select(
                **frame,
                side=pl.col("side"),
                teamId=pl.when(pl.col("side") == "home")
                         .then(pl.lit(home_id)).otherwise(pl.lit(away_id))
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
    players = _with_guarding(players, cache, game_id).sort("period", "frameIdx", "side", "playerId")
 
    b = pl.col("ball").struct.field
    xyz = b("xyz")
    ball = live.select(
        **frame,
        x=xyz.list.get(0).cast(pl.Float32),
        y=xyz.list.get(1).cast(pl.Float32),
        z=xyz.list.get(2).cast(pl.Float32),
        speed=b("speed").cast(pl.Float32),
        isDetected=b("isDetected").cast(pl.Boolean),
        predError=b("predError").cast(pl.Float32),
    ).sort("period", "frameIdx")
 
    players.sink_parquet(cache.tracking(game_id), compression="zstd", statistics=True)
    ball.sink_parquet(cache.ball(game_id), compression="zstd", statistics=True)

def _with_in_play(frames: pl.LazyFrame) -> pl.LazyFrame:
    """Add `inPlay`: the game clock ticked into this frame, so the ball is live.

    The first frame after a gap has no tick to read, so it is not in play.
    """
    return (frames.sort("period", "frameIdx")
                  .with_columns(inPlay=((pl.col("gameClock").diff() != 0) & (pl.col("frameIdx").diff() == 1))
                  .over("period").fill_null(False)))

def _stamp_event_spans(frames: pl.LazyFrame, spans: pl.LazyFrame, *, closed: str,
                       by: tuple[str, ...] = ("period",)) -> pl.LazyFrame:
    """Label each frame with the event span it falls in, null where it falls in none.

    `spans` carries `by` (the period, plus `playerId` for a span that belongs to
    one player), `startFrame`, `endFrame` and the columns to stamp.
    An as-of join backwards on `startFrame` finds the latest span to start at or
    before the frame; `closed` says whether its `endFrame` belongs to it — "left"
    when spans abut and `endFrame` is the next one's start, "both" when it is the
    last frame of the span.
    """
    end = pl.col("endFrame")
    inside = pl.col("frameIdx") < end if closed == "left" else pl.col("frameIdx") <= end
    values = [c for c in spans.collect_schema().names()
              if c not in (*by, "startFrame", "endFrame")]
    return (frames.sort("frameIdx")
                  .join_asof(spans.sort("startFrame"), left_on="frameIdx",
                             right_on="startFrame", by=list(by), strategy="backward")
                  .with_columns(pl.when(inside).then(pl.col(c)).alias(c) for c in values)
                  .drop("startFrame", "endFrame"))


def _with_attacking_team(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `offTeamId` and `possessionId`: which team was attacking on each frame,
    and in which possession, null where none was.

    Orientation is a property of a possession, not of a frame, so the sign can only
    be applied once a frame knows its possession. Stamping it here means
    `acbkit.window.orient` works on raw tracking and every event table can be
    windowed.

    Possessions are contiguous within a period and `endFrame` is the next
    possession's `startFrame`, so the span is half-open: a boundary frame belongs
    to the possession that begins there. Frames before a period's first
    possession and after its last come back null — no team is attacking.
    """
    possessions = (pl.scan_parquet(cache.events("possessions"))
                     .filter(pl.col("gameId") == game_id)
                     .select(period=pl.col("period").cast(pl.Int8),
                             startFrame=pl.col("startFrame").cast(pl.Int32),
                             endFrame=pl.col("endFrame").cast(pl.Int32),
                             offTeamId=pl.col("offTeamId").cast(pl.Int32),
                             possessionId=pl.col("id")))
    return _stamp_event_spans(frames, possessions, closed="left")


def _with_chance(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `chanceId`: the chance each frame falls in, null between chances.

    Half-open like possessions, but not contiguous. A frame's chance always
    belongs to its possession.
    """
    chances = (pl.scan_parquet(cache.events("chances"))
                 .filter(pl.col("gameId") == game_id)
                 .select(period=pl.col("period").cast(pl.Int8),
                         startFrame=pl.col("startFrame").cast(pl.Int32),
                         endFrame=pl.col("endFrame").cast(pl.Int32),
                         chanceId=pl.col("id")))
    return _stamp_event_spans(frames, chances, closed="left")


def _with_ball_handler(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `ballHandlerId` and `ballDefenderId`: who held the ball, and who guarded
    them, on each frame — null while the ball is in the air.

    From SkillCorner's `touches`, not from the player nearest the ball.
    Touches never overlap and a touch's `endFrame` is
    its last held frame.
    """
    touches = (pl.scan_parquet(cache.events("touches"))
                 .filter(pl.col("gameId") == game_id)
                 .select(period=pl.col("period").cast(pl.Int8),
                         startFrame=pl.col("startFrame").cast(pl.Int32),
                         endFrame=pl.col("endFrame").cast(pl.Int32),
                         ballHandlerId=pl.col("playerId").cast(pl.Int32),
                         ballDefenderId=pl.col("defenderId").cast(pl.Int32)))
    return _stamp_event_spans(frames, touches, closed="both")


def _with_ball_state(frames: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `ballState`, one of `BALL_STATES`: `held` while someone holds it
    (`ballHandlerId`), else `pass` or `shot` while one is in the air, else `loose`
    — loose balls, and a dead ball while the clock is stopped.

    Passes and shots span release to arrival; neither overlaps its
    own kind but 4 shots do (tip-ins), and the later start wins. A held frame
    inside a pass or shot span (1.8% of in-play frames, at release and catch) is
    held. Of in-play frames: held 80.1%, pass 6.6%, shot 5.0%, loose 8.4%.
    Needs `ballHandlerId`, so runs after `_with_ball_handler`.
    """
    def spans(table: str, state: str) -> pl.LazyFrame:
        return (pl.scan_parquet(cache.events(table))
                  .filter(pl.col("gameId") == game_id, pl.col("endFrame").is_not_null())
                  .select(period=pl.col("period").cast(pl.Int8),
                          startFrame=pl.col("startFrame").cast(pl.Int32),
                          endFrame=pl.col("endFrame").cast(pl.Int32),
                          inAir=pl.lit(state)))
    in_air = pl.concat([spans("passes", "pass"), spans("shots", "shot")])
    return (_stamp_event_spans(frames, in_air, closed="both")
            .with_columns(ballState=pl.when(pl.col("ballHandlerId").is_not_null()).then(pl.lit("held"))
                                      .otherwise(pl.col("inAir").fill_null("loose"))
                                      .cast(pl.Enum(BALL_STATES)))
            .drop("inAir"))


def _with_guarding(players: pl.LazyFrame, cache: Cache, game_id: int) -> pl.LazyFrame:
    """Add `guardingId`: the attacker a defender is assigned to, from `matchups`.

    A fact about one player, not one frame, so it is stamped on the player rows.
    Only defenders get one: a defender guards one attacker at a time, while an
    attacker can have two defenders. Group by `guardingId` for the attacker's side.

    Spans are closed. At a switch the next matchup often starts on the frame the
    last one ends, and 525 of 14,416 overlap it — by a median one frame, at most
    80, always onto a different attacker. The as-of join takes the latest span to
    start, so the new assignment wins: a switch takes effect when its matchup
    begins. 67.0% of in-play defender-frames have a matchup; the rest stay null.

    A matchup can outlast its possession by a few frames: 4,011 rows (0.14% of
    attacker-frames) would give an attacker a `guardingId`. The frame's own
    `offTeamId` decides, so those are blanked.
    """
    matchups = (pl.scan_parquet(cache.events("matchups"))
                  .filter(pl.col("gameId") == game_id)
                  .select(period=pl.col("period").cast(pl.Int8),
                          playerId=pl.col("defPlayerId").cast(pl.Int32),
                          startFrame=pl.col("startFrame").cast(pl.Int32),
                          endFrame=pl.col("endFrame").cast(pl.Int32),
                          guardingId=pl.col("offPlayerId").cast(pl.Int32)))
    return (_stamp_event_spans(players, matchups, closed="both", by=("period", "playerId"))
            .with_columns(guardingId=pl.when(pl.col("teamId") == pl.col("offTeamId"))
                                       .then(None).otherwise(pl.col("guardingId"))))


def _convert_events(source: Source, cache: Cache, ids:list[int])-> None:
    """Transfroms game centric JSON files  into event centric parquet files.
    Groups all events of the same type across all games (eg., shots.parquet, fouls.parquet)"""
    tables: dict[str, list[pl.DataFrame]] = defaultdict(list)
    for game_id in ids:    #read each JSON once
        blob = json.loads(source.events(game_id).read_text())
        for name, rows in blob.items():
            if rows:   # some games have no posts/timeouts 
                tables[name].append(pl.DataFrame(rows, infer_schema_length=None, strict=False))
    for name, frames in tables.items():           # one file per table
        df = _normalise_frames(pl.concat(frames, how="diagonal_relaxed"))
        df.write_parquet(cache.events(name), compression="zstd", statistics=True)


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


def _convert_meta(source: Source, cache: Cache, ids: list[int]) -> None:
    """Creates metadata files for the game info the rosters in the tracked games and creates
     files for all players in the season """
    games = (pl.read_json(source.matches_index())
             .filter(pl.col("id").is_in(ids))
             .select(                  # matches.json ships snake_case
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
             ))

    rosters = (pl.scan_ndjson([source.meta(g) for g in ids])
               .unpivot(index="gameId", on=["homeTeam", "awayTeam"],
                        variable_name="side", value_name="team")
               .with_columns(side=pl.col("side").str.replace("Team", ""))
               .unnest("team").explode("players").unnest("players")
               .select(
                   gameId=pl.col("gameId"),
                   side=pl.col("side"),
                   teamId=pl.col("teamId"),
                   playerId=pl.col("playerId"),
                   jersey=pl.col("jersey"),
                   name=pl.concat_str(["firstName", "lastName"], separator=" "),
               ))

    from_rosters = rosters.select("playerId", "name", tracked=pl.lit(True))

    from_aggs = pl.concat([
    pl.scan_csv(p, infer_schema_length=None)
        .select(playerId=pl.col("player_id"), name=pl.col("player_name"),
                tracked=pl.lit(False))
        for p in (source.aggregates(k) for k in AGGREGATES)
    ])

    aliases = pl.scan_csv(source.player_aliases()).select(
        playerId=pl.col("player_id"),
        canonicalId=pl.col("canonical_player_id"),
        canonicalName=pl.col("canonical_player_name"),
    )

    players = ( pl.concat([from_rosters, from_aggs])
                .group_by("playerId").agg(
                    name=pl.col("name").first(),
                    tracked=pl.col("tracked").any(),      # True wins, whatever the order
                )        
                .join(aliases, on="playerId", how="left")
                .select(
                    "playerId",
                    "tracked",
                    canonicalId=pl.coalesce("canonicalId", "playerId"),
                    name=pl.coalesce("canonicalName", "name"),
                )
            )
    
    games.write_parquet(cache.games(), compression="zstd")
    rosters.sink_parquet(cache.rosters(), compression="zstd")
    players.sink_parquet(cache.players(), compression="zstd")

def _convert_aggregates(source: Source, cache: Cache, *, force: bool = False) -> None:
    """Write the season aggregates (shots, drives, picks) as separate Parquet files.
    """
    for kind in AGGREGATES:
        out = cache.aggregates(kind)
        if not force and not _stale(out, source.aggregates(kind)):
            continue
        pl.scan_csv(source.aggregates(kind)).sink_parquet(
            out, compression="zstd", statistics=True
        )


def _stale(cache_path: Path, source_path: Path) -> bool:
    """True if the cache file is missing or older than the file it came from."""
    return (not cache_path.exists()
            or cache_path.stat().st_mtime < source_path.stat().st_mtime)


def _frame_columns(game_id: int) -> dict[str, pl.Expr]:
    """One value per frame, shared by every row of it: identity, clocks and the
    stamped frame facts. Both tracking tables carry them."""
    return {
        "gameId": pl.lit(game_id, dtype=pl.Int32),
        "period": pl.col("period").cast(pl.Int8),
        "frameIdx": pl.col("frameIdx").cast(pl.Int32),
        "wallClock": pl.col("wallClock").cast(pl.Int32),
        "gameClock": pl.col("gameClock").cast(pl.Float32),
        "shotClock": pl.col("shotClock").cast(pl.Float32),
        "gameClockStopped": pl.col("gameClockStopped"),
        "inPlay": pl.col("inPlay"),
        "offTeamId": pl.col("offTeamId"),
        "possessionId": pl.col("possessionId"),
        "chanceId": pl.col("chanceId"),
        "ballHandlerId": pl.col("ballHandlerId"),
        "ballDefenderId": pl.col("ballDefenderId"),
        "ballState": pl.col("ballState"),
    }



def main(argv: list[str] | None = None) -> int:
    """Thin CLI: parse, call the library, print. `python -m acbkit.convert`."""
    import argparse

    from acbkit.paths import DataNotFoundError, cache, source

    parser = argparse.ArgumentParser(description="Convert the ACB open dataset to Parquet.")
    parser.add_argument("--source", help="opendata-basketball checkout; default: auto-locate")
    parser.add_argument("--cache", help="cache directory; default: $ACBKIT_CACHE or ./cache")
    parser.add_argument("--games", nargs="*", type=int)
    parser.add_argument("--force", action="store_true", help="rewrite tracking even if fresh")
    args = parser.parse_args(argv)

    try:
        src = source(args.source)
    except DataNotFoundError as exc:
        print(f"error: {exc}")
        return 1
    out = cache(args.cache)
    convert(src, out, games=args.games, force=args.force)
    print(out.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
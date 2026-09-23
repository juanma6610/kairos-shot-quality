"""Converts the downloaded files into parquet format and has them in the cache ready for fast reads"""

import polars as pl
import json
from pathlib import Path

from acbkit.paths import  Source, Cache, CACHE_VERSION


##Schema of the tracking data, x/y/z coordinates for every player and the ball, frame by frame.
F = pl.Float64
BALL   = pl.Struct({"xyz": pl.List(F), "speed": F, "isDetected": F, "predError": F})
PLAYER = pl.Struct({"xyz": pl.List(F), "speed": F, "jersey": pl.String,
                    "playerId": pl.Int64, "isDetected": pl.Int64, "predError": F})

SCHEMA = {"shotClock": F, "gameClock": F, "ball": BALL,
          "homePlayers": pl.List(PLAYER), "awayPlayers": pl.List(PLAYER)}

CLOCKS = ["frameIdx", "period", "wallClock", "gameClock", "shotClock", "gameClockStopped"]

def convert(source: Source, cache: Cache, *, games=None, force=False) -> None:
    """Converts data into parquet schema"""
    cache.ensure()
    ids = games or source.game_ids() 
    for game_id in ids:
       if force or _stale(cache.tracking(game_id), source.tracking(game_id)):
            _convert_tracking(source, cache, game_id)
    _convert_events(source, cache, ids)               # pooled, per table
    _convert_meta(source, cache, ids)
    build_orientation(cache)
    cache.version_file().write_text(str(CACHE_VERSION))


def _convert_tracking(source: Source, cache: Cache, game_id: int) -> None:
    """Write one game's tracking as two Parquet tables.
 
    `tracking/{id}.parquet` holds one row per player per live frame;
    `ball/{id}.parquet` holds one row per live frame for the ball. 
    """
    live = (pl.scan_ndjson(source.tracking(game_id), schema_overrides=SCHEMA)
              .filter(pl.col("homePlayers").list.len() > 0)) #Remove dead ball situations
    clocks = _clock_cols(game_id)
 
    players = (
        live.unpivot(index=CLOCKS, on=["homePlayers", "awayPlayers"],
                     variable_name="side", value_name="p")
            .with_columns(side=pl.col("side").str.replace("Players", ""))
            .explode("p")
            .unnest("p")
            .select(
                **clocks,
                side=pl.col("side").cast(pl.Categorical),
                player_id=pl.col("playerId").cast(pl.Int32),
                jersey=pl.col("jersey").cast(pl.Categorical),
                x=pl.col("xyz").list.get(0).cast(pl.Float32),
                y=pl.col("xyz").list.get(1).cast(pl.Float32),
                speed=pl.col("speed").cast(pl.Float32),
                is_detected=pl.col("isDetected").cast(pl.Boolean),
                pred_error=pl.col("predError").cast(pl.Float32),
            )
            .sort("period", "frame_idx", "side", "player_id")
    )
 
    ball = live.select(
        **clocks,
        x=pl.col("ball").struct.field("xyz").list.get(0).cast(pl.Float32),
        y=pl.col("ball").struct.field("xyz").list.get(1).cast(pl.Float32),
        z=pl.col("ball").struct.field("xyz").list.get(2).cast(pl.Float32),
        speed=pl.col("ball").struct.field("speed").cast(pl.Float32),
        is_detected=pl.col("ball").struct.field("isDetected").cast(pl.Boolean),
        pred_error=pl.col("ball").struct.field("predError").cast(pl.Float32),
    ).sort("period", "frame_idx")
 
    players.sink_parquet(cache.tracking(game_id), compression="zstd", statistics=True)
    ball.sink_parquet(cache.ball(game_id), compression="zstd", statistics=True)

def _convert_events(source: Source, cache: Cache, ids:list[int])-> None:
    """Transfroms game centric JSON files  into event centric parquet files.
    Groups all events of the same type across all games (eg., shots.parquet, fouls.parquet)"""
    tables: dict[str, list[pl.DataFrame]]={}
    for game_id in ids:    #read each JSON once
        blob = json.loads(source.events(game_id).read_text())
        for name, rows in blob.items():
            if not rows:   # some games have no posts/timeouts 
                continue
            df = pl.DataFrame(rows, infer_schema_length=None, strict=False)
            tables.setdefault(name, []).append(df)
    for name, frames in tables.items():           # one file per table
        pl.concat(frames, how="diagonal_relaxed") \
        .write_parquet(cache.events(name), compression="zstd", statistics=True)


def _convert_meta(source: Source, cache: Cache, ids: list[int]) -> None:
    """Creates metadata files for the game info the rosters in the tracked games and creates
     files for all players in the 25/26 ACB season """
    games = (pl.read_json(source.matches_index())
             .filter(pl.col("id").is_in(ids))
             .with_columns(pl.col(s).struct.field(f).alias(f"{s}_{f}")
                           for s in ("home_team", "away_team") for f in ("id", "name"))
             .drop("home_team", "away_team")
             .rename({"id": "game_id"}))

    rosters = (pl.scan_ndjson([source.meta(g) for g in ids])
               .unpivot(index="gameId", on=["homeTeam", "awayTeam"],
                        variable_name="side", value_name="team")
               .with_columns(side=pl.col("side").str.replace("Team", ""))
               .unnest("team").explode("players").unnest("players")
               .select(
                   game_id=pl.col("gameId"),
                   side=pl.col("side"),
                   team_id=pl.col("teamId"),
                   player_id=pl.col("playerId"),
                   jersey=pl.col("jersey"),
                   name=pl.concat_str(["firstName", "lastName"], separator=" "),
               ))

    from_rosters = rosters.select("player_id", "name", tracked=pl.lit(True))

    from_aggs = pl.concat([
    pl.scan_csv(p, infer_schema_length=None)
        .select("player_id", name=pl.col("player_name"), tracked=pl.lit(False))
        for p in (source.aggregates(k) for k in ("shots", "drives", "picks"))
    ])

    aliases = pl.scan_csv(source.player_aliases()).select(
        "player_id", "canonical_player_id", "canonical_player_name"
    )

    players = ( pl.concat([from_rosters, from_aggs])
                .group_by("player_id").agg(
                    name=pl.col("name").first(),
                    tracked=pl.col("tracked").any(),      # True wins, whatever the order
                )        
                .join(aliases, on="player_id", how="left")
                .select(
                    "player_id",
                    "tracked",
                    canonical_id=pl.coalesce("canonical_player_id", "player_id"),
                    name=pl.coalesce("canonical_player_name", "name"),
                )
            )
    
    games.write_parquet(cache.games(), compression="zstd")
    rosters.sink_parquet(cache.rosters(), compression="zstd")
    players.sink_parquet(cache.players(), compression="zstd")

def _stale(cache_path: Path, source_path: Path) -> bool:
    """True if the cache file is missing or older than the file it came from."""
    return (not cache_path.exists()
            or cache_path.stat().st_mtime < source_path.stat().st_mtime)


def _clock_cols(game_id: int) -> dict[str, pl.Expr]:
    """The columns both tracking tables share."""
    return {
        "game_id": pl.lit(game_id, dtype=pl.Int32),
        "period": pl.col("period").cast(pl.Int8),
        "frame_idx": pl.col("frameIdx").cast(pl.Int32),
        "wall_clock": pl.col("wallClock").cast(pl.Int32),
        "game_clock": pl.col("gameClock").cast(pl.Float32),
        "shot_clock": pl.col("shotClock").cast(pl.Float32),
        "clock_stopped": pl.col("gameClockStopped"),
    }


class OrientationError(RuntimeError):
    """Event and tracking coordinates could not be reconciled."""


def build_orientation(cache: Cache, *, tolerance: float = 1.0) -> None:
    """Derive the sign that maps tracking coordinates onto event coordinates.

    An event's `location` is exactly the shooter's tracking (x, y) at
    `startFrame`, multiplied by +1 or -1: events are attack-normalised (the
    offensive hoop at negative x) while tracking stays in the camera's frame.
    The sign is constant for a team across a half and flips at the break. Join
    the result onto tracking and multiply x and y by `sign` to put a possession
    into the attacking team's frame — the same sign for all ten players.
    """
    shots = pl.scan_parquet(cache.events("shots")).select(
        game_id=pl.col("gameId").cast(pl.Int32),
        period=pl.col("period").cast(pl.Int8),
        frame_idx=pl.col("startFrame").cast(pl.Int32),
        player_id=pl.col("shooterId").cast(pl.Int32),
        team_id=pl.col("offTeamId").cast(pl.Int32),
        x=pl.col("location").list.get(0),
        y=pl.col("location").list.get(1),
    )

    tracking = pl.scan_parquet(cache.tracking("*")).select(
        "game_id", "period", "frame_idx", "player_id", 
        tx="x", ty="y", is_detected="is_detected"
    )

    cells = (
        shots.join(tracking, on=["game_id", "period", "frame_idx", "player_id"], how="inner")
             .filter("is_detected")
             .with_columns(
                 pos=((pl.col("tx") - pl.col("x")) ** 2 + (pl.col("ty") - pl.col("y")) ** 2).sqrt(),
                 neg=((pl.col("tx") + pl.col("x")) ** 2 + (pl.col("ty") + pl.col("y")) ** 2).sqrt())
             .group_by("game_id", "period", "team_id")
             .agg(n_shots=pl.len(), mp=pl.col("pos").median(), mn=pl.col("neg").median())
             .select("game_id", "period", "team_id", "n_shots",
                     sign=pl.when(pl.col("mn") < pl.col("mp")).then(-1).otherwise(1).cast(pl.Int8),
                     residual=pl.min_horizontal("mp", "mn"))
             .sort("game_id", "period", "team_id")
             .collect())

    if cells.is_empty():
        raise OrientationError("no shot matched a detected tracking frame")
    if (worst := cells["residual"].max()) > tolerance:
        raise OrientationError(
            f"tracking and event coordinates disagree by up to {worst:.2f} ft; "
            f"expected < {tolerance}. The frame convention may have changed.")

    cells.write_parquet(cache.orientation(), compression="zstd")


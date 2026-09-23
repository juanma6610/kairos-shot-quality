"""Converts the downloaded files into parquet format and has them in the cache ready for fast reads"""

import polars as pl
import json
from pathlib import Path


from acbkit.paths import  Source, Cache, cache


def convert(source: Source, cache: Cache, *, games=None, force=False) -> None:
    """Converts data into parquet schema"""
    ids = games or source.game_ids() 
    for game_id in ids:
       if force or _stale(cache.tracking(game_id), source.tracking(game_id)):
            _convert_tracking(source, cache, game_id)
    _convert_events(source, cache, ids)               # pooled, per table
    _convert_meta(source, cache, ids)
    build_orientation(cache)
    cache.version_file().write_text(str(CACHE_VERSION))


def _convert_tracking(source: Source, cache: Cache, game_id: int ) -> None:
    """Tracking data into parquet for faster querying"""
    pl.scan_ndjson(source.tracking(game_id), schema_overrides={"shotClock": pl.Float64, "gameClock": pl.Float64}).sink_parquet(cache.tracking(game_id), compression="zstd")

def _convert_events(source: Source, cache: Cache, ids:list[int])-> None:
    tables: dict[str, list[pl.DataFrame]]={}
    for game_id in ids:    #read each JSON once
        blob = json.loads(source.events(game_id).read_text())
        for name, rows in blob.items():
            if not rows:   # some games have no posts/timeouts WHat does this mean
                continue
            df = pl.DataFrame(rows, infer_schema_length=None, strict=False)
            tables.setdefault(name, []).append(_flatten_pairs(df))
        for name, frames in tables.items():           # one file per table
            pl.concat(frames, how="diagonal_relaxed") \
            .write_parquet(cache.events(name), compression="zstd", statistics=True)


def _convert_meta(source: Source, cache: Cache, ids: list[int]) -> None:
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

def _stale(cache_path: Path, source_path: Path):
    if cache_path


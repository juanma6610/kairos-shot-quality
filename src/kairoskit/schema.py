"""What every cached table carries: column -> type, as `convert` writes it.

The format kairoskit promises. `validate.check_cache` holds the cache to it from the
parquet footers alone, so a column that changes type without a `CACHE_VERSION`
bump — a stale cache giving wrong numbers — is caught before anything reads it.

Only the columns the library reads are listed. Tracking and orientation are ours
in full; event tables are SkillCorner's, so only their keys and the columns
`convert` stamps frames from or `check_cache` scores with.
"""

from __future__ import annotations

import polars as pl

__all__ = [
    "BALL_FRAMES",
    "BALL_STATES",
    "EVENTS",
    "EVENT_KEYS",
    "EVENT_TABLES",
    "FRAME",
    "GAMES",
    "ORIENTATION",
    "PER_SIDE",
    "PLAYERS",
    "PLAYER_FRAMES",
    "ROSTERS",
]

#: What the ball is doing on a frame, stamped by `convert` as `ballState`.
BALL_STATES = ("held", "pass", "shot", "loose")
#: Players a side on every frame with any: hulls, Voronoi and matchups need five.
PER_SIDE = 5

# ------------------------------------------------------------------ tracking

#: Columns shared by player and ball rows, stamped onto every frame.
FRAME = {
    "gameId": pl.Int32,
    "period": pl.Int8,
    "frameIdx": pl.Int32,
    "gameClock": pl.Float32,
    "inPlay": pl.Boolean,
    "offTeamId": pl.Int32,
    "possessionId": pl.String,
    "chanceId": pl.String,
    "ballHandlerId": pl.Int32,
    "ballDefenderId": pl.Int32,
    "ballState": pl.Enum(BALL_STATES),
    "x": pl.Float32,
    "y": pl.Float32,
    "isDetected": pl.Boolean,
    "predError": pl.Float32,
}
PLAYER_FRAMES = FRAME | {
    "teamId": pl.Int32,
    "playerId": pl.Int32,
    "guardingId": pl.Int32,
}
BALL_FRAMES = FRAME | {"z": pl.Float32}

# -------------------------------------------------------------- pooled tables

GAMES = {
    "gameId": pl.Int32,
    "homeTeamId": pl.Int32,
    "awayTeamId": pl.Int32,
    "homeScore": pl.Int64,
    "awayScore": pl.Int64,
}
ROSTERS = {"gameId": pl.Int32, "teamId": pl.Int32, "playerId": pl.Int32}
PLAYERS = {"playerId": pl.Int32, "canonicalId": pl.Int32}
ORIENTATION = {
    "gameId": pl.Int32,
    "period": pl.Int8,
    "teamId": pl.Int32,
    "sign": pl.Int8,
}

# --------------------------------------------------------------- event tables

#: Event tables the library reads back: `convert` stamps frames from the first
#: five, `load` and `teamstats` read the rest.
EVENT_TABLES = (
    "possessions",
    "chances",
    "touches",
    "passes",
    "matchups",
    "shots",
    "free_throws",
    "rebounds",
    "turnovers",
    "fouls",
    "picks",
)
#: Every event table's keys, as `convert` types them.
EVENT_KEYS = {
    "id": pl.String,
    "gameId": pl.Int32,
    "period": pl.Int8,
    "startFrame": pl.Int32,
    "endFrame": pl.Int32,
}
EVENTS = {t: EVENT_KEYS for t in EVENT_TABLES} | {
    "possessions": EVENT_KEYS | {"offTeamId": pl.Int32},
    "touches": EVENT_KEYS | {"playerId": pl.Int32, "defenderId": pl.Int32},
    "matchups": EVENT_KEYS | {"defPlayerId": pl.Int32, "offPlayerId": pl.Int32},
    "shots": EVENT_KEYS
    | {"offTeamId": pl.Int32, "outcome": pl.Boolean, "three": pl.Boolean},
    "free_throws": EVENT_KEYS | {"offTeamId": pl.Int32, "outcome": pl.Boolean},
}

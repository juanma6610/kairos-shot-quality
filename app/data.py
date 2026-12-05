"""The tables `app/build.py` wrote, read once per process and cached.

Where: `$KAIROSKIT_APP_DIR`, else `<kairoskit cache>/app`. Every loader returns a
polars `DataFrame`; views filter what they need.
"""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import streamlit as st

from kairoskit.paths import cache as locate_cache


def app_dir() -> Path:
    if env := os.environ.get("KAIROSKIT_APP_DIR"):
        return Path(env).expanduser()
    return locate_cache().root / "app"


def missing() -> list[str]:
    """The tables the views need that are not on disk."""
    needed = (
        "games",
        "teams",
        "players",
        "shots",
        "teamstats",
        "typicals",
        "release",
        "archetypes",
        "timeline",
        "score",
        "chances",
        "similar",
        "story",
    )
    return [t for t in needed if not (app_dir() / f"{t}.parquet").exists()]


#: Columns a view reads that an older `app/build.py` did not write: a table on
#: disk without them was built before the view and needs `--force`.
_REQUIRED = {
    "chances": ("chanceId", "defTeamId", "startGameClock", "points", "raceWon"),
    "similar": ("chanceId", "otherChanceId"),
    "story": (
        "created",
        "rank",
        "assistFrom",
        "assistStart",
        "makingPctLo",
        "hiddenAssist",
    ),
    "release": ("laneOpen",),
    "shots": ("closestDefTime", "chanceId", "complexShotType", "passerName"),
    "teamstats": (
        "fgm",
        "fga",
        "fgPct",
        "fg3Pct",
        "fg3m",
        "fg3a",
        "efg",
        "tovPct",
        "orbPct",
        "ftRate",
        "rimFgm",
        "rimFga",
        "rimPct",
        "midrangeFgm",
        "midrangeFga",
        "midrangePct",
        "rating",
        "oppRating",
        "net",
        "pace",
    ),
    "players": ("jersey",),
    "timeline": ("partnerId",),
    "frames": ("guardingId", "ballPressure", "laneOpen"),
    "score": ("period", "gameClock"),
}


def stale() -> dict[str, list[str]]:
    """Tables on disk that lack a column a view reads, with those columns."""
    out = {}
    for table, columns in _REQUIRED.items():
        path = app_dir() / f"{table}.parquet"
        if table == "frames":  # one file per game: any one carries the schema
            files = sorted((app_dir() / "frames").glob("*.parquet"))
            if not files:
                continue
            path = files[0]
        if path.exists():
            have = set(pl.read_parquet_schema(path))
            if gone := [c for c in columns if c not in have]:
                out[table] = gone
    return out


# `cache_resource`, not `cache_data`: the tables are read-only, and `cache_data`
# would unpickle a copy of a game's frames on every call.
@st.cache_resource(show_spinner=False)
def table(name: str) -> pl.DataFrame:
    return pl.read_parquet(app_dir() / f"{name}.parquet")


@st.cache_resource(show_spinner=False)
def frames(game_id: int) -> pl.DataFrame:
    return pl.read_parquet(app_dir() / "frames" / f"{game_id}.parquet")


def team_name(team_id: int) -> str:
    teams = table("teams")
    hit = teams.filter(pl.col("teamId") == team_id)
    return hit["name"][0] if hit.height else str(team_id)

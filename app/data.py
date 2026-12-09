"""The tables `app/build.py` wrote, read once per process and cached.

Where: `$KAIROSKIT_APP_DIR`, else `<kairoskit cache>/app`. Every loader returns a
polars `DataFrame`; views filter what they need.

A deployed app downloads the tables instead of building them: with
`$KAIROSKIT_APP_URL` (a zip of the app folder, e.g. a private Hugging Face
dataset's `.../resolve/main/app.zip`) and `$KAIROSKIT_APP_TOKEN` (a read token)
set, as secrets, `download` fetches and unpacks it once per process. Neither
set, nothing changes: build the tables with `app/build.py`. Make the zip,
`cache/app.zip`, with
`uv run python -c "import shutil; shutil.make_archive('cache/app', 'zip', 'cache/app')"`
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import polars as pl
import streamlit as st

from kairoskit.paths import cache as locate_cache


def app_dir() -> Path:
    if env := os.environ.get("KAIROSKIT_APP_DIR"):
        return Path(env).expanduser()
    return locate_cache().root / "app"


def remote() -> str | None:
    """The URL the tables are downloaded from, if the app is deployed."""
    return os.environ.get("KAIROSKIT_APP_URL")


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect without the token when it leaves the host: the storage
    a file host redirects to refuses a second credential, and should not see it."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


@st.cache_resource(show_spinner=False)
def download() -> Path:
    """Fetch the zip at `remote()` and unpack it into `app_dir()`, once per
    process. Unpacked beside it first and moved in, so a failed download leaves
    nothing half-written that `missing` would take for complete."""
    url = remote()
    if not url:
        raise RuntimeError("KAIROSKIT_APP_URL is not set; nothing to download")
    request = urllib.request.Request(url)
    if token := os.environ.get("KAIROSKIT_APP_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    out = app_dir()
    out.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_DropAuthOnRedirect)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        archive = Path(tmp) / "app.zip"
        try:
            with opener.open(request, timeout=120) as response, archive.open("wb") as f:
                shutil.copyfileobj(response, f)
        except OSError as err:
            raise RuntimeError(
                f"Could not download the app tables from {url}: {err}. "
                "Check KAIROSKIT_APP_URL and KAIROSKIT_APP_TOKEN."
            ) from err
        unpacked = Path(tmp) / "app"
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)
        for item in unpacked.iterdir():
            target = out / item.name
            if target.is_dir():
                shutil.rmtree(target)
            os.replace(item, target)
    return out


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
        "splits",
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

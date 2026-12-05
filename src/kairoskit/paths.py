"""Where the data lives: the raw checkout and the derived Parquet cache.

`Source` and `Cache` are layouts: they build paths and hold nothing, reading
only to list what is on disk. `source()` and `cache()` locate them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_cache_dir

__all__ = [
    "AGGREGATES",
    "CACHE_VERSION",
    "Cache",
    "CacheError",
    "DataNotFoundError",
    "Source",
    "cache",
    "source",
    "source_candidates",
]

#: Bump when the Parquet schema or its meaning changes; older caches are refused.
CACHE_VERSION = 12

#: The season roll-ups SkillCorner ships, one file each.
AGGREGATES = ("shots", "drives", "picks")

_SEASON = "20252026"  # the only season delivered; in both file names
_DIRNAME = "opendata-basketball"
_ENV_SOURCE, _ENV_CACHE, _APP = "KAIROSKIT_DATA", "KAIROSKIT_CACHE", "kairoskit"


class DataNotFoundError(FileNotFoundError):
    """No opendata-basketball checkout could be located."""


class CacheError(RuntimeError):
    """The Parquet cache is missing or was built by another version."""


def _check_aggregate(kind: str) -> None:
    if kind not in AGGREGATES:
        raise ValueError(f"unknown aggregate {kind!r}; expected {'/'.join(AGGREGATES)}")


@dataclass(frozen=True)
class Source:
    """The opendata-basketball checkout. Read-only. Layout fixed by SkillCorner."""

    root: Path

    @property
    def _data(self) -> Path:
        return self.root / "data"

    @property
    def _matches(self) -> Path:
        return self._data / "matches"

    def _game(self, game_id: int) -> Path:
        return self._matches / str(game_id)

    def tracking(self, game_id: int) -> Path:
        return self._game(game_id) / f"{game_id}_tracking_data.jsonl.gz"

    def events(self, game_id: int) -> Path:
        return self._game(game_id) / f"{game_id}_dynamic_events.json"

    def meta(self, game_id: int) -> Path:
        return self._game(game_id) / f"{game_id}_game_data.json"

    def matches_index(self) -> Path:
        return self._data / "matches.json"

    def aggregates(self, kind: str) -> Path:
        """`kind` is one of `AGGREGATES`."""
        _check_aggregate(kind)
        return self._data / "aggregates" / f"acb_{kind}aggregates_{_SEASON}.csv"

    def player_aliases(self) -> Path:
        return self._data / "player_id_aliases.csv"

    def game_ids(self) -> list[int]:
        """Games present on disk. Reads directory names, not file contents."""
        if not self._matches.is_dir():
            return []
        return sorted(
            int(game_dir.name)
            for game_dir in self._matches.iterdir()
            if game_dir.is_dir()
        )


@dataclass(frozen=True)
class Cache:
    """The derived Parquet cache."""

    root: Path

    def ensure(self) -> None:
        """Create the cache directories."""
        for sub in ("tracking", "ball", "events"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def tracking(self, game_id: int) -> Path:
        return self.root / "tracking" / f"{game_id}.parquet"

    def ball(self, game_id: int) -> Path:
        return self.root / "ball" / f"{game_id}.parquet"

    def events(self, table: str) -> Path:
        return self.root / "events" / f"{table}.parquet"

    def tracking_all(self) -> Path:
        """Glob matching every game's tracking, for `pl.scan_parquet`."""
        return self.root / "tracking" / "*.parquet"

    def ball_all(self) -> Path:
        """Glob matching every game's ball frames, for `pl.scan_parquet`."""
        return self.root / "ball" / "*.parquet"

    def aggregates(self, kind: str) -> Path:
        """`kind` is one of `AGGREGATES`."""
        _check_aggregate(kind)
        return self.root / f"acb_{kind}_aggregates_{_SEASON}.parquet"

    def games(self) -> Path:
        return self.root / "games.parquet"

    def rosters(self) -> Path:
        return self.root / "rosters.parquet"

    def players(self) -> Path:
        return self.root / "players.parquet"

    def orientation(self) -> Path:
        return self.root / "orientation.parquet"

    def version_file(self) -> Path:
        return self.root / "CACHE_VERSION"

    def event_tables(self) -> list[str]:
        """Event tables present in the cache."""
        return sorted(p.stem for p in (self.root / "events").glob("*.parquet"))

    def version(self) -> int | None:
        """The version stamped on the cache, None if it has no readable stamp."""
        try:
            return int(self.version_file().read_text().strip())
        except (OSError, ValueError):
            return None

    def require_current(self) -> None:
        """Raise unless the cache exists and matches CACHE_VERSION."""
        found = self.version()
        if found is None:
            raise CacheError(
                f"No usable cache at {self.root}. Run `python -m kairoskit.convert`."
            )
        if found != CACHE_VERSION:
            raise CacheError(
                f"Cache at {self.root} is version {found}, need {CACHE_VERSION}. "
                f"Run `python -m kairoskit.convert --force`."
            )


def source_candidates(path: str | os.PathLike[str] | None = None) -> list[Path]:
    """Every location `source()` will try, in order."""
    if path is not None:
        return [Path(path).expanduser()]
    if env := os.environ.get(_ENV_SOURCE):
        return [Path(env).expanduser()]
    return [
        Path.cwd() / _DIRNAME,
        Path.cwd() / "data" / _DIRNAME,
        Path(user_cache_dir(_APP)) / _DIRNAME,
    ]


def source(path: str | os.PathLike[str] | None = None) -> Source:
    """Locate a checkout. Raises DataNotFoundError listing what it tried."""
    tried = source_candidates(path)
    for candidate in tried:
        if Source(candidate)._matches.is_dir():
            return Source(candidate.resolve())
    raise DataNotFoundError(
        "No opendata-basketball checkout found. Looked in:\n  "
        + "\n  ".join(map(str, tried))
        + f"\nSet ${_ENV_SOURCE}, pass path=, or run `python -m kairoskit.fetch`."
    )


def cache(path=None) -> Cache:
    """Locate the cache. Unlike `source`, returns a layout whether or not it exists."""
    root = Path(path or os.environ.get(_ENV_CACHE) or Path.cwd() / "cache")
    return Cache(root.expanduser().resolve())

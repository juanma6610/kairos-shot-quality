from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from platformdirs import user_cache_dir

__all__ = [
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
CACHE_VERSION = 6

DIRNAME = "opendata-basketball"
_ENV_SOURCE, _ENV_CACHE, _APP = "ACBKIT_DATA", "ACBKIT_CACHE", "acbkit"


class DataNotFoundError(FileNotFoundError):
    """No opendata-basketball checkout could be located."""


class CacheError(RuntimeError):
    """The Parquet cache is missing or was built by another version."""

@dataclass(frozen=True)
class Source:
    """The opendata-basketball checkout. Read-only. Layout fixed by SkillCorner."""
    root: Path

    def tracking(self, game_id: int) -> Path:       #For the future maybe add an exception when the game_id does  not match
        return self.root / "data" / "matches" / str(game_id) / f"{game_id}_tracking_data.jsonl.gz"
    
    def events(self, game_id: int) -> Path: 
        return self.root / "data" / "matches" / str(game_id) / f"{game_id}_dynamic_events.json"
    
    def meta(self, game_id: int) -> Path: 
        return self.root / "data" / "matches" / str(game_id) / f"{game_id}_game_data.json"
    
    def matches_index(self) -> Path: 
        return self.root / "data" / "matches.json"
    
    def aggregates(self, kind: str) -> Path:  
        """`kind` is 'shots', 'drives' or 'picks'."""
        if kind not in {"shots", "drives", "picks"}:
            raise ValueError(f"unknown aggregate {kind!r}; expected shots/drives/picks")      #Here the season is fixed to 2025-2026, but it could be a parameter in the future
        return self.root / "data" / "aggregates" / f"acb_{kind}aggregates_20252026.csv"
    
    def player_aliases(self) -> Path: 
        return self.root / "data" / "player_id_aliases.csv"

    def game_ids(self) -> list[int]:
        """Games present on disk. Reads directory names, not file contents."""
        d = self.root / "data" / "matches"
        return sorted(int(p.name) for p in d.iterdir() if p.is_dir()) if d.is_dir() else []

    def _game(self, game_id: int) -> Path:
        return self.root / "data" / "matches" / str(game_id)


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
        return self.root / f"acb_{kind}_aggregates_20252026.parquet"

    def games(self) -> Path:
        return self.root / "games.parquet"

    def rosters(self) -> Path:
        return self.root / "rosters.parquet"

    def players(self)-> Path:
        return self.root / "players.parquet"

    def orientation(self) -> Path:
        return self.root / "orientation.parquet"

    def version_file(self) -> Path:
        return self.root / "CACHE_VERSION"

    def event_tables(self) -> list[str]:
        """Event tables present in the cache."""
        return sorted(p.stem for p in (self.root / "events").glob("*.parquet"))

    def require_current(self) -> None:
        """Raise unless the cache exists and matches CACHE_VERSION."""
        try:
            found = int(self.version_file().read_text().strip())
        except (OSError, ValueError):
            raise CacheError(
                f"No usable cache at {self.root}. Run `python -m acbkit.convert`."
            ) from None
        if found != CACHE_VERSION:
            raise CacheError(
                f"Cache at {self.root} is version {found}, need {CACHE_VERSION}. "
                f"Run `python -m acbkit.convert --force`."
            )


def source_candidates(path: str | os.PathLike[str] | None = None) -> list[Path]:
    """Every location `source()` will try, in order."""
    if path is not None:
        return [Path(path).expanduser()]
    if env := os.environ.get(_ENV_SOURCE):
        return [Path(env).expanduser()]
    return [
        Path.cwd() / DIRNAME,
        Path.cwd() / "data" / DIRNAME,
        Path(user_cache_dir(_APP)) / DIRNAME,
    ]


def source(path=None, *, check: bool = True) -> Source:
    """Locate a checkout. Raises DataNotFoundError listing what it tried."""
    tried = source_candidates(path)
    for candidate in tried:
        if not check or (candidate / "data" / "matches").is_dir():
            return Source(candidate.resolve())
    raise DataNotFoundError(
        "No opendata-basketball checkout found. Looked in:\n  "
        + "\n  ".join(map(str, tried))
        + f"\nSet ${_ENV_SOURCE}, pass path=, or run `python -m acbkit.fetch`."
    )


def cache(path=None) -> Cache:
    """Locate the cache. Unlike `source`, returns a layout whether or not it exists."""
    root = Path(path or os.environ.get(_ENV_CACHE) or Path.cwd() / "cache")
    return Cache(root.expanduser().resolve())
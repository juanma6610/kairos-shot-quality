from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import polars as pl


@dataclass(frozen=True) #Lazily scans and returns games
class Game:
    """One tracked game. Holds handles, not data — see `tracking`."""
    game_id: int
    cache: Cache
    meta: GameMeta

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Every shot event in the game, as delivered.

        Includes attempts where the shooter was fouled and missed, which FIBA
        box scores exclude. See `field_goal_attempts` for the box-score subset.
        """
        return self._events("shots")

    @cached_property
    def field_goal_attempts(self)->pl.DataFrame:
        """Shots under the FIBA box-score convention: `fouled` attempts removed."""
        return self.shots.filter(~pl.col("fouled"))   ##What if I try to access fga before shots would it break?

    def _events(self, table:str)->pl.DataFrame: #Should they be a cached property as well?
        return (
            pl.scan_parquet(self.cache / "events" / f"{table}.parquet")
            .filter(pl.col("gameId") == self.game_id)
            .collect()
        )

    def window(self, event: int, before: int, after:int )->pl.DataFrame:
        """Returns the tracking data of an event in a window of time between before and after arguments
        For event input is the eventID by SkillsCorner"""
        return (
                self._events
                )




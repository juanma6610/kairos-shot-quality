"""Base class for the models: frames in, a measurement out.

A model is arithmetic over tracking frames plus the parameters that arithmetic
needs. `Model` holds the frames and, at construction, checks they can carry it —
so a missing column or an unoriented window fails where the mistake was made,
not fifty lines into a Voronoi.

Subclass it, declare the columns you read in `requires`, and put the arithmetic
in a method. Listing `sign` in `requires` is how a model says it needs
attack-normalised coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar

import polars as pl

__all__ = ["Model", "ModelError"]


class ModelError(ValueError):
    """These frames cannot carry this model."""


@dataclass(frozen=True)
class Model:
    """Validated tracking frames, ready for one model's arithmetic.

    Parameters
    ----------
    frames
        Tracking, lazy. Anything from a handle — `game.event_windows`,
        `game.clock_window`, `season.tracked.event_windows` — already arrives
        oriented and carries every column below.

    Notes
    -----
    The check is on the **schema**, not the data, which is what keeps it honest
    and free. `orient` leaves a `sign` column behind, so its presence is a fact
    about the frames rather than an inference from them; `collect_schema()`
    reads parquet metadata and no rows, so a model over ten games costs the same
    to validate as one over ten frames.

    """

    frames: pl.LazyFrame = field(repr=False)

    #: Columns the subclass reads. Include `sign` to require oriented frames.
    requires: ClassVar[tuple[str, ...]] = ("gameId", "period", "frameIdx", "playerId")

    def __post_init__(self) -> None:
        missing = [c for c in self.requires if c not in self.columns]
        if "sign" in missing:
            raise ModelError(
                f"{type(self).__name__} needs attack-normalised coordinates, and "
                f"these frames carry no `sign`, so they have not been oriented. "
                f"Handle methods orient for you — game.event_windows(...), "
                f"game.clock_window(...) — or call "
                f"acbkit.window.orient(frames, game.signs) yourself.")
        if missing:
            raise ModelError(
                f"{type(self).__name__} needs {missing}, which these frames do not "
                f"have. Got: {self.columns}")

    @cached_property
    def columns(self) -> list[str]:
        """The frames' column names, read from metadata without touching a row."""
        return self.frames.collect_schema().names()

    def _frame_keys(self) -> list[str]:
        """What identifies a frame: `frameIdx` restarts every period of every game,
        and event windows repeat a frame once per event."""
        return ["gameId", "period", "frameIdx"] + (["eventId"] if "eventId" in self.columns else [])

    def _player_keys(self) -> list[str]:
        """What identifies one player's run of frames."""
        return ["gameId", "period", "playerId"] + (["eventId"] if "eventId" in self.columns else [])

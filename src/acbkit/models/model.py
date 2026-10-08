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

__all__ = ["Model", "ModelError", "ball", "ball_handler"]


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
    The check is on the **schema**, not the data.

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

    def _cols_required(self, *columns: str, method: str) -> None:
        """Raise unless the frames carry `columns`, which `method` reads beyond
        `requires`. `method` names the caller in the error, and is keyword-only so
        it cannot be mistaken for a column."""
        if missing := [c for c in columns if c not in self.columns]:
            raise ModelError(
                f"{method} needs {missing}; tracking from `game.tracking` or "
                f"`season.tracked.tracking` carries them.")

    def _frame_keys(self) -> list[str]:
        """What identifies a frame: `frameIdx` restarts every period of every game,
        and event windows repeat a frame once per event."""
        return ["gameId", "period", "frameIdx"] + (["eventId"] if "eventId" in self.columns else [])

    def _player_keys(self) -> list[str]:
        """What identifies one player's run of frames."""
        return ["gameId", "period", "playerId"] + (["eventId"] if "eventId" in self.columns else [])



def ball_handler(column: str, keys: list[str]) -> pl.Expr:
    """The ball handler's `column` on each frame, null while the ball is in the air.

    A window over `keys`, so apply it while all ten players are in the rows —
    before filtering to one team.
    """
    return pl.col(column).filter(pl.col("playerId") == pl.col("ballHandlerId")).first().over(keys)


def ball(keys: list[str]) -> tuple[pl.Expr, pl.Expr]:
    """Where the ball is, `(x, y)`: the handler while someone holds it, else
    SkillCorner's extrapolated ball — the ball is never detected, the handler is.
    A window, as `ball_handler`."""
    return (pl.coalesce(ball_handler("x", keys), "ballX"),
            pl.coalesce(ball_handler("y", keys), "ballY"))

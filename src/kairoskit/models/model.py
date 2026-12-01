"""Base class for the models: frames in, a measurement out.

A model is arithmetic over tracking frames plus the parameters that arithmetic
needs. `Model` holds the frames and, at construction, checks the required columns
are present.

Subclass it, declare the columns you read in `requires`, and put the arithmetic
in a method. Listing `sign` in `requires` is how a model says it needs
attack-normalised coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from itertools import permutations
from typing import ClassVar

import numpy as np
import polars as pl

__all__ = [
    "IS_ATTACK",
    "PER_SIDE",
    "Model",
    "ModelError",
    "ball",
    "ball_handler",
    "best_pairing",
    "viterbi",
    "window_sum",
]

#: Players a side on court.
PER_SIDE = 5
#: True on the attacking team's rows.
IS_ATTACK = pl.col("teamId") == pl.col("offTeamId")

#: The 120 ways to pair one side with the other, and as a 25 x 120 matrix of which
#: (row, column) cells each pairing uses, so all 120 totals are one matmul.
_PAIRINGS = np.array(list(permutations(range(PER_SIDE))))
_PAIRING_CELLS = np.zeros((PER_SIDE**2, len(_PAIRINGS)))
_PAIRING_CELLS[
    np.arange(PER_SIDE) * PER_SIDE + _PAIRINGS, np.arange(len(_PAIRINGS))[:, None]
] = 1.0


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
        oriented and carries every column a model's `requires` names.

    Notes
    -----
    The check is on the **schema**, not the data.
    """

    frames: pl.LazyFrame = field(repr=False)

    requires: ClassVar[tuple[str, ...]] = ("gameId", "period", "frameIdx", "playerId")

    def __post_init__(self) -> None:
        missing = [c for c in self.requires if c not in self.columns]
        if "sign" in missing:
            raise ModelError(
                f"{type(self).__name__} needs attack-normalised coordinates, and "
                f"these frames carry no `sign`, so they have not been oriented. "
                f"Handle methods orient for you — game.event_windows(...), "
                f"game.clock_window(...) — or call "
                f"kairoskit.window.orient(frames, game.signs) yourself."
            )
        if missing:
            raise ModelError(
                f"{type(self).__name__} needs {missing}, which these frames do not "
                f"have. Got: {self.columns}"
            )

    @cached_property
    def columns(self) -> list[str]:
        """The frames' column names, read from metadata without touching a row."""
        return self.frames.collect_schema().names()

    def _cols_required(self, *columns: str, method: str) -> None:
        """Raise unless the frames carry `columns`, which `method` reads beyond `requires`."""
        if missing := [c for c in columns if c not in self.columns]:
            raise ModelError(
                f"{method} needs {missing}; tracking from `game.tracking` or "
                f"`season.tracked.tracking` carries them."
            )

    def _frame_keys(self) -> list[str]:
        """What identifies a frame: `frameIdx` restarts every period of every game,
        and event windows repeat a frame once per event."""
        return ["gameId", "period", "frameIdx"] + (
            ["eventId"] if "eventId" in self.columns else []
        )

    def _group_keys(self) -> list[str]:
        """A frame's keys without `frameIdx`: what a run of frames lives inside."""
        return [k for k in self._frame_keys() if k != "frameIdx"]

    def _player_keys(self) -> list[str]:
        """What identifies one player's run of frames."""
        return ["gameId", "period", "playerId"] + (
            ["eventId"] if "eventId" in self.columns else []
        )


def ball_handler(column: str, keys: list[str]) -> pl.Expr:
    """The ball handler's `column` on each frame, null while the ball is in the air.

    A window over `keys`, so apply it while all ten players are in the rows —
    before filtering to one team.
    """
    return (
        pl.col(column)
        .filter(pl.col("playerId") == pl.col("ballHandlerId"))
        .first()
        .over(keys)
    )


def ball(keys: list[str]) -> tuple[pl.Expr, pl.Expr]:
    """Where the ball is, `(x, y)`: the handler while someone holds it, else
    SkillCorner's extrapolated ball — the ball is never detected, the handler is.
    A window, as `ball_handler`."""
    return (
        pl.coalesce(ball_handler("x", keys), "ballX"),
        pl.coalesce(ball_handler("y", keys), "ballY"),
    )


def best_pairing(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cheapest one-to-one pairing of `PER_SIDE` rows with `PER_SIDE` columns.

    `cost` is `(..., 5, 5)`; returns the total, `(...)`, and each row's column,
    `(..., 5)`. All 120 pairings at once, as one matrix product against which
    cells each uses: for five, far faster than a Hungarian solve per frame, and
    4x faster than indexing the cells. To maximise, pass `-cost`.
    """
    totals = cost.reshape(*cost.shape[:-2], PER_SIDE**2) @ _PAIRING_CELLS
    best = totals.argmin(-1)
    return np.take_along_axis(totals, best[..., None], -1)[..., 0], _PAIRINGS[best]


def window_sum(values: np.ndarray, group: np.ndarray, window: int) -> np.ndarray:
    """`values` summed over `window` rows either side, never across a group.

    `group` numbers the rows' runs 0, 1, 2, ... in order, so each run is
    contiguous — a stint, a set. Prefix sums: one pass whatever the window.
    """
    n = len(values)
    cs = np.zeros((n + 1, *values.shape[1:]), dtype=values.dtype)
    np.cumsum(values, axis=0, out=cs[1:])
    i = np.arange(n)
    first = np.flatnonzero(np.diff(group, prepend=-1))
    last = np.append(first[1:], n)
    return (
        cs[np.minimum(last[group], i + window + 1)]
        - cs[np.maximum(first[group], i - window)]
    )


def viterbi(log_e: np.ndarray, run: np.ndarray, stay: float) -> np.ndarray:
    """The most likely state per chain per frame, from evidence and a stay rate.

    `log_e` is frames x chains x states, the log-likelihood of each state on
    each frame; `run` numbers the stretches of frames each chain decodes alone
    (a stoppage restarts it). A chain keeps its state with probability `stay`,
    else moves to any other equally. Returns frames x chains state indices.
    Needs at least 2 states and fewer than 128 (indices are int8).
    """
    if len(log_e) == 0:
        return np.empty(log_e.shape[:2], dtype=np.int8)
    states = log_e.shape[2]
    log_stay, log_switch = np.log(stay), np.log((1 - stay) / (states - 1))
    to = np.arange(states, dtype=np.int8)
    starts = np.flatnonzero(np.diff(run, prepend=-1))
    length = np.diff(np.append(starts, len(run)))
    delta, back = log_e[starts], np.empty(log_e.shape, dtype=np.int8)
    for t in range(1, length.max()):
        r = np.flatnonzero(length > t)
        i = starts[r] + t
        scores = delta[r]  # run x chain x state
        best = scores.argmax(2)
        switch = np.take_along_axis(scores, best[:, :, None], 2) + log_switch
        back[i] = np.where(scores + log_stay >= switch, to, best[:, :, None])
        delta[r] = np.maximum(scores + log_stay, switch) + log_e[i]
    state, out = delta.argmax(2), np.empty(log_e.shape[:2], dtype=np.int8)
    for t in range(length.max() - 1, -1, -1):
        r = np.flatnonzero(length > t)
        i = starts[r] + t
        out[i] = state[r]
        state[r] = np.take_along_axis(back[i], state[r][:, :, None], 2)[:, :, 0]
    return out

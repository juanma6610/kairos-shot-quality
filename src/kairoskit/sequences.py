"""Events as model-ready arrays: the tracking before each event, in one fixed shape.

`features.py` turns each shot into a row of hand-made summaries; this turns any
events into the movement itself, for sequence, set and graph models:

>>> seq = to_sequences(season.tracked, season.tracked.field_goal_attempts,
...                    actor="shooterId", before=2.0)
>>> seq.X.shape            # events × steps × entities × features
>>> seq.X[:, -1, 0]        # every event's actor, at the event

numpy only: no deep-learning framework is imported. Join labels and table
features on `event_ids`; split folds on `groups`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from kairoskit.load import Tracked
from kairoskit.models.kinematics import K_VELOCITY
from kairoskit.models.model import IS_ATTACK, PER_SIDE
from kairoskit.window import FPS

__all__ = ["BALL_SLOT", "ENTITIES", "FEATURES", "Sequences", "to_sequences"]

#: Entities per step: the attackers in slots 0-4 (the actor first), the defenders
#: in 5-9, the ball last.
ENTITIES = 2 * PER_SIDE + 1
BALL_SLOT = ENTITIES - 1
#: The features of every entity, in `X`'s last axis. Positions oriented, in feet;
#: players' `z` is 0 (tracking keeps them on the ground); flags 0 or 1.
FEATURES = ("x", "y", "z", "vx", "vy", "isAttack", "isActor", "isBallHandler", "isBall")
#: Frames a velocity difference spans: the `K_VELOCITY` convention, ending at the step.
_SPAN = 2 * K_VELOCITY
#: The window columns `_sequences` reads; selecting them first lets polars skip the rest.
_COLUMNS = (
    "eventId",
    "frameOffset",
    "playerId",
    "teamId",
    "offTeamId",
    "ballHandlerId",
    "x",
    "y",
    "ballX",
    "ballY",
    "ballZ",
)


@dataclass(frozen=True)
class Sequences:
    """`to_sequences`' arrays, row `i` of each the event `event_ids[i]`."""

    #: events × steps × `ENTITIES` × `FEATURES`, float32; NaN where unknown.
    X: np.ndarray = field(repr=False)
    #: events × steps × `ENTITIES`: True where the entity's position and velocity are known.
    mask: np.ndarray = field(repr=False)
    #: Each row's event id, in the order the events were given.
    event_ids: np.ndarray = field(repr=False)
    #: Each row's `gameId`: split folds on it, never across a game.
    groups: np.ndarray = field(repr=False)
    #: The label of each index of `X`'s last axis.
    names: tuple[str, ...] = FEATURES


def to_sequences(
    handle: Tracked, events: pl.DataFrame, *, actor: str, before: float
) -> Sequences:
    """The `before` seconds of tracking up to each event, as fixed-shape arrays.

    Parameters
    ----------
    handle
        `season.tracked`, or a `Game`, holding the events.
    events
        One row per event: `id`, `gameId`, `period`, `startFrame`, `offTeamId` and
        the `actor` column. Row `i` of every array is row `i` of `events`.
    actor
        The column naming the event's main player, an attacker: `shooterId` for
        shots, `passerId` for passes. They take slot 0.
    before
        Seconds before the event. Steps run from `before` back to the event's own
        frame, the last step; nothing after it is read.

    Returns
    -------
    Sequences
        `X` (events × `round(before * FPS) + 1` steps × `ENTITIES` × `FEATURES`),
        `mask`, `event_ids`, `groups` and `names`.

    Notes
    -----
    Slots are fixed once per event, on its own frame, and held through the window:
    attackers in 0-4 (the actor first, then by id), defenders in 5-9 by id, the ball
    in `BALL_SLOT`. A player not on court at the event (substituted during a
    stoppage in the window) has no slot and is left out.

    A window cut short by the data is padded, not stretched: its missing steps are
    NaN and `mask` False, and an event with no tracking at its own frame keeps an
    all-False row.
    """
    n_before = round(before * FPS)
    rows = (
        handle.event_windows(events, before=(n_before + _SPAN) / FPS)
        .select(_COLUMNS)
        .collect()
    )
    return _sequences(rows, events, actor=actor, n_before=n_before)


def _sequences(
    rows: pl.DataFrame, events: pl.DataFrame, *, actor: str, n_before: int
) -> Sequences:
    """`to_sequences` on window rows that reach `n_before + _SPAN` frames back."""
    required = ("id", "gameId", "offTeamId", actor)
    if missing := [c for c in required if c not in events.columns]:
        raise ValueError(
            f"events need {missing}; `offTeamId` keeps each window oriented one way."
        )
    steps = n_before + 1 + _SPAN
    index = events.select(eventId="id", actorId=actor).with_row_index("e")
    is_actor = pl.col("playerId") == pl.col("actorId")
    rows = rows.join(index, on="eventId").with_columns(
        t=pl.col("frameOffset") + steps - 1, attack=IS_ATTACK, isActor=is_actor
    )
    # Slots once per event, on its own frame: attackers 0-4 with the actor first, defenders 5-9.
    slots = (
        rows.filter(pl.col("frameOffset") == 0)
        .sort(
            "e", "attack", "isActor", "playerId", descending=[False, True, True, False]
        )
        .with_columns(
            slot=pl.int_range(pl.len()).over("e", "attack")
            + pl.when("attack").then(0).otherwise(PER_SIDE)
        )
        .select("e", "playerId", "slot")
    )
    players = rows.join(slots, on=["e", "playerId"])

    X = np.full(
        (events.height, steps, ENTITIES, len(FEATURES)), np.nan, dtype=np.float32
    )
    nan = pl.lit(None, pl.Float32)
    e, t, s = (players[c].to_numpy() for c in ("e", "t", "slot"))
    X[e, t, s] = (
        players.select(
            "x",
            "y",
            z=pl.lit(0.0),
            vx=nan,
            vy=nan,
            isAttack="attack",
            isActor="isActor",
            isBallHandler=(pl.col("playerId") == pl.col("ballHandlerId")).fill_null(
                False
            ),
            isBall=pl.lit(0.0),
        )
        .cast(pl.Float32)
        .to_numpy()
    )
    ball = players.unique(["e", "t"])  # only where the event could be anchored
    X[ball["e"].to_numpy(), ball["t"].to_numpy(), BALL_SLOT] = (
        ball.select(
            x="ballX",
            y="ballY",
            z="ballZ",
            vx=nan,
            vy=nan,
            isAttack=pl.lit(0.0),
            isActor=pl.lit(0.0),
            isBallHandler=pl.lit(0.0),
            isBall=pl.lit(1.0),
        )
        .cast(pl.Float32)
        .to_numpy()
    )

    # Backward-looking velocity, then drop the steps that only fed it.
    X[:, _SPAN:, :, 3:5] = (X[:, _SPAN:, :, 0:2] - X[:, :-_SPAN, :, 0:2]) * (
        FPS / _SPAN
    )
    X = X[:, _SPAN:]
    return Sequences(
        X=X,
        mask=np.isfinite(X[..., :5]).all(-1),
        event_ids=events["id"].to_numpy(),
        groups=events["gameId"].to_numpy(),
    )

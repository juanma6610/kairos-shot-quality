"""Reconcile the two coordinate frames the dataset ships.

An event's `location` is attack-normalised — SkillCorner puts the offensive
hoop at negative x for every team in every period — while tracking stays in the
camera's frame, which never moves. The two differ by exactly +1 or -1 on both
axes, which is a 180 degree rotation about centre court: the origin *is* centre
court and the court is symmetric about both axes, so one sign is the whole
transform.

This module derives that sign once, at build time, into
`cache/orientation.parquet`. Applying it to frames is `window.orient`.
"""

from __future__ import annotations

import polars as pl

from kairoskit.paths import Cache

__all__ = ["OrientationError", "build_orientation"]


class OrientationError(RuntimeError):
    """Event and tracking coordinates could not be reconciled."""


def build_orientation(cache: Cache, *, tolerance: float = 1.0) -> None:
    """Derive the sign that maps tracking coordinates onto event coordinates.

    An event's `location` is exactly the shooter's tracking (x, y) at
    `startFrame`, multiplied by +1 or -1: events are attack-normalised (the
    offensive hoop at negative x) while tracking stays in the camera's frame.
    The sign is constant for a team across a half and flips at the break. Join
    the result onto tracking and multiply x and y by `sign` to put a possession
    into the attacking team's frame — the same sign for all ten players.
    """
    shots = pl.scan_parquet(cache.events("shots")).select(
        gameId=pl.col("gameId"),
        period=pl.col("period"),
        frameIdx=pl.col("startFrame"),
        playerId=pl.col("shooterId"),
        teamId=pl.col("offTeamId"),
        x=pl.col("location").list.get(0),
        y=pl.col("location").list.get(1),
    )

    tracking = pl.scan_parquet(cache.tracking_all()).select(
        "gameId",
        "period",
        "frameIdx",
        "playerId",
        tx="x",
        ty="y",
        isDetected="isDetected",
    )

    cells = (
        shots.join(
            tracking, on=["gameId", "period", "frameIdx", "playerId"], how="inner"
        )
        .filter("isDetected")
        .with_columns(
            pos=(pl.col("tx") - pl.col("x")) ** 2 + (pl.col("ty") - pl.col("y")) ** 2,
            neg=(pl.col("tx") + pl.col("x")) ** 2 + (pl.col("ty") + pl.col("y")) ** 2,
        )
        .group_by("gameId", "period", "teamId")
        .agg(nShots=pl.len(), mp=pl.col("pos").median(), mn=pl.col("neg").median())
        .select(
            "gameId",
            "period",
            "teamId",
            "nShots",
            sign=pl.when(pl.col("mn") < pl.col("mp"))
            .then(-1)
            .otherwise(1)
            .cast(pl.Int8),
            residual=pl.min_horizontal("mp", "mn").sqrt(),
        )
        .sort("gameId", "period", "teamId")
        .collect()
    )

    if cells.is_empty():
        raise OrientationError("no shot matched a detected tracking frame")
    if (worst := cells["residual"].max()) > tolerance:
        raise OrientationError(
            f"tracking and event coordinates disagree by up to {worst:.2f} ft; "
            f"expected < {tolerance}. The frame convention may have changed."
        )

    cells.write_parquet(cache.orientation(), compression="zstd")

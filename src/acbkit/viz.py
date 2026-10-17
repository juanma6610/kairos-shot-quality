"""mplbasketball adapters: our frames, drawn on its court.

The only module that draws. `court.py` stays headless so geometry is cheap to
test; everything matplotlib lives here.

mplbasketball's `fiba` court is already our coordinate system — feet, origin at
centre court, length along x — so no transform is needed. Its hoop agrees with
the one fitted from the shot locations to well under the width of a line.

Nothing here computes: the functions take frames a caller has already filtered
and put them on an axes.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from mplbasketball import Court as _MplCourt

__all__ = [
    "centroid",
    "control",
    "court",
    "hull",
    "shot_chart",
    "snapshot",
    "trajectories",
    "voronoi",
]

#: Holds no state and reads nothing: court parameters only.
_FIBA = _MplCourt(court_type="fiba", origin="center", units="ft")

_SIDE_COLOR = {"home": "#1f77b4", "away": "#d62728"}
#: Team shapes are about attack and defence, not home and away.
_ATTACK_COLOR, _DEFENCE_COLOR = "#d62728", "#1f77b4"


def _team_color(row: dict) -> str:
    return _ATTACK_COLOR if row["teamId"] == row["offTeamId"] else _DEFENCE_COLOR


def court(ax: Axes | None = None, *, half: bool = False, **kwargs: Any) -> Axes:
    """A FIBA court, in the coordinates SkillCorner delivers.

    Parameters
    ----------
    ax
        Draw here. A new figure is created when this is None.
    half
        Draw only the attacking half — negative x, where the hoop is once
        coordinates are attack-normalised. Oriented shots all land there.
    **kwargs
        Passed to `mplbasketball.Court.draw`: `line_color`, `court_color`,
        `paint_color`, `pad`, `showaxis`.

    Returns
    -------
    Axes
        The axes drawn on, so a caller can keep plotting.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6), dpi=200)
    return _FIBA.draw(ax=ax, orientation="hl" if half else "h", **kwargs)


def shot_chart(shots: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Scatter shot locations: made filled, missed as crosses.

    Reads `location`, the attack-normalised (x, y) that ships with the event, so
    pass shots as delivered.

    Parameters
    ----------
    shots
        Any slice of a `shots` table. Filter before calling: `three`, `contested`
        and the rest are the caller's business.
    **kwargs
        Passed to both `scatter` calls, e.g. `s` or `alpha`.
    """
    located = shots.filter(pl.col("location").is_not_null()).with_columns(
        x=pl.col("location").list.get(0),
        y=pl.col("location").list.get(1),
    )
    if ax is None:
        ax = court(half=True)
    style = {"s": 24, "alpha": 0.8} | kwargs
    for made, marker, color in ((True, "o", "#1a7f37"), (False, "x", "#b3261e")):
        hit = located.filter(pl.col("outcome") == made)
        ax.scatter(
            hit["x"],
            hit["y"],
            marker=marker,
            color=color,
            label="made" if made else "missed",
            **style,
        )
    return ax


def snapshot(
    frame: pl.DataFrame, ax: Axes | None = None, *, jerseys: bool = True
) -> Axes:
    """Draw one tracking frame: ten players by side, the ball if it is attached.

    Parameters
    ----------
    frame
        Exactly one frame's rows, as `game.event_window(...)` returns for an
        instantaneous event. Slice a span yourself — which frame of a play to
        draw is a decision this function should not make for you.
    jerseys
        Label each player with their number.

    Raises
    ------
    ValueError
        If the rows span more than one frame.
    """
    spanned = frame.select("period", "frameIdx").unique().height
    if spanned != 1:
        raise ValueError(
            f"snapshot draws one frame, got {spanned}. Pick one first, e.g. "
            f'frames.filter(pl.col("frameIdx") == shot["startFrame"]).'
        )
    if ax is None:
        ax = court()
    for side, rows in frame.group_by("side"):
        ax.scatter(
            rows["x"],
            rows["y"],
            s=120,
            zorder=3,
            color=_SIDE_COLOR.get(str(side[0]), "grey"),
            label=str(side[0]),
        )
    if jerseys:
        for row in frame.iter_rows(named=True):
            ax.annotate(
                row["jersey"],
                (row["x"], row["y"]),
                ha="center",
                va="center",
                fontsize=5,
                color="white",
                zorder=4,
            )
    if "ballX" in frame.columns:
        ball = frame.row(0, named=True)
        ax.scatter(
            ball["ballX"],
            ball["ballY"],
            s=40,
            zorder=5,
            color="#f0a30a",
            edgecolor="black",
            linewidth=0.3,
            label="ball",
        )
    return ax


def trajectories(frames: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Draw each player's path over a span, attack red and defence blue.

    A dot marks where each player ends, and the ball's path is drawn when
    `ballX` is attached. The ball is always extrapolated, never detected.

    Parameters
    ----------
    frames
        Oriented rows of one span — one event's window, say a shot's last few
        seconds up to release. Every row given is drawn, so filter first.
    **kwargs
        Passed to the players' `Axes.plot`, e.g. `linewidth` or `alpha`.
    """
    if ax is None:
        ax = court()
    style = {"linewidth": 1.2, "alpha": 0.9, "zorder": 3} | kwargs
    for _, path in frames.sort("period", "frameIdx").group_by(
        "playerId", maintain_order=True
    ):
        color = _team_color(path.row(0, named=True))
        ax.plot(path["x"], path["y"], color=color, **style)
        ax.scatter(path["x"][-1], path["y"][-1], s=40, color=color, zorder=4)
    if "ballX" in frames.columns:
        ball = frames.unique(["period", "frameIdx"]).sort("period", "frameIdx")
        ax.plot(
            ball["ballX"],
            ball["ballY"],
            color="#f0a30a",
            linestyle="--",
            linewidth=1.0,
            zorder=5,
            label="ball",
        )
    return ax


def hull(hulls: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Fill each team's convex hull, attack red and defence blue.

    Parameters
    ----------
    hulls
        Rows of `Space.convex_hull()` for the frame to draw. Filter to one
        frame first; every row given is drawn.
    **kwargs
        Passed to `Axes.fill`, e.g. `alpha`.
    """
    if ax is None:
        ax = court()
    style = {"alpha": 0.2, "zorder": 2} | kwargs
    for row in hulls.iter_rows(named=True):
        ax.fill(row["hullX"], row["hullY"], color=_team_color(row), **style)
    return ax


def centroid(centroids: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Mark each team's centroid, attack red and defence blue.

    Parameters
    ----------
    centroids
        Rows of `Space.centroid()` for the frame to draw — or several frames,
        to trace how a team's centre moves.
    **kwargs
        Passed to `Axes.scatter`, e.g. `s`.
    """
    if ax is None:
        ax = court()
    style = {
        "s": 90,
        "marker": "X",
        "zorder": 4,
        "edgecolor": "black",
        "linewidth": 0.5,
    } | kwargs
    ax.scatter(
        centroids["centroidX"],
        centroids["centroidY"],
        color=[_team_color(r) for r in centroids.iter_rows(named=True)],
        **style,
    )
    return ax


def voronoi(cells: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Fill each player's Voronoi cell, attack red and defence blue.

    Parameters
    ----------
    cells
        Rows of `Control.voronoi()` or `Control.attacking_half_voronoi()` for one
        frame. Draw it under `snapshot` so the players sit on their cells.
    **kwargs
        Passed to `Axes.fill`, e.g. `alpha`.
    """
    if ax is None:
        ax = court()
    style = {
        "alpha": 0.25,
        "zorder": 1,
        "edgecolor": "white",
        "linewidth": 0.8,
    } | kwargs
    for row in cells.drop_nulls("cellX").iter_rows(named=True):
        ax.fill(row["cellX"], row["cellY"], facecolor=_team_color(row), **style)
    return ax


def control(surface: pl.DataFrame, ax: Axes | None = None, **kwargs: Any) -> Axes:
    """Shade the court by who controls it: attack red, defence blue, contested white.

    Parameters
    ----------
    surface
        Rows of `Control.control_surface()` for one frame. Draw it under
        `snapshot` so the players sit on their space; redraw frame by frame
        with `FuncAnimation` to watch control shift.
    **kwargs
        Passed to `Axes.imshow`, e.g. `alpha`.
    """
    if ax is None:
        ax = court()
    grid = surface.sort("gridY", "gridX")
    xs, ys = grid["gridX"].unique(), grid["gridY"].unique()
    dx, dy = (
        (xs.max() - xs.min()) / (len(xs) - 1) / 2,
        (ys.max() - ys.min()) / (len(ys) - 1) / 2,
    )
    style = {
        "cmap": "RdBu_r",
        "vmin": 0.0,
        "vmax": 1.0,
        "alpha": 0.5,
        "zorder": 0,
        "origin": "lower",
        "interpolation": "bilinear",
        "extent": (xs.min() - dx, xs.max() + dx, ys.min() - dy, ys.max() + dy),
    } | kwargs
    ax.imshow(grid["pAttack"].to_numpy().reshape(len(ys), len(xs)), **style)
    return ax

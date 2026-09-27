"""mplbasketball adapters: our frames, drawn on its court.

The only module that draws. `court.py` stays headless so geometry is cheap to
test; everything matplotlib lives here.

mplbasketball's `fiba` court is already our coordinate system — feet, origin at
centre court, length along x — so no transform is needed. Its hoop sits 0.015 ft
from the one fitted from the shot locations, which is below the width of a line.

Nothing here computes: the functions take frames a caller has already filtered
and put them on an axes.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.axes import Axes
from mplbasketball import Court as _MplCourt

__all__ = ["court", "shot_chart", "snapshot"]

#: Holds no state and reads nothing: court parameters only.
_FIBA = _MplCourt(court_type="fiba", origin="center", units="ft")

_SIDE_COLOR = {"home": "#1f77b4", "away": "#d62728"}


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
        ax.scatter(hit["x"], hit["y"], marker=marker, color=color,
                   label="made" if made else "missed", **style)
    return ax


def snapshot(frame: pl.DataFrame, ax: Axes | None = None, *, jerseys: bool = True) -> Axes:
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
            f'frames.filter(pl.col("frameIdx") == shot["startFrame"]).')
    if ax is None:
        ax = court()
    for side, rows in frame.group_by("side"):
        ax.scatter(rows["x"], rows["y"], s=120, zorder=3,
                   color=_SIDE_COLOR.get(str(side[0]), "grey"), label=str(side[0]))
    if jerseys:
        for row in frame.iter_rows(named=True):
            ax.annotate(row["jersey"], (row["x"], row["y"]), ha="center", va="center",
                        fontsize=5, color="white", zorder=4)
    if "ballX" in frame.columns:
        ball = frame.row(0, named=True)
        ax.scatter(ball["ballX"], ball["ballY"], s=40, zorder=5,
                   color="#f0a30a", edgecolor="black", linewidth=0.3, label="ball")
    return ax

"""A FIBA court as Plotly shapes, from `kairoskit.court`'s numbers.

Two layouts. The **half court** stands the attacked basket at the top, seen from
the hoop: display x is the court's y (the attacker's left is on the viewer's
right), display y is the court's x, baseline at the top, halfway line at the
bottom. Shots and release frames are drawn on it. The **full court** keeps the
court's own axes for the Play view, the attacked hoop at negative x on the left.

`to_half(x, y)` maps attack-normalised court coordinates onto the half court's
display axes; everything drawn on it goes through that one function.
"""

from __future__ import annotations

import copy
import math
from functools import cache

import numpy as np
import plotly.graph_objects as go

from app import palette
from kairoskit.court import FIBA, Court

#: Radius of the free-throw and centre circles, in feet: 1.8 m.
CIRCLE_RADIUS = 1.8 / 0.3048
#: The hoop's radius and the backboard's half width and offset behind the hoop.
HOOP_RADIUS = 0.75
BOARD_HALF = 3.0
BOARD_OFFSET = 1.25
#: Padding around the lines, in feet.
PAD = 2.0
#: Width of the team colour chips at the scoreboard's ends, in feet.
SCOREBOARD_CHIP = 0.9


def to_half(x, y):
    """Court `(x, y)`, attack-normalised, to the half court's display axes."""
    return y, x


def _arc(cx: float, cy: float, r: float, start: float, end: float, n: int = 48):
    t = np.linspace(start, end, n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def _floor(fig: go.Figure, xs, ys) -> None:
    """The floor under the lines: one warm rectangle over the court's extent."""
    fig.add_shape(
        type="rect",
        x0=float(min(xs)),
        x1=float(max(xs)),
        y0=float(min(ys)),
        y1=float(max(ys)),
        fillcolor=palette.COURT_FLOOR,
        line={"width": 0},
        layer="below",
    )


def _path(xs, ys) -> str:
    return "M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in zip(xs, ys, strict=True))


def _line(fig: go.Figure, xs, ys, dash: str = "solid") -> None:
    fig.add_shape(
        type="path",
        path=_path(xs, ys),
        line={
            "color": palette.COURT_LINE,
            "width": palette.COURT_LINE_WIDTH,
            "dash": dash,
        },
        layer="below",
    )


def _paint(fig: go.Figure, xs, ys, color: str) -> None:
    """A painted area of the floor, under the lines."""
    fig.add_shape(
        type="path",
        path=_path(xs, ys) + " Z",
        fillcolor=color,
        line={"width": 0},
        layer="below",
    )


def scoreboard(
    fig: go.Figure, y0: float, y1: float, *, half: float, clock: float, score: float
) -> None:
    """The scoreboard's blocks, shared by the Shot and Play views: the attack's
    and defence's team blocks either side of a dark clock block (`clock` either
    side of 0), a score cell `score` wide beside the clock on each side, each
    team's colour chip at the ends, and an outline, `half` either side of 0,
    between `y0` and `y1`. Text and logos are each view's own."""
    chip = SCOREBOARD_CHIP
    for x0, x1, fill in (
        (-half, -clock, palette.SURFACE),
        (-clock, clock, palette.PAGE),
        (clock, half, palette.SURFACE),
        (-clock - score, -clock, palette.RAISED),
        (clock, clock + score, palette.RAISED),
        (-half, -half + chip, palette.ATTACK),
        (half - chip, half, palette.DEFENCE),
    ):
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=fill,
            line={"width": 0},
            layer="below",
        )
    fig.add_shape(
        type="rect",
        x0=-half,
        x1=half,
        y0=y0,
        y1=y1,
        line={"width": 1, "color": palette.AXIS},
        layer="below",
    )


def half_court(court: Court = FIBA) -> go.Figure:
    """The attacked half, hoop at the top. Add traces in `to_half` coordinates.
    A copy of one drawn once: copying is ~3x faster than drawing it again."""
    return copy.deepcopy(_half_court(court))


def full_court(court: Court = FIBA) -> go.Figure:
    """The whole court in its own axes, the attacked hoop at negative x. A copy
    of one drawn once, as `half_court`."""
    return copy.deepcopy(_full_court(court))


@cache
def _half_court(court: Court) -> go.Figure:
    fig = go.Figure()
    hx, hy = court.hoop_x, court.hoop_y
    base = -court.x_limit
    ft = court.free_throw_line_x
    lane = court.paint_width / 2
    cb = court.corner_break

    def path(xs, ys, dash="solid"):
        u, v = to_half(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
        _line(fig, u, v, dash)

    def paint(xs, ys, color):
        u, v = to_half(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float))
        _paint(fig, u, v, color)

    theta = math.atan2(court.corner_three_y, cb)
    _floor(
        fig, *to_half(np.array([base, 0.0]), np.array([-court.y_limit, court.y_limit]))
    )
    # Paint first, lines over it, as the full court: inside the arc, the key,
    # the half of the centre circle on this side.
    ax, ay = _arc(hx, hy, court.three_point_radius, -theta, theta)
    paint([base, *ax, base], [ay[0], *ay, ay[-1]], palette.COURT_ARC)
    paint([base, ft, ft, base], [-lane, -lane, lane, lane], palette.COURT_PAINT)
    cx, cy = _arc(0.0, 0.0, CIRCLE_RADIUS, math.pi / 2, 3 * math.pi / 2)
    paint(cx, cy, palette.COURT_PAINT)
    # Boundary of the half: baseline, both sidelines, halfway line.
    path(
        [base, base, 0.0, 0.0, base],
        [-court.y_limit, court.y_limit, court.y_limit, -court.y_limit, -court.y_limit],
    )
    # Key, and the free-throw circle: solid facing the court, dashed inside the key.
    path([base, ft, ft, base], [-lane, -lane, lane, lane])
    cx, cy = _arc(ft, hy, CIRCLE_RADIUS, -math.pi / 2, math.pi / 2)
    path(cx, cy)
    cx, cy = _arc(ft, hy, CIRCLE_RADIUS, math.pi / 2, 3 * math.pi / 2)
    path(cx, cy, dash="dash")
    # Restricted area: the arc facing the court.
    cx, cy = _arc(hx, hy, court.restricted_radius, -math.pi / 2, math.pi / 2)
    path(cx, cy)
    # Three-point line: corner lines to where they meet the arc, then the arc.
    for s in (-1, 1):
        path([base, hx + cb], [s * court.corner_three_y, s * court.corner_three_y])
    path(ax, ay)
    # Hoop and backboard.
    cx, cy = _arc(hx, hy, HOOP_RADIUS, 0, 2 * math.pi, 32)
    path(cx, cy)
    path([hx - BOARD_OFFSET, hx - BOARD_OFFSET], [-BOARD_HALF, BOARD_HALF])
    # Centre circle, the half on this side.
    cx, cy = _arc(0.0, 0.0, CIRCLE_RADIUS, math.pi / 2, 3 * math.pi / 2)
    path(cx, cy)

    fig.update_xaxes(
        range=[-court.y_limit - PAD, court.y_limit + PAD],
        visible=False,
        fixedrange=True,
        constrain="domain",
    )
    fig.update_yaxes(
        range=[PAD, base - PAD],  # reversed: baseline at the top
        visible=False,
        fixedrange=True,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        margin={"l": 0, "r": 0, "t": 0, "b": 28},
        font={"family": palette.FONT, "color": palette.INK},
        showlegend=True,
        legend={  # below the halfway line, off the court
            "orientation": "h",
            "yanchor": "top",
            "y": -0.01,
            "xanchor": "center",
            "x": 0.5,
            "font": {"color": palette.INK_SECONDARY},
            "traceorder": "normal",
        },
        dragmode=False,
    )
    return fig


@cache
def _full_court(court: Court) -> go.Figure:
    fig = go.Figure()
    xl, yl = court.x_limit, court.y_limit
    lane = court.paint_width / 2
    cb = court.corner_break
    theta = math.atan2(court.corner_three_y, cb)

    _floor(fig, np.array([-xl, xl]), np.array([-yl, yl]))
    # Paint first, lines over it: inside each arc, each key, the centre circle.
    for end in (-1, 1):
        hx, base = end * abs(court.hoop_x), end * xl
        facing = 0.0 if end < 0 else math.pi
        ax, ay = _arc(hx, 0.0, court.three_point_radius, facing - theta, facing + theta)
        _paint(fig, [base, *ax, base], [ay[0], *ay, ay[-1]], palette.COURT_ARC)
        ft = end * abs(court.free_throw_line_x)
        _paint(
            fig, [base, ft, ft, base], [-lane, -lane, lane, lane], palette.COURT_PAINT
        )
    cx, cy = _arc(0.0, 0.0, CIRCLE_RADIUS, 0, 2 * math.pi)
    _paint(fig, cx, cy, palette.COURT_PAINT)

    _line(fig, [-xl, xl, xl, -xl, -xl], [-yl, -yl, yl, yl, -yl])
    _line(fig, [0.0, 0.0], [-yl, yl])
    _line(fig, cx, cy)
    for end in (-1, 1):  # the attacked end is -1
        hx = end * abs(court.hoop_x)
        base = end * xl
        ft = end * abs(court.free_throw_line_x)
        facing = 0.0 if end < 0 else math.pi
        _line(fig, [base, ft, ft, base], [-lane, -lane, lane, lane])
        # Free-throw circle: solid facing the court, dashed inside the key.
        cx, cy = _arc(
            ft, 0.0, CIRCLE_RADIUS, facing - math.pi / 2, facing + math.pi / 2
        )
        _line(fig, cx, cy)
        cx, cy = _arc(
            ft, 0.0, CIRCLE_RADIUS, facing + math.pi / 2, facing + 3 * math.pi / 2
        )
        _line(fig, cx, cy, dash="dash")
        cx, cy = _arc(
            hx, 0.0, court.restricted_radius, facing - math.pi / 2, facing + math.pi / 2
        )
        _line(fig, cx, cy)
        for s in (-1, 1):
            _line(
                fig,
                [base, hx - end * cb],
                [s * court.corner_three_y, s * court.corner_three_y],
            )
        cx, cy = _arc(hx, 0.0, court.three_point_radius, facing - theta, facing + theta)
        _line(fig, cx, cy)
        cx, cy = _arc(hx, 0.0, HOOP_RADIUS, 0, 2 * math.pi, 32)
        _line(fig, cx, cy)
        _line(fig, [hx + end * BOARD_OFFSET] * 2, [-BOARD_HALF, BOARD_HALF])

    fig.update_xaxes(
        range=[-xl - PAD, xl + PAD], visible=False, fixedrange=True, constrain="domain"
    )
    fig.update_yaxes(
        range=[-yl - PAD, yl + PAD],
        visible=False,
        fixedrange=True,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        font={"family": palette.FONT, "color": palette.INK},
        dragmode=False,
    )
    return fig

"""FIBA court geometry, in the coordinate system SkillCorner delivers.

Feet, origin at centre court. The offensive hoop is at negative x once event
coordinates are attack normalised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BLOCK_MARGIN",
    "BLOCK_OFFSET",
    "CORNER_THREES",
    "COURT_ZONES",
    "FAR_DISTANCE",
    "FIBA",
    "FT_PER_M",
    "MIDDLE_ANGLE",
    "PAINT_ZONES",
    "SPOT_MARGIN",
    "Court",
    "angle",
    "angle_to_hoop",
    "distance",
    "distance_to_hoop",
    "grid",
    "in_paint",
    "in_restricted_area",
    "is_corner",
    "is_inside",
    "is_middle",
    "is_three",
    "spots",
]


#: What the geometry helpers take and return. They are plain arithmetic, so
#: polars expressions work too; left out of the hint to keep polars unimported.
Num = float | np.ndarray

#: Feet per metre. The data is in feet.
FT_PER_M = 1 / 0.3048
# Court zones, as SkillCorner labels shots in `region`.
MIDDLE_ANGLE = 22.5
#: A three beyond this is `far`: 10 m, in feet. Somewhere between the longest
#: ordinary three (30.2 ft) and the shortest far one (33.5); only 3 shots are far.
FAR_DISTANCE = 10 * FT_PER_M
#: SkillCorner's shot `region` names, so tracking occupancy and shots share them.
COURT_ZONES = (
    "ra",
    "key",
    "left corner two",
    "left wing two",
    "middle two",
    "right wing two",
    "right corner two",
    "left corner three",
    "left wing three",
    "middle three",
    "right wing three",
    "right corner three",
    "far",
    "backcourt",
)
#: The `COURT_ZONES` of the key, restricted area included.
PAINT_ZONES = ("ra", "key")
#: The `COURT_ZONES` of the corner threes.
CORNER_THREES = ("left corner three", "right corner three")

#: Feet outside the three-point arc that a perimeter spot (top, wing, high wing)
#: stands. Convention; players' mean offset from each spot is 1-3.5 ft.
SPOT_MARGIN = 3.0

#: Feet in front of the hoop (along x) that the `block` spot stands. Convention.
BLOCK_OFFSET = 3.0
#: Feet outside the lane line that the `block` and `high block` spots stand. Convention.
BLOCK_MARGIN = 1.0


@dataclass(frozen=True)
class Court:
    """Immutable court dimensions in feet."""

    length: float
    width: float
    hoop_x: float
    hoop_y: float
    three_point_radius: float
    corner_three_y: float
    restricted_radius: float
    paint_width: float
    free_throw_x: float  # free-throw line, measured from the baseline

    @property
    def x_limit(self) -> float:
        """Half the court length: the baseline, as +/- x."""
        return self.length / 2

    @property
    def y_limit(self) -> float:
        """Half the court width: the sideline, as +/- y."""
        return self.width / 2

    @property
    def free_throw_line_x(self) -> float:
        """The free-throw line, as x on the attacked (negative-x) half."""
        return -self.x_limit + self.free_throw_x

    @property
    def corner_break(self) -> float:
        """How far out from the hoop the straight corner line meets the arc."""
        return math.sqrt(self.three_point_radius**2 - self.corner_three_y**2)


FIBA = Court(
    length=91.8635,
    width=49.2126,
    hoop_x=-40.75,
    hoop_y=0.0,
    three_point_radius=22.146,
    corner_three_y=21.65,
    restricted_radius=1.25 * FT_PER_M,
    paint_width=4.9 * FT_PER_M,
    free_throw_x=5.8 * FT_PER_M,
)


def distance(x0: Num, y0: Num, x1: Num, y1: Num) -> Num:
    """Euclidean distance from `(x0, y0)` to `(x1, y1)`, in feet."""
    return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5


def distance_to_hoop(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Euclidean distance from `(x, y)` to the hoop, in feet.

    Coordinates must be **attack-normalised**. The hoop is fixed at negative x, so
    on raw camera frame tracking half the possessions are at the other end and this
    measures to the wrong basket.

    """
    return distance(x, y, court.hoop_x, court.hoop_y)


def angle(x0: Num, y0: Num, x1: Num, y1: Num) -> Num:
    """Direction from `(x0, y0)` to `(x1, y1)`, in degrees: 0 along +x, positive
    toward +y, in (-180, 180].
    """
    return np.degrees(np.arctan2(y1 - y0, x1 - x0))


def angle_to_hoop(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Direction of `(x, y)` seen from the hoop, in degrees: 0 straight out along
    the court, +/-90 along the baseline. Take `abs` for a side-free angle.
    """
    return angle(court.hoop_x, court.hoop_y, x, y)


def is_inside(x: Num, y: Num, court: Court = FIBA, *, margin: float = 0.0) -> Num:
    """Is this position within the court boundary?"""
    return (abs(x) <= court.x_limit + margin) & (abs(y) <= court.y_limit + margin)


# Zone tests. Plain arithmetic with `&` and `|`, never `and`/`or`, so each works
# on floats, numpy arrays and polars expressions alike. Coordinates must be
# attack-normalised: the attacked hoop is the one at `court.hoop_x`.


def in_restricted_area(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Within the restricted-area arc: `court.restricted_radius` of the hoop."""
    return distance_to_hoop(x, y, court) <= court.restricted_radius


def in_paint(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Inside the key, baseline to the free-throw line."""
    return (abs(y - court.hoop_y) <= court.paint_width / 2) & (
        x <= court.free_throw_line_x
    )


def is_three(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Beyond the three-point line: past the corner line or outside the arc.

    For tracking, which has no labels. Shots ship their own `three`; use it.
    """
    return (abs(y - court.hoop_y) > court.corner_three_y) | (
        distance_to_hoop(x, y, court) > court.three_point_radius
    )


def is_corner(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Wider from the hoop than where the corner line meets the arc: the
    corner, two or three. Separates every labelled corner shot from every wing
    shot."""
    return (
        abs(y - court.hoop_y) * court.corner_break
        > (x - court.hoop_x) * court.corner_three_y
    )


def is_middle(x: Num, y: Num, court: Court = FIBA) -> Num:
    """Within `MIDDLE_ANGLE` of straight out from the hoop."""
    return abs(y - court.hoop_y) <= math.tan(math.radians(MIDDLE_ANGLE)) * (
        x - court.hoop_x
    )


def spots(court: Court = FIBA) -> dict[str, tuple[float, float]]:
    """The half court's named spots, attack-normalised, from its lines.

    `top`, then `wing`, `corner`, `high wing` (the free-throw line extended,
    outside the arc), `elbow`, `block` and `high block`, each with ` L` (positive
    y) and ` R`. Perimeter spots stand `SPOT_MARGIN` outside the arc.
    """
    hx, lane = court.hoop_x, court.paint_width / 2
    r = court.three_point_radius + SPOT_MARGIN
    free_throw = court.free_throw_line_x
    block_x, block_y = hx + BLOCK_OFFSET, lane + BLOCK_MARGIN
    left = {
        "wing": (hx + r / math.sqrt(2), r / math.sqrt(2)),
        "corner": (hx, (court.corner_three_y + court.y_limit) / 2),
        "high wing": (free_throw, math.sqrt(r**2 - (free_throw - hx) ** 2)),
        "elbow": (free_throw, lane),
        "block": (block_x, block_y),
        "high block": ((block_x + free_throw) / 2, block_y),
    }
    out = {"top": (hx + r, 0.0)}
    for name, (x, y) in left.items():
        out[f"{name} L"], out[f"{name} R"] = (x, y), (x, -y)
    return out


def grid(step: float, court: Court = FIBA) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Cell centres tiling `court` exactly, in cells of about `step` feet.

    Returns `(points, cell_area, (nx, ny))`: an `(nx * ny, 2)` array of centres,
    x varying fastest, so values per cell reshape to `(ny, nx)` for an image;
    the area of one cell; and the grid's shape. The step is rounded so that a
    whole number of cells spans each side, and the areas sum to the court's.
    """
    nx, ny = round(court.length / step), round(court.width / step)
    gx, gy = np.meshgrid(
        (np.arange(nx) + 0.5) * court.length / nx - court.x_limit,
        (np.arange(ny) + 0.5) * court.width / ny - court.y_limit,
    )
    return (
        np.column_stack([gx.ravel(), gy.ravel()]),
        court.length * court.width / (nx * ny),
        (nx, ny),
    )

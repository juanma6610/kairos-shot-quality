"""FIBA court geometry, in the coordinate system SkillCorner delivers.

Feet, origin at centre court. The offensive hoop is at negative x once event
coordinates are attack-normalised. 
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["COURT_ZONES", "FAR_DISTANCE", "FIBA", "FT_PER_M", "MIDDLE_ANGLE", "Court", "distance_to_hoop", "grid", "in_paint",
           "in_restricted_area", "is_corner", "is_inside", "is_middle", "is_three"]


#: Feet per metre. The data is in feet; FIBA rules and sport science are in metres.
FT_PER_M = 1 / 0.3048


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
    free_throw_x: float          # free-throw line, measured from the baseline

    @property
    def x_limit(self) -> float:
        """Half the court length: the baseline, as +/- x."""
        return self.length / 2

    @property
    def y_limit(self) -> float:
        """Half the court width: the sideline, as +/- y."""
        return self.width / 2

    @property
    def corner_break(self) -> float:
        """How far out from the hoop the straight corner line meets the arc."""
        return math.sqrt(self.three_point_radius ** 2 - self.corner_three_y ** 2)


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

# Court zones, as SkillCorner labels shots in `region`. 
MIDDLE_ANGLE = 22.5
#: A three beyond this is `far`: 10 m, in feet. Somewhere between the longest
#: ordinary three (30.2 ft) and the shortest far one (33.5); only 3 shots are far.
FAR_DISTANCE = 10 * FT_PER_M
#: SkillCorner's shot `region` names, so tracking occupancy and shots share them.
COURT_ZONES = ("ra", "key",
               "left corner two", "left wing two", "middle two", "right wing two",
               "right corner two",
               "left corner three", "left wing three", "middle three", "right wing three",
               "right corner three",
               "far", "backcourt")

def distance_to_hoop(x: float, y: float, court: Court = FIBA) -> float:
    """Euclidean distance from `(x, y)` to the hoop, in feet.

    Coordinates must be **attack-normalised**. The hoop is fixed at negative x, so
    on raw camera-frame tracking half the possessions are at the other end and this
    measures to the wrong basket.

    """
    return ((x - court.hoop_x) ** 2 + (y - court.hoop_y) ** 2) ** 0.5


def is_inside(x: float, y: float, court: Court = FIBA, *, margin: float = 0.0) -> bool:
    """Is this position within the court boundary?

    Tracking includes bench and out-of-bounds detections, so filter before
    computing any spatial feature.

    >>> is_inside(0.0, 0.0)
    True
    >>> is_inside(59.9, 0.0)
    False
    """
    return (abs(x) <= court.x_limit + margin) & (abs(y) <= court.y_limit + margin)


# Zone tests. Plain arithmetic with `&` and `|`, never `and`/`or`, so each works
# on floats, numpy arrays and polars expressions alike. Coordinates must be
# attack-normalised: the attacked hoop is the one at `court.hoop_x`.

def in_restricted_area(x, y, court: Court = FIBA):
    """Within the restricted-area arc: 1.25 m of the hoop."""
    return distance_to_hoop(x, y, court) <= court.restricted_radius


def in_paint(x, y, court: Court = FIBA):
    """Inside the key: 4.9 m wide, baseline to the free-throw line."""
    return ((abs(y - court.hoop_y) <= court.paint_width / 2)
            & (x + court.x_limit <= court.free_throw_x))


def is_three(x, y, court: Court = FIBA):
    """Beyond the three-point line: past the corner line or outside the arc.

    For tracking, which has no labels. Shots ship their own `three`; use it.
    """
    return ((abs(y - court.hoop_y) > court.corner_three_y)
            | (distance_to_hoop(x, y, court) > court.three_point_radius))


def is_corner(x, y, court: Court = FIBA):
    """Wider from the hoop than where the corner line meets the arc (77.85 deg
    on FIBA) — the corner, two or three. Separates every labelled corner shot
    from every wing shot."""
    return abs(y - court.hoop_y) * court.corner_break > (x - court.hoop_x) * court.corner_three_y


def is_middle(x, y, court: Court = FIBA):
    """Within `MIDDLE_ANGLE` of straight out from the hoop."""
    return abs(y - court.hoop_y) <= math.tan(math.radians(MIDDLE_ANGLE)) * (x - court.hoop_x)


def grid(step: float, court: Court = FIBA) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Cell centres tiling `court` exactly, in cells of about `step` feet.

    Returns `(points, cell_area, (nx, ny))`: an `(nx * ny, 2)` array of centres,
    x varying fastest, so values per cell reshape to `(ny, nx)` for an image;
    the area of one cell; and the grid's shape. The step is rounded so that a
    whole number of cells spans each side, and the areas sum to the court's.
    """
    nx, ny = round(court.length / step), round(court.width / step)
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * court.length / nx - court.x_limit,
                         (np.arange(ny) + 0.5) * court.width / ny - court.y_limit)
    return np.column_stack([gx.ravel(), gy.ravel()]), court.length * court.width / (nx * ny), (nx, ny)

"""FIBA court geometry, in the coordinate system SkillCorner delivers.

Feet, origin at centre court. The offensive hoop is at negative x once event
coordinates are attack-normalised. 
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FIBA", "Court", "is_inside"]


@dataclass(frozen=True)
class Court:
    """Immutable court dimensions in feet."""

    length: float
    width: float
    hoop_x: float
    hoop_y: float
    three_point_radius: float
    corner_three_x: float

    @property
    def x_limit(self) -> float:
        """Half the court length: the baseline, as +/- x."""
        return self.length / 2

    @property
    def y_limit(self) -> float:
        """Half the court width: the sideline, as +/- y."""
        return self.width / 2


FIBA = Court(
    length=91.8635,
    width=49.2126,
    hoop_x=-40.75,
    hoop_y=0.0,
    three_point_radius=22.146,
    corner_three_x=21.65,
)


def is_inside(x: float, y: float, court: Court = FIBA, *, margin: float = 0.0) -> bool:
    """Is this position within the court boundary?

    Tracking includes bench and out-of-bounds detections, so filter before
    computing any spatial feature.

    >>> is_inside(0.0, 0.0)
    True
    >>> is_inside(59.9, 0.0)
    False
    """
    return abs(x) <= court.x_limit + margin and abs(y) <= court.y_limit + margin
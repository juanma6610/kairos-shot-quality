
from dataclasses import dataclass


FT_PER_M = 3.280839895

@dataclass(frozen=True)
class Court:
    length: float; width: float
    hoop_x: float; hoop_y: float
    three_point_radius: float; corner_three_x: float
    @property x_limit / y_limit

FIBA = Court(...)

distance_to_hoop(x, y, court=FIBA)
angle_to_hoop(x, y, court=FIBA)
is_inside(x, y, court=FIBA, *, margin=0.0)
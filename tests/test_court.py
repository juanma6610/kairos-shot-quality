"""Court geometry. Pure arithmetic, so most of it needs no dataset."""

import numpy as np
import polars as pl
import pytest

from kairoskit.court import (
    FIBA,
    Court,
    angle,
    angle_to_hoop,
    distance,
    distance_to_hoop,
    grid,
    in_paint,
    in_restricted_area,
    is_corner,
    is_inside,
    is_middle,
    is_three,
)

# A second court, so a helper that quietly hardcodes FIBA is caught.
OTHER = Court(
    length=94.0,
    width=50.0,
    hoop_x=0.0,
    hoop_y=10.0,
    three_point_radius=23.75,
    corner_three_y=22.0,
    restricted_radius=4.0,
    paint_width=16.0,
    free_throw_x=19.0,
)


def test_distance_to_hoop_is_euclidean_from_the_courts_own_hoop():
    assert distance(0.0, 0.0, 3.0, 4.0) == 5.0
    assert distance_to_hoop(FIBA.hoop_x, FIBA.hoop_y) == pytest.approx(0.0)
    assert distance_to_hoop(0.0, 0.0) == pytest.approx(abs(FIBA.hoop_x))
    assert distance_to_hoop(FIBA.hoop_x, 20.0) == pytest.approx(
        20.0
    )  # y counts, not x alone
    # The `court` argument is used, not shadowed by the FIBA default.
    assert distance_to_hoop(OTHER.hoop_x, OTHER.hoop_y, OTHER) == pytest.approx(0.0)
    assert distance_to_hoop(0.0, 0.0, OTHER) == pytest.approx(10.0)


#: Every geometry helper of a point, as f(x, y).
HELPERS = {
    "distance": lambda x, y: distance(x, y, 0.0, 0.0),
    "distance_to_hoop": distance_to_hoop,
    "angle_to_hoop": angle_to_hoop,
    "is_inside": is_inside,
    "in_restricted_area": in_restricted_area,
    "in_paint": in_paint,
    "is_three": is_three,
    "is_corner": is_corner,
    "is_middle": is_middle,
}


@pytest.mark.parametrize("name", HELPERS)
def test_every_helper_gives_the_same_answer_on_floats_arrays_and_expressions(name):
    """Plain arithmetic, so one definition serves all three: a method such as
    `.sqrt()` or `and` would work on one type and break on another."""
    f = HELPERS[name]
    xs, ys = [FIBA.hoop_x + 23.0, FIBA.hoop_x + 5.0, 30.0], [0.0, 3.0, -12.0]
    floats = [f(x, y) for x, y in zip(xs, ys)]
    arrays = f(np.array(xs), np.array(ys))
    exprs = pl.DataFrame({"x": xs, "y": ys}).select(v=f(pl.col("x"), pl.col("y")))["v"]
    assert np.asarray(arrays).tolist() == pytest.approx(floats)
    assert exprs.to_list() == pytest.approx(floats)


def test_is_inside_rejects_positions_past_the_lines():
    assert is_inside(0.0, 0.0)
    assert not is_inside(59.9, 0.0)  # tracking reaches x +/- 59.98
    assert is_inside(59.9, 0.0, margin=15.0)


# ------------------------------------------------------------------- zones


def test_restricted_area_is_1_25_m_from_the_hoop():
    assert in_restricted_area(FIBA.hoop_x + 4.0, 0.0)
    assert not in_restricted_area(FIBA.hoop_x + 4.2, 0.0)
    assert in_restricted_area(
        OTHER.hoop_x, OTHER.hoop_y + 3.9, OTHER
    )  # honours `court`


def test_paint_is_4_9_m_wide_to_the_free_throw_line():
    baseline = -FIBA.x_limit
    assert in_paint(baseline + 19.0, 8.0)
    assert not in_paint(baseline + 19.1, 0.0)  # past the free-throw line
    assert not in_paint(baseline + 10.0, 8.1)  # outside the lane line


def test_three_is_beyond_the_arc_or_the_corner_line():
    assert is_three(FIBA.hoop_x + 23.0, 0.0)  # top of the arc
    assert not is_three(FIBA.hoop_x + 22.0, 0.0)
    assert is_three(FIBA.hoop_x, 21.7)  # corner: 21.7 ft out, inside the radius
    assert not is_three(FIBA.hoop_x, 21.6)


def test_corner_and_middle_split_by_angle_from_the_hoop():
    assert is_corner(FIBA.hoop_x + 2.0, 15.0)  # 82 deg off straight
    assert not is_corner(FIBA.hoop_x + 10.0, 15.0)  # 56 deg: wing
    assert is_middle(FIBA.hoop_x + 20.0, 5.0)  # 14 deg
    assert not is_middle(FIBA.hoop_x + 20.0, 10.0)  # 27 deg


# -------------------------------------------------------------------- grid


@pytest.mark.parametrize("court", [FIBA, OTHER], ids=["fiba", "other"])
def test_grid_tiles_the_court_exactly(court):
    points, cell_area, (nx, ny) = grid(1.0, court)
    assert len(points) == nx * ny
    assert cell_area * len(points) == pytest.approx(court.length * court.width)
    assert (abs(points[:, 0]) < court.x_limit).all() and (
        abs(points[:, 1]) < court.y_limit
    ).all()


def test_grid_rounds_the_step_to_fit_and_reshapes_to_an_image():
    points, _, (nx, ny) = grid(1.0)
    assert (nx, ny) == (92, 49)  # 91.86 x 49.21 ft
    image_x = points[:, 0].reshape(ny, nx)
    assert (image_x[0] == image_x[-1]).all()  # x varies along a row
    assert (abs(image_x[:, 0] + FIBA.x_limit - FIBA.length / nx / 2) < 1e-9).all()


def test_spots_sit_where_their_names_say():
    from kairoskit.court import spots

    s = spots()
    assert len(s) == 13
    for name, (x, y) in s.items():
        if name.endswith(" L"):  # every left spot has its mirror
            assert s[name[:-2] + " R"] == (x, -y) and y > 0
    for name in (
        "top",
        "wing L",
        "corner L",
        "high wing L",
    ):  # perimeter: beyond the line
        assert is_three(*s[name])
    for name in ("elbow L", "block L", "high block L"):  # inside it
        assert not is_three(*s[name])
    assert in_paint(*s["elbow L"]) and not in_paint(
        *s["block L"]
    )  # elbow on the lane line, block just off it


def test_angle_is_the_direction_from_the_first_point_to_the_second():
    assert angle(0.0, 0.0, 5.0, 0.0) == pytest.approx(0.0)
    assert angle(0.0, 0.0, 0.0, 5.0) == pytest.approx(90.0)
    assert angle(0.0, 0.0, -5.0, 0.0) == pytest.approx(180.0)
    assert angle(1.0, 1.0, 1.0, -4.0) == pytest.approx(-90.0)


def test_angle_to_hoop_is_zero_straight_out_and_ninety_along_the_baseline():
    hx, hy = FIBA.hoop_x, FIBA.hoop_y
    assert angle_to_hoop(hx + 20.0, hy) == pytest.approx(0.0)
    assert angle_to_hoop(hx, hy + 20.0) == pytest.approx(90.0)
    assert angle_to_hoop(hx + 10.0, hy - 10.0) == pytest.approx(-45.0)  # sign follows y
    assert angle_to_hoop(5.0, 3.0, OTHER) == pytest.approx(
        angle(OTHER.hoop_x, OTHER.hoop_y, 5.0, 3.0)
    )

"""Court geometry. Pure arithmetic, so most of it needs no dataset."""

import numpy as np
import polars as pl
import pytest

from acbkit.court import (
    FIBA,
    Court,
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
OTHER = Court(length=94.0, width=50.0, hoop_x=0.0, hoop_y=10.0,
              three_point_radius=23.75, corner_three_y=22.0,
              restricted_radius=4.0, paint_width=16.0, free_throw_x=19.0)


def test_distance_at_the_hoop_is_zero():
    assert distance_to_hoop(FIBA.hoop_x, FIBA.hoop_y) == pytest.approx(0.0)


def test_distance_from_centre_court_is_the_hoop_offset():
    assert distance_to_hoop(0.0, 0.0) == pytest.approx(abs(FIBA.hoop_x))


def test_distance_honours_a_court_other_than_fiba():
    """The `court` argument has to be used, not shadowed by the FIBA default."""
    assert distance_to_hoop(OTHER.hoop_x, OTHER.hoop_y, OTHER) == pytest.approx(0.0)
    assert distance_to_hoop(0.0, 0.0, OTHER) == pytest.approx(10.0)


def test_distance_is_plain_arithmetic_on_every_input_type():
    """One definition for floats, numpy arrays and polars expressions.

    `** 0.5` satisfies all three; a `.sqrt()` method satisfies only polars and
    raises AttributeError on a float.
    """
    assert distance_to_hoop(0.0, 0.0) == pytest.approx(40.75)

    got = distance_to_hoop(np.array([0.0, FIBA.hoop_x]), np.array([0.0, 0.0]))
    assert isinstance(got, np.ndarray)
    np.testing.assert_allclose(got, [40.75, 0.0])

    frame = pl.DataFrame({"x": [0.0, FIBA.hoop_x], "y": [0.0, 0.0]})
    out = frame.select(d=distance_to_hoop(pl.col("x"), pl.col("y")))["d"]
    assert out.to_list() == pytest.approx([40.75, 0.0])


def test_distance_grows_with_y_as_well_as_x():
    """Not an x-only shortcut: a corner is further than the baseline centre."""
    assert distance_to_hoop(FIBA.hoop_x, 20.0) == pytest.approx(20.0)
    assert distance_to_hoop(FIBA.hoop_x, 20.0) > distance_to_hoop(FIBA.hoop_x, 5.0)


def test_is_inside_rejects_positions_past_the_lines():
    assert is_inside(0.0, 0.0)
    assert not is_inside(59.9, 0.0)        # tracking reaches x +/- 59.98
    assert is_inside(59.9, 0.0, margin=15.0)


# ------------------------------------------------------------------- zones

def test_restricted_area_is_1_25_m_from_the_hoop():
    assert in_restricted_area(FIBA.hoop_x + 4.0, 0.0)
    assert not in_restricted_area(FIBA.hoop_x + 4.2, 0.0)
    assert in_restricted_area(OTHER.hoop_x, OTHER.hoop_y + 3.9, OTHER)        # honours `court`


def test_paint_is_4_9_m_wide_to_the_free_throw_line():
    baseline = -FIBA.x_limit
    assert in_paint(baseline + 19.0, 8.0)
    assert not in_paint(baseline + 19.1, 0.0)            # past the free-throw line
    assert not in_paint(baseline + 10.0, 8.1)            # outside the lane line


def test_three_is_beyond_the_arc_or_the_corner_line():
    assert is_three(FIBA.hoop_x + 23.0, 0.0)             # top of the arc
    assert not is_three(FIBA.hoop_x + 22.0, 0.0)
    assert is_three(FIBA.hoop_x, 21.7)                   # corner: 21.7 ft out, inside the radius
    assert not is_three(FIBA.hoop_x, 21.6)


def test_corner_and_middle_split_by_angle_from_the_hoop():
    assert is_corner(FIBA.hoop_x + 2.0, 15.0)            # 82 deg off straight
    assert not is_corner(FIBA.hoop_x + 10.0, 15.0)       # 56 deg: wing
    assert is_middle(FIBA.hoop_x + 20.0, 5.0)            # 14 deg
    assert not is_middle(FIBA.hoop_x + 20.0, 10.0)       # 27 deg


def test_zone_tests_work_on_every_input_type():
    xs, ys = [FIBA.hoop_x + 23.0, FIBA.hoop_x + 5.0], [0.0, 0.0]
    assert is_three(xs[0], ys[0]) and not is_three(xs[1], ys[1])
    assert is_three(np.array(xs), np.array(ys)).tolist() == [True, False]
    frame = pl.DataFrame({"x": xs, "y": ys})
    assert frame.select(t=is_three(pl.col("x"), pl.col("y")))["t"].to_list() == [True, False]


# -------------------------------------------------------------------- grid

@pytest.mark.parametrize("court", [FIBA, OTHER], ids=["fiba", "other"])
def test_grid_tiles_the_court_exactly(court):
    points, cell_area, (nx, ny) = grid(1.0, court)
    assert len(points) == nx * ny
    assert cell_area * len(points) == pytest.approx(court.length * court.width)
    assert (abs(points[:, 0]) < court.x_limit).all() and (abs(points[:, 1]) < court.y_limit).all()


def test_grid_rounds_the_step_to_fit_and_reshapes_to_an_image():
    points, _, (nx, ny) = grid(1.0)
    assert (nx, ny) == (92, 49)                          # 91.86 x 49.21 ft
    image_x = points[:, 0].reshape(ny, nx)
    assert (image_x[0] == image_x[-1]).all()             # x varies along a row
    assert (abs(image_x[:, 0] + FIBA.x_limit - FIBA.length / nx / 2) < 1e-9).all()


def test_distance_works_on_floats_arrays_and_expressions():
    assert distance(0.0, 0.0, 3.0, 4.0) == 5.0
    assert distance(np.zeros(2), np.zeros(2), np.array([3.0, 6.0]), np.array([4.0, 8.0])).tolist() == [5.0, 10.0]
    df = pl.DataFrame({"x": [0.0], "y": [0.0], "tx": [3.0], "ty": [4.0]})
    assert df.select(distance(pl.col("x"), pl.col("y"), pl.col("tx"), pl.col("ty"))).item() == 5.0


def test_spots_sit_where_their_names_say():
    from acbkit.court import spots

    s = spots()
    assert len(s) == 13
    for name, (x, y) in s.items():
        if name.endswith(" L"):                                 # every left spot has its mirror
            assert s[name[:-2] + " R"] == (x, -y) and y > 0
    for name in ("top", "wing L", "corner L", "high wing L"):    # perimeter: beyond the line
        assert is_three(*s[name])
    for name in ("elbow L", "block L", "high block L"):          # inside it
        assert not is_three(*s[name])
    assert in_paint(*s["elbow L"]) and not in_paint(*s["block L"])   # elbow on the lane line, block just off it

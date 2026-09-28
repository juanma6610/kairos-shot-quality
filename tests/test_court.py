"""Court geometry. Pure arithmetic, so most of it needs no dataset."""

import numpy as np
import polars as pl
import pytest

from acbkit.court import FIBA, Court, distance_to_hoop, is_inside

# A second court, so a helper that quietly hardcodes FIBA is caught.
OTHER = Court(length=94.0, width=50.0, hoop_x=0.0, hoop_y=10.0,
              three_point_radius=23.75, corner_three_y=22.0)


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


def test_is_inside_rejects_the_bench_detections():
    assert is_inside(0.0, 0.0)
    assert not is_inside(59.9, 0.0)        # tracking reaches x +/- 59.98
    assert is_inside(59.9, 0.0, margin=15.0)

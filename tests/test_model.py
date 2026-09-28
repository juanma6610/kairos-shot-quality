"""The base model's construction guard. Fixtures only, no dataset."""

import polars as pl
import pytest

from acbkit.load import Season
from acbkit.models.model import Model, ModelError


class Spread(Model):
    """A model that needs oriented coordinates."""

    requires = ("gameId", "period", "frameIdx", "playerId", "x", "y", "sign")


class Pace(Model):
    """A kinematic model: invariant under the sign flip, so it needs no `sign`."""

    requires = ("gameId", "period", "frameIdx", "playerId", "speed")


@pytest.fixture
def game(mini_cache):
    season = Season(mini_cache)
    return season.game(season.game_ids[0])


def test_an_oriented_window_constructs(game):
    model = Spread(game.clock_window(1, 600, 0))
    assert "sign" in model.columns


def test_unoriented_frames_are_refused_by_name(game):
    """`game.tracking` is the camera frame — the mistake this guard exists for."""
    with pytest.raises(ModelError, match="not been oriented"):
        Spread(game.tracking)


def test_the_refusal_names_the_fix(game):
    with pytest.raises(ModelError) as excinfo:
        Spread(game.tracking)
    assert "orient(frames, game.signs)" in str(excinfo.value)


def test_a_missing_column_is_named(game):
    with pytest.raises(ModelError, match=r"needs \['y'\]"):
        Spread(game.clock_window(1, 600, 0).drop("y"))


def test_a_kinematic_model_does_not_need_orienting(game):
    """The flip is a rotation: it preserves speed, so requiring `sign` would be
    a restriction the arithmetic does not earn."""
    assert Pace(game.tracking).columns


def test_the_check_reads_no_rows(game):
    """Schema only. A model over pooled tracking must cost what one game costs."""
    frames = game.tracking.filter(pl.col("period") == 99)   # matches nothing
    assert Pace(frames).columns == Pace(game.tracking).columns

"""The base model's construction guard. Fixtures only, no dataset."""

import polars as pl
import pytest

from acbkit.load import Season
from acbkit.models.model import Model, ModelError, ball, ball_handler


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


def test_the_ball_is_the_handler_while_held_else_the_extrapolated_ball():
    keys = ["gameId", "period", "frameIdx"]
    f = pl.DataFrame({"gameId": [1] * 4, "period": [1] * 4, "frameIdx": [0, 0, 1, 1],
                      "playerId": [7, 8, 7, 8], "teamId": [10, 20, 10, 20],
                      "x": [-30.0, -20.0, -31.0, -21.0], "y": [5.0, 6.0, 5.0, 6.0],
                      "ballHandlerId": [7, 7, None, None],
                      "ballX": [-29.0, -29.0, -25.0, -25.0], "ballY": [4.0, 4.0, 0.0, 0.0]})
    bx, by = ball(keys)
    out = f.with_columns(bx=bx, by=by, team=ball_handler("teamId", keys))
    assert out["bx"].to_list() == [-30.0, -30.0, -25.0, -25.0]       # handler, then the ball
    assert out["by"].to_list() == [5.0, 5.0, 0.0, 0.0]
    assert out["team"].to_list() == [10, 10, None, None]

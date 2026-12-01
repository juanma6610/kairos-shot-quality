"""The mplbasketball bridge. Draws to the Agg backend; needs no dataset."""

import matplotlib
import polars as pl
import pytest
from mplbasketball.court_params import _get_court_params_in_desired_units

from kairoskit.court import FIBA
from kairoskit.viz import (
    centroid,
    control,
    court,
    hull,
    shot_chart,
    snapshot,
    trajectories,
    voronoi,
)

matplotlib.use("Agg")  # headless: never open a window in CI


def _frame(**overrides) -> pl.DataFrame:
    rows = {
        "period": [1] * 4,
        "frameIdx": [7] * 4,
        "side": ["home", "home", "away", "away"],
        "jersey": ["9", "7", "4", "11"],
        "x": [-30.0, -20.0, -31.0, -22.0],
        "y": [2.0, -5.0, 1.0, -4.0],
    }
    return pl.DataFrame(rows | overrides)


def _shots() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "location": [[-40.0, 1.0], [-25.0, 10.0], None],
            "outcome": [True, False, True],
        }
    )


def _points(ax) -> int:
    """How many points the scatters put on the axes. The court draws none."""
    return sum(len(c.get_offsets()) for c in ax.collections)


# ------------------------------------------------------------------- court


def test_mplbasketball_fiba_is_our_court():
    """Our fitted geometry and theirs agree, so no transform is needed."""
    params = _get_court_params_in_desired_units("fiba", "ft")
    length, width = params["court_dims"]
    assert (length, width) == (FIBA.length, FIBA.width)
    their_hoop_x = -(length / 2 - params["hoop_distance_from_edge"])
    assert abs(their_hoop_x - FIBA.hoop_x) < 0.02  # 0.015 ft, under a line


def test_court_draws_nothing_but_the_court():
    assert _points(court()) == 0


def test_half_court_shows_the_attacking_end():
    """Attack-normalised coordinates are negative x; the half view must hold them."""
    lo, hi = court(half=True).get_xlim()
    assert lo < FIBA.hoop_x < hi <= 1.0


# -------------------------------------------------------------- shot chart


def test_shot_chart_plots_made_and_missed_and_drops_null_locations():
    ax = shot_chart(_shots())
    assert _points(ax) == 2  # the null row is gone
    assert [t.get_text() for t in ax.legend().get_texts()] == ["made", "missed"]


# ---------------------------------------------------------------- snapshot


def test_snapshot_plots_every_player():
    assert _points(snapshot(_frame())) == 4


def test_snapshot_plots_the_ball_when_it_is_attached():
    frame = _frame().with_columns(ballX=pl.lit(-38.0), ballY=pl.lit(0.5))
    assert _points(snapshot(frame)) == 5  # four players plus the ball


def test_snapshot_refuses_a_span():
    span = pl.concat([_frame(), _frame(frameIdx=[8] * 4)])
    with pytest.raises(ValueError, match="one frame, got 2"):
        snapshot(span)


# ------------------------------------------------------------- team shapes


def _teams(**columns) -> pl.DataFrame:
    """Two teams on one frame; team 10 attacks."""
    return pl.DataFrame({"teamId": [10, 20], "offTeamId": [10, 10]} | columns)


def test_hull_fills_one_polygon_per_team_in_attack_and_defence_colours():
    from matplotlib.colors import to_hex

    ax = court()
    before = len(ax.patches)
    hull(
        _teams(
            hullX=[[-40.0, -30.0, -35.0]] * 2, hullY=[[0.0, 0.0, 5.0], [1.0, 1.0, 6.0]]
        ),
        ax=ax,
    )
    drawn = ax.patches[before:]
    assert len(drawn) == 2
    assert [to_hex(p.get_facecolor()) for p in drawn] == ["#d62728", "#1f77b4"]


def test_centroid_marks_one_point_per_team():
    ax = centroid(_teams(centroidX=[-30.0, -33.0], centroidY=[0.0, 1.0]))
    assert _points(ax) == 2


def test_voronoi_fills_one_patch_per_cell_and_skips_missing_ones():
    ax = court()
    before = len(ax.patches)
    cells = pl.DataFrame(
        {
            "teamId": [10, 20, 20],
            "offTeamId": [10, 10, 10],
            "cellX": [[-45.0, -40.0, -42.0], [-30.0, -20.0, -25.0], None],
            "cellY": [[0.0, 0.0, 4.0], [1.0, 1.0, 6.0], None],
        }
    )
    voronoi(cells, ax=ax)
    assert len(ax.patches) - before == 2


def test_control_draws_one_image_over_the_whole_court():
    xs, ys = [-40.0, 0.0, 40.0], [-20.0, 20.0]
    surface = pl.DataFrame(
        {
            "gridX": xs * 2,
            "gridY": [y for y in ys for _ in xs],
            "pAttack": [0.0, 0.5, 1.0, 1.0, 0.5, 0.0],
        }
    )
    ax = control(surface)
    (image,) = ax.get_images()
    assert image.get_array().shape == (2, 3)
    assert image.get_array()[0, 2] == 1.0  # y = -20, x = 40: attack
    assert image.get_extent() == [-60.0, 60.0, -40.0, 40.0]


def test_trajectories_draw_one_path_per_player_and_the_ball():
    from matplotlib.colors import to_hex

    frames = pl.DataFrame(
        {
            "period": [1] * 4,
            "frameIdx": [2, 1, 2, 1],
            "playerId": [1, 1, 2, 2],
            "teamId": [10, 10, 20, 20],
            "offTeamId": [10] * 4,
            "x": [-30.0, -28.0, -35.0, -34.0],
            "y": [0.0, 1.0, 2.0, 3.0],
            "ballX": [-29.0, -27.0, -29.0, -27.0],
            "ballY": [0.0, 1.0, 0.0, 1.0],
        }
    )
    ax = court()
    before = len(ax.lines)
    trajectories(frames, ax=ax)
    players, ball = ax.lines[before : before + 2], ax.lines[before + 2]
    assert [to_hex(line.get_color()) for line in players] == ["#d62728", "#1f77b4"]
    assert list(players[0].get_xdata()) == [-28.0, -30.0]  # in frame order
    assert list(ball.get_xdata()) == [-27.0, -29.0]
    assert _points(ax) == 2  # one end dot per player

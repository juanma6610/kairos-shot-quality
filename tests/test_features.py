"""ShotFeatures on the miniature cache."""

import numpy as np
import polars as pl
import pytest

from kairoskit.features import ShotFeatures, xy
from kairoskit.load import Game, Tracked
from tests.conftest import GAME_IDS


@pytest.fixture
def features(mini_cache) -> ShotFeatures:
    return ShotFeatures(Tracked(cache=mini_cache))


def test_the_table_has_one_row_per_shot_and_the_outcome_only_once(features):
    t = features.table("geometry", "shot_type", "contest", "tempo")
    assert t.height == features.shots.height == t["shotId"].n_unique()
    assert t.columns[:3] == ["shotId", "gameId", "outcome"]
    for block in ("geometry", "shot_type", "contest", "tempo"):
        assert "outcome" not in getattr(features, block).columns


def test_a_shot_clock_reset_at_the_release_is_read_on_the_frame_before(features):
    shots = features.shots.with_columns(
        shotClock=pl.when(pl.int_range(pl.len()) == 0)
        .then(24.0)
        .otherwise(pl.col("shotClock"))
    )
    features.__dict__["shots"] = shots  # the first shot's clock was reset as it went up
    clock = features.tempo["shotClock"]
    first = shots.row(0, named=True)
    assert clock[0] == pytest.approx(
        24.0 - (first["startFrame"] - 1)
    )  # fixture clock: 24 - frame
    assert (
        clock[1:].to_list() == shots["shotClock"][1:].to_list()
    )  # the rest pass through


def test_given_attempts_are_described_instead_of_the_box_score_ones(mini_cache):
    handle = Tracked(cache=mini_cache)
    every = handle.shots.filter(pl.col("location").is_not_null())
    assert every.height > ShotFeatures(handle).shots.height  # fouled misses are back
    f = ShotFeatures(handle, every)
    assert f.table("geometry")["shotId"].to_list() == every["id"].to_list()


def test_an_unknown_block_names_the_ones_there_are(features):
    with pytest.raises(ValueError, match="geometry"):
        features.table("geometry", "vibes")


def test_blocked_is_folded_into_plus(features):
    levels = set(features.contest["contestLevel"])
    assert "blocked" not in levels and "plus" in levels


def test_release_stops_at_the_release_and_puts_the_shooter_on_the_shot(features):
    assert features._frames["frameOffset"].max() == 0  # nothing after release
    r = features._players_at_release
    assert r["frameOffset"].unique().to_list() == [0]  # nothing after release
    assert r.group_by("shotId").len()["len"].unique().to_list() == [
        10
    ]  # every player, once
    shooter = r.join(
        features.shots.select(shotId="id", shooterId="shooterId", location="location"),
        on="shotId",
    ).filter(pl.col("playerId") == pl.col("shooterId"))
    assert np.allclose(shooter["x"], shooter["location"].list.get(0))
    assert np.allclose(shooter["y"], shooter["location"].list.get(1))


def test_xy_one_hots_text_and_keeps_games_for_grouping(features):
    X, y, groups, names = xy(
        features.table("geometry", "contest"), min_level=1
    )  # 8 fixture shots
    assert X.shape == (features.shots.height, len(names)) and X.dtype == np.float64
    assert {"contestLevel_open", "contestLevel_plus"} <= set(names)
    assert set(np.unique(y)) <= {0, 1}
    assert set(groups) == set(GAME_IDS)


def test_a_game_gives_only_its_own_shots(mini_cache):
    g = ShotFeatures(Game(game_id=GAME_IDS[0], cache=mini_cache))
    assert g.table("geometry")["gameId"].unique().to_list() == [GAME_IDS[0]]


def _hand_built(rows) -> pl.DataFrame:
    """A release for one shot `s`: (playerId, teamId, x, y, vx, vy, ax, ay); team 10
    attacks, player 1 shoots."""
    from kairoskit.features import _defence_table

    release = pl.DataFrame(
        [
            {
                "shotId": "s",
                "playerId": p,
                "teamId": t,
                "offTeamId": 10,
                "x": x,
                "y": y,
                "vx": vx,
                "vy": vy,
                "ax": ax,
                "ay": ay,
            }
            for p, t, x, y, vx, vy, ax, ay in rows
        ]
    )
    return _defence_table(
        release, pl.DataFrame({"shotId": ["s"], "shooterId": [1]})
    ).sort("playerId")


def test_defence_measures_each_defender_from_the_shooter_and_the_hoop():
    """Shooter 10 ft straight out; defender 2 stands 3 ft in front, on the line;
    3 is 5 ft behind; 4 is in the key, 2 ft off the line; 5 is far away."""
    from kairoskit.court import FIBA
    from kairoskit.models.kinematics import time_to_reach

    hx = FIBA.hoop_x
    d = _hand_built(
        [
            (1, 10, hx + 10, 0, 0, 0, 0, 0),
            (2, 20, hx + 7, 0, 0, 0, 0, 0),
            (3, 20, hx + 15, 0, 0, 0, 0, 0),
            (4, 20, hx + 6, 2, 0, 0, 0, 0),
            (5, 20, hx + 30, 20, 0, 0, 0, 0),
        ]
    )
    assert d["playerId"].to_list() == [2, 3, 4, 5]  # defenders only
    assert d["dist"][:2].to_list() == pytest.approx([3, 5])
    assert d["angle"][:2].to_list() == pytest.approx([0, 180])  # in front, behind
    assert d["hoop"][0] == pytest.approx(7)
    assert d["onTheWay"].to_list() == [True, False, True, False]
    assert d["time"][0] == pytest.approx(time_to_reach(hx + 7, 0, 0, 0, hx + 10, 0))


def test_defence_carries_the_shooters_motion_and_the_closing_speed():
    """Shooter drifting to the hoop at 3 ft/s and sideways at 4; the defender 3 ft
    in front steps toward the shooter at 2 ft/s."""
    from kairoskit.court import FIBA

    hx = FIBA.hoop_x
    d = _hand_built(
        [(1, 10, hx + 10, 0, -3, 4, 1, 0), (2, 20, hx + 7, 0, 2, 0, 0, -5)]
    ).row(0, named=True)
    assert (d["ux"], d["uy"]) == pytest.approx((-1, 0))  # shot line points at the hoop
    assert (d["svx"], d["svy"], d["sax"]) == pytest.approx((-3, 4, 1))
    assert d["closing"] == pytest.approx(2)


def test_drift_is_signed_toward_the_shooters_own_left():
    """Facing the hoop along -x, the shooter's left is +y (SkillCorner: attacking, a
    team's left is +y): moving +y drifts left, moving -y right, by the same amount."""
    from kairoskit.court import FIBA
    from kairoskit.features import _motion

    hx = FIBA.hoop_x
    defender = (2, 20, hx + 7, 0, 0, 0, 0, 0)
    left = _motion(_hand_built([(1, 10, hx + 10, 0, 0, 4, 0, 0), defender])).row(
        0, named=True
    )
    right = _motion(_hand_built([(1, 10, hx + 10, 0, 0, -4, 0, 0), defender])).row(
        0, named=True
    )
    assert left["shooterDrift"] == pytest.approx(4) and right[
        "shooterDrift"
    ] == pytest.approx(-4)
    assert left["shooterAcross"] == right["shooterAcross"] == pytest.approx(4)


def test_control_around_the_shooter_falls_when_a_defender_stands_on_them():
    """Two shots from the same spot 10 ft out, standing still: in one the only
    defender is far away, in the other he stands a foot from the shooter."""
    from kairoskit.court import FIBA
    from kairoskit.features import _control_around

    hx = FIBA.hoop_x
    rows = [
        ("open", 1, 10, hx + 10, 0.0),
        ("open", 2, 20, hx + 40, 20.0),
        ("tight", 1, 10, hx + 10, 0.0),
        ("tight", 2, 20, hx + 11, 0.0),
    ]
    players = pl.DataFrame(
        [
            {
                "shotId": s,
                "playerId": p,
                "teamId": t,
                "offTeamId": 10,
                "x": x,
                "y": y,
                "vx": 0.0,
                "vy": 0.0,
            }
            for s, p, t, x, y in rows
        ]
    )
    c = _control_around(
        players, pl.DataFrame({"shotId": ["open", "tight"], "shooterId": [1, 1]})
    )
    space = dict(c.select("shotId", "spaceAround").iter_rows())
    rim = dict(c.select("shotId", "rimControl").iter_rows())
    assert space["open"] > 0.95 and space["tight"] < space["open"] - 0.2
    assert rim["open"] > 0.9


def test_space_has_one_row_per_shot_on_the_fixture(features):
    sp = features.space
    assert sp.height == features.shots.height == sp["shotId"].n_unique()
    assert sp["spaceAround"].is_between(0, 1).all()


def test_xy_pools_text_values_under_the_floor_and_keeps_the_rest():
    from kairoskit.features import xy

    table = pl.DataFrame(
        {
            "shotId": [f"s{i}" for i in range(6)],
            "gameId": [1, 1, 1, 2, 2, 2],
            "outcome": [True, False] * 3,
            "coverage": ["over", "over", "over", "ice", "blitz", None],
        }
    )
    _, _, _, names = xy(table, min_level=2)
    assert names == [
        "coverage_null",
        "coverage_over",
        "coverage_rare",
    ]  # ice, blitz pooled; null kept
    _, _, _, names = xy(table, min_level=1)
    assert (
        "coverage_ice" in names and "coverage_rare" not in names
    )  # enough data: own column


def test_seconds_of_play_leave_stoppages_out():
    from kairoskit.window import FPS

    # Frames 0-99 of one period; the clock stops on frames 40-59. Frames 100-109 are
    # missing (between court frames), and 110-119 are in play again.
    frames = [*range(100), *range(110, 120)]
    ball = pl.DataFrame(
        {
            "gameId": 1,
            "period": 1,
            "frameIdx": frames,
            "inPlay": [not 40 <= i < 60 for i in frames],
        },
        schema_overrides={"gameId": pl.Int32, "period": pl.Int8, "frameIdx": pl.Int32},
    )
    live = pl.col("inPlay").cast(pl.Int32)
    f = ShotFeatures(handle=None)
    f.__dict__["_played"] = ball.select(
        "gameId",
        "period",
        "frameIdx",
        played=(live.cum_sum() - live).over("gameId", "period"),
    )
    spans = pl.DataFrame(
        {
            "gameId": [1, 1, 1],
            "period": [1, 1, 1],
            "start": [10, 30, -50],
            "end": [30, 115, 20],
        },
        schema_overrides={
            "gameId": pl.Int32,
            "period": pl.Int8,
            "start": pl.Int32,
            "end": pl.Int32,
        },
    )
    out = f._seconds_of_play(spans, "start", "end", "seconds").sort("start")
    # before tracking: 20 frames | all in play: 20 | 85 frames, 20 stopped, 10 missing: 55
    assert out["seconds"].to_list() == pytest.approx([20 / FPS, 20 / FPS, 55 / FPS])

"""ShotFeatures on the miniature cache."""

import numpy as np
import polars as pl
import pytest

from acbkit.features import ShotFeatures, xy
from acbkit.load import Game, Tracked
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


def test_an_unknown_block_names_the_ones_there_are(features):
    with pytest.raises(ValueError, match="geometry"):
        features.table("geometry", "vibes")


def test_blocked_is_folded_into_plus(features):
    levels = set(features.contest["contestLevel"])
    assert "blocked" not in levels and "plus" in levels


def test_release_stops_at_the_release_and_puts_the_shooter_on_the_shot(features):
    assert features._frames["frameOffset"].max() == 0                   # nothing after release
    r = features._players_at_release
    assert r["frameOffset"].unique().to_list() == [0]                  # nothing after release
    assert r.group_by("shotId").len()["len"].unique().to_list() == [10]  # every player, once
    shooter = (r.join(features.shots.select(shotId="id", shooterId="shooterId", location="location"),
                      on="shotId")
                .filter(pl.col("playerId") == pl.col("shooterId")))
    assert np.allclose(shooter["x"], shooter["location"].list.get(0))
    assert np.allclose(shooter["y"], shooter["location"].list.get(1))


def test_xy_one_hots_text_and_keeps_games_for_grouping(features):
    X, y, groups, names = xy(features.table("geometry", "contest"), min_level=1)   # 8 fixture shots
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
    from acbkit.features import _defence_table

    release = pl.DataFrame([{"shotId": "s", "playerId": p, "teamId": t, "offTeamId": 10, "x": x, "y": y,
                             "vx": vx, "vy": vy, "ax": ax, "ay": ay} for p, t, x, y, vx, vy, ax, ay in rows])
    return _defence_table(release, pl.DataFrame({"shotId": ["s"], "shooterId": [1]})).sort("playerId")


def test_defence_measures_each_defender_from_the_shooter_and_the_hoop():
    """Shooter 10 ft straight out; defender 2 stands 3 ft in front, on the line;
    3 is 5 ft behind; 4 is in the key, 2 ft off the line; 5 is far away."""
    from acbkit.court import FIBA
    from acbkit.models.kinematics import time_to_reach

    hx = FIBA.hoop_x
    d = _hand_built([(1, 10, hx + 10, 0, 0, 0, 0, 0), (2, 20, hx + 7, 0, 0, 0, 0, 0),
                     (3, 20, hx + 15, 0, 0, 0, 0, 0), (4, 20, hx + 6, 2, 0, 0, 0, 0),
                     (5, 20, hx + 30, 20, 0, 0, 0, 0)])
    assert d["playerId"].to_list() == [2, 3, 4, 5]                      # defenders only
    assert d["dist"][:2].to_list() == pytest.approx([3, 5])
    assert d["angle"][:2].to_list() == pytest.approx([0, 180])          # in front, behind
    assert d["hoop"][0] == pytest.approx(7)
    assert d["onTheWay"].to_list() == [True, False, True, False]
    assert d["time"][0] == pytest.approx(time_to_reach(hx + 7, 0, 0, 0, hx + 10, 0))


def test_defence_carries_the_shooters_motion_and_the_closing_speed():
    """Shooter drifting to the hoop at 3 ft/s and sideways at 4; the defender 3 ft
    in front steps toward the shooter at 2 ft/s."""
    from acbkit.court import FIBA

    hx = FIBA.hoop_x
    d = _hand_built([(1, 10, hx + 10, 0, -3, 4, 1, 0), (2, 20, hx + 7, 0, 2, 0, 0, -5)]).row(0, named=True)
    assert (d["ux"], d["uy"]) == pytest.approx((-1, 0))                # shot line points at the hoop
    assert (d["svx"], d["svy"], d["sax"]) == pytest.approx((-3, 4, 1))
    assert d["closing"] == pytest.approx(2)


def test_control_around_the_shooter_falls_when_a_defender_stands_on_them():
    """Two shots from the same spot 10 ft out, standing still: in one the only
    defender is far away, in the other he stands a foot from the shooter."""
    from acbkit.court import FIBA
    from acbkit.features import _control_around

    hx = FIBA.hoop_x
    rows = [("open", 1, 10, hx + 10, 0.0), ("open", 2, 20, hx + 40, 20.0),
            ("tight", 1, 10, hx + 10, 0.0), ("tight", 2, 20, hx + 11, 0.0)]
    players = pl.DataFrame([{"shotId": s, "playerId": p, "teamId": t, "offTeamId": 10, "x": x, "y": y,
                             "vx": 0.0, "vy": 0.0} for s, p, t, x, y in rows])
    c = _control_around(players, pl.DataFrame({"shotId": ["open", "tight"], "shooterId": [1, 1]}))
    space = dict(c.select("shotId", "spaceAround").iter_rows())
    rim = dict(c.select("shotId", "rimControl").iter_rows())
    assert space["open"] > 0.95 and space["tight"] < space["open"] - 0.2
    assert rim["open"] > 0.9


def test_space_has_one_row_per_shot_on_the_fixture(features):
    sp = features.space
    assert sp.height == features.shots.height == sp["shotId"].n_unique()
    assert sp["spaceAround"].is_between(0, 1).all()


def test_xy_pools_text_values_under_the_floor_and_keeps_the_rest():
    from acbkit.features import xy

    table = pl.DataFrame({"shotId": [f"s{i}" for i in range(6)], "gameId": [1, 1, 1, 2, 2, 2],
                          "outcome": [True, False] * 3,
                          "coverage": ["over", "over", "over", "ice", "blitz", None]})
    _, _, _, names = xy(table, min_level=2)
    assert names == ["coverage_null", "coverage_over", "coverage_rare"]   # ice, blitz pooled; null kept
    _, _, _, names = xy(table, min_level=1)
    assert "coverage_ice" in names and "coverage_rare" not in names     # enough data: own column

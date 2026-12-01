"""The handles over the cache: `Season`, `Game`, `Tracked`, `Aggregates`, the timeline.

Runs on the miniature cache.
"""

import polars as pl
import pytest

from kairoskit.load import Game, Season, load_game, season
from tests.conftest import AWAY_PLAYERS, AWAY_TEAM, GAME_IDS, HOME_PLAYERS, HOME_TEAM

N_PLAYERS = len(HOME_PLAYERS) + len(AWAY_PLAYERS)


@pytest.fixture
def game(mini_cache) -> Game:
    return Game(game_id=GAME_IDS[0], cache=mini_cache)


# ------------------------------------------------------------- entry points


def test_season_and_load_game_find_the_cache_from_its_env_var(mini_cache, monkeypatch):
    monkeypatch.setenv("kairoskit_CACHE", str(mini_cache.root))
    assert season().game_ids == sorted(GAME_IDS)
    assert load_game(GAME_IDS[1]).game_id == GAME_IDS[1]


def test_players_include_the_untracked_and_resolve_aliases(mini_cache):
    players = Season(mini_cache).players
    assert 303 in players["playerId"].to_list()  # aggregates only, never tracked
    alias = players.filter(pl.col("playerId") == 102)
    assert alias["canonicalId"].item() == 101


def test_every_aggregate_table_is_read(mini_cache):
    aggregates = Season(mini_cache).aggregates
    for table in (aggregates.shots, aggregates.drives, aggregates.picks):
        assert sorted(table["player_id"].to_list()) == [101, 303]


def test_an_event_from_another_game_is_not_found(mini_cache, game):
    other = Game(game_id=GAME_IDS[1], cache=mini_cache).shots["id"][0]
    with pytest.raises(KeyError, match="no event"):
        game.event(other)


def test_a_game_not_in_the_cache_has_no_meta(mini_cache):
    with pytest.raises(KeyError, match="not in the cache"):
        _ = Game(game_id=999999, cache=mini_cache).meta


# ----------------------------------------------------------------- handles


def test_event_is_found_without_naming_its_table(game):
    shot = game.shots.row(0, named=True)
    assert game.event(shot["id"])["id"] == shot["id"]
    pick = game.events("picks").row(0, named=True)
    assert game.event(pick["id"])["id"] == pick["id"]


def test_an_unknown_event_id_says_what_exists(game):
    with pytest.raises(KeyError, match="unknown event id"):
        game.event("banana-900001-1-0")


def test_season_constructs_games(mini_cache):
    s = Season(mini_cache)
    assert s.game_ids == sorted(GAME_IDS)
    assert s.game(GAME_IDS[0]).game_id == GAME_IDS[0]


def test_season_refuses_an_untracked_game(mini_cache):
    with pytest.raises(KeyError, match="not tracked"):
        Season(mini_cache).game(999999)


def test_game_meta_and_roster(game):
    assert game.meta["gameId"] == GAME_IDS[0]
    assert game.meta["homeTeamId"] == HOME_TEAM
    assert game.roster.height == N_PLAYERS


def test_tracking_is_lazy_shots_are_not(game):
    assert isinstance(game.tracking, pl.LazyFrame)
    assert isinstance(game.ball, pl.LazyFrame)
    assert isinstance(game.shots, pl.DataFrame)


def test_tracking_carries_team_id(game):
    """`side` is home/away; `teamId` is what events speak in."""
    frames = game.tracking.collect()
    assert set(frames["teamId"].unique()) == {HOME_TEAM, AWAY_TEAM}
    pairs = frames.group_by("side").agg(pl.col("teamId").unique())
    assert pairs.filter(pl.col("side") == "home")["teamId"].item().to_list() == [
        HOME_TEAM
    ]


def test_a_game_is_a_tracked_handle_narrowed_to_one_game(game, mini_cache):
    from kairoskit.load import Tracked

    pooled = Tracked(cache=mini_cache)
    assert isinstance(game, Tracked)
    assert pooled.shots["gameId"].n_unique() == len(GAME_IDS)
    for table in (
        game.shots,
        game.events("picks"),
        game.signs,
        game.tracking.collect(),
        game.ball.collect(),
    ):
        assert table["gameId"].unique().to_list() == [GAME_IDS[0]]


def test_a_game_is_built_by_keyword_only(mini_cache):
    with pytest.raises(TypeError):
        Game(GAME_IDS[0], mini_cache)


def test_field_goal_attempts_drop_fouled_misses_only(game):
    """The fixture's four shots per team: and-one, make, fouled miss, miss."""
    fga = game.field_goal_attempts
    assert game.shots.filter(pl.col("fouled") & ~pl.col("outcome")).height > 0
    assert not (fga["fouled"] & ~fga["outcome"]).any()
    assert (fga["fouled"] & fga["outcome"]).any()
    assert fga.height == game.shots.filter(~pl.col("fouled") | pl.col("outcome")).height


def test_the_timeline_is_every_event_once_in_frame_order(game):
    from kairoskit.load import TIMELINE_TYPES

    tl = game.timeline
    expected = sum(
        game.events(t).height
        for t in (
            "shots",
            "picks",
            "closeouts",
            "passes",
            "free_throws",
            "fouls",
            "rebounds",
            "turnovers",
        )
    )
    assert tl.height == expected == tl["id"].n_unique()
    assert set(tl["type"].cast(str)) <= set(TIMELINE_TYPES) and "touch" not in set(
        tl["type"].cast(str)
    )
    assert tl.equals(
        tl.sort("gameId", "period", "startFrame", "type", "endFrame", "id")
    )
    assert tl.columns == [
        "id",
        "type",
        "gameId",
        "period",
        "startFrame",
        "endFrame",
        "playerId",
        "possessionId",
        "chanceId",
        "offTeamId",
    ]


def test_a_shot_comes_before_the_foul_on_the_same_frame(game):
    same = (
        game.timeline.filter(pl.col("period") == 1, pl.col("startFrame") == 3)["type"]
        .cast(str)
        .to_list()
    )
    assert same.index("shot") < same.index("foul")


def test_the_actor_is_the_tables_main_player(game):
    tl = game.timeline
    actor = dict(zip(tl["id"], tl["playerId"]))
    shot = game.events("shots").row(0, named=True)
    assert actor[shot["id"]] == shot["shooterId"]
    assert actor[game.events("fouls")["id"][0]] == game.events("fouls")["foulerId"][0]

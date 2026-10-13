"""The keystone: event -> frames. Runs on the miniature cache."""

import polars as pl
import pytest

from acbkit.load import Game, Season
from acbkit.window import (
    FPS,
    OVERTIME_SECONDS,
    PERIOD_SECONDS,
    WindowError,
    clock_seconds,
    fill_attacking_team,
    orient,
    period_seconds,
    window,
    windows,
)
from tests.conftest import (
    AWAY_PLAYERS,
    AWAY_TEAM,
    GAME_IDS,
    HOME_PLAYERS,
    HOME_TEAM,
    SIGNS,
    _xy,
)

N_PLAYERS = len(HOME_PLAYERS) + len(AWAY_PLAYERS)


@pytest.fixture
def game(mini_cache) -> Game:
    return Game(game_id=GAME_IDS[0], cache=mini_cache)


# ---------------------------------------------------------------- one event

def test_window_spans_the_event(game):
    shot = game.shots.filter(pl.col("shooterId") == 101).row(0, named=True)
    frames = game.event_window(shot["id"]).collect()
    assert sorted(frames["frameIdx"].unique()) == [3, 4]     # startFrame..endFrame
    assert frames.height == 2 * N_PLAYERS


def test_window_pads_in_seconds(game):
    shot = game.shots.filter(pl.col("shooterId") == 101).row(0, named=True)
    one_frame = 1 / FPS
    frames = game.event_window(shot["id"], before=one_frame, after=one_frame).collect()
    assert sorted(frames["frameIdx"].unique()) == [2, 3, 4, 5]


def test_window_keeps_all_ten_players(game):
    shot = game.shots.filter(pl.col("shooterId") == 101).row(0, named=True)
    frames = game.event_window(shot["id"]).collect()
    per_frame = frames.group_by("frameIdx").len()["len"].unique().to_list()
    assert per_frame == [N_PLAYERS]          # defenders too, not just the shooters


def test_window_on_an_instant_is_one_frame(game):
    pick = game.events("picks").row(0, named=True)
    frames = game.event_window(pick["id"]).collect()
    assert frames["frameIdx"].unique().to_list() == [pick["startFrame"]]


def test_padding_an_instant_gives_it_context(game):
    pick = game.events("picks").row(0, named=True)
    frames = game.event_window(pick["id"], before=2 / FPS, after=2 / FPS).collect()
    assert frames["frameIdx"].n_unique() == 5


def test_window_refuses_an_event_with_no_end(game):
    incomplete = game.events("passes").filter(~pl.col("complete")).row(0, named=True)
    with pytest.raises(WindowError, match="no span"):
        game.event_window(incomplete["id"])


def test_window_refuses_a_backwards_span(game):
    shot = game.shots.row(0, named=True)
    with pytest.raises(WindowError, match="backwards"):
        window(game.tracking, shot | {"startFrame": 9, "endFrame": 2})


def test_event_is_found_without_naming_its_table(game):
    shot = game.shots.row(0, named=True)
    assert game.event(shot["id"])["id"] == shot["id"]
    pick = game.events("picks").row(0, named=True)
    assert game.event(pick["id"])["id"] == pick["id"]


def test_an_unknown_event_id_says_what_exists(game):
    with pytest.raises(KeyError, match="unknown event id"):
        game.event("banana-900001-1-0")


# -------------------------------------------------------------- many events

def test_windows_gives_ten_rows_per_event(game):
    snaps = game.event_windows(game.shots).collect()
    assert snaps.height == game.shots.height * N_PLAYERS
    assert snaps["eventId"].n_unique() == game.shots.height


def test_windows_samples_the_requested_frame(game):
    at_start = game.event_windows(game.shots, frame="startFrame").collect()
    at_end = game.event_windows(game.shots, frame="endFrame").collect()
    assert at_start["frameIdx"].min() == 3
    assert at_end["frameIdx"].min() == 4


def test_windows_drops_events_with_no_frame(game):
    """The incomplete pass has no endFrame; it cannot be sampled there."""
    passes = game.events("passes")
    at_end = game.event_windows(passes, frame="endFrame").collect()
    assert at_end["eventId"].n_unique() == passes.height - 1


def test_windows_carries_the_attacking_team(game):
    snaps = game.event_windows(game.shots).collect()
    assert "offTeamId" in snaps.columns
    assert set(snaps["offTeamId"].unique()) == {HOME_TEAM, AWAY_TEAM}


# ------------------------------------------------------------- orientation

def test_orient_applies_the_attacking_team_sign(game):
    snaps = game.event_windows(game.shots).collect()
    row = snaps.filter(pl.col("playerId") == 101, pl.col("period") == 1,
                       pl.col("offTeamId") == HOME_TEAM)
    x, _ = _xy(101, 3)
    assert row["x"].item() == pytest.approx(x * SIGNS[(1, HOME_TEAM)], abs=1e-4)


def test_orient_flips_the_second_half(game):
    snaps = game.event_windows(game.shots).collect()
    signs = (snaps.filter(pl.col("offTeamId") == HOME_TEAM)
                  .group_by("period").agg(pl.col("sign").first())
                  .sort("period"))
    assert signs["sign"].to_list() == [SIGNS[(1, HOME_TEAM)], SIGNS[(2, HOME_TEAM)]]


def test_orient_applies_one_sign_to_all_ten_players(game):
    snaps = game.event_windows(game.shots).collect()
    per_event = snaps.group_by("eventId").agg(pl.col("sign").n_unique())
    assert per_event["sign"].unique().to_list() == [1]


def test_orient_refuses_frames_with_no_attacking_team(game):
    """`tracking` now carries `offTeamId`; strip it and orient must still refuse."""
    with pytest.raises(WindowError, match="offTeamId"):
        orient(game.tracking.drop("offTeamId"), game.signs)


# -------------------------------------------------------------------- index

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


# ----------------------------------------------------------------- the ball

def test_orient_flips_the_ball_with_the_players(game):
    """`tracking` carries the ball, so every orient must flip it too."""
    frames = windows(game.tracking, game.shots)          # raw: the primitive
    raw = frames.collect()
    out = orient(frames, game.signs).collect()
    for col in ("x", "y", "ballX", "ballY"):
        assert (out[col] == raw[col] * out["sign"]).all(), col
    assert (out["ballZ"] == raw["ballZ"]).all()        # height never flips


def test_orient_works_on_ball_free_frames(game, mini_cache):
    """Raw tracking parquet has no ball columns; orient must not require them."""
    raw = (pl.scan_parquet(mini_cache.tracking(game.game_id))
             .join(game.shots.lazy().select("gameId", "period", "offTeamId",
                                            frameIdx="startFrame"),
                   on=["gameId", "period", "frameIdx"], how="inner"))
    out = orient(raw, game.signs).collect()
    assert "ballX" not in out.columns
    assert out.height > 0


# ------------------------------------------------------------------- teams

def test_tracking_carries_team_id(game):
    """`side` is home/away; `teamId` is what events speak in."""
    frames = game.tracking.collect()
    assert set(frames["teamId"].unique()) == {HOME_TEAM, AWAY_TEAM}
    pairs = frames.group_by("side").agg(pl.col("teamId").unique())
    assert pairs.filter(pl.col("side") == "home")["teamId"].item().to_list() == [HOME_TEAM]


def test_offence_is_a_column_comparison(game):
    """The point of teamId: no roster join to tell offence from defence."""
    snaps = game.event_windows(game.shots).collect()
    offence = snaps.filter(pl.col("teamId") == pl.col("offTeamId"))
    assert offence.height == game.shots.height * (N_PLAYERS // 2)


# --------------------------------------------------------- padded windows

def test_windows_default_is_one_snapshot(game):
    out = game.event_windows(game.shots).collect()
    assert out["frameOffset"].unique().to_list() == [0]
    assert out.height == game.shots.height * N_PLAYERS


def test_windows_pads_in_seconds(game):
    """Two frames either side at 25 fps is 0.08 s."""
    out = game.event_windows(game.shots, before=2 / FPS, after=2 / FPS).collect()
    assert sorted(out["frameOffset"].unique()) == [-2, -1, 0, 1, 2]


def test_windows_keeps_ten_players_in_every_frame(game):
    out = game.event_windows(game.shots, before=2 / FPS).collect()
    per = out.group_by("eventId", "frameOffset").len()["len"].unique().to_list()
    assert per == [N_PLAYERS]


def test_windows_are_clipped_not_padded(game):
    """A window reaching past the data comes back short; frameOffset shows it."""
    out = game.event_windows(game.shots, before=10.0, after=10.0).collect()
    span = out.group_by("eventId").agg(n=pl.col("frameOffset").n_unique())
    assert span["n"].max() < 2 * round(10.0 * FPS) + 1      # clipped by the game
    assert out["frameOffset"].min() > -round(10.0 * FPS)


def test_windows_support_differencing(game):
    """The motion case a single snapshot cannot express."""
    out = game.event_windows(game.shots, before=4 / FPS).collect()
    moved = (out.sort("frameOffset")
                .group_by("eventId", "playerId")
                .agg(dx=pl.col("x").last() - pl.col("x").first(),
                     frames=pl.col("frameOffset").n_unique()))
    assert moved.height == game.shots.height * N_PLAYERS
    assert moved["dx"].abs().sum() > 0


# ------------------------------------------------------------------- game clock

@pytest.mark.parametrize(("given", "want"), [
    ("2:30", 150.0),        # as shown on the clock: time remaining
    ("1:10", 70.0),
    ("10:00", PERIOD_SECONDS),
    ("0:00", 0.0),
    ("4:59.5", 299.5),      # the clock ticks in 1/25 s, so seconds are fractional
    ("30", 30.0),           # no colon: already seconds
    (150, 150.0),           # numbers pass through
    (150.0, 150.0),
])
def test_clock_seconds_reads_the_clock(given, want):
    assert clock_seconds(given) == want


@pytest.mark.parametrize("given", ["2:3O", "", ":30", "2:30:00", "ten"])
def test_clock_seconds_refuses_nonsense(given):
    with pytest.raises(WindowError, match="game clock"):
        clock_seconds(given)


def test_period_seconds_knows_overtime():
    assert [period_seconds(p) for p in (1, 2, 3, 4)] == [PERIOD_SECONDS] * 4
    assert period_seconds(5) == period_seconds(6) == OVERTIME_SECONDS
    with pytest.raises(WindowError, match="periods start at 1"):
        period_seconds(0)


def test_clock_window_returns_only_that_period_and_range(game):
    """The mini clock is 600 - frameIdx, so the bounds pick known frames."""
    out = game.clock_window(1, "10:00", 594).collect()
    assert out["period"].unique().to_list() == [1]
    assert out["gameClock"].min() >= 594.0
    assert out["gameClock"].max() <= PERIOD_SECONDS


def test_clock_window_ignores_the_order_of_its_bounds(game):
    """Both spellings name the same interval; neither is wrong."""
    down = game.clock_window(1, "10:00", 594).collect()
    up = game.clock_window(1, 594, "10:00").collect()
    assert down.equals(up)


def test_clock_window_accepts_seconds_and_mmss_alike(game):
    assert (game.clock_window(1, "10:00", 594).collect()
            .equals(game.clock_window(1, 600, 594).collect()))


def test_clock_window_drops_frames_with_no_possession(game):
    """Frame 0 precedes the first possession, so orienting has to drop it."""
    raw = game.tracking.filter(pl.col("period") == 1).collect()
    assert raw.filter(pl.col("frameIdx") == 0)["offTeamId"].null_count() > 0
    out = game.clock_window(1, "10:00", 594).collect()
    assert 0 not in out["frameIdx"].to_list()


@pytest.mark.parametrize(("period", "start", "end"), [
    (1, "12:00", "1:10"),       # past a quarter's 600 s
    (5, "7:00", "1:00"),        # past an overtime's 300 s
    (1, "2:00", -1),            # below zero
])
def test_clock_window_refuses_readings_outside_the_period(game, period, start, end):
    with pytest.raises(WindowError, match="outside period"):
        game.clock_window(period, start, end)


# --------------------------------------------------- filling the possession gaps

def test_fill_attacking_team_leaves_no_gaps(game):
    before = game.tracking.collect()
    after = fill_attacking_team(game.tracking).collect()
    assert before["offTeamId"].null_count() > 0
    assert after["offTeamId"].null_count() == 0
    assert after.height == before.height


def test_fill_attacking_team_changes_nothing_already_known(game):
    """Only the nulls move; a frame inside a possession keeps its own team."""
    before = game.tracking.collect().sort("period", "frameIdx", "playerId")
    after = fill_attacking_team(game.tracking).collect().sort("period", "frameIdx", "playerId")
    known = before["offTeamId"].is_not_null()
    assert (before.filter(known)["offTeamId"] == after.filter(known)["offTeamId"]).all()


def test_fill_attacking_team_never_crosses_a_period(game):
    """The sign flips at half time, so a fill that leaked across it would invert."""
    after = fill_attacking_team(game.tracking).collect()
    # frame 0 of each period precedes that period's first possession (HOME_TEAM),
    # and period 1 ends on AWAY_TEAM — a leak would show up as AWAY in period 2.
    for period in (1, 2):
        opening = after.filter(pl.col("period") == period, pl.col("frameIdx") == 0)
        assert opening["offTeamId"].unique().to_list() == [HOME_TEAM], period


def test_fill_attacking_team_needs_the_column(game):
    with pytest.raises(WindowError, match="offTeamId"):
        fill_attacking_team(game.tracking.drop("offTeamId"))


def test_filled_frames_survive_orienting(game):
    """The whole point: orient drops the gaps, filling keeps them."""
    dropped = orient(game.tracking, game.signs).collect()
    kept = orient(fill_attacking_team(game.tracking), game.signs).collect()
    assert kept.height > dropped.height
    assert kept.height == game.tracking.collect().height


def test_fill_before_filter_recovers_more_than_after(game):
    """The gap has no possession inside it, so slicing first starves the fill."""
    gap = pl.col("frameIdx") == 0          # precedes the period's first possession
    fill_then_slice = fill_attacking_team(game.tracking).filter(gap).collect()
    slice_then_fill = fill_attacking_team(game.tracking.filter(gap)).collect()
    assert fill_then_slice["offTeamId"].null_count() == 0
    assert slice_then_fill["offTeamId"].null_count() == slice_then_fill.height


# ------------------------------------------------ Game is Tracked, narrowed

def test_a_game_is_a_tracked_handle_narrowed_to_one_game(game, mini_cache):
    from acbkit.load import Tracked

    pooled = Tracked(cache=mini_cache)
    assert isinstance(game, Tracked)
    assert pooled.shots["gameId"].n_unique() == len(GAME_IDS)
    for table in (game.shots, game.events("picks"), game.signs,
                  game.tracking.collect(), game.ball.collect()):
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

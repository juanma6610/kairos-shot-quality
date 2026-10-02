"""`convert()` against the miniature source — no dataset needed."""

import os
import shutil
from pathlib import Path

import polars as pl
import pytest

from acbkit.convert import _stale, convert
from acbkit.paths import CACHE_VERSION, Cache, Source
from tests.conftest import (
    AWAY_PLAYERS,
    DEAD_FRAMES,
    GAME_IDS,
    HOME_PLAYERS,
    LIVE_FRAMES,
    PERIODS,
    _xy,
)

N_PLAYERS = len(HOME_PLAYERS) + len(AWAY_PLAYERS)


# ---------------------------------------------------------------- tracking

def test_tracking_has_one_row_per_player_per_live_frame(mini_cache):
    df = pl.read_parquet(mini_cache.tracking(GAME_IDS[0]))
    assert df.height == len(PERIODS) * LIVE_FRAMES * N_PLAYERS


def test_dead_frames_are_dropped(mini_cache):
    df = pl.read_parquet(mini_cache.tracking(GAME_IDS[0]))
    assert df["frameIdx"].max() == LIVE_FRAMES - 1      # the DEAD_FRAMES tail is gone
    assert DEAD_FRAMES > 0


def test_tracking_schema_is_narrow_and_typed(mini_cache):
    schema = pl.read_parquet_schema(mini_cache.tracking(GAME_IDS[0]))
    assert schema["gameId"] == pl.Int32
    assert schema["period"] == pl.Int8
    assert schema["frameIdx"] == pl.Int32
    assert schema["x"] == pl.Float32 and schema["y"] == pl.Float32
    assert schema["isDetected"] == pl.Boolean          # int on players, bool in cache
    assert "xyz" not in schema                          # the struct was flattened


def test_tracking_carries_its_game_id(mini_cache):
    for game_id in GAME_IDS:
        df = pl.read_parquet(mini_cache.tracking(game_id))
        assert df["gameId"].unique().to_list() == [game_id]


def test_both_sides_survive_the_unpivot(mini_cache):
    df = pl.read_parquet(mini_cache.tracking(GAME_IDS[0]))
    assert sorted(df["side"].unique().to_list()) == ["away", "home"]
    assert sorted(df["playerId"].unique().to_list()) == sorted(
        [*HOME_PLAYERS, *AWAY_PLAYERS])


def test_tracking_coordinates_round_trip(mini_cache):
    df = pl.read_parquet(mini_cache.tracking(GAME_IDS[0]))
    row = df.filter(pl.col("playerId") == 101, pl.col("frameIdx") == 3,
                    pl.col("period") == 1)
    x, y = _xy(101, 3)
    assert row["x"].item() == pytest.approx(x, abs=1e-4)
    assert row["y"].item() == pytest.approx(y, abs=1e-4)


def test_ball_has_one_row_per_live_frame(mini_cache):
    df = pl.read_parquet(mini_cache.ball(GAME_IDS[0]))
    assert df.height == len(PERIODS) * LIVE_FRAMES
    assert df["isDetected"].any() == False             # never detected, as shipped


def test_ball_keeps_z(mini_cache):
    assert "z" in pl.read_parquet_schema(mini_cache.ball(GAME_IDS[0]))


# ------------------------------------------------------------------ events

def test_events_are_pooled_across_games(mini_cache):
    shots = pl.read_parquet(mini_cache.events("shots"))
    assert sorted(shots["gameId"].unique().to_list()) == sorted(GAME_IDS)
    assert shots.height == len(GAME_IDS) * len(PERIODS) * 2


def test_empty_event_tables_are_skipped(mini_cache):
    assert "timeouts" not in mini_cache.event_tables()  # every game had zero
    assert set(mini_cache.event_tables()) == {
        "shots", "picks", "closeouts", "passes", "chance_players", "possessions", "touches"}


def test_event_ids_are_globally_unique(mini_cache):
    ids = pl.concat([
        pl.read_parquet(mini_cache.events(t))["id"] for t in mini_cache.event_tables()
    ])
    assert ids.n_unique() == len(ids)


# ------------------------------------------------------------------- meta

def test_games_preserves_every_source_column(mini_cache):
    """Nothing matches.json ships is dropped; the team structs are flattened."""
    games = pl.read_parquet(mini_cache.games())
    assert games.height == len(GAME_IDS)
    assert games.columns == [
        "gameId", "dateTime", "homeTeamId", "homeTeamName",
        "awayTeamId", "awayTeamName", "homeScore", "awayScore",
        "competitionId", "competitionName", "competitionEditionId",
        "seasonId", "season", "status",
    ]


def test_rosters_cover_every_player_in_every_game(mini_cache):
    rosters = pl.read_parquet(mini_cache.rosters())
    assert rosters.height == len(GAME_IDS) * N_PLAYERS
    assert rosters["name"][0].startswith("P")


def test_players_is_unique_on_id(mini_cache):
    players = pl.read_parquet(mini_cache.players())
    assert not players["playerId"].is_duplicated().any()


def test_players_unions_tracked_and_aggregate_only(mini_cache):
    players = pl.read_parquet(mini_cache.players())
    tracked = set(players.filter("tracked")["playerId"].to_list())
    assert tracked == {*HOME_PLAYERS, *AWAY_PLAYERS}
    assert 303 in players["playerId"].to_list()        # aggregates-only, untracked
    assert players.filter(pl.col("playerId") == 303)["tracked"].item() is False


def test_aliases_resolve_to_a_canonical_id(mini_cache):
    players = pl.read_parquet(mini_cache.players())
    row = players.filter(pl.col("playerId") == 102)
    assert row["canonicalId"].item() == 101
    assert row["name"].item() == "P101 Test"


# ------------------------------------------------------- pipeline plumbing

def test_convert_stamps_the_version_last(mini_cache):
    assert mini_cache.version_file().read_text().strip() == str(CACHE_VERSION)


def test_stale_is_true_when_the_cache_is_missing(tmp_path):
    src = tmp_path / "src.json"
    src.touch()
    assert _stale(tmp_path / "missing.parquet", src)


def test_stale_is_false_when_the_cache_is_newer(tmp_path):
    src, dst = tmp_path / "src.json", tmp_path / "dst.parquet"
    src.touch()
    dst.touch()
    import os
    os.utime(dst, (src.stat().st_atime + 10, src.stat().st_mtime + 10))
    assert not _stale(dst, src)


def test_convert_is_incremental(mini, tmp_path):
    cache = Cache(tmp_path)
    convert(mini, cache)
    stamp = cache.tracking(GAME_IDS[0]).stat().st_mtime_ns
    convert(mini, cache)                                # nothing changed
    assert cache.tracking(GAME_IDS[0]).stat().st_mtime_ns == stamp


def test_force_rewrites_tracking(mini, tmp_path):
    cache = Cache(tmp_path)
    convert(mini, cache)
    stamp = cache.tracking(GAME_IDS[0]).stat().st_mtime_ns
    convert(mini, cache, force=True)
    assert cache.tracking(GAME_IDS[0]).stat().st_mtime_ns != stamp


def test_an_old_cache_version_rebuilds_tracking(mini, tmp_path):
    """A bump must not be blessed by the stamp while fresh-looking files survive."""
    cache = Cache(tmp_path)
    convert(mini, cache)
    stamp = cache.tracking(GAME_IDS[0]).stat().st_mtime_ns
    cache.version_file().write_text(str(CACHE_VERSION - 1))
    convert(mini, cache)                                # no force
    assert cache.tracking(GAME_IDS[0]).stat().st_mtime_ns != stamp
    assert cache.version_file().read_text() == str(CACHE_VERSION)


def test_newer_events_rebuild_that_games_tracking(mini, tmp_path):
    """`offTeamId` comes from `possessions`, so tracking is stale when events change."""
    src = Source(Path(shutil.copytree(mini.root, tmp_path / "src")))
    cache = Cache(tmp_path / "cache")
    convert(src, cache)
    touched, untouched = (cache.tracking(g) for g in GAME_IDS)
    stamps = touched.stat().st_mtime_ns, untouched.stat().st_mtime_ns
    later = touched.stat().st_mtime + 10
    os.utime(src.events(GAME_IDS[0]), (later, later))
    convert(src, cache)
    assert touched.stat().st_mtime_ns != stamps[0]
    assert untouched.stat().st_mtime_ns == stamps[1]


def test_converting_a_subset_keeps_every_game(mini, tmp_path):
    """Pooled tables are rebuilt from all games; `games=` only limits tracking."""
    cache = Cache(tmp_path)
    convert(mini, cache)
    convert(mini, cache, games=[GAME_IDS[0]])
    assert pl.read_parquet(cache.events("shots"))["gameId"].n_unique() == len(GAME_IDS)
    assert pl.read_parquet(cache.games()).height == len(GAME_IDS)
    assert pl.read_parquet(cache.orientation())["gameId"].n_unique() == len(GAME_IDS)


# ------------------------------------------------------ frame normalisation

SPAN = ("startFrame", "endFrame")


def test_every_event_table_gets_the_same_span(mini_cache):
    for table in ("shots", "picks", "closeouts", "passes"):
        cols = pl.read_parquet_schema(mini_cache.events(table))
        assert set(SPAN) <= set(cols), table
        assert cols["startFrame"] == pl.Int32, table
        assert cols["endFrame"] == pl.Int32, table


def test_the_instant_column_does_not_survive(mini_cache):
    """`frame` is gone everywhere; the span is always startFrame/endFrame."""
    for table in mini_cache.event_tables():
        assert "frame" not in pl.read_parquet_schema(mini_cache.events(table)), table


def test_instants_collapse_to_a_single_frame(mini_cache):
    picks = pl.read_parquet(mini_cache.events("picks"))
    assert (picks["startFrame"] == picks["endFrame"]).all()


def test_spans_are_preserved(mini_cache):
    shots = pl.read_parquet(mini_cache.events("shots"))
    assert (shots["endFrame"] - shots["startFrame"] == 1).all()


def test_a_third_frame_is_kept_as_an_annotation(mini_cache):
    """closeouts keeps touchFrame as a column, not as a competing span."""
    closeouts = pl.read_parquet(mini_cache.events("closeouts"))
    assert "touchFrame" in closeouts.columns
    row = closeouts.filter(pl.col("gameId") == GAME_IDS[0])
    assert row["startFrame"].item() == 2
    assert row["endFrame"].item() == 6
    assert row["touchFrame"].item() == 4              # inside the span
    assert (closeouts["startFrame"] <= closeouts["touchFrame"]).all()
    assert (closeouts["touchFrame"] <= closeouts["endFrame"]).all()


def test_a_missing_end_stays_null(mini_cache):
    """The incomplete pass never arrived; nothing is invented for it."""
    passes = pl.read_parquet(mini_cache.events("passes"))
    incomplete = passes.filter(~pl.col("complete"))
    assert incomplete.height == len(GAME_IDS)
    assert incomplete["endFrame"].null_count() == incomplete.height
    assert passes.filter("complete")["endFrame"].null_count() == 0


def test_a_dimension_table_gets_no_span(mini_cache):
    """chance_players is one row per player per chance, not an event."""
    cols = pl.read_parquet_schema(mini_cache.events("chance_players"))
    assert not set(SPAN) & set(cols)




# ------------------------------------------------------------------ in play

def test_in_play_is_stamped_once_per_frame(mini_cache):
    """The fixture clock runs every frame, so only each period's first live frame
    — with no tick before it — is out of play; players and ball agree."""
    players = pl.read_parquet(mini_cache.tracking(GAME_IDS[0]))
    ball = pl.read_parquet(mini_cache.ball(GAME_IDS[0]))
    assert players.schema["inPlay"] == pl.Boolean
    per_frame = players.group_by("period", "frameIdx").agg(pl.col("inPlay").n_unique())
    assert per_frame["inPlay"].max() == 1                       # one answer for all players
    assert ball.filter(~pl.col("inPlay"))["frameIdx"].unique().to_list() == [0]
    assert ball.select("period", "frameIdx", "inPlay").sort("period", "frameIdx").equals(
        players.select("period", "frameIdx", "inPlay").unique().sort("period", "frameIdx"))


def test_a_stopped_clock_or_a_gap_is_not_play():
    from acbkit.convert import _with_in_play

    frames = pl.LazyFrame({"period": [1] * 6, "frameIdx": [0, 1, 2, 3, 7, 8],
                           "gameClock": [600.0, 599.96, 599.96, 599.92, 599.80, 599.76]})
    got = _with_in_play(frames).collect()["inPlay"].to_list()
    #           first   tick   stopped  tick   after gap  tick
    assert got == [False, True, False,   True,  False,     True]


# ------------------------------------------------- frame facts from events

def _frame_facts(mini_cache, table):
    path = mini_cache.tracking(GAME_IDS[0]) if table == "tracking" else mini_cache.ball(GAME_IDS[0])
    return (pl.read_parquet(path).filter(pl.col("period") == 1)
              .select("frameIdx", "offTeamId", "ballHandlerId", "ballDefenderId")
              .unique().sort("frameIdx"))


def test_ball_handler_comes_from_touches_and_is_null_in_the_air(mini_cache):
    f = _frame_facts(mini_cache, "ball")
    assert f["ballHandlerId"].to_list() == [None, 101, 101, 101, None, 201, 201, None]
    assert f["ballDefenderId"].to_list() == [None, 201, 201, 201, None, 101, 101, None]


def test_the_attacking_team_is_half_open_and_the_touch_is_closed(mini_cache):
    """Possession 1-4 hands frame 4 to the next possession; touch 1-3 keeps frame 3."""
    f = _frame_facts(mini_cache, "ball")
    assert f["offTeamId"].to_list() == [None, 1, 1, 1, 2, 2, 2, None]


def test_players_and_ball_carry_the_same_frame_facts(mini_cache):
    assert _frame_facts(mini_cache, "tracking").equals(_frame_facts(mini_cache, "ball"))


def test_stamp_event_spans_honours_its_boundary():
    from acbkit.convert import _stamp_event_spans

    frames = pl.LazyFrame({"period": [1] * 5, "frameIdx": [0, 1, 2, 3, 4]})
    spans = pl.LazyFrame({"period": [1], "startFrame": [1], "endFrame": [3], "v": [7]})
    got = lambda closed: _stamp_event_spans(frames, spans, closed=closed).sort("frameIdx").collect()["v"].to_list()
    assert got("left") == [None, 7, 7, None, None]
    assert got("both") == [None, 7, 7, 7, None]

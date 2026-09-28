"""Validation: checks the *data*, not our code. Needs the real 344 MB.

Every number here was measured against the dataset, not recalled. When one
changes, the dataset or the conversion changed — find out which before
editing the expectation.
"""

import polars as pl
import pytest

from acbkit.convert import convert
from acbkit.court import distance_to_hoop
from acbkit.paths import Cache

pytestmark = pytest.mark.integration

TRACKED_GAMES = 10


@pytest.fixture(scope="module")
def real_cache(source, tmp_path_factory) -> Cache:
    """Convert the whole dataset once for this module (~20 s)."""
    cache = Cache(tmp_path_factory.mktemp("real-cache"))
    convert(source, cache)
    return cache


def test_every_game_converts(source, real_cache):
    ids = source.game_ids()
    assert len(ids) == TRACKED_GAMES
    for game_id in ids:
        assert real_cache.tracking(game_id).exists()
        assert real_cache.ball(game_id).exists()


def test_all_twenty_event_tables_are_present(real_cache):
    assert len(real_cache.event_tables()) == 20
    assert "shots" in real_cache.event_tables()


def test_shot_count_matches_the_delivered_events(real_cache):
    shots = pl.read_parquet(real_cache.events("shots"))
    assert shots.height == 1459
    assert shots["location"].is_not_null().sum() == 1433


def test_event_ids_are_globally_unique_across_all_tables(real_cache):
    """The property `Game.window` relies on: an id names its own table."""
    ids = pl.concat([
        pl.read_parquet(real_cache.events(t))["id"]
        for t in real_cache.event_tables()
    ])
    assert ids.n_unique() == len(ids) == 71_984


def test_event_id_prefix_identifies_its_table(real_cache):
    for table in real_cache.event_tables():
        heads = (pl.read_parquet(real_cache.events(table))["id"]
                 .str.split("-").list.get(0).unique().to_list())
        assert len(heads) == 1, table
        assert table in (heads[0] + "s", heads[0] + "es", heads[0]), table


def test_every_event_table_has_the_span_except_the_dimension_table(real_cache):
    for table in real_cache.event_tables():
        cols = set(pl.read_parquet_schema(real_cache.events(table)))
        if table == "chance_players":
            assert not {"startFrame", "endFrame"} & cols
        else:
            assert {"startFrame", "endFrame"} <= cols, table
        assert "frame" not in cols, table


def test_the_nine_instant_tables_collapse_to_one_frame(real_cache):
    instants = ["dribbles", "fouls", "free_throws", "handoffs", "off_ball_screens",
                "picks", "rebounds", "timeouts", "turnovers"]
    for table in instants:
        df = pl.read_parquet(real_cache.events(table))
        assert (df["startFrame"] == df["endFrame"]).all(), table


def test_spans_are_ordered_except_three_broken_chances(real_cache):
    """`chances` ships 3 rows of 2055 whose span runs backwards, one by 2312
    frames (92 s). Measured, not assumed: every other table is clean, so a
    caller can trust `startFrame <= endFrame` everywhere but `chances`.
    """
    broken = {
        "chance-178442-4-165", "chance-179612-3-126", "chance-191313-4-203",
    }
    for table in real_cache.event_tables():
        if table == "chance_players":
            continue
        df = pl.read_parquet(real_cache.events(table))
        bad = df.filter(pl.col("startFrame") > pl.col("endFrame"))
        assert set(bad["id"]) == (broken if table == "chances" else set()), table


def test_only_incomplete_passes_lack_an_end(real_cache):
    """68 passes never arrived. The null is honest; nothing is filled in."""
    passes = pl.read_parquet(real_cache.events("passes"))
    missing = passes.filter(pl.col("endFrame").is_null())
    assert missing.height == 68
    assert not missing["complete"].any()


def test_the_two_third_frames_are_kept_as_annotations(real_cache):
    chances = pl.read_parquet(real_cache.events("chances"))
    assert "frontcourtFrame" in chances.columns
    inside = chances.filter(pl.col("frontcourtFrame").is_not_null())
    assert ((inside["frontcourtFrame"] >= inside["startFrame"]) &
            (inside["frontcourtFrame"] <= inside["endFrame"])).all()

    closeouts = pl.read_parquet(real_cache.events("closeouts"))
    assert "touchFrame" in closeouts.columns
    assert (closeouts["startFrame"] <= closeouts["touchFrame"]).drop_nulls().all()


def test_closeout_end_is_a_fixed_window_after_the_touch(real_cache):
    """`endFrame` is derived, not observed: touch + 20 frames (0.8 s at 25 fps)."""
    closeouts = pl.read_parquet(real_cache.events("closeouts"))
    delta = (closeouts["endFrame"] - closeouts["touchFrame"]).drop_nulls()
    assert (delta == 20).sum() == 594
    assert len(delta) == 600


def test_players_is_unique_on_id(real_cache):
    players = pl.read_parquet(real_cache.players())
    assert not players["playerId"].is_duplicated().any()


def test_players_covers_both_sources(real_cache):
    players = pl.read_parquet(real_cache.players())
    assert players.height == 320
    assert players["tracked"].sum() == 208


def test_aliases_resolve(real_cache):
    players = pl.read_parquet(real_cache.players())
    row = players.filter(pl.col("playerId") == 59237)
    assert row["canonicalId"].item() == 59129


def test_rosters_and_games(real_cache):
    assert pl.read_parquet(real_cache.games()).height == TRACKED_GAMES
    assert pl.read_parquet(real_cache.rosters()).height == 234


def test_tracking_row_count(real_cache):
    n = pl.scan_parquet(real_cache.tracking("*")).select(pl.len()).collect().item()
    assert n == 8_297_040


def test_orientation_covers_every_game_half(real_cache):
    o = pl.read_parquet(real_cache.orientation())
    assert o.height == 82                       # 10 games x halves x 2 teams, plus OT
    assert o["sign"].is_in([-1, 1]).all()


def test_orientation_residual_is_far_below_tolerance(real_cache):
    """Events are tracking coordinates times +-1 — residual is float noise."""
    o = pl.read_parquet(real_cache.orientation())
    assert o["residual"].max() < 1e-4


def test_teams_in_a_half_carry_opposite_signs(real_cache):
    o = pl.read_parquet(real_cache.orientation())
    halves = o.group_by("gameId", "period").agg(pl.col("sign").sum())
    assert halves["sign"].abs().max() == 0


def test_the_ball_is_never_detected(real_cache, source):
    """Documented quirk: every ball position is extrapolated."""
    game_id = source.game_ids()[0]
    ball = pl.read_parquet(real_cache.ball(game_id))
    assert not ball["isDetected"].any()


def test_tracking_extends_beyond_the_court(real_cache):
    """Bench and out-of-bounds detections. Clip before any spatial feature."""
    bounds = (pl.scan_parquet(real_cache.tracking("*"))
                .select(pl.col("x").abs().max().alias("x"),
                        pl.col("y").abs().max().alias("y"))
                .collect())
    assert bounds["x"].item() > 50.0
    assert bounds["y"].item() > 30.0


def test_distance_to_hoop_reproduces_the_shipped_shot_distance(real_cache):
    """`shots.location` is attack-normalised, so ours must match `shots.distance`.

    Measured: p99 residual 0.0000 ft over 1,433 located attempts. A regression here
    means the hoop constant moved or the shipped coordinates changed convention.
    """
    shots = (pl.read_parquet(real_cache.events("shots"))
               .filter(pl.col("location").is_not_null())
               .with_columns(ours=distance_to_hoop(pl.col("location").list.get(0),
                                                   pl.col("location").list.get(1))))
    assert shots.height == 1433
    residual = (shots["ours"] - shots["distance"]).abs()
    assert residual.quantile(0.99) < 1e-4
    assert residual.max() < 1e-3


def test_shot_outcome_is_a_boolean(real_cache):
    """The fixture once said the string "made"; the data says True/False."""
    assert pl.read_parquet(real_cache.events("shots")).schema["outcome"] == pl.Boolean

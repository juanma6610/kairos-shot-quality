"""The sign that reconciles event and tracking coordinates."""

import polars as pl
import pytest

from kairoskit.convert import convert
from kairoskit.orientation import OrientationError, build_orientation
from kairoskit.paths import Cache
from tests.conftest import GAME_IDS, PERIODS, SIGNS


def test_orientation_recovers_the_sign_per_team_per_period(mini_cache):
    o = pl.read_parquet(mini_cache.orientation())
    assert o.height == len(GAME_IDS) * len(PERIODS) * 2
    for (period, team), expected in SIGNS.items():
        got = o.filter(pl.col("period") == period, pl.col("teamId") == team)
        assert got["sign"].unique().to_list() == [expected], (period, team)


def test_orientation_residual_is_essentially_zero(mini_cache):
    o = pl.read_parquet(mini_cache.orientation())
    assert o["residual"].max() < 1e-3


def test_teams_always_carry_opposite_signs(mini_cache):
    o = pl.read_parquet(mini_cache.orientation())
    per_half = o.group_by("gameId", "period").agg(pl.col("sign").sum())
    assert per_half["sign"].abs().max() == 0


def test_orientation_raises_when_nothing_matches(mini, tmp_path):
    cache = Cache(tmp_path)
    convert(mini, cache)
    # Shift every shot a frame out of alignment: no join partner survives.
    shots = pl.read_parquet(cache.events("shots")).with_columns(
        startFrame=pl.col("startFrame") + 9999
    )
    shots.write_parquet(cache.events("shots"))
    with pytest.raises(OrientationError):
        build_orientation(cache)

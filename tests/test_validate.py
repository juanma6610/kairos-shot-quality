"""`check_cache` failure paths on a copy of the miniature cache."""

import shutil

import polars as pl
import pytest

from acbkit.paths import CACHE_VERSION, Cache
from acbkit.validate import check_cache
from tests.conftest import GAME_IDS


@pytest.fixture
def cache(mini_cache, tmp_path) -> Cache:
    """A copy to break: `mini_cache` is shared by the whole session."""
    shutil.copytree(mini_cache.root, tmp_path / "cache")
    return Cache(tmp_path / "cache")


def test_no_cache_names_the_command(tmp_path):
    report = check_cache(Cache(tmp_path))
    assert not report.ok
    assert "python -m acbkit.convert" in str(report)


def test_an_old_version_asks_for_a_forced_rebuild(cache):
    cache.version_file().write_text(str(CACHE_VERSION - 1))
    assert "--force" in str(check_cache(cache))


def test_a_missing_game_file_is_named(cache):
    cache.tracking(GAME_IDS[0]).unlink()
    assert f"tracking missing for [{GAME_IDS[0]}]" in check_cache(cache).problems


def test_the_mini_cache_passes(mini_cache):
    report = check_cache(mini_cache)
    assert report.ok, str(report)
    assert report.games == list(GAME_IDS)


def test_missing_event_tables_are_listed(cache):
    cache.events("free_throws").unlink()
    assert check_cache(cache).problems == ["event tables missing: ['free_throws']"]


def test_points_that_miss_the_final_score_are_reported(cache):
    games = pl.read_parquet(cache.games()).with_columns(homeScore=pl.lit(99, pl.Int64))
    games.write_parquet(cache.games())
    (problem,) = check_cache(cache).problems
    assert "final score" in problem and str(GAME_IDS[0]) in problem


def test_convert_raises_and_unstamps_a_cache_that_fails(mini, tmp_path):
    """A source whose final score disagrees with its events."""
    from acbkit.convert import convert
    from acbkit.paths import CacheError, Source

    shutil.copytree(mini.root, tmp_path / "src")
    index = tmp_path / "src" / "data" / "matches.json"
    index.write_text(index.read_text().replace('"home_score": 3', '"home_score": 4'))
    cache = Cache(tmp_path / "cache")
    with pytest.raises(CacheError, match="final score"):
        convert(Source(tmp_path / "src"), cache)
    assert not cache.version_file().exists()


def test_a_column_of_the_wrong_type_is_named(cache):
    path = cache.tracking(GAME_IDS[0])
    pl.read_parquet(path).with_columns(pl.col("x").cast(pl.Float64)).write_parquet(path)
    (problem,) = check_cache(cache).problems
    assert "x is Float64, expected Float32" in problem and "--force" in problem


def test_a_missing_stamped_column_is_named(cache):
    path = cache.tracking(GAME_IDS[0])
    pl.read_parquet(path).drop("guardingId").write_parquet(path)
    assert check_cache(cache).problems == [f"tracking {GAME_IDS[0]}: columns missing ['guardingId']"]


def test_an_event_column_of_the_wrong_type_is_named(cache):
    path = cache.events("shots")
    pl.read_parquet(path).with_columns(pl.col("outcome").cast(pl.Int8)).write_parquet(path)
    (problem,) = check_cache(cache).problems
    assert problem.startswith("shots: outcome is Int8, expected Boolean")


def test_a_frame_without_five_a_side_is_reported(cache):
    path = cache.tracking(GAME_IDS[0])
    t = pl.read_parquet(path)
    t.filter(pl.int_range(pl.len()) != 0).write_parquet(path)         # drop one player-row
    (problem,) = check_cache(cache).problems
    assert "1 team-frame(s) without 5 players" in problem

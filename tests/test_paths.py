"""Layouts hold nothing and read nothing, so these tests touch no disk."""

import pytest

from acbkit.paths import (
    CACHE_VERSION,
    Cache,
    CacheError,
    DataNotFoundError,
    Source,
    cache,
    source,
    source_candidates,
)


def test_source_paths_are_built_not_read(tmp_path):
    src = Source(tmp_path)
    assert src.tracking(114086).name == "114086_tracking_data.jsonl.gz"
    assert src.events(114086).name == "114086_dynamic_events.json"
    assert src.meta(114086).name == "114086_game_data.json"
    assert src.tracking(114086).parent == tmp_path / "data" / "matches" / "114086"
    assert not tmp_path.joinpath("data").exists()      # nothing was created


def test_aggregates_filename_matches_the_dataset(tmp_path):
    p = Source(tmp_path).aggregates("shots")
    assert p.name == "acb_shotsaggregates_20252026.csv"


def test_aggregates_rejects_unknown_kind(tmp_path):
    with pytest.raises(ValueError, match="shots/drives/picks"):
        Source(tmp_path).aggregates("rebounds")


def test_game_ids_reads_directory_names(tmp_path):
    for name in ("114099", "114086", "not-a-game"):
        (tmp_path / "data" / "matches" / name).mkdir(parents=True)
    (tmp_path / "data" / "matches" / "114086" / "file.json").touch()
    with pytest.raises(ValueError):                    # 'not-a-game' is not an int
        Source(tmp_path).game_ids()


def test_game_ids_is_sorted(tmp_path):
    for name in ("114099", "114086"):
        (tmp_path / "data" / "matches" / name).mkdir(parents=True)
    assert Source(tmp_path).game_ids() == [114086, 114099]


def test_game_ids_empty_when_no_matches_dir(tmp_path):
    assert Source(tmp_path).game_ids() == []


def test_cache_paths(tmp_path):
    c = Cache(tmp_path)
    assert c.tracking(114086) == tmp_path / "tracking" / "114086.parquet"
    assert c.ball(114086) == tmp_path / "ball" / "114086.parquet"
    assert c.events("shots") == tmp_path / "events" / "shots.parquet"
    assert c.orientation() == tmp_path / "orientation.parquet"


def test_event_tables_lists_what_exists(tmp_path):
    c = Cache(tmp_path)
    c.ensure()
    for name in ("shots", "picks"):
        c.events(name).touch()
    assert c.event_tables() == ["picks", "shots"]


def test_require_current_rejects_a_missing_cache(tmp_path):
    with pytest.raises(CacheError, match="acbkit.convert"):
        Cache(tmp_path).require_current()


def test_require_current_rejects_a_stale_version(tmp_path):
    c = Cache(tmp_path)
    c.ensure()
    c.version_file().write_text(str(CACHE_VERSION + 1))
    with pytest.raises(CacheError, match="--force"):
        c.require_current()


def test_require_current_accepts_a_matching_version(tmp_path):
    c = Cache(tmp_path)
    c.ensure()
    c.version_file().write_text(str(CACHE_VERSION))
    c.require_current()                                 # does not raise


def test_source_candidates_prefers_the_explicit_path(tmp_path):
    assert source_candidates(tmp_path) == [tmp_path]


def test_source_candidates_reads_the_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("ACBKIT_DATA", str(tmp_path))
    assert source_candidates() == [tmp_path]


def test_source_raises_listing_what_it_tried(tmp_path, monkeypatch):
    monkeypatch.setenv("ACBKIT_DATA", str(tmp_path / "nope"))
    with pytest.raises(DataNotFoundError) as exc:
        source()
    assert "nope" in str(exc.value)
    assert "ACBKIT_DATA" in str(exc.value)


def test_source_accepts_a_real_looking_checkout(tmp_path):
    (tmp_path / "data" / "matches").mkdir(parents=True)
    assert source(tmp_path).root == tmp_path.resolve()


def test_cache_honours_its_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("ACBKIT_CACHE", str(tmp_path))
    assert cache().root == tmp_path.resolve()

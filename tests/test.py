def test_players_is_unique_on_id(players):
    assert not players["player_id"].is_duplicated().any()

def test_players_covers_both_sources(players):
    assert players.height == 320
    assert players["tracked"].sum() == 208

def test_aliases_resolve(players):
    row = players.filter(pl.col("player_id") == 59237)
    assert row["canonical_id"].item() == 59129
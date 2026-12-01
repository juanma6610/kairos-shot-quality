"""`box_score` and `ratings` on hand-built event tables — no dataset needed."""

import polars as pl
import pytest

from kairoskit.teamstats import box_score, ratings, totals


class Events:
    """Stands in for a `Tracked` handle: `shots`, `field_goal_attempts`, `events(table)`."""

    def __init__(self, **tables: list[dict]):
        self.tables = {k: pl.DataFrame(v) for k, v in tables.items()}
        self.shots = self.tables["shots"]
        self.field_goal_attempts = self.shots.filter(
            ~pl.col("fouled") | pl.col("outcome")
        )

    def events(self, table: str) -> pl.DataFrame:
        return self.tables[table]


def shot(off, *, made=False, three=False, fouled=False, assisted=False, blocked=False):
    return {
        "gameId": 1,
        "offTeamId": off,
        "defTeamId": 30 - off,
        "outcome": made,
        "three": three,
        "fouled": fouled,
        "assisted": assisted,
        "blocked": blocked,
    }


def game(periods: int = 4) -> Events:
    """Team 10 attacks three times, team 20 twice."""
    return Events(
        possessions=[
            {"gameId": 1, "period": p, "offTeamId": t}
            for p, t in [(1, 10), (1, 20), (2, 10), (2, 20), (periods, 10)]
        ],
        shots=[
            shot(10, made=True, three=True, assisted=True),
            shot(10, made=True, fouled=True),  # and-one: an attempt
            shot(10, fouled=True),  # fouled miss: not one
            shot(10, blocked=True),
            shot(20, made=True),
        ],
        free_throws=[
            {"gameId": 1, "offTeamId": 10, "outcome": o} for o in (True, False)
        ],
        rebounds=[
            {"gameId": 1, "teamId": 10, "defensive": False},
            {"gameId": 1, "teamId": 20, "defensive": True},
            {"gameId": 1, "teamId": 20, "defensive": True},
        ],
        turnovers=[
            {"gameId": 1, "offTeamId": 20, "defTeamId": 10, "stealerId": s}
            for s in (7, None)
        ],
        fouls=[{"gameId": 1, "foulerTeamId": 20}],
    )


def row(box: pl.DataFrame, team: int) -> dict:
    return box.filter(pl.col("teamId") == team).row(0, named=True)


def test_counts_follow_the_box_score_conventions():
    a = row(box_score(game()), 10)
    assert (a["poss"], a["fgm"], a["fga"], a["fg3m"], a["fg3a"]) == (3, 2, 3, 1, 1)
    assert (a["ftm"], a["fta"], a["pts"]) == (1, 2, 6)
    assert (a["orb"], a["drb"], a["ast"], a["stl"], a["blk"], a["tov"], a["pf"]) == (
        1,
        0,
        1,
        1,
        0,
        0,
        0,
    )


def test_defence_is_the_opponents_offence():
    box = box_score(game())
    a, b = row(box, 10), row(box, 20)
    assert box.height == 2
    assert (a["oppTeamId"], a["oppPts"], a["oppTov"], a["oppBlk"]) == (20, 2, 2, 1)
    assert b["oppFga"] == a["fga"]


def test_a_team_missing_from_a_table_gets_zeros():
    b = row(box_score(game()), 20)
    assert (b["ftm"], b["fta"], b["orb"], b["pf"]) == (0, 0, 0, 1)


def test_overtime_adds_five_minutes():
    assert row(box_score(game()), 10)["minutes"] == 40
    assert row(box_score(game(periods=5)), 10)["minutes"] == 45


def test_rates():
    r = row(ratings(box_score(game(periods=5))), 10)
    assert r["efg"] == pytest.approx((2 + 0.5) / 3)
    assert r["ts"] == pytest.approx(6 / (2 * (3 + 0.44 * 2)))
    assert r["orbPct"] == pytest.approx(1 / (1 + 2))
    assert r["rating"] == pytest.approx(100 * 6 / 3)
    assert r["oppRating"] == pytest.approx(100 * 2 / 2)
    assert r["net"] == pytest.approx(200 - 100)
    assert r["pace"] == pytest.approx(40 * 3 / 45)
    assert r["oppTovPct"] == pytest.approx(2 / 2)


def test_rates_of_summed_games_come_from_summed_counts():
    box = pl.concat(
        [
            box_score(game()),
            box_score(game()).with_columns(gameId=pl.lit(2, dtype=pl.Int64)),
        ]
    )
    total = totals(box)
    assert total.height == 2
    t = row(ratings(total), 10)
    assert (t["games"], t["minutes"], t["pts"], t["oppPts"]) == (2, 80, 12, 4)
    assert t["rating"] == pytest.approx(200)

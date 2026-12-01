
"""Team box scores from the event tables.

`box_score` gives one row per team per game with each count for the team and,
prefixed ``opp``, for its opponent: defence is the opponent's offence.
`totals` sums those rows per team over every game in the table, and `ratings`
turns either into rates. Counts add up and rates do not, so rates over several
games come from summed counts, never averaged percentages:

>>> box = box_score(season.tracked)
>>> ratings(box)            # per team per game
>>> ratings(totals(box))    # per team, over every game in `box`
"""

from __future__ import annotations

import polars as pl

from kairoskit.load import Tracked

__all__ = ["COUNTS", "box_score", "ratings", "totals"]

#: Columns of `box_score`, each also given for the opponent as ``opp`` + name.
COUNTS = [
    "poss",
    "pts",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "orb",
    "drb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
]

PERIOD_MINUTES = 10
REGULATION_PERIODS = 4
OVERTIME_MINUTES = 5


def _count(table: pl.DataFrame, team: str, **counts: pl.Expr) -> pl.DataFrame:
    return table.group_by("gameId", teamId=team).agg(**counts)


def box_score(games: Tracked) -> pl.DataFrame:
    """Team counts per game, for and against: one row per team per game.

    Parameters
    ----------
    games
        A `Game`, or `season.tracked` for every tracked game.

    Returns
    -------
    DataFrame
        `gameId`, `teamId`, `minutes`, the `COUNTS` and the same for the opponent
        (``oppPts``, ``oppFga``, ...). Box-score conventions:

        - `fga` leaves out shots where the shooter was fouled and missed (and ones count as attempts).
        - `orb`/`drb` include team rebounds.
        - `tov` includes team turnovers.
        - `minutes` is 40 plus 5 per overtime period.
    """
    shots = games.field_goal_attempts
    possessions, turnovers = games.events("possessions"), games.events("turnovers")
    made = pl.col("outcome")
    three = pl.col("three")
    parts = [
        _count(possessions, "offTeamId", poss=pl.len()),
        _count(
            shots,
            "offTeamId",
            fgm=made.sum(),
            fga=pl.len(),
            fg3m=(made & three).sum(),
            fg3a=three.sum(),
            ast=(made & pl.col("assisted")).sum(),
        ),
        _count(games.events("free_throws"), "offTeamId", ftm=made.sum(), fta=pl.len()),
        _count(
            games.events("rebounds"),
            "teamId",
            orb=(~pl.col("defensive")).sum(),
            drb=pl.col("defensive").sum(),
        ),
        _count(turnovers, "offTeamId", tov=pl.len()),
        _count(turnovers, "defTeamId", stl=pl.col("stealerId").is_not_null().sum()),
        _count(games.shots, "defTeamId", blk=pl.col("blocked").sum()),
        _count(games.events("fouls"), "foulerTeamId", pf=pl.len()),
    ]
    # Every team appears in `possessions`; a team with no rows elsewhere has zeros.
    box = parts[0]
    for part in parts[1:]:
        box = box.join(part, on=["gameId", "teamId"], how="left")
    periods = possessions.group_by("gameId").agg(periods=pl.max("period"))
    box = (
        box.join(periods, on="gameId")
        .with_columns(
            pl.exclude("gameId", "teamId", "poss", "periods").fill_null(0),
            minutes=REGULATION_PERIODS * PERIOD_MINUTES
            + (pl.col("periods") - REGULATION_PERIODS) * OVERTIME_MINUTES,
        )
        .with_columns(pts=2 * pl.col("fgm") + pl.col("fg3m") + pl.col("ftm"))
        .select("gameId", "teamId", "minutes", *COUNTS)
    )
    opp = box.select("gameId", oppTeamId="teamId", **{_opp(c): c for c in COUNTS})
    return (
        box.join(opp, on="gameId")
        .filter(pl.col("teamId") != pl.col("oppTeamId"))
        .sort("gameId", "teamId")
    )


def totals(box: pl.DataFrame) -> pl.DataFrame:
    """`box_score` rows summed per team: one row per team, with `games` played.

    Opponent counts are summed too, so ``oppPts`` is points allowed over all games.
    """
    return (
        box.group_by("teamId")
        .agg(
            pl.len().alias("games"),
            pl.sum("minutes"),
            pl.sum(*COUNTS),
            pl.sum(*map(_opp, COUNTS)),
        )
        .sort("teamId")
    )


def _opp(name: str) -> str:
    return "opp" + name[0].upper() + name[1:]


def _rates(opp: bool) -> dict[str, pl.Expr]:
    """Shooting and four-factor rates for the team, or for its opponent."""

    def c(n: str) -> pl.Expr:
        return pl.col(_opp(n) if opp else n)

    def other(n: str) -> pl.Expr:
        return pl.col(n if opp else _opp(n))

    rates = {
        "fgPct": c("fgm") / c("fga"),
        "fg3Pct": c("fg3m") / c("fg3a"),
        "ftPct": c("ftm") / c("fta"),
        "efg": (c("fgm") + 0.5 * c("fg3m")) / c("fga"),
        "ts": c("pts") / (2 * (c("fga") + 0.44 * c("fta"))),
        "tovPct": c("tov") / c("poss"),
        "orbPct": c("orb") / (c("orb") + other("drb")),
        "ftRate": c("fta") / c("fga"),
        "rating": 100 * c("pts") / c("poss"),
    }
    return {_opp(k) if opp else k: v for k, v in rates.items()}


def ratings(box: pl.DataFrame) -> pl.DataFrame:
    """Rates from `box_score` (per game) or `totals` (per team) counts.

    Adds, for the team and with an ``opp`` prefix for its opponent: `fgPct`,
    `fg3Pct`, `ftPct`, `efg` (effective FG%), `ts` (true shooting), the four
    factors `efg`, `tovPct` (per possession), `orbPct`, `ftRate` (FTA/FGA), and
    `rating` (points per 100 possessions). `oppRating` is the defensive rating,
    `net` their difference, `pace` possessions per 40 minutes.
    """
    return box.with_columns(**_rates(False), **_rates(True)).with_columns(
        net=pl.col("rating") - pl.col("oppRating"),
        pace=40 * pl.col("poss") / pl.col("minutes"),
    )

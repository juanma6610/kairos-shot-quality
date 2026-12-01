"""Choose PRESSURE_HALF for `kairoskit.models.matchups.Matchups.pressure`.

    uv run python scripts/sweep_pressure.py

NBA's Defensive Pressure Score publishes its seven parts but not how each
becomes a score. The rule here: a part scores 1 at zero and 0.5 at its median
over real matchups — SkillCorner's `guardingId` pairs, in play — so a defender
guarding their man the typical way sits at 0.5 on each.

Then checks the result: how often the pairing that maximises pressure picks the
attacker `guardingId` names, and how pressure differs between the two.
"""

import polars as pl

from kairoskit.load import season
from kairoskit.models.matchups import Matchups
from kairoskit.window import orient

PARTS = ("distance", "relative", "lane", "basketLine", "speedDiff")


def matched_pairs(game) -> pl.DataFrame:
    """Every defender-attacker pair in play, raw, with `guardingId` alongside."""
    keys = ["gameId", "period", "frameIdx"]
    frames = game.tracking.filter("inPlay")
    guarding = frames.select(*keys, defenderId="playerId", guardingId="guardingId")
    oriented = orient(frames, game.signs)
    return (
        Matchups(oriented)
        ._pressure_pairs()
        .join(guarding, on=[*keys, "defenderId"])
        .filter(pl.col("guardingId").is_not_null())
        .collect()
    )


def main() -> None:
    s = season()
    pairs = pl.concat(
        [
            matched_pairs(s.game(g))
            .filter(pl.col("guardingId") == pl.col("attackerId"))
            .select(*PARTS)
            for g in s.game_ids
        ]
    )
    print(f"{pairs.height:,} matched defender-frames")
    print("PRESSURE_HALF = {")
    for c in PARTS:
        print(f'    "{c}": {pairs[c].drop_nulls().median():.3f},')
    print("}")

    agree, n = 0, 0
    for g in s.game_ids:
        frames = orient(s.game(g).tracking.filter("inPlay"), s.game(g).signs)
        p = (
            Matchups(frames)
            .pressure()
            .join(
                frames.select(
                    "gameId",
                    "period",
                    "frameIdx",
                    defenderId="playerId",
                    guardingId="guardingId",
                ),
                on=["gameId", "period", "frameIdx", "defenderId"],
            )
            .filter(pl.col("guardingId").is_not_null(), "matched")
            .collect()
        )
        agree += (p["attackerId"] == p["guardingId"]).sum()
        n += p.height
    print(f"matched attacker == guardingId: {agree / n:.1%} of {n:,} defender-frames")


if __name__ == "__main__":
    main()

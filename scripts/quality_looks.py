"""Quality looks: passes that create a good shot, whether or not it goes in.

An assist needs the shot to go in, so it counts the shooter's touch as much as the pass. Football's answer is
expected assists: credit the pass with the chance it created. SkillCorner's calibrated `shotQuality` already
values the shot at the release, so no possession-value model is needed:

    expected assists (xA)  = Σ shotQuality         over the shots a player's passes set up
    look points            = Σ shotQuality x points
    created                = Σ (shotQuality - location baseline) x points     (`shot_creation`)

A pass sets up a shot when SkillCorner flags it `assistOpp`: the receiver shoots on the touch after the pass,
within 3 s of the catch. A **quality look** is one whose shot is at least `QUALITY_LOOK` likely to go in.
**Hidden assists** are quality looks the shooter missed: good passes the box score never sees.

**Secondary looks** credit the pass before: the completed pass that gave the assister the ball, in the same
possession and at most `SECONDARY_WINDOW` seconds before the assisting pass, gets the same shot's quality
(secondary xA). It catches the swing pass that moved the defence before the pass that found the shooter.
Measured 2026-12-04: looks with a pass before have the same raw quality, but more of them are threes, and
beyond what their spot is worth they are better by about 4 points per 100 shots (90%: -0.1 to 7.7): an open
look for the spot rather than a closer one, suggestive at ten games.

Ten games: what happened in them, never a passer rating.

    uv run python -m scripts.quality_looks
"""

import numpy as np
import polars as pl

from kairoskit.load import season
from kairoskit.window import FPS
from scripts.shot_creation import created

#: A look is a quality look when its shot goes in at least this often (SkillCorner's `shotQuality`).
QUALITY_LOOK = 0.5
#: Longest gap, in seconds, between the pass before and the assisting pass (the assister's touch).
SECONDARY_WINDOW = 4.0


def secondary(t, looks: pl.DataFrame) -> pl.DataFrame:
    """Each look's assisting pass and the pass before it: `shotId`, `assisterId`, `assistFrom` / `assistTo`
    (where the assisting pass was thrown and caught, attack-normalised [x, y]), `assistStart` (its frame),
    `secondId` (the passer before, else null), `beforeFrom` / `beforeTo`, `beforeStart` and `gap` (seconds from the pass before to the assisting pass).
    Passes are joined by frame and possession."""
    passes = t.events("passes").filter(pl.col("complete").fill_null(False))
    assist = (
        looks.select("shotId", "possessionId", "shooterId", "shotFrame")
        .join(
            passes.filter(pl.col("assistOpp")).select(
                "possessionId",
                shooterId="receiverId",
                assistStart=pl.col("startFrame").cast(pl.Int64),
                assistEnd=pl.col("endFrame").cast(pl.Int64),
                assisterId="passerId",
                assistFrom="passerLoc",
                assistTo="receiverLoc",
            ),
            on=["possessionId", "shooterId"],
        )
        .filter(pl.col("assistEnd") <= pl.col("shotFrame"))
        .sort("assistEnd")
        .group_by("shotId")
        .last()
    )
    before = (
        assist.join(
            passes.filter(~pl.col("inbounds").fill_null(False)).select(
                "possessionId",
                assisterId="receiverId",
                secondId="passerId",
                beforeStart=pl.col("startFrame").cast(pl.Int64),
                beforeEnd=pl.col("endFrame").cast(pl.Int64),
                beforeFrom="passerLoc",
                beforeTo="receiverLoc",
            ),
            on=["possessionId", "assisterId"],
        )
        .filter(
            pl.col("beforeEnd") <= pl.col("assistStart"),
            pl.col("assistStart") - pl.col("beforeEnd") <= SECONDARY_WINDOW * FPS,
        )
        .sort("beforeEnd")
        .group_by("shotId")
        .last()
        .select(
            "shotId",
            "secondId",
            "beforeFrom",
            "beforeTo",
            "beforeStart",
            gap=(pl.col("assistStart") - pl.col("beforeEnd")) / FPS,
        )
    )
    return assist.select(
        "shotId", "assisterId", "assistFrom", "assistTo", "assistStart"
    ).join(before, on="shotId", how="left")


def print_secondary(s, looks: pl.DataFrame) -> None:
    """Secondary looks: the pass before the assisting pass, credited with the same shot."""
    chain = secondary(s.tracked, looks)
    names = s.players.select(secondId="playerId", second="name")
    both = looks.join(chain, on="shotId", how="left").join(
        names, on="secondId", how="left"
    )
    matched = both["assisterId"].is_not_null().sum()
    agree = both.filter(pl.col("assisterId").is_not_null())
    agree = (agree["assisterId"] == agree["passerId"]).mean()
    has = both.filter(pl.col("secondId").is_not_null())
    q = both.filter("quality")
    print(
        f"\nSecondary looks: assisting pass found for {matched} of {both.height} looks (passer agrees with the "
        f"shot's `passerId` on {agree:.0%}); a pass before it within {SECONDARY_WINDOW:.0f} s on {has.height} "
        f"({has.height / both.height:.0%}), median gap {has['gap'].median():.1f} s"
    )
    print(
        f"quality looks with a pass before: {q['secondId'].is_not_null().mean():.0%}, against "
        f"{both.filter(~pl.col('quality'))['secondId'].is_not_null().mean():.0%} for the other looks; "
        f"mean quality {has['q'].mean():.1%} with a pass before, "
        f"{both.filter(pl.col('secondId').is_null())['q'].mean():.1%} without"
    )
    # the same look's quality beyond its spot, with and without a pass before (90%: resampling possessions)
    v = both["createdPts"].to_numpy()
    b = both["secondId"].is_not_null().to_numpy()
    possessions, index = np.unique(both["possessionId"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(1000):
        w = np.bincount(
            rng.integers(0, len(possessions), len(possessions)),
            minlength=len(possessions),
        )[index]
        draws.append(
            ((w * v)[b].sum() / w[b].sum() - (w * v)[~b].sum() / w[~b].sum()) * 100
        )
    lo, hi = np.quantile(draws, [0.05, 0.95])
    print(
        f"quality beyond the spot, with a pass before minus without: {(v[b].mean() - v[~b].mean()) * 100:+.1f} "
        f"points per 100 shots (90%: {lo:+.1f} to {hi:+.1f}); threes {both.filter(pl.col('secondId').is_not_null())['three'].mean():.0%} "
        f"against {both.filter(pl.col('secondId').is_null())['three'].mean():.0%}"
    )
    with pl.Config(tbl_rows=10, float_precision=2):
        print("\nBy the passer before, ten games (what happened, not a rating):")
        print(
            has.group_by("second")
            .agg(
                secondaryLooks=pl.len(),
                secondaryXA=pl.col("q").sum(),
                qualityLooks=pl.col("quality").sum(),
            )
            .sort("secondaryXA", descending=True)
            .head(10)
        )


# ------------------------------------------------------------------ report


def main() -> None:
    s = season()
    t = s.tracked
    quality = created(s).select("shotId", "created", "pts")
    names = s.players.select(passerId="playerId", passer="name")
    looks = (
        t.field_goal_attempts.filter(
            pl.col("assistOpp"), pl.col("shotQuality").is_not_null()
        )
        .select(
            shotId="id",
            possessionId="possessionId",
            shooterId="shooterId",
            shotFrame=pl.col("startFrame").cast(pl.Int64),
            passerId="passerId",
            q=pl.col("shotQuality") / 100,
            made="outcome",
            assisted="assisted",
            three="three",
        )
        .join(quality, on="shotId", how="left")
        .join(names, on="passerId", how="left")
        .with_columns(
            quality=pl.col("q") >= QUALITY_LOOK,
            lookPts=pl.col("q") * pl.col("pts"),
            createdPts=pl.col("created") * pl.col("pts"),
        )
    )
    n = looks.height
    ql = looks.filter("quality")
    print(
        f"{n} box-score attempts set up by a pass (assistOpp) with a quality; {looks['assisted'].sum()} were assists"
    )
    print(
        f"expected assists {looks['q'].sum():.0f} vs {looks['made'].sum()} made; "
        f"quality looks (P(make) >= {QUALITY_LOOK:.0%}): {ql.height} ({ql.height / n:.0%}), "
        f"of which missed, hidden assists: {ql.filter(~pl.col('made')).height}"
    )
    poor = looks.filter("made", pl.col("q") < 0.35)
    print(
        f"made shots off a pass worth under 35%, assists the shooter earned: {poor.height}"
    )

    print("\nBy passer, ten games (what happened, not a rating):")
    with pl.Config(tbl_rows=12, float_precision=2):
        print(
            looks.group_by("passer")
            .agg(
                looks=pl.len(),
                qualityLooks=pl.col("quality").sum(),
                xA=pl.col("q").sum(),
                assists=pl.col("assisted").sum(),
                hidden=(pl.col("quality") & ~pl.col("made")).sum(),
                created=pl.col("createdPts").sum(),
            )
            .with_columns(assistsMinusXA=pl.col("assists") - pl.col("xA"))
            .sort("xA", descending=True)
            .head(12)
        )
    print_secondary(s, looks)


if __name__ == "__main__":
    main()

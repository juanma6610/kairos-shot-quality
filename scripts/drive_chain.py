"""Drives, followed to what they produced: is a drive's value in its finish or in its pass?

`shot_creation` credits each shot to one play, so a drive that ends in a kick-out three is counted as a
kick-out, and "own drive" holds only the drives the driver finished himself. Here every drive is followed
to the first thing that ended its possession after it started:

- a shot: valued at its quality (`shotQuality` x points); a fouled shot at the points it actually produced
  (the make and the free throws), since quality is the chance of a make without a foul;
- free throws from a non-shooting foul in the bonus: the points scored;
- a turnover: 0.

The ending is labelled by who produced it: the driver (`finish`), a teammate (`after a pass`), or neither
(`turnover`, `free throws`). A drive's value is the mean over all its endings, so the kick-outs it set up
count for it. Only drives in half-court chances (no transition, no putback); the yardstick is the same value
from the start of every half-court chance.

Intervals resample whole possessions.

    uv run python -m scripts.drive_chain
"""

import numpy as np
import polars as pl

from kairoskit.load import Season, season

DRAWS = 1000


def endings(s: Season) -> pl.DataFrame:
    """Every possession-ending event: `possessionId`, `frame`, `kind` (shot, free throws, turnover),
    `playerId` (the shooter, else null), `value` (points, expected for a clean shot)."""
    t = s.tracked
    ft_points = (
        t.events("free_throws")
        .group_by("foulId")
        .agg(ftPts=pl.col("outcome").cast(pl.Int64).sum())
    )
    shots = (
        t.shots.join(ft_points, on="foulId", how="left")
        .with_columns(pts=pl.when("three").then(3).otherwise(2))
        .select(
            "possessionId",
            frame="startFrame",
            kind=pl.lit("shot"),
            playerId="shooterId",
            value=pl.when("fouled")
            .then(
                pl.col("outcome").cast(pl.Int64) * pl.col("pts")
                + pl.col("ftPts").fill_null(0)
            )
            .when(pl.col("shotQuality").is_not_null())
            .then(pl.col("shotQuality") / 100 * pl.col("pts"))
            .otherwise(pl.col("outcome").cast(pl.Int64) * pl.col("pts"))
            .cast(pl.Float64),
        )
    )
    bonus = (
        t.events("fouls")
        .filter(~pl.col("shooting"))
        .join(ft_points, left_on="id", right_on="foulId", how="inner")
        .select(
            "possessionId",
            frame="startFrame",
            kind=pl.lit("free throws"),
            playerId=pl.lit(None, pl.Int32),
            value=pl.col("ftPts").cast(pl.Float64),
        )
    )
    turnovers = t.events("turnovers").select(
        "possessionId",
        frame="startFrame",
        kind=pl.lit("turnover"),
        playerId=pl.lit(None, pl.Int32),
        value=pl.lit(0.0),
    )
    return pl.concat(
        [
            e.with_columns(
                pl.col("frame").cast(pl.Int64), pl.col("playerId").cast(pl.Int32)
            )
            for e in (shots, bonus, turnovers)
        ]
    )


def drive_outcomes(s: Season, ends: pl.DataFrame) -> pl.DataFrame:
    """Each drive with the first ending of its possession at or after its start: `driveId`,
    `possessionId`, `endType` (SkillCorner's), `category`, `branch`, `value`."""
    drives = s.tracked.events("drives").select(
        driveId="id",
        possessionId="possessionId",
        start=pl.col("startFrame").cast(pl.Int64),
        driverId="ballhandlerId",
        endType="endType",
        category="category",
    )
    first = (
        drives.join(ends, on="possessionId")
        .filter(pl.col("frame") >= pl.col("start"))
        .sort("frame")
        .group_by("driveId")
        .first()
    )
    return (
        drives.join(
            first.select("driveId", "kind", "playerId", "value"),
            on="driveId",
            how="left",
        )
        .with_columns(
            branch=pl.when(pl.col("kind").is_null())
            .then(pl.lit("no ending"))
            .when(pl.col("kind") != "shot")
            .then(pl.col("kind"))
            .when(pl.col("playerId") == pl.col("driverId"))
            .then(pl.lit("finish"))
            .otherwise(pl.lit("after a pass"))
        )
        .drop("kind", "playerId")
    )


def half_court_chances(s: Season) -> pl.DataFrame:
    """Chances started in the half court (no transition, no putback): `chanceId`, `possessionId`, `start`."""
    return (
        s.tracked.events("chances")
        .filter(
            ~pl.col("transition").fill_null(False),
            ~pl.col("startType").is_in(["FGORB", "FTORB"]),
        )
        .select(
            chanceId="id",
            possessionId="possessionId",
            start=pl.col("startFrame").cast(pl.Int64),
        )
    )


def half_court_reference(chances: pl.DataFrame, ends: pl.DataFrame) -> pl.DataFrame:
    """The yardstick: for every half-court chance, the first ending of its possession at or after its start:
    `possessionId`, `value`. Chances with no ending are left out, as drives with none are."""
    return (
        chances.join(ends, on="possessionId")
        .filter(pl.col("frame") >= pl.col("start"))
        .sort("frame")
        .group_by("chanceId")
        .first()
        .select("possessionId", "value")
    )


def _interval(
    df: pl.DataFrame, value: pl.Expr, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Mean of `value` over df and its 90% interval, resampling possessions."""
    v = df.select(value.alias("v"))["v"].cast(pl.Float64).to_numpy()
    possessions, index = np.unique(df["possessionId"].to_numpy(), return_inverse=True)
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        w = np.bincount(
            rng.integers(0, len(possessions), len(possessions)),
            minlength=len(possessions),
        )[index]
        draws[i] = (w * v).sum() / max(w.sum(), 1)
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return float(v.mean()), float(lo), float(hi)


def _gap(df: pl.DataFrame, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean value of endings after a pass minus the driver's own finishes, with its 90% interval: both means
    from the same resampled possessions."""
    v = df["value"].to_numpy()
    passed = (df["branch"] == "after a pass").to_numpy()
    finish = (df["branch"] == "finish").to_numpy()
    possessions, index = np.unique(df["possessionId"].to_numpy(), return_inverse=True)
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        w = np.bincount(
            rng.integers(0, len(possessions), len(possessions)),
            minlength=len(possessions),
        )[index]
        draws[i] = (w * v)[passed].sum() / w[passed].sum() - (w * v)[finish].sum() / w[
            finish
        ].sum()
    lo, hi = np.quantile(draws, [0.05, 0.95])
    return float(v[passed].mean() - v[finish].mean()), float(lo), float(hi)


def main() -> None:
    s = season()
    rng = np.random.default_rng(0)
    ends = endings(s)
    chances = half_court_chances(s)
    drives = (
        drive_outcomes(s, ends)
        .join(
            s.tracked.events("drives").select(driveId="id", chanceId="chanceId"),
            on="driveId",
        )
        .filter(pl.col("chanceId").is_in(chances["chanceId"].implode()))
    )
    ended = drives.filter(pl.col("branch") != "no ending")
    print(
        f"{drives.height} half-court drives; {ended.height} followed to a possession ending "
        f"({drives.height - ended.height} with none: end of period)"
    )

    pl.Config.set_tbl_rows(20)
    pl.Config.set_float_precision(3)
    print(
        "\nWhere drives end, by SkillCorner's end type, and what the possession got from there:"
    )
    print(
        ended.group_by("endType")
        .agg(
            drives=pl.len(),
            share=pl.len() / ended.height,
            value=pl.col("value").mean(),
            finish=(pl.col("branch") == "finish").mean(),
            afterPass=(pl.col("branch") == "after a pass").mean(),
        )
        .sort("drives", descending=True)
    )

    print("\nBy who produced the ending (points per drive, 90% interval):")
    rows = []
    for branch in ("finish", "after a pass", "free throws", "turnover"):
        sub = ended.filter(pl.col("branch") == branch)
        m, lo, hi = _interval(sub, pl.col("value"), rng)
        rows.append(
            {
                "branch": branch,
                "drives": sub.height,
                "share": sub.height / ended.height,
                "value": m,
                "lo": lo,
                "hi": hi,
                "partOfDriveValue": sub["value"].sum() / ended["value"].sum(),
            }
        )
    print(pl.DataFrame(rows))

    total = _interval(ended, pl.col("value"), rng)
    ref = _interval(half_court_reference(chances, ends), pl.col("value"), rng)
    gap = _gap(ended, rng)
    print(
        f"\nA drive, all endings counted: {total[0]:.3f} points (90%: {total[1]:.3f} to {total[2]:.3f}); "
        f"a half-court possession's ending: {ref[0]:.3f} ({ref[1]:.3f} to {ref[2]:.3f})"
    )
    print(
        f"ending after a pass minus the driver's own finish: {gap[0]:+.3f} points (90%: {gap[1]:+.3f} to "
        f"{gap[2]:+.3f})"
    )

    print("\nBy the action the drive came from:")
    print(
        ended.group_by("category")
        .agg(
            drives=pl.len(),
            value=pl.col("value").mean(),
            afterPass=(pl.col("branch") == "after a pass").mean(),
            finishValue=pl.col("value").filter(pl.col("branch") == "finish").mean(),
            passValue=pl.col("value").filter(pl.col("branch") == "after a pass").mean(),
        )
        .sort("drives", descending=True)
    )


if __name__ == "__main__":
    main()

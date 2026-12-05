"""How much of SkillCorner's `shotQuality` can be rebuilt from tracking and events?

Target: logit(`shotQuality`), on every box-score attempt with a location and a quality. R² is out of fold,
leave-one-game-out, on the logit scale. The ladder adds one thing at a time:

1. where the shot was taken (`ShotFeatures.geometry`);
2. SkillCorner's own closest-defender distance;
3. the shipped shot type;
4. every `ShotFeatures` block (geometry, shot type, contest, tempo, pressure, rim, kinematics, space, gravity,
   context, structure), default boosting, then shallower boosting;
5. the ball at the release, from SkillCorner's ball estimate (`ballZ` now, its range and value 5 and 10
   frames earlier over the last second, `ballSpeed`, the ball's distance to the hoop), the shooter's speed
   and `predError`;
6. a blend: shallow boosting and extra-trees averaged.

Rim finishes hold about 80% of the error left, on the logit and the probability scale alike, spread over the
whole quality range; no feature correlates with it (Spearman 0.11 at most). Tested 2026-12-04 and not kept:
bodies around the rim (defenders near the hoop, in the shooter's path, within 3 and 6 ft, at the release and
0.2 s before) lower rim R² 0.714 -> 0.704, and a model for rim shots only to 0.682. Player size, which the
rim most likely needs, is not in the data.

    uv run python -m scripts.shot_quality_model
"""

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline

from kairoskit.court import FIBA, distance
from kairoskit.features import BLOCKS, ShotFeatures, xy
from kairoskit.load import Season, season

SHIPPED_TYPE = ["shotType", "complexShotType", "catchAndShoot", "createdFromPaint"]


def ball_at_release(s: Season, f: ShotFeatures) -> pl.DataFrame:
    """The ball and the shooter over the last second before the release, one row per shot."""
    w = (
        s.tracked.event_windows(f.shots, before=1.0)
        .select(
            "eventId",
            "frameOffset",
            "playerId",
            "speed",
            "ballX",
            "ballY",
            "ballZ",
            "ballSpeed",
            "predError",
        )
        .collect()
        .rename({"eventId": "shotId"})
    )
    at = pl.col("frameOffset")
    return (
        w.join(f.shots.select(shotId="id", shooterId="shooterId"), on="shotId")
        .filter(pl.col("playerId") == pl.col("shooterId"))
        .group_by("shotId")
        .agg(
            ballZ=pl.col("ballZ").filter(at == 0).first(),
            ballZmax=pl.col("ballZ").max(),
            ballZmin=pl.col("ballZ").min(),
            ballZ5=pl.col("ballZ").filter(at == -5).first(),
            ballZ10=pl.col("ballZ").filter(at == -10).first(),
            ballSpeed=pl.col("ballSpeed").filter(at == 0).first(),
            shooterSpeed=pl.col("speed").filter(at == 0).first(),
            shooterSpeedMax=pl.col("speed").max(),
            ballHoop=distance(
                pl.col("ballX"), pl.col("ballY"), FIBA.hoop_x, FIBA.hoop_y
            )
            .filter(at == 0)
            .first(),
            predErr=pl.col("predError").filter(at == 0).first(),
        )
    )


def boosting(depth: int | None = None) -> HistGradientBoostingRegressor:
    if depth is None:
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=0
        )
    return HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.03, max_depth=depth, random_state=0
    )


def extra_trees():
    return make_pipeline(
        SimpleImputer(),
        ExtraTreesRegressor(
            800, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0
        ),
    )


def main() -> None:
    s = season()
    f = ShotFeatures(s.tracked)
    quality = f.shots.select(shotId="id", q=pl.col("shotQuality") / 100)
    table = (
        f.table(*BLOCKS)
        .join(quality, on="shotId")
        .join(ball_at_release(s, f), on="shotId", how="left")
        .filter(pl.col("q").is_not_null())
    )
    target = np.log(table["q"] / (1 - table["q"])).to_numpy()
    print(
        f"{table.height:,} box-score attempts with a location and a quality, {len(BLOCKS)} blocks"
    )

    def cols(*blocks: str) -> list[str]:
        return [c for b in blocks for c in getattr(f, b).columns if c != "shotId"]

    ball = [
        "ballZ",
        "ballZmax",
        "ballZmin",
        "ballZ5",
        "ballZ10",
        "ballSpeed",
        "shooterSpeed",
        "shooterSpeedMax",
        "ballHoop",
        "predErr",
    ]
    every = cols(*BLOCKS)

    def oof(columns: list[str], model) -> np.ndarray:
        X, _, groups, _ = xy(table.select("shotId", "gameId", "outcome", *columns))
        return cross_val_predict(model, X, target, groups=groups, cv=LeaveOneGroupOut())

    steps = [
        ("where the shot was taken", cols("geometry"), boosting()),
        (
            "+ SkillCorner's closest-defender distance",
            cols("geometry") + ["closestDefDist"],
            boosting(),
        ),
        (
            "+ the shipped shot type",
            cols("geometry") + ["closestDefDist"] + SHIPPED_TYPE,
            boosting(),
        ),
        ("every ShotFeatures block, default boosting", every, boosting()),
        ("  shallower boosting (depth 3)", every, boosting(3)),
        ("+ the ball at the release", every + ball, boosting(3)),
    ]
    rows = []
    for name, columns, model in steps:
        rows.append((name, len(columns), r2_score(target, oof(columns, model))))
        print(
            f"  {rows[-1][0]:46s} {rows[-1][1]:3d} columns   R² {rows[-1][2]:.3f}",
            flush=True,
        )
    boosted = oof(every + ball, boosting(3))
    trees = oof(every + ball, extra_trees())
    blend = (boosted + trees) / 2
    print(
        f"  {'extra-trees alone':46s} {len(every + ball):3d} columns   R² {r2_score(target, trees):.3f}"
    )
    print(
        f"  {'blend: boosting + extra-trees':46s} {len(every + ball):3d} columns   R² {r2_score(target, blend):.3f}"
    )

    q = table["q"].to_numpy()
    rim = (
        table["shotType"].is_in(["layup", "dunk", "tip", "lob"]).to_numpy()
        if "shotType" in table.columns
        else None
    )
    print(
        f"\nblend on the probability scale: R² {r2_score(q, 1 / (1 + np.exp(-blend))):.3f}; "
        f"correlation {np.corrcoef(q, 1 / (1 + np.exp(-blend)))[0, 1]:.2f}"
    )
    if rim is not None:
        err = (target - blend) ** 2
        print(
            f"rim finishes hold {err[rim].sum() / err.sum():.0%} of the remaining squared error "
            f"({rim.sum()} of {len(rim)} shots); R² on them {r2_score(target[rim], blend[rim]):.2f}, "
            f"on the rest {r2_score(target[~rim], blend[~rim]):.2f}"
        )


if __name__ == "__main__":
    main()

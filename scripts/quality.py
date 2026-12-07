"""§1 What makes a shot good? How much of SkillCorner's `shotQuality` tracking can rebuild, and the same
quality carried to every attempt of the season.

**Rebuilt from tracking** (`ladder`). Target: logit(`shotQuality`) on every box-score attempt with a location
and a quality, R² out of fold, leave-one-game-out. One thing added at a time: where the shot was taken, the
closest defender, the shot type, every `ShotFeatures` block, the ball at the release, then a blend of shallow
boosting and extra-trees. Rim finishes hold about 80% of the error left; player size, which the rim most likely
needs, is not in the data.

**Carried to the season** (`season_model`). The 293-game aggregates carry each player's attempts by zone,
contest, shot type and a few joint counts, and their mean distance. A model that is a *sum* of those effects
needs nothing more:

    expected makes = Σ zone attempts · α_zone + Σ contest attempts · γ + Σ type attempts · δ
                     + Σ joint attempts · ε + total feet · β

γ, δ, ε, β are fitted to `shotQuality` on the tracked box-score attempts (held-out R² reported); α is each
zone's level, set so the league's expected FG% in a zone is its actual season FG% (`making.score`). With
SkillCorner's own levels, shot-making tracked where players shoot, not how well.
"""

from typing import NamedTuple

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline

from kairoskit.court import FIBA, distance
from kairoskit.features import BLOCKS, ShotFeatures, xy
from kairoskit.load import Season
from scripts.common import HAS_QUALITY, per_player, zone

SHIPPED_TYPE = ["shotType", "complexShotType", "catchAndShoot", "createdFromPaint"]
BALL = [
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
ZONES = [
    "restricted_area",
    "paint_non_ra",
    "mid_range",
    "corner_3",
    "above_break_3",
    "far",
    "backcourt",
    "other",
]
CONTESTS = ["open", "light", "average", "plus", "blocked"]
TYPES = [
    "catch_and_shoot",
    "dribble_pull_up",
    "dunk",
    "floater",
    "heave",
    "hook",
    "layup",
    "leaner",
    "lob",
    "off_move",
    "post_fadeaway",
    "shake_and_raise",
    "stepback",
    "tip",
]
#: Joint counts the aggregates carry, as model terms: catch-and-shoot and contested, by two or three.
JOINT = ["cns_three", "cns_two", "contested_three", "contested_two"]
TYPE_NAMES = {
    "catchAndShoot": "catch_and_shoot",
    "dribblePullUp": "dribble_pull_up",
    "postFadeaway": "post_fadeaway",
    "offMove": "off_move",
    "shakeAndRaise": "shake_and_raise",
}


# ------------------------------------------------------------------ rebuilt from tracking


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


def _boosting(depth: int | None = None) -> HistGradientBoostingRegressor:
    if depth is None:
        return HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=0
        )
    return HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.03, max_depth=depth, random_state=0
    )


def _extra_trees():
    return make_pipeline(
        SimpleImputer(),
        ExtraTreesRegressor(
            800, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=0
        ),
    )


def ladder(s: Season) -> pl.DataFrame:
    """How much of logit(`shotQuality`) each step rebuilds: `step`, `columns`, `r2` (held out by game)."""
    f = ShotFeatures(s.tracked)
    quality = f.shots.select(shotId="id", q=pl.col("shotQuality") / 100)
    table = (
        f.table(*BLOCKS)
        .join(quality, on="shotId")
        .join(ball_at_release(s, f), on="shotId", how="left")
        .filter(pl.col("q").is_not_null())
    )
    target = np.log(table["q"] / (1 - table["q"])).to_numpy()

    def cols(*blocks: str) -> list[str]:
        return [c for b in blocks for c in getattr(f, b).columns if c != "shotId"]

    def oof(columns: list[str], model) -> np.ndarray:
        X, _, groups, _ = xy(table.select("shotId", "gameId", "outcome", *columns))
        return cross_val_predict(model, X, target, groups=groups, cv=LeaveOneGroupOut())

    where, every = cols("geometry"), cols(*BLOCKS)
    steps = [
        ("where the shot was taken", where, _boosting()),
        ("+ closest-defender distance", where + ["closestDefDist"], _boosting()),
        ("+ shot type", where + ["closestDefDist"] + SHIPPED_TYPE, _boosting()),
        ("+ every tracking feature", every, _boosting(3)),
        ("+ the ball at the release", every + BALL, _boosting(3)),
    ]
    rows, last = [], None
    for name, columns, model in steps:
        last = oof(columns, model)
        rows.append(
            {"step": name, "columns": len(columns), "r2": r2_score(target, last)}
        )
    blend = (last + oof(every + BALL, _extra_trees())) / 2
    rows.append(
        {
            "step": "blend with extra-trees",
            "columns": len(every + BALL),
            "r2": r2_score(target, blend),
        }
    )
    return pl.DataFrame(rows)


# ------------------------------------------------------------------ carried to the season


class SeasonModel(NamedTuple):
    #: γ, δ, ε and the slope per foot (keyed ``("distance", "ft")``), by (block, level).
    effects: dict[tuple[str, str], float]
    #: Each zone's mean effect over the tracked shots, to set its level α.
    zone_mean: dict[str, float]
    #: Held-out R² against `shotQuality`, leave-one-game-out.
    r2: float


def _levels() -> list[tuple[str, str]]:
    """The model's contest and type columns, each without its reference level (open, layup), `unknown` for
    attempts SkillCorner left unlabelled; then the joint counts."""
    return (
        [("contest", c) for c in [*CONTESTS[1:], "unknown"]]
        + [("type", t) for t in TYPES if t != "layup"]
        + [("type", "unknown")]
        + [("joint", j) for j in JOINT]
    )


def season_model(s: Season) -> SeasonModel:
    """Fit the effects on the tracked box-score attempts, the season's own definition of an attempt.

    Distance enters as one straight line because the aggregates carry each player's mean distance, and mean
    times attempts is the sum a linear term needs; a slope per zone would need the mean per zone."""
    shots = s.tracked.field_goal_attempts.filter(HAS_QUALITY).with_columns(
        zone=zone(),
        contest=pl.col("contestLevel").fill_null("unknown"),
        type=pl.col("complexShotType").replace(TYPE_NAMES).fill_null("unknown"),
        q=pl.col("shotQuality") / 100,
        joint_cns_three=pl.col("catchAndShoot").fill_null(False) & pl.col("three"),
        joint_cns_two=pl.col("catchAndShoot").fill_null(False) & ~pl.col("three"),
        joint_contested_three=pl.col("contested").fill_null(False) & pl.col("three"),
        joint_contested_two=pl.col("contested").fill_null(False) & ~pl.col("three"),
    )
    levels = [*_levels(), ("distance", "ft")]
    X = np.column_stack(
        [
            np.ones(shots.height),
            *[(shots["zone"] == z).to_numpy() for z in ZONES[1:]],
            *[
                (shots[f"joint_{v}"] if c == "joint" else shots[c] == v).to_numpy()
                for c, v in levels[:-1]
            ],
            shots["distance"].to_numpy(),
        ]
    ).astype(float)
    y, games = shots["q"].to_numpy(), shots["gameId"].to_numpy()
    held = np.empty(len(y))
    for k in np.unique(games):
        held[games == k] = (
            X[games == k] @ np.linalg.lstsq(X[games != k], y[games != k], rcond=None)[0]
        )
    b = np.linalg.lstsq(X, y, rcond=None)[0][
        len(ZONES) :
    ]  # every effect but the zone levels
    within = X[:, len(ZONES) :] @ b
    zone_mean = {
        z: float(within[(shots["zone"] == z).to_numpy()].mean())
        if (shots["zone"] == z).any()
        else 0.0
        for z in ZONES
    }
    return SeasonModel(dict(zip(levels, b)), zone_mean, float(r2_score(y, held)))


def count_column(block: str, level: str) -> str:
    """The aggregates column that counts a model term per player: attempts at a level, or total feet."""
    if block == "distance":
        return "total_distance"
    prefix = {"contest": "cl_", "type": "cst_", "joint": ""}[block]
    return f"{prefix}{level}_attempts"


def with_unknown(p: pl.DataFrame) -> pl.DataFrame:
    """Attempts with no contest or no type label, as the remainder."""
    return p.with_columns(
        cl_unknown_attempts=pl.col("attempts")
        - pl.sum_horizontal(f"cl_{c}_attempts" for c in CONTESTS),
        cst_unknown_attempts=pl.col("attempts")
        - pl.sum_horizontal(f"cst_{t}_attempts" for t in TYPES),
    )


def season_counts(s: Season) -> pl.DataFrame:
    """Every model count per player, summed over teams: attempts and makes by zone, attempts by contest, type
    and joint category (`unknown` as the remainder), and `total_distance` (mean distance x attempts)."""
    counts = (
        ["attempts", "mades"]
        + [f"zone_{z}_{m}" for z in ZONES for m in ("attempts", "mades")]
        + [f"cl_{c}_attempts" for c in CONTESTS]
        + [f"cst_{t}_attempts" for t in TYPES]
        + [f"{j}_attempts" for j in JOINT]
        + ["total_distance"]
    )
    table = s.aggregates.shots.with_columns(
        total_distance=(pl.col("avg_attempts_distance") * pl.col("attempts")).fill_null(
            0.0
        )
    )
    return with_unknown(per_player(s, table, counts).filter(pl.col("attempts") > 0))

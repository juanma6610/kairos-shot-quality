"""Shot creation: how much of a shot's quality did the play create, beyond where it was taken?

    created = shotQuality - location baseline

The baseline is what a shot from that spot is worth on average: `shotQuality` predicted from where it was
taken only (distance, sideline offset, depth, two or three), held out by game. What is left, positive or
negative, is what the play bought there: an open look, a dunk instead of a contested layup, a catch-and-shoot
instead of a pull-up. Each shot is credited to the play it came from (`shot_selection.plays`), and to its
team in attack and in defence.

Then the second half of the chain, from `points_lost`: did the right player take the look the play
created? Per play, points created per shot next to points lost to allocation (best teammate in the same zone
family, same look).

Ten games: by play and by team, never by player. Intervals resample whole possessions.

    uv run python -m scripts.shot_creation
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from kairoskit.features import ShotFeatures
from kairoskit.load import Season, season
from scripts.panels import bar_panel, join
from scripts.points_lost import _draw, family_making, per_shot, shots_with_floor

DRAWS = 1000
FIGURE = Path(__file__).resolve().parents[1] / "figures" / "creation.png"
#: Fewest shots a play needs to be read.
MIN_PLAY_SHOTS = 40


#: How the shooter got the shot, as in `shot_selection.plays`; a shot takes the first that applies in an order.
PLAY_RULES = {
    "putback": pl.col("chanceStart").is_in(["FGORB", "FTORB"]),
    "transition": pl.col("transition").fill_null(False),
    "post-up": pl.col("postUp").fill_null(False),
    "isolation": pl.col("isolation").fill_null(False),
    "own drive": pl.col("shooterDrove").fill_null(False),
    "pick, handler": pl.col("shooterInPick") == "handler",
    "pick, roll or pop": pl.col("shooterInPick") == "screener",
    "off-ball screen": pl.col("offScreen").fill_null(False),
    "kick-out from the paint": pl.col("kickOut").fill_null(False),
    "other catch": pl.col("passDistance").is_not_null(),
}
#: The order `shot_selection.plays` uses, and two others to check the ranking does not hinge on it.
ORDERS = {
    "main": list(PLAY_RULES),
    "passes first": [
        "putback",
        "transition",
        "kick-out from the paint",
        "off-ball screen",
        "pick, roll or pop",
        "pick, handler",
        "own drive",
        "isolation",
        "post-up",
        "other catch",
    ],
    "picks first": [
        "putback",
        "transition",
        "pick, handler",
        "pick, roll or pop",
        "off-ball screen",
        "kick-out from the paint",
        "own drive",
        "isolation",
        "post-up",
        "other catch",
    ],
}


def label(order: list[str]) -> pl.Expr:
    """The play of each shot under `order`; `other` when none applies."""
    expr = pl.lit("other")
    for name in reversed(order):
        expr = pl.when(PLAY_RULES[name]).then(pl.lit(name)).otherwise(expr)
    return expr


def attempts(s: Season) -> pl.DataFrame:
    """Every shot with a `shotQuality`, fouled misses included (`boxScore` marks the box-score attempts), with
    its location, its play flags and two values: `q` x points, and `value`, which counts fouls (a fouled shot
    at the points it produced, the make and the free throws; a clean one at its quality)."""
    t = s.tracked
    shots = t.shots.filter(pl.col("shotQuality").is_not_null())
    flags = (
        ShotFeatures(t, shots)
        .table("context", "tempo")
        .select(
            "shotId",
            "chanceStart",
            "transition",
            "postUp",
            "isolation",
            "shooterDrove",
            "shooterInPick",
            "offScreen",
            "kickOut",
            "passDistance",
        )
    )
    ft = (
        t.events("free_throws")
        .group_by("foulId")
        .agg(ftPts=pl.col("outcome").cast(pl.Int64).sum())
    )
    return (
        shots.join(ft, on="foulId", how="left")
        .join(flags, left_on="id", right_on="shotId", how="left")
        .with_columns(
            x=pl.col("location").list.get(0),
            absY=pl.col("location").list.get(1).abs(),
            pts=pl.when("three").then(3).otherwise(2),
            q=pl.col("shotQuality") / 100,
            boxScore=~pl.col("fouled") | pl.col("outcome"),
        )
        .with_columns(
            value=pl.when("fouled")
            .then(
                pl.col("outcome").cast(pl.Int64) * pl.col("pts")
                + pl.col("ftPts").fill_null(0)
            )
            .otherwise(pl.col("q") * pl.col("pts"))
            .cast(pl.Float64),
            play=label(ORDERS["main"]),
        )
    )


def location_baseline(
    df: pl.DataFrame, target: np.ndarray, kind: str = "boosting"
) -> np.ndarray:
    """`target` predicted from where the shot was taken only, held out by game. `kind`: `boosting` (distance,
    depth, sideline offset, two or three) or `spline` (a distance spline, sideline offset, two or three).

    Fit on the scale the result is used on (probability or points), never on the logit: averaging logits and
    converting back overshoots where quality is spread, and put rim shots 8 points per 100 below their own
    spot on average (fixed 2026-12-04)"""
    if kind == "boosting":
        X = df.select(
            "distance", "x", "absY", pl.col("three").cast(pl.Float64)
        ).to_numpy()
    else:
        X = df.select("distance", "absY", pl.col("three").cast(pl.Float64)).to_numpy()
    games = df["gameId"].to_numpy()
    held = np.empty(len(target))
    for g in np.unique(games):
        if kind == "boosting":
            model = HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=30,
                random_state=0,
            )
        else:
            spline = ColumnTransformer(
                [("d", SplineTransformer(n_knots=6), [0])], remainder="passthrough"
            )
            model = make_pipeline(spline, LinearRegression())
        model.fit(X[games != g], target[games != g])
        held[games == g] = model.predict(X[games == g])
    return held


def created(s: Season) -> pl.DataFrame:
    """One row per box-score attempt with a `shotQuality`: `shotId`, `possessionId`, `gameId`, `offTeamId`,
    `defTeamId`, `pts`, `q`, `baseline` (held out by game), `created` (q - baseline), plus what the look was:
    `closestDefDist`, `open` (open or light contest), `catchAndShoot`, `rimFinish`, `play`."""
    shots = attempts(s).filter("boxScore")
    q = shots["q"].to_numpy()
    base = location_baseline(shots, q)
    r2 = 1 - ((q - base) ** 2).sum() / ((q - q.mean()) ** 2).sum()
    print(
        f"Location alone explains {r2:.0%} of `shotQuality` (held out by game, {shots.height:,} attempts); "
        f"the rest, spread {np.std(q - base) * 100:.1f} points, is what the play created"
    )
    return shots.with_columns(baseline=pl.Series(base)).select(
        shotId="id",
        possessionId="possessionId",
        gameId="gameId",
        offTeamId="offTeamId",
        defTeamId="defTeamId",
        pts="pts",
        q="q",
        baseline="baseline",
        created=pl.col("q") - pl.col("baseline"),
        closestDefDist="closestDefDist",
        open=pl.col("contestLevel").is_in(["open", "light"]),
        catchAndShoot=pl.col("catchAndShoot").fill_null(False),
        rimFinish=pl.col("complexShotType").is_in(["layup", "dunk", "tip", "lob"]),
        play="play",
    )


def robustness(s: Season) -> pl.DataFrame:
    """Points created per shot, per play, under each variant: the play order, the location model, and fouls
    counted. Each column is held out by game as the main one is."""
    shots = attempts(s)
    box = shots.filter("boxScore")
    q = box["q"].to_numpy()
    main_base = location_baseline(box, q)
    spline_base = location_baseline(box, q, "spline")
    fouls_base = location_baseline(shots, shots["value"].to_numpy())
    columns = {
        "main": box.with_columns(c=(pl.col("q") - main_base) * pl.col("pts")),
        "passes first": box.with_columns(
            c=(pl.col("q") - main_base) * pl.col("pts"),
            play=label(ORDERS["passes first"]),
        ),
        "picks first": box.with_columns(
            c=(pl.col("q") - main_base) * pl.col("pts"),
            play=label(ORDERS["picks first"]),
        ),
        "spline location": box.with_columns(
            c=(pl.col("q") - spline_base) * pl.col("pts")
        ),
        "fouls counted": shots.with_columns(c=pl.col("value") - fouls_base),
    }
    out = None
    for name, df in columns.items():
        t = df.group_by("play").agg(
            pl.col("c").mean().alias(name), pl.len().alias(f"n {name}")
        )
        out = t if out is None else out.join(t, on="play", how="full", coalesce=True)
    return out


def bootstrap(
    df: pl.DataFrame, by: str, columns: list[str], rng: np.random.Generator
) -> pl.DataFrame:
    """Per group of `by`: the mean of each column and its 90% interval, resampling whole possessions."""
    possessions, index = np.unique(df["possessionId"].to_numpy(), return_inverse=True)
    counts = np.stack(
        [
            np.bincount(
                rng.integers(0, len(possessions), len(possessions)),
                minlength=len(possessions),
            )
            for _ in range(DRAWS)
        ]
    )
    weights = counts[:, index].astype(float)  # draws x shots
    groups = df[by].to_numpy()
    rows = []
    for g in np.unique(groups):
        mask = groups == g
        row: dict = {by: g, "shots": int(mask.sum())}
        w = weights[:, mask]
        for c in columns:
            v = df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[mask]
            ok = ~np.isnan(v)
            row[c] = float(v[ok].mean())
            draws = (w[:, ok] @ v[ok]) / np.maximum(w[:, ok].sum(axis=1), 1)
            row[f"{c}Lo"], row[f"{c}Hi"] = (
                float(x) for x in np.quantile(draws, [0.05, 0.95])
            )
        rows.append(row)
    return pl.DataFrame(rows)


#: Short names for the figure.
PLAY_NAMES = {
    "kick-out from the paint": "Kick-out from the paint",
    "transition": "Transition",
    "pick, roll or pop": "Pick: roll or pop",
    "pick, handler": "Pick: handler shoots",
    "other catch": "Other catch",
    "off-ball screen": "Off-ball screen",
    "putback": "Putback",
    "post-up": "Post-up",
    "isolation": "Isolation",
    "own drive": "Drive, finished by the driver",
}
#: A play is drawn in colour when it creates or spends this much, in points per 100 shots.
CLEAR_EFFECT = 5


#: Panel B's rungs, top to bottom: from the most passing to the most dribbling.
LADDER = [
    "2+ passes",
    "1 pass",
    "Own shot, 0-2 dribbles",
    "Own shot, 3-5 dribbles",
    "Own shot, 6+ dribbles",
]


def teamwork_ladder(s: Season, shots: pl.DataFrame) -> pl.DataFrame:
    """Each shot on the ladder from teamwork to one-on-one (`LADDER`), with `possessionId` and `createdPts`.

    Set up by a pass: SkillCorner's `assistOpp` (shot within 3 s of the catch); 2+ passes when the assister had
    caught a pass himself within `quality_looks.SECONDARY_WINDOW`. Otherwise the shooter's own shot, by
    `dribblesBefore`. Measured 2026-12-04 on the whole pass chain: 1 pass +3, 2 passes +7, 3+ passes +8 per 100
    shots, so the second pass is the one that counts; 0, 1 and 2 dribbles (23, 45, 79 shots) do not separate,
    so they stay pooled. Putbacks and shots with no dribble count are left off the ladder."""
    from scripts.quality_looks import (
        secondary,  # here, not at the top: quality_looks imports this module
    )

    t = s.tracked
    f = t.field_goal_attempts.select(
        shotId="id",
        assistOpp="assistOpp",
        dribbles="dribblesBefore",
        shooterId="shooterId",
        shotFrame=pl.col("startFrame").cast(pl.Int64),
    )
    d = shots.join(f, on="shotId")
    looks = d.filter("assistOpp").select(
        "shotId", "possessionId", "shooterId", "shotFrame"
    )
    two = secondary(t, looks).select("shotId", two=pl.col("secondId").is_not_null())
    return (
        d.join(two, on="shotId", how="left")
        .with_columns(
            name=pl.when(pl.col("play") == "putback")
            .then(None)
            .when(pl.col("assistOpp") & pl.col("two").fill_null(False))
            .then(pl.lit(LADDER[0]))
            .when(pl.col("assistOpp"))
            .then(pl.lit(LADDER[1]))
            .when(pl.col("dribbles") <= 2)
            .then(pl.lit(LADDER[2]))
            .when(pl.col("dribbles") <= 5)
            .then(pl.lit(LADDER[3]))
            .when(pl.col("dribbles") >= 6)
            .then(pl.lit(LADDER[4]))
        )
        .drop_nulls("name")
        .select("shotId", "possessionId", "name", "createdPts")
    )


def figure(plays_: pl.DataFrame, ladder: pl.DataFrame) -> Path:
    """Figure 1, two skillcornerviz panels side by side, both in points per 100 shots.
    (A) the quality each play created beyond its spot (§2): green clearly creates, red clearly spends.
    (B) the same along a ladder from teamwork to one-on-one (`teamwork_ladder`): 2+ passes, 1 pass, then the
    shooter's own shot by dribbles before it. Every rung's interval excludes zero, so green is above, red below."""
    a = (
        plays_.filter(pl.col("shots") >= MIN_PLAY_SHOTS)
        .select(
            name=pl.col("play").replace_strict(PLAY_NAMES, default=pl.col("play")),
            value=(pl.col("createdPts") * 100).round(0),
        )
        .to_pandas()
    )
    b = ladder.select("name", value=(pl.col("createdPts") * 100).round(0)).to_pandas()
    # one measure, one scale: both panels share the range, so bar lengths compare across them
    values = list(a["value"]) + list(b["value"])
    limits = (min(min(values), 0.0), max(max(values), 0.0))
    left = bar_panel(
        a,
        "value",
        "Quality created beyond the spot (points per 100 shots)",
        "A. Passes create good shots. Isolations are costly.",
        a.loc[a["value"] >= CLEAR_EFFECT, "name"].tolist(),
        a.loc[a["value"] <= -CLEAR_EFFECT, "name"].tolist(),
        (8, 4.2),
        limits,
    )
    right = bar_panel(
        b,
        "value",
        "Quality created beyond the spot (points per 100 shots)",
        "B. Teamwork makes the dream work.",
        b.loc[b["value"] > 0, "name"].tolist(),
        b.loc[b["value"] < 0, "name"].tolist(),
        (5.5, 4.2),
        limits,
        order=LADDER,
    )
    FIGURE.parent.mkdir(exist_ok=True)
    join(left, right).save(FIGURE, dpi=(200, 200))
    return FIGURE


def main() -> None:
    s = season()
    rng = np.random.default_rng(0)
    shots = created(s).with_columns(
        createdPts=pl.col("created") * pl.col("pts"),
        baselinePts=pl.col("baseline") * pl.col("pts"),
    )

    # the second half of the chain: points lost to allocation, per shot (posterior means)
    print("\nShot-making per zone family, for allocation:")
    lost = per_shot(shots_with_floor(s), _draw(family_making(s), None)).select(
        "shotId", "lostSame"
    )
    shots = shots.join(lost, on="shotId", how="left")
    print(
        f"{shots['lostSame'].is_not_null().sum():,} attempts also carry points lost to allocation"
    )

    pl.Config.set_tbl_rows(30)
    pl.Config.set_tbl_cols(16)
    pl.Config.set_float_precision(3)
    pl.Config.set_tbl_width_chars(200)

    plays_ = bootstrap(shots, "play", ["createdPts", "lostSame"], rng).join(
        shots.group_by("play").agg(
            baselinePts=pl.col("baselinePts").mean(),
            quality=pl.col("q").mean(),
            openShare=pl.col("open").mean(),
            catchShare=pl.col("catchAndShoot").mean(),
            rimShare=pl.col("rimFinish").mean(),
            defDist=pl.col("closestDefDist").median(),
        ),
        on="play",
    )
    print(
        f"\nBy play (shots {MIN_PLAY_SHOTS}+), points per shot: what its location is worth, what the play created "
        "beyond it, and what was lost to allocation:"
    )
    print(
        plays_.filter(pl.col("shots") >= MIN_PLAY_SHOTS)
        .with_columns(
            # where: what the play's locations are worth against the average shot; where + created = the
            # play's shot value against the average shot, before allocation
            where=pl.col("baselinePts") - shots["baselinePts"].mean(),
        )
        .with_columns(
            total=pl.col("where") + pl.col("createdPts"),
            net=pl.col("where") + pl.col("createdPts") - pl.col("lostSame"),
        )
        .select(
            "play",
            "shots",
            "where",
            "createdPts",
            "createdPtsLo",
            "createdPtsHi",
            "total",
            "lostSame",
            "net",
            "openShare",
            "catchShare",
            "rimShare",
            "defDist",
        )
        .sort("net", descending=True)
    )

    names = (
        s.aggregates.shots.filter(pl.col("team_name") != "total")
        .select(teamId="team_id", team="team_name")
        .unique("teamId")
    )
    attack = bootstrap(
        shots.rename({"offTeamId": "teamId"}), "teamId", ["createdPts"], rng
    )
    defence = bootstrap(
        shots.rename({"defTeamId": "teamId"}), "teamId", ["createdPts"], rng
    ).rename(
        {
            "shots": "shotsAgainst",
            "createdPts": "conceded",
            "createdPtsLo": "concededLo",
            "createdPtsHi": "concededHi",
        }
    )
    teams = attack.join(defence, on="teamId").join(
        names.with_columns(pl.col("teamId").cast(pl.Int64)), on="teamId"
    )
    print(
        "\nBy team, points created per shot in attack, and conceded in defence (1-2 tracked games each):"
    )
    print(
        teams.select(
            "team",
            "shots",
            "createdPts",
            "createdPtsLo",
            "createdPtsHi",
            "shotsAgainst",
            "conceded",
            "concededLo",
            "concededHi",
        ).sort("createdPts", descending=True)
    )
    clear = teams.filter(
        (pl.col("createdPtsLo") > 0) | (pl.col("createdPtsHi") < 0)
    ).height
    clear_d = teams.filter(
        (pl.col("concededLo") > 0) | (pl.col("concededHi") < 0)
    ).height
    print(
        f"teams whose 90% interval excludes 0: {clear} of {teams.height} in attack, {clear_d} in defence"
    )

    ladder = teamwork_ladder(s, shots)
    print("\nFrom teamwork to one-on-one, points created per shot (90% interval):")
    print(
        bootstrap(ladder, "name", ["createdPts"], rng).sort(
            pl.col("name").replace_strict(
                {n: i for i, n in enumerate(LADDER)}, default=99
            )
        )
    )
    print(
        f"\nfigure: {figure(plays_, ladder.group_by('name').agg(pl.col('createdPts').mean()))}"
    )
    print_robustness(s)


def print_robustness(s: Season) -> None:
    """The creation table under each variant, with its rank agreement with the main one."""
    r = robustness(s)
    variants = [c for c in r.columns if c != "play" and not c.startswith("n ")]
    kept = r.filter(pl.col("n main") >= MIN_PLAY_SHOTS)
    print(
        "\nRobustness: points created per shot by play under each variant (plays with 40+ shots in the main one):"
    )
    print(
        kept.select("play", *variants, "n fouls counted").sort("main", descending=True)
    )
    for v in variants[1:]:
        rho = kept.select(pl.corr("main", v, method="spearman")).item()
        flips = kept.filter(pl.col("main").sign() != pl.col(v).sign()).height
        print(
            f"  {v:16s} rank agreement with main {rho:.2f}; plays changing sign: {flips}"
        )


if __name__ == "__main__":
    main()

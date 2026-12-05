"""Shot Quality over the whole season: who takes good shots, and who makes them.

SkillCorner rates every shot by how likely it was to go in (`shotQuality`), but only the ten tracked games
carry it. The season aggregates (293 games, 38,029 attempts) carry each player's attempts by zone, contest
level and shot type. A model that is a *sum* of zone, contest and type effects needs nothing more, so it
carries Shot Quality to every attempt of the season:

    expected makes = Σ zone attempts · α_zone + Σ contest attempts · γ_contest + Σ type attempts · δ_type
                     + Σ joint attempts · ε_joint

- γ, δ: how the contest and the shot type move SkillCorner's `shotQuality` within a zone, fitted on the
  tracked box-score attempts (held-out R² against `shotQuality` printed).
- ε: the joint counts the aggregates also carry (catch-and-shoot, contested, each by two or three), because
  the same factor does not move every type of shot alike (exp6). Held-out R² 0.581 -> 0.610, better in 9 of 10
  games.
- α: each zone's level, set so the league's expected FG% in that zone is its actual season FG%. With
  SkillCorner's own levels, shot-making correlated with a player's rim share (+0.27) and against their three
  share (-0.36): it graded where players shoot, not how well.

Then, per player, as in SkillCorner's "A player season in numbers":
- **Shot Quality**: expected FG% of their attempts, the looks they get and take.
- **Shot-making**: FG% minus expected FG%, against the league, pulled toward 0 by a prior worth as many
  shots as the real spread between players warrants (empirical Bayes).
Grades are percentiles within the player's archetype (exp3), since a rim big's looks are not a guard's.

    uv run python -m scripts.shooting_grades     -> figures/shooting.png, figures/grades.csv
"""

from pathlib import Path

import numpy as np
import polars as pl
from skillcornerviz.standard_plots import scatter_plot

from kairoskit.load import Season, season
from scripts.panels import RED, bar_panel, join, to_image
from scripts.shot_selection import selection_by_zone

FIGURES = Path(__file__).resolve().parents[1] / "figures"
MIN_ATTEMPTS = 100  # graded players: 175 of 308 shooters
Z90 = 1.645  # half-width of a 90% normal interval, in standard deviations
PCT_DRAWS = 1000  # draws for the percentile intervals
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
_TYPE_NAMES = {
    "catchAndShoot": "catch_and_shoot",
    "dribblePullUp": "dribble_pull_up",
    "postFadeaway": "post_fadeaway",
    "offMove": "off_move",
    "shakeAndRaise": "shake_and_raise",
}
# archetypes (exp3): players with this many season attempts, drive rates shrunk by this many pseudo-drives,
# a tied Gaussian mixture of 4 on 4 principal components (BIC flat 4 to 5; k = 4 the more stable, ARI 0.79)
ARCHETYPE_MIN_ATTEMPTS = 50
ARCHETYPE_PRIOR = 10
ARCHETYPE_K = ARCHETYPE_PCS = 4


#: Zone names for Figure 2 (A).
ZONE_NAMES = {
    "rim": "Rim",
    "paint": "Paint",
    "mid-range": "Mid-range",
    "corner three": "Corner three",
    "above-the-break three": "Above-the-break three",
}


# ------------------------------------------------------------------ one row per player


def per_player(s: Season, table: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """An aggregates table summed per player: per-team rows added up, `total` rows (traded players' season
    totals) skipped, aliases merged onto the canonical id `pid`."""
    canonical = s.players.select(player_id="playerId", pid="canonicalId")
    return (
        table.filter(pl.col("team_name") != "total")
        .join(canonical, on="player_id", how="left")
        .with_columns(pid=pl.coalesce("pid", "player_id"))
        .group_by("pid")
        .agg(pl.col(columns).sum())
        .sort(
            "pid"
        )  # a fixed row order, so seeded draws over players repeat run to run
    )


def archetypes(s: Season) -> pl.DataFrame:
    """exp3's shooter archetypes: `playerId`, `archetype`, `confidence`. Style shares from the aggregates
    (where, how and how often a player shoots, drives and runs picks, no efficiency), PCA, a tied Gaussian
    mixture, named by profile. Players under `ARCHETYPE_MIN_ATTEMPTS` are `low volume`."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    zones = {
        "rim": "zone_restricted_area",
        "paint": "zone_paint_non_ra",
        "mid": "zone_mid_range",
        "corner3": "zone_corner_3",
        "arc3": "zone_above_break_3",
    }
    ends = {
        "Kickout": "end_type_kickout_count",
        "Pullup": "end_type_pullup_count",
        "RimFinish": "end_type_shot_near_basket_count",
        "Dump": "end_type_interior_pass_count",
    }
    agg = s.aggregates
    shots = agg.shots.with_columns(
        distanceSum=pl.col("avg_attempts_distance") * pl.col("attempts")
    )
    table = (
        per_player(
            s,
            shots,
            [
                "games_played",
                "attempts",
                "cns_attempts",
                "od_attempts",
                "contested_attempts",
                "distanceSum",
                *[z + "_attempts" for z in zones.values()],
            ],
        )
        .join(
            per_player(s, agg.drives, ["total_drives", "blowby_count", *ends.values()]),
            on="pid",
            how="left",
        )
        .join(
            per_player(s, agg.picks, ["handler_total_picks", "screener_total_picks"]),
            on="pid",
            how="left",
        )
        .fill_null(0)
        .filter(pl.col("attempts") >= ARCHETYPE_MIN_ATTEMPTS)
        .sort("pid")
    )

    def shrunk(count: str) -> pl.Expr:
        league = table[count].sum() / table["total_drives"].sum()
        return (pl.col(count) + ARCHETYPE_PRIOR * league) / (
            pl.col("total_drives") + ARCHETYPE_PRIOR
        )

    att = pl.col("attempts")
    style = table.select(
        **{f"{k}Share": pl.col(v + "_attempts") / att for k, v in zones.items()},
        avgDistance=pl.col("distanceSum") / att,
        cnsShare=pl.col("cns_attempts") / att,
        odShare=pl.col("od_attempts") / att,
        contestedShare=pl.col("contested_attempts") / att,
        shotsPerGame=att / pl.col("games_played"),
        drivesPerShot=pl.col("total_drives") / att,
        handlerPicksPerShot=pl.col("handler_total_picks") / att,
        screenerPicksPerShot=pl.col("screener_total_picks") / att,
        blowbyRate=shrunk("blowby_count"),
        **{f"drive{k}": shrunk(v) for k, v in ends.items()},
    )
    Z = PCA(ARCHETYPE_PCS, random_state=0).fit_transform(
        StandardScaler().fit_transform(style.to_numpy())
    )
    probs = (
        GaussianMixture(ARCHETYPE_K, covariance_type="tied", n_init=10, random_state=0)
        .fit(Z)
        .predict_proba(Z)
    )
    labels = probs.argmax(1)
    # names follow the profile, not the cluster number, so they survive a refit
    profile = (
        style.with_columns(cluster=pl.Series(labels))
        .group_by("cluster")
        .agg(pl.all().mean())
    )
    names = {
        profile.sort("screenerPicksPerShot")["cluster"][-1]: "rim big",
        profile.sort("handlerPicksPerShot")["cluster"][-1]: "lead guard",
    }
    rest = profile.filter(~pl.col("cluster").is_in(list(names))).sort("odShare")
    names[rest["cluster"][-1]] = "scoring wing"
    names[rest["cluster"][0]] = "spot-up forward"
    fitted = pl.DataFrame(
        {
            "pid": table["pid"],
            "archetype": [names[c] for c in labels],
            "confidence": probs.max(1),
        }
    )
    return (
        s.players.select("playerId", pid=pl.coalesce("canonicalId", "playerId"))
        .join(fitted, on="pid", how="left")
        .with_columns(pl.col("archetype").fill_null("low volume"))
        .select("playerId", "archetype", "confidence")
        .sort("playerId")
    )


# ------------------------------------------------------------------ Shot Quality, carried to the season


def _zone(region: str | None) -> str:
    if region is None:
        return "other"
    named = {
        "ra": "restricted_area",
        "key": "paint_non_ra",
        "far": "far",
        "backcourt": "backcourt",
    }
    if region in named:
        return named[region]
    return (
        "corner_3"
        if "corner three" in region
        else "above_break_3"
        if "three" in region
        else "mid_range"
    )


def _levels() -> list[tuple[str, str]]:
    """The contest and type columns of the model, each block without its reference level (open, layup);
    `unknown` gets its own, for attempts SkillCorner left unlabelled. Then the joint counts the aggregates
    carry: a contest, or a catch-and-shoot, does not move a three as it moves a two (exp6)."""
    return (
        [("contest", c) for c in [*CONTESTS[1:], "unknown"]]
        + [("type", t) for t in TYPES if t != "layup"]
        + [("type", "unknown")]
        + [("joint", j) for j in JOINT]
    )


def quality_effects(
    s: Season, verbose: bool = True
) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    """γ, δ: the contest and type effects on `shotQuality`, the joint effects, and one slope per foot of
    distance (keyed ``("distance", "ft")``); and each zone's mean effect over the tracked shots (to set α).
    Fitted on the tracked box-score attempts, the season's own definition of an attempt.

    Distance enters as one straight line because the aggregates carry each player's mean distance, and mean
    times attempts is the sum a linear term needs: held-out R² 0.610 -> 0.621, better in 9 of 10 games. A
    slope per zone would need the mean distance per zone, which the aggregates do not carry."""
    shots = s.tracked.field_goal_attempts.filter(
        pl.col("shotQuality").is_not_null()
    ).with_columns(
        zone=pl.col("region").map_elements(_zone, return_dtype=pl.String),
        contest=pl.col("contestLevel").fill_null("unknown"),
        type=pl.col("complexShotType").replace(_TYPE_NAMES).fill_null("unknown"),
        q=pl.col("shotQuality") / 100,
        joint_cns_three=pl.col("catchAndShoot").fill_null(False) & pl.col("three"),
        joint_cns_two=pl.col("catchAndShoot").fill_null(False) & ~pl.col("three"),
        joint_contested_three=pl.col("contested").fill_null(False) & pl.col("three"),
        joint_contested_two=pl.col("contested").fill_null(False) & ~pl.col("three"),
    )
    levels = [*_levels(), ("distance", "ft")]
    zone_cols = [(shots["zone"] == z).to_numpy() for z in ZONES[1:]]
    X = np.column_stack(
        [
            np.ones(shots.height),
            *zone_cols,
            *[
                (shots[f"joint_{v}"] if c == "joint" else shots[c] == v).to_numpy()
                for c, v in levels[:-1]
            ],
            shots["distance"].to_numpy(),
        ]
    )
    X = X.astype(float)
    y, games = shots["q"].to_numpy(), shots["gameId"].to_numpy()
    held = np.empty(len(y))
    for k in np.unique(games):
        held[games == k] = (
            X[games == k] @ np.linalg.lstsq(X[games != k], y[games != k], rcond=None)[0]
        )
    if verbose:
        r2 = 1 - ((y - held) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(
            f"Shot Quality from zone + contest + type + joint + distance: held-out R² {r2:.3f}"
            f" against SkillCorner's, {shots.height} tracked attempts"
        )
    b = np.linalg.lstsq(X, y, rcond=None)[0][
        len(ZONES) :
    ]  # every effect but the zone levels
    effects = dict(zip(levels, b))
    within = X[:, len(ZONES) :] @ b
    zone_mean = {
        z: float(within[(shots["zone"] == z).to_numpy()].mean())
        if (shots["zone"] == z).any()
        else 0.0
        for z in ZONES
    }
    return effects, zone_mean


def count_column(block: str, level: str) -> str:
    """The aggregates column that counts a model term per player: attempts at a level, or total feet."""
    if block == "distance":
        return "total_distance"
    prefix = {"contest": "cl_", "type": "cst_", "joint": ""}[block]
    return f"{prefix}{level}_attempts"


def season_counts(s: Season) -> pl.DataFrame:
    """Every model count per player, summed over teams: attempts and makes by zone, attempts by contest, type
    and joint category (`unknown` levels as the remainder), and `total_distance` (mean distance x attempts)."""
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
    return _with_unknown(per_player(s, table, counts).filter(pl.col("attempts") > 0))


def _with_unknown(p: pl.DataFrame) -> pl.DataFrame:
    return p.with_columns(
        cl_unknown_attempts=pl.col("attempts")
        - pl.sum_horizontal(f"cl_{c}_attempts" for c in CONTESTS),
        cst_unknown_attempts=pl.col("attempts")
        - pl.sum_horizontal(f"cst_{t}_attempts" for t in TYPES),
    )


def score(
    p: pl.DataFrame, effects: dict, zone_mean: dict, verbose: bool = True
) -> pl.DataFrame:
    """Shot Quality and shot-making per player from `season_counts`-shaped counts: `shotQuality`, `fg`,
    `making` (raw, against the league), `makingShrunk` (empirical-Bayes posterior mean) and `makingSd`
    (its posterior sd). The zone levels α are set from these counts' own zone FG%."""
    # α: the zone's FG% in these counts, less the mean effect of its tracked shots
    alpha = {
        z: p[f"zone_{z}_mades"].sum() / max(p[f"zone_{z}_attempts"].sum(), 1)
        - zone_mean[z]
        for z in ZONES
    }
    expected = pl.sum_horizontal(
        pl.col(f"zone_{z}_attempts") * alpha[z] for z in ZONES
    ) + pl.sum_horizontal(
        pl.col(count_column(c, v)) * g for (c, v), g in effects.items()
    )
    p = p.with_columns(
        shotQuality=expected / pl.col("attempts"),
        fg=pl.col("mades") / pl.col("attempts"),
    )
    norm = (p["mades"].sum() - (p["shotQuality"] * p["attempts"]).sum()) / p[
        "attempts"
    ].sum()
    p = p.with_columns(making=pl.col("fg") - pl.col("shotQuality") - norm)

    # empirical Bayes: the real spread of shot-making is its spread less binomial noise
    g = p.filter(pl.col("attempts") >= MIN_ATTEMPTS)
    q, n = g["shotQuality"].to_numpy(), g["attempts"].to_numpy()
    noise = float(np.mean(q * (1 - q) / n))
    real = max(float(g["making"].var()) - noise, 1e-6)
    prior = float(np.mean(q * (1 - q))) / real
    if verbose:
        rim = pl.col("zone_restricted_area_attempts") / pl.col("attempts")
        three = (
            pl.col("zone_corner_3_attempts") + pl.col("zone_above_break_3_attempts")
        ) / pl.col("attempts")
        print(
            f"league FG% {p['mades'].sum() / p['attempts'].sum():.3f}, norm {norm:+.3f} | {g.height} players with "
            f"{MIN_ATTEMPTS}+ attempts: corr(Shot Quality, FG%) {np.corrcoef(q, g['fg'])[0, 1]:.2f}; shot-making "
            f"spread {g['making'].std():.3f}, noise {np.sqrt(noise):.3f}, real {np.sqrt(real):.3f}, prior "
            f"{prior:.0f} shots; corr with rim share {g.select(pl.corr(rim, 'making')).item():+.2f}, three share "
            f"{g.select(pl.corr(three, 'making')).item():+.2f}"
        )
    shrink = pl.col("attempts") / (pl.col("attempts") + prior)
    return p.with_columns(
        makingShrunk=pl.col("making") * shrink, makingSd=(real * (1 - shrink)) ** 0.5
    )


def _percentiles(p: pl.DataFrame, graded: pl.Expr) -> pl.DataFrame:
    """Percentiles of Shot Quality and shrunk shot-making within the archetype, graded players only. The
    shot-making percentile gets a 90% interval (`makingPctLo`, `makingPctHi`): every graded player's
    shot-making drawn from its posterior, then ranked again within the archetype."""

    def pct(col: str | pl.Expr) -> pl.Expr:
        e = pl.col(col) if isinstance(col, str) else col
        return (e.rank().over("archetype") / pl.len().over("archetype") * 100).round()

    g = p.filter(graded).with_columns(
        qualityPct=pct("shotQuality"), makingPct=pct("makingShrunk")
    )
    rng = np.random.default_rng(0)
    mean, sd = g["makingShrunk"].to_numpy(), g["makingSd"].to_numpy()
    draws = np.stack(
        [
            g.select(pid="pid", archetype="archetype")
            .with_columns(m=pl.Series(mean + sd * rng.standard_normal(len(mean))))
            .select(pct("m"))
            .to_series()
            .to_numpy()
            for _ in range(PCT_DRAWS)
        ]
    )
    g = g.with_columns(
        makingPctLo=pl.Series(np.quantile(draws, 0.05, axis=0)),
        makingPctHi=pl.Series(np.quantile(draws, 0.95, axis=0)),
    )
    return p.join(
        g.select("pid", "qualityPct", "makingPct", "makingPctLo", "makingPctHi"),
        on="pid",
        how="left",
    ).sort("makingShrunk", descending=True)


def grades(s: Season) -> pl.DataFrame:
    """One row per player with a shot: attempts, FG%, Shot Quality (expected FG%), shot-making raw and
    shrunk (against the league) with its 90% interval, archetype, and percentiles within the archetype for
    those graded, the shot-making one with its 90% interval."""
    effects, zone_mean = quality_effects(s)
    p = score(season_counts(s), effects, zone_mean)
    names = s.players.select(pid="playerId", name="name")
    kinds = archetypes(s).select(pid="playerId", archetype="archetype")
    graded = pl.col("attempts") >= MIN_ATTEMPTS
    return (
        p.join(names, on="pid", how="left")
        .join(kinds, on="pid", how="left")
        .with_columns(
            makingLo=pl.col("makingShrunk") - Z90 * pl.col("makingSd"),
            makingHi=pl.col("makingShrunk") + Z90 * pl.col("makingSd"),
        )
        .select(
            "pid",
            "name",
            "archetype",
            "attempts",
            "fg",
            "shotQuality",
            "making",
            "makingShrunk",
            "makingLo",
            "makingHi",
            "makingSd",
        )
        .pipe(_percentiles, graded)
    )


# ------------------------------------------------------------------ checks: is shot-making a skill?


def tracked_counts(s: Season) -> pl.DataFrame:
    """The tracked box-score attempts as `season_counts` columns, per shooter, so they can be subtracted."""
    shots = s.tracked.field_goal_attempts.with_columns(
        zone=pl.col("region").map_elements(_zone, return_dtype=pl.String),
        type=pl.col("complexShotType").replace(_TYPE_NAMES),
        cns=pl.col("catchAndShoot").fill_null(False),
        contested=pl.col("contested").fill_null(False),
    )
    canonical = s.players.select(
        shooterId="playerId", pid=pl.coalesce("canonicalId", "playerId")
    )
    cols = (
        [pl.len().alias("attempts"), pl.col("outcome").sum().alias("mades")]
        + [(pl.col("zone") == z).sum().alias(f"zone_{z}_attempts") for z in ZONES]
        + [
            ((pl.col("zone") == z) & pl.col("outcome")).sum().alias(f"zone_{z}_mades")
            for z in ZONES
        ]
        + [
            (pl.col("contestLevel") == c).sum().alias(f"cl_{c}_attempts")
            for c in CONTESTS
        ]
        + [(pl.col("type") == t).sum().alias(f"cst_{t}_attempts") for t in TYPES]
        + [
            (pl.col("cns") & pl.col("three")).sum().alias("cns_three_attempts"),
            (pl.col("cns") & ~pl.col("three")).sum().alias("cns_two_attempts"),
            (pl.col("contested") & pl.col("three"))
            .sum()
            .alias("contested_three_attempts"),
            (pl.col("contested") & ~pl.col("three"))
            .sum()
            .alias("contested_two_attempts"),
            pl.col("distance").fill_null(0.0).sum().alias("total_distance"),
        ]
    )
    return (
        shots.join(canonical, on="shooterId", how="left")
        .with_columns(pid=pl.coalesce("pid", "shooterId").cast(pl.Int64))
        .group_by("pid")
        .agg(cols)
    )


def out_of_sample(s: Season) -> None:
    """Is shot-making a skill? Shot-making measured with the tracked games left out of the season counts,
    tested on the tracked shots: the slope of (made - shotQuality) on it is about 1 for a real, well-shrunk
    skill and about 0 for luck. The effects come from `shotQuality`, never from makes, so no tracked outcome
    leaks in. Intervals resample shooters (a shooter's shots share one value)."""
    effects, zone_mean = quality_effects(s, verbose=False)
    full = season_counts(s)
    sub = tracked_counts(s)
    count_cols = [c for c in sub.columns if c != "pid"]
    rest = (
        full.drop("cl_unknown_attempts", "cst_unknown_attempts")
        .with_columns(pl.col("pid").cast(pl.Int64))
        .join(sub, on="pid", how="left", suffix="_tracked")
        .with_columns(
            pl.col(c) - pl.col(f"{c}_tracked").fill_null(0) for c in count_cols
        )
        .drop([f"{c}_tracked" for c in count_cols])
    )
    negative = rest.select(
        pl.sum_horizontal(
            (pl.col(c) < -1e-9).cast(pl.Int64)
            for c in count_cols
            if c != "total_distance"
        ).sum()
    ).item()
    rest = _with_unknown(rest.filter(pl.col("attempts") > 0))
    print(
        f"\nOut of sample: {int(sub['attempts'].sum()):,} tracked attempts subtracted, "
        f"{int(rest['attempts'].sum()):,} remain; negative counts: {negative}"
    )
    oos = score(rest, effects, zone_mean, verbose=False).select(
        "pid", oos="makingShrunk"
    )
    canonical = s.players.select(
        shooterId="playerId", pid=pl.coalesce("canonicalId", "playerId")
    )
    test = (
        s.tracked.field_goal_attempts.filter(pl.col("shotQuality").is_not_null())
        .join(canonical, on="shooterId", how="left")
        .with_columns(pid=pl.coalesce("pid", "shooterId").cast(pl.Int64))
        .join(oos, on="pid", how="left")
        .with_columns(pl.col("oos").fill_null(0.0), q=pl.col("shotQuality") / 100)
        .with_columns(resid=pl.col("outcome").cast(pl.Float64) - pl.col("q"))
    )
    x, y, made = (
        test["oos"].to_numpy(),
        test["resid"].to_numpy(),
        test["outcome"].to_numpy(),
    )
    q = test["q"].to_numpy()

    def slope(i: np.ndarray) -> float:
        xi, yi = x[i], y[i]
        return float(np.cov(xi, yi)[0, 1] / np.var(xi, ddof=1))

    def loss(p: np.ndarray, i: np.ndarray) -> float:
        p = np.clip(p[i], 1e-4, 1 - 1e-4)
        return float(-np.mean(made[i] * np.log(p) + (1 - made[i]) * np.log(1 - p)))

    shooters, index = np.unique(test["pid"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(index == k) for k in range(len(shooters))]
    rng = np.random.default_rng(0)
    slopes, deltas = [], []
    adjusted = np.clip(q + x, 0.01, 0.99)
    for _ in range(1000):
        i = np.concatenate(
            [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        )
        slopes.append(slope(i))
        deltas.append(loss(adjusted, i) - loss(q, i))
    everything = np.arange(len(y))
    lo, hi = np.quantile(slopes, [0.05, 0.95])
    dlo, dhi = np.quantile(deltas, [0.05, 0.95])
    print(
        f"{len(y):,} tracked shots, {len(shooters)} shooters: slope of (made - shotQuality) on out-of-sample "
        f"shot-making {slope(everything):.2f} (90%: {lo:.2f} to {hi:.2f}; P(<= 0) {np.mean(np.array(slopes) <= 0):.2f})"
    )
    print(
        f"log loss, shotQuality -> shotQuality + shot-making (nothing fitted): {loss(q, everything):.4f} -> "
        f"{loss(adjusted, everything):.4f} (90% of the change: {dlo:+.4f} to {dhi:+.4f})"
    )
    fifths = test.with_columns(
        fifth=pl.col("oos").qcut(5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    )
    print(
        fifths.group_by("fifth")
        .agg(
            shots=pl.len(),
            making=pl.col("oos").mean() * 100,
            madeMinusQuality=pl.col("resid").mean() * 100,
        )
        .sort("fifth")
    )


def effects_table(s: Season) -> None:
    """The fitted effects (vs open, layup) and the season zone levels, as the doc's tables."""
    effects, zone_mean = quality_effects(s, verbose=False)
    p = season_counts(s)
    total = p["attempts"].sum()
    rows = [
        {
            "block": c,
            "level": v,
            "effect": g,
            "share": p[count_column(c, v)].sum() / total if c != "distance" else None,
        }
        for (c, v), g in effects.items()
    ]
    with pl.Config(tbl_rows=40, float_precision=3):
        print(
            "\nEffects on P(make), from `shotQuality` (distance: per foot, share empty):"
        )
        print(pl.DataFrame(rows))
        zones = pl.DataFrame(
            [
                {
                    "zone": z,
                    "attempts": p[f"zone_{z}_attempts"].sum(),
                    "seasonFg": p[f"zone_{z}_mades"].sum()
                    / max(p[f"zone_{z}_attempts"].sum(), 1),
                    "meanEffect": zone_mean[z],
                    "alpha": p[f"zone_{z}_mades"].sum()
                    / max(p[f"zone_{z}_attempts"].sum(), 1)
                    - zone_mean[z],
                }
                for z in ZONES
            ]
        )
        print(zones)


# ------------------------------------------------------------------ figure and report


def figure(g: pl.DataFrame, by_zone: pl.DataFrame) -> Path:
    """Figure 2, two skillcornerviz panels side by side.
    (A) what a shot from each zone is worth against playing on (`shot_selection.selection_by_zone`), points per
    100 shots: green where its interval clears zero, grey where it does not.
    (B) Shot Quality against shot-making, one dot per graded player, sized by attempts. Only the players whose
    shot-making interval excludes zero are named: green above average, red below."""
    a = by_zone.select(
        name=pl.col("zone").replace_strict(ZONE_NAMES, default=pl.col("zone")),
        value=(pl.col("selection") * 100).round(0),
        clear=pl.col("low") > 0,
    ).to_pandas()
    left = bar_panel(
        a,
        "value",
        "Value of the shot over playing on (points per 100 shots)",
        "A. Where is it worth it to shoot?",
        a.loc[a["clear"], "name"].tolist(),
        [],
        (5.5, 5),
        (0.0, float(a["value"].max())),
    )
    g = g.filter(pl.col("attempts") >= MIN_ATTEMPTS)
    d = g.select(
        player_name="name",
        quality=(pl.col("shotQuality") * 100).round(1),
        making=(pl.col("makingShrunk") * 100).round(1),
        attempts="attempts",
        above=pl.col("makingLo") > 0,
        below=pl.col("makingHi") < 0,
    ).to_pandas()
    fig, _ax = scatter_plot.plot_scatter(
        d,
        "quality",
        "making",
        z_metric="attempts",
        x_label="Shot Quality: expected FG% of the player's looks",
        y_label="Shot-making: FG% above expected (points)",
        z_label="Attempts",
        custom_annotation=[
            "Tough looks, missed",
            "Tough looks, made",
            "Good looks, made",
            "Good looks, missed",
        ],
        primary_highlight_group=d.loc[d["above"], "player_name"].tolist(),
        secondary_highlight_group=d.loc[d["below"], "player_name"].tolist(),
        secondary_highlight_color=RED,
        plot_title="B. Who gets good looks, and who makes them.",
        figsize=(8, 5),
    )
    _ax.title.set_fontsize(11)
    path = FIGURES / "shooting.png"
    join(left, to_image(fig)).save(path, dpi=(200, 200))
    return path


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    g = grades(season())
    g.write_csv(FIGURES / "grades.csv")
    graded = g.filter(pl.col("attempts") >= MIN_ATTEMPTS)
    with pl.Config(tbl_rows=12, tbl_width_chars=160):
        show = graded.select(
            "name",
            "archetype",
            "attempts",
            (pl.col("fg") * 100).round(1),
            (pl.col("shotQuality") * 100).round(1),
            (pl.col("makingShrunk") * 100).round(1),
            (pl.col("makingLo") * 100).round(1),
            (pl.col("makingHi") * 100).round(1),
            "qualityPct",
            "makingPct",
            "makingPctLo",
            "makingPctHi",
        )
        print(show.head(6))
        print(show.tail(4))
        print(
            graded.group_by("archetype")
            .agg(
                players=pl.len(),
                shotQuality=(pl.col("shotQuality").mean() * 100).round(1),
                making=(pl.col("makingShrunk").mean() * 100).round(2),
            )
            .sort("archetype")
        )
    width = (graded["makingPctHi"] - graded["makingPctLo"]).median()
    clear = graded.filter((pl.col("makingLo") > 0) | (pl.col("makingHi") < 0)).height
    print(
        f"shot-making percentile, median 90% interval width: {width:.0f} points; "
        f"{clear} of {graded.height} graded players have a 90% shot-making interval that excludes 0"
    )
    print(f"figure: {figure(g, selection_by_zone(season().tracked))}")
    s = season()
    effects_table(s)
    out_of_sample(s)


if __name__ == "__main__":
    main()

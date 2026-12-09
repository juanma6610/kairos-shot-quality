"""§4 Takers vs makers: who gets good looks over the season, and who makes them.

With `shotQuality` carried to every season attempt (`quality.season_model`), per player, as in SkillCorner's
"A player season in numbers":

- **Shot Quality**: expected FG% of their attempts, the looks they get and take.
- **Shot-making**: FG% minus expected FG%, against the league, pulled toward 0 by a prior worth as many shots as
  the real spread between players warrants (empirical Bayes).

Grades are percentiles within the player's archetype, since a rim big's looks are not a guard's.
`out_of_sample` asks whether shot-making is a skill: measured without the tracked games, does it predict them?
"""

import numpy as np
import polars as pl
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from PIL import Image
from skillcornerviz.standard_plots import scatter_plot

from kairoskit.load import Season
from scripts.common import (
    GREEN,
    HAS_QUALITY,
    RED,
    canonical,
    no_show,
    per_player,
    to_image,
    zone,
)
from scripts.quality import (
    CONTESTS,
    TYPE_NAMES,
    TYPES,
    ZONES,
    SeasonModel,
    count_column,
    season_counts,
    season_model,
    with_unknown,
)

MIN_ATTEMPTS = 100  # graded players: 175 of 308 shooters
Z90 = 1.645  # half-width of a 90% normal interval, in standard deviations
PCT_DRAWS = 1000  # draws for the percentile intervals
# archetypes: players with this many season attempts, drive rates shrunk by this many pseudo-drives, a tied
# Gaussian mixture of 4 on 4 principal components (BIC flat 4 to 5; k = 4 the more stable, ARI 0.79)
ARCHETYPE_MIN_ATTEMPTS = 50
ARCHETYPE_PRIOR = 10
ARCHETYPE_K = ARCHETYPE_PCS = 4
# figure 2: a rim big named in "good looks, made" (second-best shot-making of the bigs, better looks than the first)
NAMED_BIG = "Giorgi Shermadini"
# figure 2: one dot shape per archetype
MARKERS = {
    "rim big": "s",
    "lead guard": "D",
    "scoring wing": "o",
    "spot-up forward": "^",
}


# ------------------------------------------------------------------ archetypes


def archetypes(s: Season) -> pl.DataFrame:
    """Shooter archetypes: `playerId`, `archetype`, `confidence`. Style shares from the aggregates (where, how
    and how often a player shoots, drives and runs picks, no efficiency), PCA, a tied Gaussian mixture, named
    by profile. Players under `ARCHETYPE_MIN_ATTEMPTS` are `low volume`."""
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
    shot_columns = [
        "games_played",
        "attempts",
        "cns_attempts",
        "od_attempts",
        "contested_attempts",
        "distanceSum",
        *[z + "_attempts" for z in zones.values()],
    ]
    table = (
        per_player(s, shots, shot_columns)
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
        canonical(s)
        .join(fitted, on="pid", how="left")
        .with_columns(pl.col("archetype").fill_null("low volume"))
        .select("playerId", "archetype", "confidence")
        .sort("playerId")
    )


# ------------------------------------------------------------------ Shot Quality and shot-making per player


def _spread(p: pl.DataFrame) -> tuple[float, float]:
    """The real variance of shot-making among graded players (its spread less binomial noise), and the prior
    it implies, in attempts."""
    g = p.filter(pl.col("attempts") >= MIN_ATTEMPTS)
    q, n = g["shotQuality"].to_numpy(), g["attempts"].to_numpy()
    real = max(float(g["making"].var()) - float(np.mean(q * (1 - q) / n)), 1e-6)
    return real, float(np.mean(q * (1 - q))) / real


def real_spread(g: pl.DataFrame) -> float:
    """Standard deviation of real shot-making between graded players, beyond noise (`grades` rows)."""
    return _spread(g)[0] ** 0.5


def score(p: pl.DataFrame, model: SeasonModel) -> pl.DataFrame:
    """Shot Quality and shot-making per player from `season_counts`-shaped counts: `shotQuality`, `fg`,
    `making` (raw, against the league), `makingShrunk` (posterior mean) and `makingSd` (posterior sd). The zone
    levels α are set from these counts' own zone FG%."""
    alpha = {
        z: p[f"zone_{z}_mades"].sum() / max(p[f"zone_{z}_attempts"].sum(), 1)
        - model.zone_mean[z]
        for z in ZONES
    }
    expected = pl.sum_horizontal(
        pl.col(f"zone_{z}_attempts") * alpha[z] for z in ZONES
    ) + pl.sum_horizontal(
        pl.col(count_column(c, v)) * g for (c, v), g in model.effects.items()
    )
    p = p.with_columns(
        shotQuality=expected / pl.col("attempts"),
        fg=pl.col("mades") / pl.col("attempts"),
    )
    norm = (p["mades"].sum() - (p["shotQuality"] * p["attempts"]).sum()) / p[
        "attempts"
    ].sum()
    p = p.with_columns(making=pl.col("fg") - pl.col("shotQuality") - norm)
    real, prior = _spread(p)
    shrink = pl.col("attempts") / (pl.col("attempts") + prior)
    return p.with_columns(
        makingShrunk=pl.col("making") * shrink, makingSd=(real * (1 - shrink)) ** 0.5
    )


def _percentiles(p: pl.DataFrame, graded: pl.Expr) -> pl.DataFrame:
    """Percentiles of Shot Quality and shrunk shot-making within the archetype, graded players only; the
    shot-making one with a 90% interval (every graded player's shot-making drawn from its posterior, ranked
    again)."""

    def pct(col: str) -> pl.Expr:
        return (
            pl.col(col).rank().over("archetype") / pl.len().over("archetype") * 100
        ).round()

    g = p.filter(graded).with_columns(
        qualityPct=pct("shotQuality"), makingPct=pct("makingShrunk")
    )
    rng = np.random.default_rng(0)
    mean, sd = g["makingShrunk"].to_numpy(), g["makingSd"].to_numpy()
    draws = np.stack(
        [
            g.select("archetype")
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
    """One row per player with a shot: attempts, FG%, Shot Quality (expected FG%), shot-making raw and shrunk
    with its 90% interval, archetype, and, for those graded, percentiles within the archetype."""
    p = score(season_counts(s), season_model(s))
    names = s.players.select(pid="playerId", name="name")
    kinds = archetypes(s).select(pid="playerId", archetype="archetype")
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
        .pipe(_percentiles, pl.col("attempts") >= MIN_ATTEMPTS)
    )


# ------------------------------------------------------------------ is shot-making a skill?


def _tracked_counts(s: Season) -> pl.DataFrame:
    """The tracked box-score attempts as `season_counts` columns, per shooter, so they can be subtracted."""
    shots = s.tracked.field_goal_attempts.with_columns(
        zone=zone(),
        type=pl.col("complexShotType").replace(TYPE_NAMES),
        cns=pl.col("catchAndShoot").fill_null(False),
        contested=pl.col("contested").fill_null(False),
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
        shots.join(canonical(s, "shooterId"), on="shooterId", how="left")
        .with_columns(pid=pl.coalesce("pid", "shooterId").cast(pl.Int64))
        .group_by("pid")
        .agg(cols)
    )


def out_of_sample(s: Season) -> dict[str, float]:
    """Shot-making measured with the tracked games left out of the season counts, tested on the tracked shots:
    the slope of (made - shotQuality) on it is about 1 for a real, well-shrunk skill and about 0 for luck.
    The effects come from `shotQuality`, never from makes, so no tracked outcome leaks in. The 90% interval
    resamples shooters (a shooter's shots share one value). Returns `slope`, `lo`, `hi`, `shots`, `shooters`."""
    sub = _tracked_counts(s)
    count_cols = [c for c in sub.columns if c != "pid"]
    rest = (
        season_counts(s)
        .drop("cl_unknown_attempts", "cst_unknown_attempts")
        .with_columns(pl.col("pid").cast(pl.Int64))
        .join(sub, on="pid", how="left", suffix="_tracked")
        .with_columns(
            pl.col(c) - pl.col(f"{c}_tracked").fill_null(0) for c in count_cols
        )
        .drop([f"{c}_tracked" for c in count_cols])
    )
    oos = score(
        with_unknown(rest.filter(pl.col("attempts") > 0)), season_model(s)
    ).select("pid", oos="makingShrunk")
    test = (
        s.tracked.field_goal_attempts.filter(HAS_QUALITY)
        .join(canonical(s, "shooterId"), on="shooterId", how="left")
        .with_columns(pid=pl.coalesce("pid", "shooterId").cast(pl.Int64))
        .join(oos, on="pid", how="left")
        .with_columns(pl.col("oos").fill_null(0.0))
        .with_columns(
            resid=pl.col("outcome").cast(pl.Float64) - pl.col("shotQuality") / 100
        )
    )
    x, y = test["oos"].to_numpy(), test["resid"].to_numpy()

    def slope(i: np.ndarray) -> float:
        return float(np.cov(x[i], y[i])[0, 1] / np.var(x[i], ddof=1))

    shooters, index = np.unique(test["pid"].to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(index == k) for k in range(len(shooters))]
    rng = np.random.default_rng(0)
    slopes = [
        slope(
            np.concatenate(
                [groups[k] for k in rng.integers(0, len(groups), len(groups))]
            )
        )
        for _ in range(1000)
    ]
    lo, hi = np.quantile(slopes, [0.05, 0.95])
    return {
        "slope": slope(np.arange(len(y))),
        "lo": float(lo),
        "hi": float(hi),
        "shots": len(y),
        "shooters": len(shooters),
    }


# ------------------------------------------------------------------ figure 2


def _marker(archetype: str) -> Path:
    """The archetype's dot shape, scaled to a circle's area so size still reads as attempts alone."""
    style = MarkerStyle(MARKERS[archetype])
    path = style.get_path().transformed(style.get_transform())
    if MARKERS[archetype] == "o":
        return path
    x, y = path.vertices[:-1].T
    area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
    return path.transformed(Affine2D().scale((np.pi / 4 / area) ** 0.5))


def figure(g: pl.DataFrame) -> Image.Image:
    """Figure 2: Shot Quality against shot-making, one dot per graded player, sized by attempts and shaped by
    archetype; only players whose shot-making interval excludes zero are named: green above average, red
    below. `NAMED_BIG`, a rim big who gets good looks and makes them, is named in green too."""
    d = (
        g.filter(pl.col("attempts") >= MIN_ATTEMPTS)
        .select(
            player_name="name",
            quality=(pl.col("shotQuality") * 100).round(1),
            making=(pl.col("makingShrunk") * 100).round(1),
            attempts="attempts",
            archetype="archetype",
            above=pl.col("makingLo") > 0,
            below=pl.col("makingHi") < 0,
        )
        .to_pandas()
    )
    with no_show():
        fig, ax = scatter_plot.plot_scatter(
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
            plot_title="Who gets good looks, and who makes them.",
            figsize=(5.2, 3.6),
        )
    ax.title.set_fontsize(11)
    # shapes by archetype: the first two collections are every dot and the highlighted ones on top
    shape = {
        (x, y): _marker(a)
        for x, y, a in zip(d["quality"], d["making"], d["archetype"], strict=True)
    }
    for dots in ax.collections[:2]:
        dots.set_paths([shape[(x, y)] for x, y in dots.get_offsets()])
    old = ax.get_legend()
    handles, labels = ax.get_legend_handles_labels()
    handles += [Line2D([], [], ls="")] * 2 + [
        Line2D([], [], ls="", marker=m, mfc="white", mec="black", mew=0.5, ms=6)
        for m in MARKERS.values()
    ]
    labels += [" ", "Archetype:"] + [a.capitalize() for a in MARKERS]
    ax.legend(
        handles,
        labels,
        frameon=False,
        fontsize=old.get_texts()[0].get_fontsize(),
        labelcolor=old.get_texts()[0].get_color(),
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    # adjust_text leaves some names overlapping: the left one of each such pair ends at its dot instead
    names = [t for t in ax.texts if t.get_text() in set(d["player_name"])]
    renderer = fig.canvas.get_renderer()
    for a in names:
        for b in names:
            left_of = a.get_position()[0] < b.get_position()[0]
            box_a, box_b = (t.get_window_extent(renderer) for t in (a, b))
            if a is not b and left_of and box_a.overlaps(box_b):
                a.set_horizontalalignment("right")
    # one big in "good looks, made", recoloured in place and named in the others' style
    big = d[d["player_name"] == NAMED_BIG].iloc[0]
    dots = ax.collections[0]
    i = [tuple(o) for o in dots.get_offsets()].index((big["quality"], big["making"]))
    ax.scatter(
        big["quality"],
        big["making"],
        s=dots.get_sizes()[i],
        marker=_marker("rim big"),
        c=GREEN,
        edgecolor="white",
        lw=0.5,
        zorder=5,
    )
    ax.text(
        big["quality"],
        big["making"] + 0.5,
        big["player_name"],
        ha="center",
        color=names[0].get_color(),
        fontsize=names[0].get_fontsize(),
        fontweight="bold",
        path_effects=names[0].get_path_effects(),
        zorder=6,
    )
    return to_image(fig)

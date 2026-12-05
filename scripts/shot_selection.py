"""Shot selection: was each shot worth more than passing it up and playing on?

    selection = value of the shot - value of carrying on

- **Value of the shot**: SkillCorner's `shotQuality` x points, with the shooting-foul branch, plus what a
  possession scores after an attempt beyond that (offensive rebounds, putbacks).
- **Value of carrying on**: Goldman & Rao (2011), "Allocative and Dynamic Efficiency in NBA Decision Making"
  (MIT SSAC). V(s) is the mean points still scored by possessions alive with s seconds on the shot clock; a shot
  taken at s passes up V(s - 1), being a possession that is still alive one second later.

Every fitted piece (foul model, V(s), the after-shot constant) is fitted on the other nine games. Intervals
resample whole possessions and refit V(s) each time, so they cover both sides of the subtraction.

    uv run python scripts/shot_selection.py      -> figures/selection.png, tables printed
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kairoskit.court import CORNER_THREES
from kairoskit.features import ShotFeatures, xy
from kairoskit.load import Tracked, season

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "selection.png"
LAG = 1  # seconds: a shot passes up being a possession still alive this much later (Goldman & Rao)
DRAWS = 300  # bootstrap draws, resampling whole possessions
CLOCK_BINS = ["20–24", "16–20", "12–16", "8–12", "4–8", "0–4"]  # as the clock runs down
POINTS = pl.when("three").then(3).otherwise(2)
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"
#: Fewest shots a family or play needs to be drawn.
MIN_GROUP_SHOTS = 40


# ------------------------------------------------------------------ points and the clock


def scoring(t: Tracked) -> pl.DataFrame:
    """Every point scored: possessionId, frame, pts (made attempts and made free throws, never `ptsScored`)."""
    return pl.concat(
        [
            t.events("shots")
            .filter("outcome")
            .select("possessionId", frame="startFrame", pts=POINTS),
            t.events("free_throws")
            .filter("outcome")
            .select("possessionId", frame="startFrame", pts=pl.lit(1)),
        ]
    ).with_columns(pl.col("frame").cast(pl.Int64), pl.col("pts").cast(pl.Float64))


def remaining(rows: pl.DataFrame, points: pl.DataFrame) -> pl.DataFrame:
    """`rows` (possessionId, frame) with `rem`: the points their possession scores at or after `frame`."""
    r = rows.with_row_index("row")
    rem = (
        r.select("row", "possessionId", "frame")
        .join(points, on="possessionId", suffix="Scored")
        .filter(pl.col("frameScored") >= pl.col("frame"))
        .group_by("row")
        .agg(rem=pl.col("pts").sum())
    )
    return (
        r.join(rem, on="row", how="left")
        .with_columns(pl.col("rem").fill_null(0.0))
        .drop("row")
    )


def alive(t: Tracked, points: pl.DataFrame) -> pl.DataFrame:
    """One row per possession, chance and whole second of shot clock it was alive at, in play: gameId,
    possessionId, s, rem. A reset to 14 after an offensive rebound is a new chance, so a new pass through s."""
    frames = (
        t.ball.filter(
            "inPlay", pl.col("possessionId").is_not_null(), pl.col("shotClock") > 0
        )
        .select(
            "gameId",
            "possessionId",
            "chanceId",
            frame=pl.col("frameIdx").cast(pl.Int64),
            s=pl.col("shotClock").floor().cast(pl.Int32),
        )
        .collect()
    )
    first = frames.sort("frame").group_by("possessionId", "chanceId", "s").first()
    return remaining(first, points).select("gameId", "possessionId", "s", "rem")


# ------------------------------------------------------------------ value of carrying on


def carry_on_curves(
    a: pl.DataFrame, weight: dict[int, float] | None = None
) -> dict[int, np.ndarray]:
    """Per game, V(0..24) fitted on the other games' rows: the weighted mean of `rem` at each second, made
    increasing in s (more clock left is never worth less). `weight`: possessionId -> bootstrap multiplicity."""
    w = (
        np.ones(a.height)
        if weight is None
        else a["possessionId"].replace_strict(weight, default=0.0).to_numpy()
    )
    df = a.with_columns(w=pl.Series(w, dtype=pl.Float64)).filter(pl.col("w") > 0)
    cells = df.group_by("gameId", "s").agg(
        sw=pl.col("w").sum(), swr=(pl.col("w") * pl.col("rem")).sum()
    )
    curves = {}
    for k in a["gameId"].unique().to_list():
        other = (
            cells.filter(pl.col("gameId") != k)
            .group_by("s")
            .agg(pl.col("sw", "swr").sum())
            .sort("s")
        )
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        iso.fit(other["s"], other["swr"] / other["sw"], sample_weight=other["sw"])
        curves[k] = iso.predict(np.arange(25))
    return curves


def carry_on(shots: pl.DataFrame, curves: dict[int, np.ndarray]) -> np.ndarray:
    """V(s - LAG) for each shot, from its own game's held-out curve."""
    s = np.clip(np.floor(shots["clock"].to_numpy()) - LAG, 0, 24).astype(int)
    return np.array([curves[g][i] for g, i in zip(shots["gameId"].to_list(), s)])


# ------------------------------------------------------------------ value of the shot


def zone() -> pl.Expr:
    """rim / paint / mid-range / corner three / above-the-break three, from the shipped `region` and `three`."""
    return (
        pl.when(pl.col("region") == "ra")
        .then(pl.lit("rim"))
        .when(pl.col("region") == "key")
        .then(pl.lit("paint"))
        .when(~pl.col("three"))
        .then(pl.lit("mid-range"))
        .when(pl.col("region").is_in(CORNER_THREES))
        .then(pl.lit("corner three"))
        .otherwise(pl.lit("above-the-break three"))
    )


def foul_probability(shots: pl.DataFrame, labels: pl.DataFrame) -> np.ndarray:
    """P(the attempt is fouled) from its `ShotFeatures` labels (where, what kind, the contest, when), each game
    predicted by a logistic fitted on the other nine. A richer model (26 tracking features, the shooter's
    season foul rate) is within 0.003 log loss and moves no zone's selection value by more than 0.02 points."""
    fouled = labels.join(shots.select(shotId="id", fouled="fouled"), on="shotId")
    X, y, games, _ = xy(fouled.drop("outcome"), "fouled")
    p = np.empty(len(y))
    for k in np.unique(games):
        model = make_pipeline(
            SimpleImputer(), StandardScaler(), LogisticRegression(C=0.03, max_iter=5000)
        )
        p[games == k] = model.fit(X[games != k], y[games != k]).predict_proba(
            X[games == k]
        )[:, 1]
    print(
        f"foul model: {y.sum()} fouled of {len(y)} | held-out log loss {log_loss(y, p):.4f} "
        f"(league rate {log_loss(y, np.full(len(y), y.mean())):.4f}), AUC {roc_auc_score(y, p):.3f}"
    )
    return p


def shot_values(
    t: Tracked, shots: pl.DataFrame, labels: pl.DataFrame, points: pl.DataFrame
) -> pl.DataFrame:
    """`shots` with `shotValue` = (1 - pFoul)·q·pts + pFoul·fouledPoints + after, every piece held out by game."""
    linked_ft = (
        t.events("free_throws").filter(pl.col("shotId").is_not_null())["outcome"].mean()
    )
    and_one = t.events("shots").filter("fouled")["outcome"].mean()
    fouled_points = (
        and_one * (pl.col("pts") + linked_ft)
        + (1 - and_one) * pl.col("pts") * linked_ft
    )
    v = shots.with_columns(
        pFoul=pl.Series(foul_probability(shots, labels)),
        pts=POINTS,
        q=pl.col("shotQuality") / 100,
    )
    v = v.with_columns(
        own=(1 - pl.col("pFoul")) * pl.col("q") * pl.col("pts")
        + pl.col("pFoul") * fouled_points
    )
    # after: what a possession scores after an attempt beyond its own value, the other games' mean
    v = remaining(v.with_columns(frame=pl.col("startFrame").cast(pl.Int64)), points)
    beyond = v.group_by("gameId").agg(
        total=(pl.col("rem") - pl.col("own")).sum(), n=pl.len()
    )
    after = beyond.with_columns(
        after=(pl.col("total").sum() - pl.col("total"))
        / (pl.col("n").sum() - pl.col("n"))
    )
    print(
        f"fouled attempts: and-one {and_one:.3f}, FT% {linked_ft:.3f} | after an attempt "
        f"{after['after'].mean():+.3f} pts beyond its value"
    )
    return v.join(after.select("gameId", "after"), on="gameId").with_columns(
        shotValue=pl.col("own") + pl.col("after")
    )


# ------------------------------------------------------------------ the shots


def shots_at_release(t: Tracked) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every attempt with a quality, fouled misses included, with its zone and the shot clock the shooter
    had; and their `ShotFeatures` labels, which read that clock on the frame before the release when the
    shipped one already shows the 24 s reset."""
    attempts = t.shots.filter(pl.col("shotQuality").is_not_null())
    labels = ShotFeatures(t, attempts).table(
        "geometry", "shot_type", "contest", "tempo"
    )
    labels = labels.drop("period", "gameClock")  # when in the game says nothing here
    clock = labels.select(id="shotId", clock="shotClock")
    shots = attempts.join(clock, on="id").with_columns(
        zone=zone(),
        possession="possessionId",
        clockBin=pl.when(~(pl.col("clock") > 0))
        .then(pl.lit("clock off"))
        .otherwise(
            pl.col("clock")
            .cut([4, 8, 12, 16, 20], labels=CLOCK_BINS[::-1])
            .cast(pl.String)
        ),
    )
    return shots, labels


def plays(t: Tracked) -> pl.DataFrame:
    """`id`, `family` (exp6's five types of shot) and `play`: how the shooter got this shot, one per shot, the
    first that applies in this order: putback, transition, post-up, isolation, own drive, pick (as handler or
    as screener), off-ball screen, kick-out from the paint, other catch."""
    attempts = t.shots.filter(pl.col("shotQuality").is_not_null())
    ctx = ShotFeatures(t, attempts).table("context", "tempo")
    kind = pl.col("complexShotType")
    family = (
        pl.when(kind.is_in(["layup", "dunk", "tip", "lob"]))
        .then(pl.lit("rim finish"))
        .when(kind.is_in(["floater", "hook", "leaner", "postFadeaway"]))
        .then(pl.lit("floater, hook"))
        .when(pl.col("three") & pl.col("catchAndShoot").fill_null(False))
        .then(pl.lit("catch-and-shoot three"))
        .when(pl.col("three"))
        .then(pl.lit("pull-up three"))
        .when(kind.is_not_null() & (kind != "heave"))
        .then(pl.lit("two-point jumper"))
    )
    play = (
        pl.when(pl.col("chanceStart").is_in(["FGORB", "FTORB"]))
        .then(pl.lit("putback"))
        .when(pl.col("transition").fill_null(False))
        .then(pl.lit("transition"))
        .when(pl.col("postUp"))
        .then(pl.lit("post-up"))
        .when(pl.col("isolation"))
        .then(pl.lit("isolation"))
        .when(pl.col("shooterDrove"))
        .then(pl.lit("own drive"))
        .when(pl.col("shooterInPick") == "handler")
        .then(pl.lit("pick, handler"))
        .when(pl.col("shooterInPick") == "screener")
        .then(pl.lit("pick, roll or pop"))
        .when(pl.col("offScreen"))
        .then(pl.lit("off-ball screen"))
        .when(pl.col("kickOut"))
        .then(pl.lit("kick-out from the paint"))
        .when(pl.col("passDistance").is_not_null())
        .then(pl.lit("other catch"))
    )
    return ctx.join(
        attempts.select(
            shotId="id",
            complexShotType="complexShotType",
            three="three",
            catchAndShoot="catchAndShoot",
        ),
        on="shotId",
    ).select(id="shotId", family=family, play=play)


# ------------------------------------------------------------------ summaries


def summarise(shots: pl.DataFrame, a: pl.DataFrame, by: str) -> pl.DataFrame:
    """Per group: shots, the shot, carrying on, selection with its 95% interval (whole possessions resampled,
    V(s) refitted each draw), the share worth more than carrying on, and the make rate."""
    groups = shots[by].to_numpy()
    keys = [k for k in dict.fromkeys(groups)]
    possessions = np.unique(
        np.concatenate(
            [a["possessionId"].unique().to_numpy(), shots["possession"].to_numpy()]
        )
    )
    rng = np.random.default_rng(0)
    draws = {k: [] for k in keys}
    for _ in range(DRAWS):
        counts = np.bincount(
            rng.integers(len(possessions), size=len(possessions)),
            minlength=len(possessions),
        )
        weight = dict(zip(possessions.tolist(), counts.astype(float).tolist()))
        sel = shots["shotValue"].to_numpy() - carry_on(
            shots, carry_on_curves(a, weight)
        )
        w = shots["possession"].replace_strict(weight, default=0.0).to_numpy()
        for k in keys:
            m = (groups == k) & (w > 0)
            draws[k].append(np.average(sel[m], weights=w[m]) if m.any() else np.nan)
    rows = []
    for k in keys:
        d = shots.filter(pl.col(by) == k)
        rows.append(
            {
                by: k,
                "shots": d.height,
                "shot": d["shotValue"].mean(),
                "carryOn": d["carryOn"].mean(),
                "selection": d["selection"].mean(),
                "low": np.nanquantile(draws[k], 0.025),
                "high": np.nanquantile(draws[k], 0.975),
                "worthIt": (d["selection"] > 0).mean(),
                "made": d["outcome"].mean(),
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(3))


def _by_clock(ax, table: pl.DataFrame) -> None:
    """The shot taken against carrying on, by shot clock; the gap is the selection value."""
    t = table.filter(pl.col("clockBin").is_in(CLOCK_BINS)).sort(
        pl.col("clockBin").replace_strict({b: i for i, b in enumerate(CLOCK_BINS)})
    )
    xs = np.arange(t.height)
    ax.fill_between(xs, t["carryOn"], t["shot"], color=BLUE, alpha=0.12, linewidth=0)
    for column, color, name in (
        ("shot", BLUE, "the shot taken"),
        ("carryOn", ORANGE, "carrying on instead"),
    ):
        ax.plot(
            xs, t[column], color=color, lw=2, marker="o", ms=8, mec="white", label=name
        )
    for x, row in zip(xs, t.iter_rows(named=True)):
        ax.annotate(
            f"+{row['selection']:.2f}\n({row['low']:.2f}–{row['high']:.2f})",
            (x, (row["shot"] + row["carryOn"]) / 2),
            ha="center",
            va="center",
            fontsize=8,
            color=INK,
        )
        ax.annotate(
            f"{row['shots']} shots", (x, 0.55), ha="center", color=INK_2, fontsize=8
        )
    ax.set_xticks(xs, t["clockBin"])
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_xlabel("shot clock at release (s)", color=INK)
    ax.set_ylabel("expected points", color=INK)
    ax.set_ylim(0.5, 1.6)
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(
        "A. Late shots are worse shots, not worse choices",
        loc="left",
        fontsize=11,
        color=INK,
    )


def _by_play(ax, families: pl.DataFrame, plays: pl.DataFrame, overall: float) -> None:
    """Selection value with its 95% interval, per type of shot and per play, ranked within each block."""
    rows: list[tuple[str, dict | None]] = []
    for title, table, key in (
        ("type of shot", families, "family"),
        ("how the shot came", plays, "play"),
    ):
        rows.append((title, None))
        for r in (
            table.filter(pl.col("shots") >= MIN_GROUP_SHOTS)
            .sort("selection", descending=True)
            .iter_rows(named=True)
        ):
            rows.append((r[key], r))
    ys = np.arange(len(rows))[::-1]
    for y, (name, r) in zip(ys, rows):
        if r is None:
            ax.annotate(
                name.upper(),
                (0, y),
                xycoords=("axes fraction", "data"),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8,
                color=INK_2,
                fontweight="bold",
            )
            continue
        ax.plot([r["low"], r["high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(r["selection"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        ax.annotate(
            f"{r['selection']:+.2f}",
            (r["high"], y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )
    labels = [f"{n} ({r['shots']})" if r else "" for n, r in rows]
    ax.set_yticks(ys, labels, fontsize=9, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.axvline(overall, color=INK_2, lw=0.8, ls="--")
    ax.annotate(
        f"all shots {overall:+.2f}",
        (overall, ys[0] + 0.6),
        ha="center",
        fontsize=8,
        color=INK_2,
    )
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.2)
    ax.set_xlabel("selection value: the shot minus carrying on (points)", color=INK)
    ax.grid(axis="x", color=GRID)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("B. Shots off a pass pay most", loc="left", fontsize=11, color=INK)


def figure(
    by_clock: pl.DataFrame, families: pl.DataFrame, plays: pl.DataFrame, overall: float
) -> None:
    """Figure 1: (A) the shot against carrying on by shot clock; (B) selection value by type of shot and play."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55}
    )
    _by_clock(left, by_clock)
    _by_play(right, families, plays, overall)
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=150, bbox_inches="tight")


def selection_by_zone(t: Tracked) -> pl.DataFrame:
    """Figure 2 (A): the shot against carrying on, per zone, with its 95% interval (`summarise`): `zone`,
    `shots`, `selection`, `low`, `high`, in points per shot. Shots with a running clock, as in `main`."""
    points = scoring(t)
    a = alive(t, points)
    shots = shot_values(t, *shots_at_release(t), points).filter(pl.col("clock") > 0)
    shots = shots.with_columns(
        carryOn=pl.Series(carry_on(shots, carry_on_curves(a)))
    ).with_columns(selection=pl.col("shotValue") - pl.col("carryOn"))
    return summarise(shots, a, "zone")


def main() -> None:
    t = season().tracked
    points = scoring(t)
    a = alive(t, points)
    print(
        f"carrying on: {a.height:,} possession-seconds over {a['possessionId'].n_unique():,} possessions"
    )
    shots = shot_values(t, *shots_at_release(t), points)
    running = shots.filter(pl.col("clock") > 0)
    running = running.with_columns(
        carryOn=pl.Series(carry_on(running, carry_on_curves(a)))
    )
    running = running.with_columns(
        selection=pl.col("shotValue") - pl.col("carryOn")
    ).join(plays(t), on="id", how="left")
    print(
        f"{running.height} of {shots.height} shots with a running shot clock | shot {running['shotValue'].mean():.3f}, "
        f"carrying on {running['carryOn'].mean():.3f}, selection {running['selection'].mean():+.3f}; "
        f"{(running['selection'] > 0).mean():.1%} worth more than carrying on"
    )
    with pl.Config(tbl_cols=-1, tbl_width_chars=200, tbl_rows=-1):
        by_clock = summarise(running, a, "clockBin")
        print(
            by_clock.sort(
                pl.col("clockBin").replace_strict(
                    {b: i for i, b in enumerate(CLOCK_BINS)}
                )
            )
        )
        print(summarise(running, a, "zone").sort("selection"))
        print(
            summarise(
                running.with_columns(pl.col("contestLevel").fill_null("unknown")),
                a,
                "contestLevel",
            ).sort("selection")
        )
        by_family = summarise(running.drop_nulls("family"), a, "family")
        by_play = summarise(running.drop_nulls("play"), a, "play")
        print(by_family.sort("selection", descending=True))
        print(by_play.sort("selection", descending=True))
    figure(by_clock, by_family, by_play, float(running["selection"].mean()))
    print(f"figure: {FIGURE}")


if __name__ == "__main__":
    main()

"""§2 Which plays create good looks?

**Created** (`created`). A shot's quality beyond where it was taken:

    created = shotQuality - location baseline

The baseline is `shotQuality` predicted from the spot only (distance, depth, sideline offset, two or three),
held out by game. What is left is what the play bought there: an open look, a dunk instead of a contested
layup. Each shot is credited to the play it came from (`PLAY_RULES`), and placed on a ladder from teamwork to
one-on-one (`rungs`).

**Drives** (`drives`), followed to the first thing that ended their possession: a shot (at its quality, a
fouled one at the points it produced), free throws from a foul in the bonus, or a turnover; labelled by who
produced it, the driver (`finish`) or a teammate (`after a pass`). Half-court chances only.

**Quality looks** (`looks`): passes that set up a shot (SkillCorner's `assistOpp`), valued by the shot's
quality whether or not it went in. A quality look is one at least `QUALITY_LOOK` likely to go in; one the
shooter missed is a hidden assist.

Ten games: by play and by team, never by player. Intervals resample whole possessions.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from PIL import Image
from skillcornerviz.utils._fonts import load_shentox_fonts
from sklearn.ensemble import HistGradientBoostingRegressor

from kairoskit.features import ShotFeatures
from kairoskit.load import Season, Tracked
from kairoskit.window import FPS
from scripts.common import (
    GREEN,
    GREY,
    HAS_QUALITY,
    INK,
    POINTS,
    READABLE,
    RED,
    RIM_TYPES,
    bootstrap,
    gap,
    interval_dots,
    to_image,
)

#: Fewest shots a play needs to be read.
MIN_PLAY_SHOTS = 40
#: How the shooter got the shot; a shot takes the first rule that applies, in this order.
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
#: The `ShotFeatures` columns `PLAY_RULES` reads.
FLAGS = [
    "chanceStart",
    "transition",
    "postUp",
    "isolation",
    "shooterDrove",
    "shooterInPick",
    "offScreen",
    "kickOut",
    "passDistance",
]
#: The ladder from teamwork to one-on-one, top to bottom (`rungs`).
LADDER = [
    "2+ passes",
    "1 pass",
    "Own shot, 0-2 dribbles",
    "Own shot, 3-5 dribbles",
    "Own shot, 6+ dribbles",
]
#: A look is a quality look when its shot goes in at least this often (SkillCorner's `shotQuality`).
QUALITY_LOOK = 0.5
#: Longest gap, in seconds, between the pass before and the assisting pass (the assister's touch).
SECONDARY_WINDOW = 4.0
#: Short names for Figure 1.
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
#: A play is drawn in colour in Figure 1 when it creates or spends this much, in points per 100 shots.
CLEAR_EFFECT = 5


# ------------------------------------------------------------------ quality created beyond the spot


def play() -> pl.Expr:
    """The play of each shot: the first rule of `PLAY_RULES` that applies, `other` when none does."""
    expr = pl.lit("other")
    for name in reversed(PLAY_RULES):
        expr = pl.when(PLAY_RULES[name]).then(pl.lit(name)).otherwise(expr)
    return expr


def _location_baseline(df: pl.DataFrame) -> np.ndarray:
    """`q` predicted from where the shot was taken only, held out by game. Fitted on the probability scale,
    never the logit: averaging logits overshoots where quality is spread."""
    X = df.select("distance", "x", "absY", pl.col("three").cast(pl.Float64)).to_numpy()
    q, games = df["q"].to_numpy(), df["gameId"].to_numpy()
    held = np.empty(len(q))
    for g in np.unique(games):
        model = HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=30,
            random_state=0,
        )
        held[games == g] = model.fit(X[games != g], q[games != g]).predict(
            X[games == g]
        )
    return held


def created(s: Season) -> pl.DataFrame:
    """One row per box-score attempt with a `shotQuality`: `shotId`, `possessionId`, `gameId`, `offTeamId`,
    `defTeamId`, `pts`, `q`, `baseline` (held out by game), `created` (q - baseline), `createdPts` (x points),
    what the look was (`closestDefDist`, `open`, `catchAndShoot`, `rimFinish`) and its `play`."""
    t = s.tracked
    shots = t.shots.filter(HAS_QUALITY, ~pl.col("fouled") | pl.col("outcome"))
    flags = ShotFeatures(t, shots).table("context", "tempo").select("shotId", *FLAGS)
    shots = shots.join(flags, left_on="id", right_on="shotId", how="left").with_columns(
        x=pl.col("location").list.get(0),
        absY=pl.col("location").list.get(1).abs(),
        pts=POINTS,
        q=pl.col("shotQuality") / 100,
        play=play(),
    )
    return shots.with_columns(baseline=pl.Series(_location_baseline(shots))).select(
        shotId="id",
        possessionId="possessionId",
        gameId="gameId",
        offTeamId="offTeamId",
        defTeamId="defTeamId",
        pts="pts",
        q="q",
        baseline="baseline",
        created=pl.col("q") - pl.col("baseline"),
        createdPts=(pl.col("q") - pl.col("baseline")) * pl.col("pts"),
        closestDefDist="closestDefDist",
        open=pl.col("contestLevel").is_in(["open", "light"]),
        catchAndShoot=pl.col("catchAndShoot").fill_null(False),
        rimFinish=pl.col("complexShotType").is_in(RIM_TYPES),
        play="play",
    )


def location_r2(c: pl.DataFrame) -> float:
    """Share of `shotQuality`'s variance the spot alone explains (`created` rows), held out by game."""
    return float(1 - (c["created"] ** 2).sum() / ((c["q"] - c["q"].mean()) ** 2).sum())


def by_play(c: pl.DataFrame) -> pl.DataFrame:
    """Points created per shot by play, with 90% intervals, plays with `MIN_PLAY_SHOTS` or more."""
    return (
        bootstrap(c, "play", ["createdPts"])
        .filter(pl.col("shots") >= MIN_PLAY_SHOTS)
        .sort("createdPts", descending=True)
    )


def rungs(s: Season, c: pl.DataFrame) -> pl.DataFrame:
    """Each shot on the ladder from teamwork to one-on-one (`LADDER`): `shotId`, `possessionId`, `rung`,
    `createdPts`.

    Set up by a pass: SkillCorner's `assistOpp` (shot within 3 s of the catch); 2+ passes when the assister had
    caught a pass himself within `SECONDARY_WINDOW`. Otherwise the shooter's own shot, by `dribblesBefore`
    (0, 1 and 2 dribbles do not separate, so they are pooled). Putbacks and shots with no dribble count are
    left off."""
    t = s.tracked
    f = t.field_goal_attempts.select(
        shotId="id",
        assistOpp="assistOpp",
        dribbles="dribblesBefore",
        shooterId="shooterId",
        shotFrame=pl.col("startFrame").cast(pl.Int64),
    )
    d = c.join(f, on="shotId")
    looks = d.filter("assistOpp").select(
        "shotId", "possessionId", "shooterId", "shotFrame"
    )
    two = secondary(t, looks).select("shotId", two=pl.col("secondId").is_not_null())
    return (
        d.join(two, on="shotId", how="left")
        .with_columns(
            rung=pl.when(pl.col("play") == "putback")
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
        .drop_nulls("rung")
        .select("shotId", "possessionId", "rung", "createdPts")
    )


def by_rung(r: pl.DataFrame) -> pl.DataFrame:
    """Points created per shot on each rung of the ladder, top to bottom, with 90% intervals."""
    return bootstrap(r, "rung", ["createdPts"]).sort(
        pl.col("rung").replace_strict({n: i for i, n in enumerate(LADDER)})
    )


def pass_gap(r: pl.DataFrame) -> tuple[float, float, float]:
    """Points created per shot set up by a pass minus per shot the shooter made alone, with its 90% interval."""
    passed = pl.col("rung").is_in(LADDER[:2])
    return gap(r, "createdPts", passed, ~passed)


# ------------------------------------------------------------------ drives, followed to their ending


def _endings(t: Tracked) -> pl.DataFrame:
    """Every possession-ending event: `possessionId`, `frame`, `kind` (shot, free throws, turnover),
    `playerId` (the shooter, else null), `value` (points, expected for a clean shot)."""
    ft = (
        t.events("free_throws")
        .group_by("foulId")
        .agg(ftPts=pl.col("outcome").cast(pl.Int64).sum())
    )
    made = pl.col("outcome").cast(pl.Int64) * POINTS
    shots = t.shots.join(ft, on="foulId", how="left").select(
        "possessionId",
        frame="startFrame",
        kind=pl.lit("shot"),
        playerId="shooterId",
        value=pl.when("fouled")
        .then(made + pl.col("ftPts").fill_null(0))
        .when(HAS_QUALITY)
        .then(pl.col("shotQuality") / 100 * POINTS)
        .otherwise(made)
        .cast(pl.Float64),
    )
    bonus = (
        t.events("fouls")
        .filter(~pl.col("shooting"))
        .join(ft, left_on="id", right_on="foulId", how="inner")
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
        e.with_columns(
            pl.col("frame").cast(pl.Int64), pl.col("playerId").cast(pl.Int32)
        )
        for e in (shots, bonus, turnovers)
    )


def drives(s: Season) -> pl.DataFrame:
    """Every half-court drive (no transition, no putback) followed to the first ending of its possession at or
    after its start: `driveId`, `possessionId`, `branch` (finish, after a pass, free throws, turnover),
    `value`. Drives with no ending (end of period) are left out."""
    t = s.tracked
    half_court = t.events("chances").filter(
        ~pl.col("transition").fill_null(False),
        ~pl.col("startType").is_in(["FGORB", "FTORB"]),
    )["id"]
    d = (
        t.events("drives")
        .filter(pl.col("chanceId").is_in(half_court.implode()))
        .select(
            driveId="id",
            possessionId="possessionId",
            start=pl.col("startFrame").cast(pl.Int64),
            driverId="ballhandlerId",
        )
    )
    first = (
        d.join(_endings(t), on="possessionId")
        .filter(pl.col("frame") >= pl.col("start"))
        .sort("frame")
        .group_by("driveId")
        .first()
    )
    return first.with_columns(
        branch=pl.when(pl.col("kind") != "shot")
        .then(pl.col("kind"))
        .when(pl.col("playerId") == pl.col("driverId"))
        .then(pl.lit("finish"))
        .otherwise(pl.lit("after a pass"))
    ).select("driveId", "possessionId", "branch", "value")


# ------------------------------------------------------------------ quality looks


def secondary(t: Tracked, looks: pl.DataFrame) -> pl.DataFrame:
    """Each look's assisting pass and the pass before it: `shotId`, `assisterId`, `assistFrom` / `assistTo`
    (where the assisting pass was thrown and caught, attack-normalised [x, y]), `assistStart` (its frame),
    `secondId` (the passer before, else null), `beforeFrom` / `beforeTo`, `beforeStart` and `gap` (seconds
    from the pass before to the assisting pass). `looks`: `shotId`, `possessionId`, `shooterId`, `shotFrame`.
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


def looks(s: Season) -> dict[str, int]:
    """Box-score attempts set up by a pass, with a quality: `looks`, `assists`, `quality` (at least
    `QUALITY_LOOK` likely to go in) and `hidden` (quality looks the shooter missed)."""
    d = s.tracked.field_goal_attempts.filter(pl.col("assistOpp"), HAS_QUALITY)
    quality = d.filter(pl.col("shotQuality") / 100 >= QUALITY_LOOK)
    return {
        "looks": d.height,
        "assists": int(d["assisted"].sum()),
        "quality": quality.height,
        "hidden": quality.filter(~pl.col("outcome")).height,
    }


# ------------------------------------------------------------------ figure 1


def figure(plays: pl.DataFrame, ladder: pl.DataFrame) -> Image.Image:
    """Figure 1, one bar chart in points per 100 shots of quality created beyond the spot, in two groups of
    rows on one axis: by play (`by_play`; green clearly creates, red clearly spends), then along the ladder
    from teamwork to one-on-one (`by_rung`; green above zero, red below)."""
    by_play = plays.select(
        name=pl.col("play").replace_strict(PLAY_NAMES, default=pl.col("play")),
        value=(pl.col("createdPts") * 100).round(0),
    ).sort("value", descending=True)
    by_rung = dict(
        ladder.select("rung", value=(pl.col("createdPts") * 100).round(0)).rows()
    )
    groups = [
        (
            "How the shot was created",
            [
                (
                    n,
                    v,
                    GREEN if v >= CLEAR_EFFECT else RED if v <= -CLEAR_EFFECT else GREY,
                )
                for n, v in by_play.rows()
            ],
        ),
        (
            "Passes before the shot, or the shooter's dribbles",
            [(n, by_rung[n], GREEN if by_rung[n] > 0 else RED) for n in LADDER],
        ),
    ]
    load_shentox_fonts()
    plt.rcParams["font.family"] = "Shentox"
    rows = sum(len(items) + 1.6 for _, items in groups)
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * rows + 0.6))
    y, ticks, labels, bold = 0.0, [], [], []
    for title, items in groups:
        ax.annotate(
            title,
            (0, y),
            xycoords=("axes fraction", "data"),
            xytext=(-150, 0),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
            va="center",
        )
        y += 1
        for name, v, colour in items:
            ax.barh(y, v, color=colour, height=0.72)
            ax.text(
                v + (0.5 if v >= 0 else -0.5),
                y,
                f"{v:+.0f}" if v else "+0",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=7.5,
                color=INK,
            )
            ticks.append(y)
            labels.append(name)
            bold.append(colour != GREY)
            y += 1
        y += 0.6
    ax.set_yticks(ticks, labels, fontsize=7.5)
    for label, b in zip(ax.get_yticklabels(), bold, strict=True):
        label.set_fontweight("bold" if b else "normal")
    ax.invert_yaxis()
    ax.set_ylim(y - 0.6, -0.8)
    ax.set_xlim(-17, 14)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel(
        "Quality created beyond the spot (points per 100 shots)",
        fontsize=8,
        fontweight="bold",
        color=INK,
    )
    ax.tick_params(axis="x", labelsize=7.5)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(
        "Passes create good shots. Isolations are costly.",
        fontsize=11,
        fontweight="bold",
        color=INK,
        loc="left",
        x=-0.47,
    )
    return to_image(fig)


@plt.rc_context(READABLE)
def chain_figure(r: pl.DataFrame, d: pl.DataFrame, n: dict[str, int]) -> Figure:
    """The pass, three ways. (A) quality created per 100 shots set up by a pass and created alone (`rungs`);
    (B) points per half-court drive by who finished it (`drives`); (C) passes that set up a shot, the assists
    among them, and the good looks the box score never counted (`looks`). Intervals are 90%."""
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(10, 9.5), gridspec_kw={"hspace": 0.9})

    kind = (
        pl.when(pl.col("rung").is_in(LADDER[:2]))
        .then(pl.lit("pass"))
        .otherwise(pl.lit("alone"))
    )
    p = bootstrap(r.with_columns(kind=kind), "kind", ["createdPts"]).sort(
        "kind", descending=True
    )
    est, lo, hi = pass_gap(r)
    interval_dots(
        a,
        ["Set up by a pass", "Created alone"],
        p["createdPts"] * 100,
        p["createdPtsLo"] * 100,
        p["createdPtsHi"] * 100,
        [GREEN, RED],
    )
    a.axvline(0, color=INK, linewidth=0.8)
    a.set_xlabel("quality created beyond the spot, per 100 shots", color=INK)
    a.set_title(
        f"A. A pass adds {est * 100:.0f} per 100 shots (90%: {lo * 100:.0f} to {hi * 100:.0f})"
    )

    v = bootstrap(
        d.filter(pl.col("branch").is_in(["after a pass", "finish"])),
        "branch",
        ["value"],
    )
    est, lo, hi = gap(
        d, "value", pl.col("branch") == "after a pass", pl.col("branch") == "finish"
    )
    interval_dots(
        b,
        ["Teammate shoots after a pass", "Driver finishes"],
        v["value"],
        v["valueLo"],
        v["valueHi"],
        [GREEN, "#8c8c88"],
        "{:.2f}",
    )
    b.set_xlabel("points per drive", color=INK)
    b.set_title(
        f"B. Drives pay through the pass: {est * 100:+.0f} per 100 drives (90%: {lo * 100:.0f} to {hi * 100:.0f})"
    )

    labels = [
        "Passes that set up a shot",
        "Became assists",
        "Good looks (50%+)",
        "Good looks missed",
    ]
    counts = [n["looks"], n["assists"], n["quality"], n["hidden"]]
    y = list(range(len(labels)))[::-1]
    c.barh(y, counts, color=[GREY, GREY, GREY, GREEN], height=0.6)
    for yi, k in zip(y, counts):
        c.text(k + 12, yi, str(k), va="center", color=INK)
    c.set_yticks(y, labels, color=INK)
    c.tick_params(axis="y", length=0)
    c.set_xlim(0, max(counts) * 1.15)
    c.spines[["top", "right", "left"]].set_visible(False)
    c.set_xlabel("passes", color=INK)
    c.set_title(f"C. {n['hidden']} good looks never counted as assists")
    return fig

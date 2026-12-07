"""§3 Was it the right shot? When to shoot, and who should.

**When** (`selection`). After Goldman & Rao (2011), "Allocative and Dynamic Efficiency in NBA Decision Making"
(MIT SSAC):

    selection = value of the shot - value of carrying on

- *Value of the shot*: SkillCorner's `shotQuality` x points, with the shooting-foul branch, plus what a
  possession scores after an attempt beyond that (offensive rebounds, putbacks).
- *Value of carrying on*: V(s), the mean points still scored by possessions alive with s seconds on the shot
  clock; a shot taken at s passes up V(s - 1), a possession still alive one second later.

Every fitted piece (foul model, V(s), the after-shot constant) is fitted on the other nine games; intervals
resample whole possessions and refit V(s) each time.

**Who** (`allocation`, `season_allocation`). After Sandholtz, Mortensen & Bornn, "Chuckers" (MIT SSAC 2019):
points are lost when a worse shooter takes a look a better teammate could have taken. Shot-making per zone
family (rim, other two, three) comes from the season aggregates, shrunk by the real spread in that family.

- *Tracked games, per shot*: each attempt against the four teammates on the floor at its release, the same look
  valued with each one's shot-making; points lost = best teammate in the shot's family - shooter, floored at 0.
- *Season, per team*: in each family, attempts per 100 possessions reassigned so the best shot-maker gets the
  highest rate; lineup points lost per 100 team possessions,
  LPL = Σ_j w_j · points · making_j · (rate the j-th best shot-maker should have - rate j has),
  w_j = 5 · possessions_j / Σ possessions.
"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kairoskit.court import in_restricted_area, is_three
from kairoskit.features import ShotFeatures, xy
from kairoskit.load import Season, Tracked
from kairoskit.window import orient
from scripts.common import (
    GREEN,
    GREY,
    HAS_QUALITY,
    INK,
    POINTS,
    canonical,
    per_player,
    resample,
    zone,
)
from scripts.quality import (
    CONTESTS,
    JOINT,
    TYPES,
    ZONES,
    count_column,
    season_model,
    with_unknown,
)

LAG = 1  # seconds: a shot passes up being a possession still alive this much later (Goldman & Rao)
DRAWS = 300  # bootstrap draws (V(s) is refitted in each)
CLOCK_BINS = ["20–24", "16–20", "12–16", "8–12", "4–8", "0–4"]  # as the clock runs down
FAMILIES = {
    "rim": ["restricted_area"],
    "two": ["paint_non_ra", "mid_range"],
    "three": ["corner_3", "above_break_3"],
}
FAMILY_POINTS = {"rim": 2, "two": 2, "three": 3}
#: Fewest season attempts in a family for a player to enter that family's spread estimate.
MIN_FAMILY_ATTEMPTS = 30
#: Fewest possessions on a team for a player to enter its season allocation (about four games' worth).
MIN_POSSESSIONS = 200


# ------------------------------------------------------------------ when: the value of carrying on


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


# ------------------------------------------------------------------ when: the value of the shot


def foul_probability(shots: pl.DataFrame, labels: pl.DataFrame) -> np.ndarray:
    """P(the attempt is fouled) from its `ShotFeatures` labels (where, what kind, the contest, when), each game
    predicted by a logistic fitted on the other nine."""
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
    ).with_columns(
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
    return v.join(after.select("gameId", "after"), on="gameId").with_columns(
        shotValue=pl.col("own") + pl.col("after")
    )


def shot_zone() -> pl.Expr:
    """Figure 2 (A)'s five zones: rim, paint, mid-range (every other two), corner three, above-the-break three
    (every other three)."""
    z = zone()
    return (
        pl.when(z == "restricted_area")
        .then(pl.lit("rim"))
        .when(z == "paint_non_ra")
        .then(pl.lit("paint"))
        .when(~pl.col("three"))
        .then(pl.lit("mid-range"))
        .when(z == "corner_3")
        .then(pl.lit("corner three"))
        .otherwise(pl.lit("above-the-break three"))
    )


def shots_at_release(t: Tracked) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every attempt with a quality, fouled misses included, with its zone and the shot clock the shooter had;
    and their `ShotFeatures` labels, which read that clock on the frame before the release when the shipped
    one already shows the 24 s reset."""
    attempts = t.shots.filter(HAS_QUALITY)
    labels = ShotFeatures(t, attempts).table(
        "geometry", "shot_type", "contest", "tempo"
    )
    labels = labels.drop("period", "gameClock")  # when in the game says nothing here
    clock = labels.select(id="shotId", clock="shotClock")
    shots = attempts.join(clock, on="id").with_columns(
        zone=shot_zone(),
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


def selection(t: Tracked) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every attempt with a quality and a running shot clock, with `shotValue`, `carryOn` and `selection`
    (points); and the possession-seconds V(s) is fitted on, for `summarise`."""
    points = scoring(t)
    a = alive(t, points)
    shots = shot_values(t, *shots_at_release(t), points).filter(pl.col("clock") > 0)
    shots = shots.with_columns(
        carryOn=pl.Series(carry_on(shots, carry_on_curves(a)))
    ).with_columns(selection=pl.col("shotValue") - pl.col("carryOn"))
    return shots, a


def summarise(shots: pl.DataFrame, a: pl.DataFrame, by: str) -> pl.DataFrame:
    """Per group of `by`: shots, the shot, carrying on, selection with its 95% interval (whole possessions
    resampled, V(s) refitted each draw), the share worth more than carrying on, and the make rate."""
    groups = shots[by].to_numpy()
    keys = list(dict.fromkeys(groups))
    possessions = np.unique(
        np.concatenate(
            [a["possessionId"].unique().to_numpy(), shots["possession"].to_numpy()]
        )
    )
    draws = {k: [] for k in keys}
    for counts in resample(len(possessions), DRAWS):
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
    out = pl.DataFrame(rows).with_columns(pl.col(pl.Float64).round(3))
    if by == "clockBin":
        out = out.filter(pl.col(by).is_in(CLOCK_BINS)).sort(
            pl.col(by).replace_strict({b: i for i, b in enumerate(CLOCK_BINS)})
        )
    return out


# ------------------------------------------------------------------ who: shot-making per zone family


def family_making(s: Season) -> pl.DataFrame:
    """Shot-making per player per zone family: `pid`, `family`, `attempts`, `making` (raw), `makingShrunk`
    (posterior mean) and `makingSd` (posterior sd).

    Expected makes in a family: its zones' levels α (distance at the zone's tracked mean), plus the player's
    mean contest and type effect per attempt, and the joint effects per two or per three. The aggregates never
    say which zone a contest fell in, so contest and type effects are spread evenly over the attempts."""
    counts = (
        ["attempts", "two_attempts", "three_attempts"]
        + [f"zone_{z}_{m}" for z in ZONES for m in ("attempts", "mades")]
        + [f"cl_{c}_attempts" for c in CONTESTS]
        + [f"cst_{t}_attempts" for t in TYPES]
        + [f"{j}_attempts" for j in JOINT]
    )
    p = with_unknown(
        per_player(s, s.aggregates.shots, counts).filter(pl.col("attempts") > 0)
    )
    model = season_model(s)
    effects = model.effects
    # zone_mean holds every effect's mean, distance included, so α + zone_mean is the zone's season FG%; the
    # contest and type part is added per player below, so only the distance part stays with the zone
    tracked = s.tracked.field_goal_attempts.filter(HAS_QUALITY).with_columns(
        zone=zone()
    )
    mean_distance = dict(
        tracked.group_by("zone").agg(pl.col("distance").mean()).iter_rows()
    )
    level = {
        z: p[f"zone_{z}_mades"].sum() / max(p[f"zone_{z}_attempts"].sum(), 1)
        - model.zone_mean[z]
        + effects[("distance", "ft")] * mean_distance.get(z, 0.0)
        for z in ZONES
    }
    shared = pl.sum_horizontal(
        pl.col(count_column(c, v)) * g
        for (c, v), g in effects.items()
        if c in ("contest", "type")
    ) / pl.col("attempts")
    joint = {j: effects[("joint", j)] for j in JOINT}
    per_two = (
        pl.col("cns_two_attempts") * joint["cns_two"]
        + pl.col("contested_two_attempts") * joint["contested_two"]
    ) / pl.col("two_attempts")
    per_three = (
        pl.col("cns_three_attempts") * joint["cns_three"]
        + pl.col("contested_three_attempts") * joint["contested_three"]
    ) / pl.col("three_attempts")

    rows = []
    for family, zones in FAMILIES.items():
        extra = (per_three if family == "three" else per_two).fill_nan(0).fill_null(0)
        att = pl.sum_horizontal(f"zone_{z}_attempts" for z in zones)
        f = p.with_columns(
            att=att,
            made=pl.sum_horizontal(f"zone_{z}_mades" for z in zones),
            exp=pl.sum_horizontal(
                pl.col(f"zone_{z}_attempts") * level[z] for z in zones
            )
            + att * (shared + extra),
        ).filter(pl.col("att") > 0)
        norm = (f["made"].sum() - f["exp"].sum()) / f["att"].sum()
        f = f.with_columns(
            making=(pl.col("made") - pl.col("exp")) / pl.col("att") - norm,
            q=pl.col("exp") / pl.col("att"),
        )
        g = f.filter(pl.col("att") >= MIN_FAMILY_ATTEMPTS)
        noise = float((g["q"] * (1 - g["q"]) / g["att"]).mean())
        real = max(float(g["making"].var()) - noise, 1e-6)
        prior = float((g["q"] * (1 - g["q"])).mean()) / real
        shrink = pl.col("att") / (pl.col("att") + prior)
        rows.append(
            f.select(
                "pid",
                family=pl.lit(family),
                attempts="att",
                making="making",
                makingShrunk=pl.col("making") * shrink,
                makingSd=(real * (1 - shrink)) ** 0.5,
            )
        )
    return pl.concat(rows)


def draw(making: pl.DataFrame, rng: np.random.Generator | None) -> pl.DataFrame:
    """`pid`, `family`, `m`: the posterior mean, or one draw from the posterior."""
    m = making["makingShrunk"].to_numpy()
    if rng is not None:
        m = m + making["makingSd"].to_numpy() * rng.standard_normal(len(m))
    return making.select("pid", "family").with_columns(m=pl.Series(m))


# ------------------------------------------------------------------ who: tracked games, per shot


def shots_with_floor(s: Season) -> pl.DataFrame:
    """Every tracked box-score attempt with a `shotQuality` and a zone family, one row per attacker on the
    floor at the release: `shotId`, `possessionId`, `shotTeam`, `family`, `pts`, `q`, `pid`, `isShooter`,
    `teammateFamily` (the family the attacker stood in). Shots without exactly five attackers are dropped."""
    t = s.tracked
    shots = (
        t.field_goal_attempts.filter(HAS_QUALITY)
        .with_columns(
            family=zone().replace_strict(
                {z: f for f, zs in FAMILIES.items() for z in zs}, default=None
            )
        )
        .filter(pl.col("family").is_not_null())
        .select(
            shotId="id",
            gameId="gameId",
            period="period",
            frameIdx=pl.col("startFrame").cast(pl.Int32),
            possessionId="possessionId",
            shotTeam="offTeamId",
            shooterId="shooterId",
            family="family",
            pts=POINTS,
            q=pl.col("shotQuality") / 100,
        )
    )
    keys = shots.select("gameId", "period", "frameIdx", "shotTeam").unique()
    frames = (
        t.tracking.join(keys.lazy(), on=["gameId", "period", "frameIdx"])
        .filter(pl.col("teamId") == pl.col("shotTeam"))
        .with_columns(
            offTeamId=pl.col("shotTeam")
        )  # the shot's team wins at possession edges
        .select("gameId", "period", "frameIdx", "offTeamId", "playerId", "x", "y")
    )
    floor = (
        orient(frames, t.signs)
        .with_columns(
            teammateFamily=pl.when(in_restricted_area(pl.col("x"), pl.col("y")))
            .then(pl.lit("rim"))
            .when(is_three(pl.col("x"), pl.col("y")))
            .then(pl.lit("three"))
            .otherwise(pl.lit("two"))
        )
        .select("gameId", "period", "frameIdx", "playerId", "teammateFamily")
        .collect()
    )
    rows = (
        shots.join(floor, on=["gameId", "period", "frameIdx"])
        .with_columns(isShooter=pl.col("playerId") == pl.col("shooterId"))
        .join(canonical(s), on="playerId", how="left")
        .with_columns(pid=pl.coalesce("pid", "playerId"))
    )
    ok = (
        rows.group_by("shotId")
        .agg(n=pl.len(), shooters=pl.col("isShooter").sum())
        .filter(pl.col("n") == 5, pl.col("shooters") == 1)["shotId"]
    )
    return rows.filter(pl.col("shotId").is_in(ok.implode()))


def per_shot(rows: pl.DataFrame, m: pl.DataFrame) -> pl.DataFrame:
    """One row per shot: `lostSame` (points lost to the best teammate standing in the shot's family),
    `rank` (1 = best of the five for this look), `floor` (the five `playerId`s, best first). A player with no
    season attempts in the family is the league."""
    v = rows.join(m, on=["pid", "family"], how="left").with_columns(
        value=(pl.col("q") + pl.col("m").fill_null(0.0)).clip(0, 1) * pl.col("pts")
    )
    return (
        v.group_by("shotId", "possessionId", "shotTeam", "family")
        .agg(
            shooter=pl.col("value").filter("isShooter").first(),
            bestSame=pl.col("value")
            .filter(~pl.col("isShooter"), pl.col("teammateFamily") == pl.col("family"))
            .max(),
            rank=pl.col("value")
            .rank(descending=True, method="average")
            .filter("isShooter")
            .first(),
            floor=pl.col("playerId").sort_by("value", descending=True),
        )
        .with_columns(
            lostSame=(pl.col("bestSame") - pl.col("shooter"))
            .clip(lower_bound=0)
            .fill_null(0.0)
        )
    )


def allocation(s: Season, making: pl.DataFrame) -> dict[str, float]:
    """Points lost per 100 tracked shots to the best teammate in the shot's family, same look: `lost` at the
    posterior means, with a 90% interval (`lo`, `hi`) that resamples possessions and draws shot-making. Drawn
    shot-making is noisier than its mean, and the best of four noisy teammates inflates every loss, so the
    draws give the spread only, recentred on the estimate."""
    rows = shots_with_floor(s)
    point = per_shot(rows, draw(making, None))
    possessions = point["possessionId"].unique().sort()
    rng = np.random.default_rng(0)
    means = []
    for counts in resample(len(possessions), DRAWS):
        d = per_shot(rows, draw(making, rng)).join(
            pl.DataFrame({"possessionId": possessions, "w": counts.astype(float)}),
            on="possessionId",
        )
        means.append((d["lostSame"] * d["w"]).sum() / d["w"].sum() * 100)
    lost = float(point["lostSame"].mean() * 100)
    lo, hi = np.quantile(means, [0.05, 0.95]) - np.mean(means)
    return {"shots": point.height, "lost": lost, "lo": lost + lo, "hi": lost + hi}


# ------------------------------------------------------------------ who: season, per team


def team_lpl(s: Season, m: pl.DataFrame) -> pl.DataFrame:
    """Lineup points lost per 100 team possessions per team, `teamId`, `team`, `lpl`, from shot-making `m`
    (`draw`), players with `MIN_POSSESSIONS` on the team."""
    rows = (
        s.aggregates.shots.filter(pl.col("team_name") != "total")
        .join(canonical(s, "player_id"), on="player_id", how="left")
        .with_columns(pid=pl.coalesce("pid", "player_id"))
        .filter(pl.col("possessions_played") >= MIN_POSSESSIONS)
    )
    out = []
    for family, zones in FAMILIES.items():
        f = (
            rows.select(
                "pid",
                teamId="team_id",
                team="team_name",
                poss="possessions_played",
                att=pl.sum_horizontal(f"zone_{z}_attempts" for z in zones),
            )
            .join(
                m.filter(pl.col("family") == family).drop("family"),
                on="pid",
                how="left",
            )
            .with_columns(
                m=pl.col("m").fill_null(0.0),
                rate=pl.col("att") / pl.col("poss") * 100,
                w=5 * pl.col("poss") / pl.col("poss").sum().over("teamId"),
            )
            # the j-th best shot-maker gets the j-th highest rate
            .with_columns(
                makingRank=pl.col("m").rank("ordinal", descending=True).over("teamId")
            )
        )
        ranked = (
            f.select("teamId", "rate")
            .sort("teamId", pl.col("rate"), descending=[False, True])
            .with_columns(
                makingRank=pl.int_range(1, pl.len() + 1).over("teamId").cast(pl.UInt32)
            )
            .rename({"rate": "optimalRate"})
        )
        out.append(
            f.join(ranked, on=["teamId", "makingRank"]).with_columns(
                plc=pl.col("w")
                * FAMILY_POINTS[family]
                * pl.col("m")
                * (pl.col("optimalRate") - pl.col("rate"))
            )
        )
    return (
        pl.concat(out)
        .group_by("teamId", "team")
        .agg(lpl=pl.col("plc").sum())
        .sort("teamId")
    )


def season_allocation(
    s: Season, making: pl.DataFrame, draws: int = DRAWS
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Each team's LPL per 100 possessions (`team_lpl`, at the posterior means), and the league mean with a 90%
    interval from shot-making drawn from its posterior (recentred, as the best of noisy rankings inflates every
    loss): `lpl`, `lo`, `hi`."""
    teams = team_lpl(s, draw(making, None))
    lpl = float(teams["lpl"].mean())
    rng = np.random.default_rng(1)
    means = np.array(
        [team_lpl(s, draw(making, rng))["lpl"].mean() for _ in range(draws)]
    )
    lo, hi = np.quantile(means, [0.05, 0.95]) - means.mean()
    return teams, {"lpl": lpl, "lo": lpl + lo, "hi": lpl + hi}


def who_figure(
    plays: pl.DataFrame,
    lost: dict[str, float],
    teams: pl.DataFrame,
    season: dict[str, float],
) -> Figure:
    """Who shoots, against how the shot was made. (A) in points per 100 shots: the gap between the best and the
    worst play (`creation.by_play`) and what choosing the best shooter would gain (`allocation`); (B) each team's
    season points lost to allocation per 100 possessions, the league mean dashed (`season_allocation`)."""
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1.1]}
    )
    spread = float(plays["createdPts"].max() - plays["createdPts"].min()) * 100
    labels = ["Best play vs worst play", "Choosing the best shooter"]
    a.barh([1, 0], [spread, lost["lost"]], color=[GREEN, GREY], height=0.55)
    a.errorbar(
        lost["lost"],
        0,
        xerr=[[lost["lost"] - lost["lo"]], [lost["hi"] - lost["lost"]]],
        color=INK,
        capsize=3,
    )
    for yi, v in ((1, spread), (0, lost["hi"])):
        a.text(
            v + 0.5,
            yi,
            f"{spread:.0f}" if yi else f"{lost['lost']:.1f}",
            va="center",
            fontsize=9,
            color=INK,
        )
    a.set_yticks([1, 0], labels, color=INK)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, spread * 1.15)
    a.spines[["top", "right", "left"]].set_visible(False)
    a.set_xlabel("points per 100 shots", color=INK)
    a.set_title(
        f"A. How the shot is made matters {spread / lost['lost']:.0f}x more than who takes it",
        loc="left",
    )

    t = teams.sort("lpl")
    b.barh(t["team"], t["lpl"], color=GREY, height=0.7)
    b.axvline(season["lpl"], color=INK, linestyle="--", linewidth=1)
    b.text(
        season["lpl"],
        len(t) - 0.2,
        f" league {season['lpl']:.2f}",
        fontsize=9,
        color=INK,
        va="bottom",
    )
    b.tick_params(axis="y", length=0, labelsize=8)
    b.spines[["top", "right", "left"]].set_visible(False)
    b.set_xlabel("season points lost to allocation, per 100 possessions", color=INK)
    b.set_title(
        f"B. Season: {season['lpl']:.2f} per 100 possessions (90%: {season['lo']:.2f} to {season['hi']:.2f})",
        loc="left",
    )
    return fig

"""Points lost to shot allocation: did the right player take the shot?

After Sandholtz, Mortensen & Bornn, "Chuckers" (MIT SSAC 2019): a team loses points when a worse shooter takes
shots a better teammate could have taken. Shot-making comes from the season aggregates (`shooting_grades`),
per zone family (rim, other two, three), shrunk by the real spread between players in that family.

**Tracked games, per shot.** Each attempt is compared with the four teammates on the floor at its release, so
the lineup is observed, not estimated:

    shooter's value   = (shotQuality + shooter's shot-making in the shot's family) x points
    teammate's value  = (shotQuality + teammate's shot-making there) x points    (same look, other shooter)
    points lost       = best teammate's value - shooter's value, floored at 0

Two bounds: the best of the four wherever they stood (an upper bound: the defence would adjust, Skinner, "The
price of anarchy in basketball", 2010), and only teammates standing in the shot's family at the release. The
yardstick is random allocation, the shooter drawn at random from the five. Intervals resample whole
possessions and draw each player's shot-making from its uncertainty.

**Season, per team** (Chuckers' lineup points lost, per team-season since the aggregates carry no lineups):
in each family, each player's attempts per 100 of their possessions are reassigned so the best shot-maker
gets the highest rate, the second best the second highest, and so on. Points lost per 100 team possessions:

    LPL = Σ_j w_j · points · making_j · (rate the j-th best shot-maker should have - rate j has)

w_j = 5 · possessions_j / Σ possessions: each player's share of the team's floor time. Players who rarely
shared the floor are compared all the same: a limit of the data, not a finding.

    uv run python -m scripts.points_lost
"""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import polars as pl

from kairoskit.court import in_restricted_area, is_three
from kairoskit.load import Season, season
from kairoskit.window import orient
from scripts.shooting_grades import (
    CONTESTS,
    JOINT,
    TYPES,
    ZONES,
    _zone,
    count_column,
    per_player,
    quality_effects,
)
from scripts.shot_selection import plays

FAMILIES = {
    "rim": ["restricted_area"],
    "two": ["paint_non_ra", "mid_range"],
    "three": ["corner_3", "above_break_3"],
}
POINTS = {"rim": 2, "two": 2, "three": 3}
#: Fewest season attempts in a family for a player to enter that family's spread estimate.
MIN_FAMILY_ATTEMPTS = 30
#: Fewest possessions on a team for a player to enter its season allocation (about four games' worth).
MIN_POSSESSIONS = 200
#: Fewest tracked shots a play type needs to be read.
MIN_PLAY_SHOTS = 40
DRAWS = 300


# ------------------------------------------------------------------ shot-making per family


def family_making(s: Season) -> pl.DataFrame:
    """Shot-making per player per zone family: `pid`, `family`, `attempts`, `making` (raw), `makingShrunk`
    (posterior mean) and `makingSd` (posterior sd).

    Expected makes in a family: its zones' levels α (as in `grades`, distance at the zone's tracked mean),
    plus the player's mean contest and type effect per attempt, and the joint effects per two or per three.
    The aggregates never say which zone a contest fell in, so contest and type effects are spread evenly
    over the player's attempts: an approximation the overall grade does not need.
    """
    counts = (
        ["attempts", "two_attempts", "three_attempts"]
        + [f"zone_{z}_{m}" for z in ZONES for m in ("attempts", "mades")]
        + [f"cl_{c}_attempts" for c in CONTESTS]
        + [f"cst_{t}_attempts" for t in TYPES]
        + [f"{j}_attempts" for j in JOINT]
    )
    p = (
        per_player(s, s.aggregates.shots, counts)
        .filter(pl.col("attempts") > 0)
        .with_columns(
            cl_unknown_attempts=pl.col("attempts")
            - pl.sum_horizontal(f"cl_{c}_attempts" for c in CONTESTS),
            cst_unknown_attempts=pl.col("attempts")
            - pl.sum_horizontal(f"cst_{t}_attempts" for t in TYPES),
        )
    )
    effects, zone_mean = quality_effects(s)
    # zone_mean holds the mean of every effect, distance included, so α + zone_mean is the zone's season FG%;
    # the contest and type part is added per player below, so only the distance part stays with the zone
    tracked = s.tracked.field_goal_attempts.filter(
        pl.col("shotQuality").is_not_null()
    ).with_columns(zone=pl.col("region").map_elements(_zone, return_dtype=pl.String))
    mean_distance = dict(
        tracked.group_by("zone").agg(pl.col("distance").mean()).iter_rows()
    )
    slope = effects[("distance", "ft")]
    level = {
        z: p[f"zone_{z}_mades"].sum() / max(p[f"zone_{z}_attempts"].sum(), 1)
        - zone_mean[z]
        + slope * mean_distance.get(z, 0.0)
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
        print(
            f"  {family:5s} {g.height:3d} players with {MIN_FAMILY_ATTEMPTS}+: spread {g['making'].std():.3f}, "
            f"noise {np.sqrt(noise):.3f}, real {np.sqrt(real):.3f}, prior {prior:.0f} attempts"
        )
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


def _draw(making: pl.DataFrame, rng: np.random.Generator | None) -> pl.DataFrame:
    """`pid`, `family`, `m`: the posterior mean, or one draw from the posterior."""
    m = making["makingShrunk"].to_numpy()
    if rng is not None:
        m = m + making["makingSd"].to_numpy() * rng.standard_normal(len(m))
    return making.select("pid", "family").with_columns(m=pl.Series(m))


# ------------------------------------------------------------------ tracked games, per shot


def shots_with_floor(s: Season) -> pl.DataFrame:
    """Every tracked box-score attempt with a `shotQuality` and a zone family, one row per attacker on the
    floor at the release: `shotId`, `possessionId`, `shotTeam`, `family`, `pts`, `q`, `pid`, `isShooter`,
    `teammateFamily` (the family the attacker stood in). Shots without exactly five attackers are dropped."""
    t = s.tracked
    shots = (
        t.field_goal_attempts.filter(pl.col("shotQuality").is_not_null())
        .with_columns(zone=pl.col("region").map_elements(_zone, return_dtype=pl.String))
        .with_columns(
            family=pl.col("zone").replace_strict(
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
            pts=pl.when("three").then(3).otherwise(2),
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
    canonical = s.players.select("playerId", pid=pl.coalesce("canonicalId", "playerId"))
    rows = (
        shots.join(floor, on=["gameId", "period", "frameIdx"])
        .with_columns(isShooter=pl.col("playerId") == pl.col("shooterId"))
        .join(canonical, on="playerId", how="left")
        .with_columns(pid=pl.coalesce("pid", "playerId"))
    )
    ok = (
        rows.group_by("shotId")
        .agg(n=pl.len(), shooters=pl.col("isShooter").sum())
        .filter(pl.col("n") == 5, pl.col("shooters") == 1)["shotId"]
    )
    return rows.filter(pl.col("shotId").is_in(ok.implode()))


def per_shot(rows: pl.DataFrame, m: pl.DataFrame) -> pl.DataFrame:
    """One row per shot: `lostAny`, `lostSame`, `lostRandom` (points), `best` (the shooter was the best of the
    five for this look), `rank` (1 = best), `floor` (the five `playerId`s, best first). A player with no season attempts in the family is the league."""
    v = rows.join(m, on=["pid", "family"], how="left").with_columns(
        value=(pl.col("q") + pl.col("m").fill_null(0.0)).clip(0, 1) * pl.col("pts")
    )
    mate = ~pl.col("isShooter")
    return (
        v.group_by("shotId", "possessionId", "shotTeam", "family")
        .agg(
            shooter=pl.col("value").filter("isShooter").first(),
            bestAny=pl.col("value").filter(mate).max(),
            bestSame=pl.col("value")
            .filter(mate, pl.col("teammateFamily") == pl.col("family"))
            .max(),
            # random allocation: expected loss if the shooter were drawn at random from the five; for each
            # possible shooter the loss is (best of the others - them)+, which averages to best - mean
            lostRandom=pl.col("value").max() - pl.col("value").mean(),
            rank=pl.col("value")
            .rank(descending=True, method="average")
            .filter("isShooter")
            .first(),
            floor=pl.col("playerId").sort_by("value", descending=True),
        )
        .with_columns(
            lostAny=(pl.col("bestAny") - pl.col("shooter")).clip(lower_bound=0),
            lostSame=(pl.col("bestSame") - pl.col("shooter"))
            .clip(lower_bound=0)
            .fill_null(0.0),
            best=pl.col("rank") <= 1.5,
        )
    )


def summary(
    shots: pl.DataFrame, by: list[str], weight: str | None = None
) -> pl.DataFrame:
    """Per 100 shots, by `by` (empty: overall); `weight` resamples (a column of draw counts)."""
    w = pl.col(weight) if weight else pl.lit(1.0).repeat_by(pl.len()).explode()

    def mean(e: pl.Expr) -> pl.Expr:
        return (e * w).sum() / w.sum()

    aggs = {
        "shots": w.sum(),
        "lostAny": mean(pl.col("lostAny")) * 100,
        "lostSame": mean(pl.col("lostSame")) * 100,
        "lostRandom": mean(pl.col("lostRandom")) * 100,
        "saved": mean(pl.col("lostRandom") - pl.col("lostAny")) * 100,
        "best": mean(pl.col("best").cast(pl.Float64)),
    }
    return shots.group_by(by).agg(**aggs) if by else shots.select(**aggs)


def tracked_allocation(s: Season, making: pl.DataFrame) -> pl.DataFrame:
    """Print the tracked-games tables, overall, by family and by play type; return each team's points lost."""
    rows = shots_with_floor(s)
    play = plays(s.tracked).select(shotId="id", play="play")
    print(
        f"\n{rows['shotId'].n_unique():,} attempts with the shooter and four teammates on the floor; teammates "
        f"with season attempts in the shot's family: "
        f"{rows.filter(~pl.col('isShooter')).join(making, on=['pid', 'family'], how='left')['attempts'].is_not_null().mean():.0%}"
    )
    point = (
        per_shot(rows, _draw(making, None))
        .join(play, on="shotId", how="left")
        .with_columns(pl.col("play").fill_null("other"))
    )

    # draws: resample possessions and draw shot-making from its posterior, together
    rng = np.random.default_rng(0)
    possessions = point["possessionId"].unique().sort()
    tables: dict[str, list[pl.DataFrame]] = {"": [], "family": [], "play": []}
    for _ in range(DRAWS):
        counts = np.bincount(
            rng.integers(0, len(possessions), len(possessions)),
            minlength=len(possessions),
        )
        weights = pl.DataFrame({"possessionId": possessions, "w": counts.astype(float)})
        d = (
            per_shot(rows, _draw(making, rng))
            .join(play, on="shotId", how="left")
            .with_columns(pl.col("play").fill_null("other"))
            .join(weights, on="possessionId")
        )
        for by, drawn in tables.items():
            drawn.append(summary(d, [by] if by else [], "w"))

    def with_intervals(by: str) -> pl.DataFrame:
        """The estimate at the posterior means, with the draws' 90% spread around it. Drawn shot-making is
        noisier than its mean, and the best of four noisy teammates inflates every loss, so the draws are
        used for their spread only, recentred on the estimate."""
        keys = [by] if by else []
        est = summary(point, keys)
        draws = pl.concat(tables[by])
        q = draws.group_by(keys or pl.lit(0).alias("_")).agg(
            *[
                (pl.col(c).quantile(x) - pl.col(c).mean()).alias(f"{c}{tag}")
                for c in ("lostSame", "saved")
                for x, tag in ((0.05, "Lo"), (0.95, "Hi"))
            ]
        )
        out = est.join(q, on=keys, how="left") if keys else est.hstack(q.drop("_"))
        return out.with_columns(
            pl.col(f"{c}{tag}") + pl.col(c)
            for c in ("lostSame", "saved")
            for tag in ("Lo", "Hi")
        )

    pl.Config.set_tbl_cols(12)
    pl.Config.set_float_precision(2)
    print(
        "\nPoints lost per 100 shots, against the best teammate on the floor (same look). 90% intervals resample "
        "possessions and draw shot-making:"
    )
    print(with_intervals(""))
    print("\nBy zone family:")
    print(with_intervals("family").sort("family"))
    print(f"\nBy how the shot came (plays with {MIN_PLAY_SHOTS}+ shots):")
    print(
        with_intervals("play")
        .filter(pl.col("shots") >= MIN_PLAY_SHOTS)
        .sort("lostSame", descending=True)
    )
    return summary(point, ["shotTeam"]).select(
        teamId="shotTeam", trackedShots="shots", trackedLost="lostSame"
    )


# ------------------------------------------------------------------ season, per team


def season_allocation(
    s: Season, m: pl.DataFrame, min_possessions: int = MIN_POSSESSIONS
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chuckers per team-season: (`teams`: LPL per 100 team possessions per family and in all; `players`:
    each player's part, with `rateChange` the change in attempts per 100 possessions asked of them). `m`: shot-making
    per player and family (`_draw`); players with `min_possessions` on the team."""
    canonical = s.players.select(
        player_id="playerId", pid=pl.coalesce("canonicalId", "playerId")
    )
    rows = (
        s.aggregates.shots.filter(pl.col("team_name") != "total")
        .join(canonical, on="player_id", how="left")
        .with_columns(pid=pl.coalesce("pid", "player_id"))
        .filter(pl.col("possessions_played") >= min_possessions)
    )
    names = s.players.select(pid="playerId", name="name")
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
                makingRank=pl.col("m").rank("ordinal", descending=True).over("teamId"),
            )
        )
        ranked_rates = (
            f.select("teamId", "rate")
            .sort("teamId", pl.col("rate"), descending=[False, True])
            .with_columns(
                makingRank=pl.int_range(1, pl.len() + 1).over("teamId").cast(pl.UInt32)
            )
            .rename({"rate": "optimalRate"})
        )
        f = f.join(ranked_rates, on=["teamId", "makingRank"]).with_columns(
            family=pl.lit(family),
            # each player's part of LPL; Chuckers' PLC sign (under- or over-use) is the sign of the rate change,
            # since shot-making here is centred on the league, not a FG% level
            plc=pl.col("w")
            * POINTS[family]
            * pl.col("m")
            * (pl.col("optimalRate") - pl.col("rate")),
            rateChange=pl.col("optimalRate") - pl.col("rate"),
        )
        out.append(f)
    players = pl.concat(out).join(names, on="pid", how="left")
    teams = (
        players.group_by("teamId", "team")
        .agg(
            *[
                pl.col("plc").filter(pl.col("family") == fam).sum().alias(fam)
                for fam in FAMILIES
            ],
            lpl=pl.col("plc").sum(),
        )
        .sort("lpl", descending=True)
    )
    return teams, players


def flagged(players: pl.DataFrame, n: int = 8) -> dict[str, pl.DataFrame]:
    """The players behind the most LPL, split by whether the allocation asks them to shoot less (`over`) or
    more (`under`), points-weighted over the families."""
    per_player = players.group_by("pid", "name", "team").agg(
        lost=pl.col("plc").sum(),
        **{
            f"{fam}Change": pl.col("rateChange").filter(pl.col("family") == fam).first()
            for fam in FAMILIES
        },
    )
    use = pl.sum_horizontal(
        pl.col(f"{fam}Change").fill_null(0) * POINTS[fam] for fam in FAMILIES
    )
    per_player = per_player.with_columns(
        use=pl.when(use < 0).then(pl.lit("over")).otherwise(pl.lit("under"))
    )
    return {
        side: per_player.filter(pl.col("use") == side)
        .sort("lost", descending=True)
        .head(n)
        for side in ("over", "under")
    }


def print_season(s: Season, making: pl.DataFrame, tracked: pl.DataFrame) -> None:
    """The season tables: team LPL with intervals (shot-making drawn from its posterior; recentred, as the
    best of noisy rankings inflates every loss), the players behind it, and the sensitivity to the floor on
    possessions."""
    teams, players = season_allocation(s, _draw(making, None))
    rng = np.random.default_rng(1)
    draws = pl.concat(
        [
            season_allocation(s, _draw(making, rng))[0].select("teamId", "lpl")
            for _ in range(DRAWS)
        ]
    )
    spread = draws.group_by("teamId").agg(
        lo=pl.col("lpl").quantile(0.05) - pl.col("lpl").mean(),
        hi=pl.col("lpl").quantile(0.95) - pl.col("lpl").mean(),
    )
    teams = (
        teams.join(spread, on="teamId")
        .with_columns(
            lplLo=pl.col("lpl") + pl.col("lo"), lplHi=pl.col("lpl") + pl.col("hi")
        )
        .drop("lo", "hi")
        .sort("lpl", descending=True)
    )
    league = draws.group_by((pl.int_range(pl.len()) // teams.height).alias("draw")).agg(
        pl.col("lpl").mean()
    )
    lo, hi = (league["lpl"].quantile(x) - league["lpl"].mean() for x in (0.05, 0.95))
    print(
        f"\nSeason, lineup points lost per 100 team possessions (Chuckers, per team; players with "
        f"{MIN_POSSESSIONS}+ possessions on the team; 90% intervals draw shot-making):"
    )
    pl.Config.set_tbl_rows(20)
    print(teams)
    mean = teams["lpl"].mean()
    print(
        f"league mean {mean:.2f} (90%: {mean + lo:.2f} to {mean + hi:.2f}) per 100 possessions "
        f"(rim {teams['rim'].mean():.2f}, two {teams['two'].mean():.2f}, three {teams['three'].mean():.2f})"
    )
    ranked = teams.sort("lpl")
    print(
        f"best and worst team: {ranked['team'][0]} {ranked['lpl'][0]:.2f} ({ranked['lplLo'][0]:.2f} to "
        f"{ranked['lplHi'][0]:.2f}), {ranked['team'][-1]} {ranked['lpl'][-1]:.2f} ({ranked['lplLo'][-1]:.2f} to "
        f"{ranked['lplHi'][-1]:.2f})"
    )

    main_flags = flagged(players)
    print(
        "\nLargest parts of LPL (points per 100 team possessions) and the change in each player's attempts per 100"
        " possessions the allocation asks for, by family (negative: shoot less):"
    )
    for side in ("over", "under"):
        print(main_flags[side])

    print("\nSensitivity to the floor on possessions:")
    for floor in (100, 200, 400):
        t, p = season_allocation(s, _draw(making, None), floor)
        f = flagged(p, 5)
        kept = {
            side: len(set(f[side]["pid"]) & set(main_flags[side].head(5)["pid"]))
            for side in ("over", "under")
        }
        print(
            f"  {floor:3d}+ possessions: {p['pid'].n_unique():3d} players, league LPL {t['lpl'].mean():.2f}; "
            f"top-5 over-used kept {kept['over']}/5, under-used {kept['under']}/5"
        )

    check = tracked.join(teams.select("teamId", "lpl"), on="teamId")
    rho = check.select(pl.corr("trackedLost", "lpl", method="spearman")).item()
    print(
        f"\nTracked points lost (same family) against season LPL, {check.height} teams with 1-2 tracked games "
        f"each: Spearman {rho:.2f}"
    )


def main() -> None:
    s = season()
    print("Shot-making per zone family, season aggregates:")
    making = family_making(s)
    tracked = tracked_allocation(s, making)
    print_season(s, making, tracked)


if __name__ == "__main__":
    main()

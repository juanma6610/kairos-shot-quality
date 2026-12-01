"""Precompute what the coaching interface reads: `cache/app/*.parquet`.

    uv run python -m app.build                 # every table, into $kairoskit_CACHE/app
    uv run python -m app.build --only shots    # one table
    uv run python -m app.build --force         # rebuild tables that exist

The app never touches tracking: each view reads one or two of the tables below,
built once here from `kairoskit`. Every number a view shows is in a column of these.

| table | one row per |
|---|---|
| `games` / `teams` | tracked game / team |
| `shots` | field-goal attempt with a location |
| `archetypes` | player: exp3's shooter archetype, refitted from the aggregates |
| `teamstats` | team per game: box-score rates and rim/midrange shooting |
| `typicals` | court zone: medians the Shot view compares against |
| `quarters` | team per game per period: quality taken and allowed |
| `timeline` | event, with a plain `label` |
| `score` | made shot or free throw: the team, its points and the frame it lands |
| `chances` | chance: clock, points, phase runs, alignment segments, actions |
| `frames/{gameId}` | player per frame at `PLAYBACK_HZ`, oriented |
| `release` | player per shot at the release, with motion and time to the shooter |
| `similar` | set: its `SIMILAR_K` nearest sets by `set_distances` |

The archetype fit needs scikit-learn (the `analysis` group); the library
does not import it. Tables are independent except as noted in `TABLES`, so
`--only` rebuilds one without the rest.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import polars as pl

from kairoskit.court import COURT_ZONES
from kairoskit.features import ShotFeatures
from kairoskit.load import Season, Tracked, season
from kairoskit.models.control import Control
from kairoskit.models.kinematics import K_VELOCITY
from kairoskit.models.matchups import Matchups
from kairoskit.models.playbook import (
    ACTION_TABLES,
    Playbook,
    action_sequences,
    set_distances,
)
from kairoskit.models.space import court_zone
from kairoskit.teamstats import box_score
from kairoskit.teamstats import ratings as team_ratings
from kairoskit.window import orient

log = logging.getLogger("app.build")

#: Playback rate of `frames`, in frames a second: every second tracking frame.
PLAYBACK_HZ = 12.5
_PLAYBACK_STEP = 2
#: Fewest shots a zone needs for its own typicals; below it, the zone takes the
#: medians over every shot.
MIN_ZONE_SHOTS = 20
#: exp3's shooter archetypes: players with this many season attempts (226; 176
#: have 100+), drive rates shrunk toward the league's by this many pseudo-drives,
#: and a tied Gaussian mixture of 4 on 4 principal components (BIC flat 4 to 5,
#: k = 4 the more stable, bootstrap ARI 0.79 vs 0.72).
ARCHETYPE_MIN_ATTEMPTS = 50
ARCHETYPE_PRIOR = 10
ARCHETYPE_K = ARCHETYPE_PCS = 4
#: Nearest sets kept per set in `similar`.
SIMILAR_K = 5

#: The columns `frames` keeps, in order.
FRAME_COLUMNS = (
    "possessionId",
    "chanceId",
    "period",
    "frameIdx",
    "gameClock",
    "shotClock",
    "inPlay",
    "offTeamId",
    "teamId",
    "playerId",
    "jersey",
    "x",
    "y",
    "ballX",
    "ballY",
    "ballZ",
    "ballHandlerId",
    "guardingId",
)
#: Per event table, the column naming the event's second participant, tried in
#: order: the screener of a pick, the receiver of a pass, the defender closest
#: to a shot. The timeline's `playerId` is the first.
_PARTNERS: dict[str, tuple[str, ...]] = {
    "picks": ("screenerId",),
    "handoffs": ("receiverId", "ballhandlerId"),
    "off_ball_screens": ("screenerId",),
    "passes": ("receiverId",),
    "closeouts": ("ballhandlerDefId",),
    "shots": ("closestDefId",),
    "fouls": ("fouledId",),
    "turnovers": ("stealerId",),
}
#: Per event table, the columns a `label` reads and the label.
_LABELS: dict[str, tuple[tuple[str, ...], pl.Expr]] = {
    "picks": (
        ("locationType", "bhrDefType"),
        pl.concat_str(
            ["locationType", "bhrDefType"], separator=" · ", ignore_nulls=True
        ),
    ),
    "drives": (("endType",), pl.col("endType")),
    "passes": (
        ("complete",),
        pl.when("complete").then(pl.lit("complete")).otherwise(pl.lit("incomplete")),
    ),
    "shots": (
        ("outcome", "three"),
        pl.when("outcome").then(pl.lit("made ")).otherwise(pl.lit("missed "))
        + pl.when("three").then(pl.lit("3")).otherwise(pl.lit("2")),
    ),
    "free_throws": (
        ("outcome",),
        pl.when("outcome").then(pl.lit("made")).otherwise(pl.lit("missed")),
    ),
    "rebounds": (
        ("defensive",),
        pl.when("defensive").then(pl.lit("defensive")).otherwise(pl.lit("offensive")),
    ),
}


@dataclass
class Build:
    """One build: the season, the handles the tables share, and where they go.

    `features` and `plays` are built once and shared: `ShotFeatures` reads four
    seconds of tracking before every shot, and `Playbook` decodes every set of
    every game; both are minutes of work.
    """

    season: Season
    out: Path
    players: pl.DataFrame = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        self.players = self.season.players.select("playerId", "name")

    @property
    def handle(self) -> Tracked:
        return self.season.tracked

    @cached_property
    def features(self) -> ShotFeatures:
        return ShotFeatures(self.handle)

    @cached_property
    def plays(self) -> Playbook:
        return Playbook(orient(self.handle.tracking, self.handle.signs))

    @cached_property
    def sets(self) -> pl.DataFrame:
        return self.plays.sets().collect()

    def path(self, table: str) -> Path:
        return self.out / f"{table}.parquet"

    def read(self, table: str) -> pl.DataFrame:
        """A table built earlier in this run, or in an earlier one."""
        if not self.path(table).exists():
            raise FileNotFoundError(f"{table} is not built yet; build it first")
        return pl.read_parquet(self.path(table))

    # ------------------------------------------------------------------ games

    def games(self) -> pl.DataFrame:
        """`games.parquet` from the cache: teams, names, scores, date."""
        return self.season.games.sort("dateTime")

    def teams(self) -> pl.DataFrame:
        """One row per team: `teamId`, `name`."""
        g = self.season.games
        return (
            pl.concat(
                [
                    g.select(teamId="homeTeamId", name="homeTeamName"),
                    g.select(teamId="awayTeamId", name="awayTeamName"),
                ]
            )
            .unique("teamId")
            .sort("teamId")
        )

    def players_by_game(self) -> pl.DataFrame:
        """The rosters: one row per player per game, `gameId`, `teamId`, `playerId`,
        `jersey`, `name`, so a court can label every player."""
        return (
            pl.read_parquet(self.season.cache.rosters())
            .select(
                "gameId",
                "teamId",
                "playerId",
                jersey=pl.col("jersey").cast(pl.String),
                name="name",
            )
            .sort("gameId", "teamId", "playerId")
        )

    # ------------------------------------------------------------- archetypes

    def archetypes(self) -> pl.DataFrame:
        """exp3's shooter archetypes, refitted: `playerId`, `archetype`,
        `confidence`. Style shares from the 293-game aggregates (where, how and
        how often a player shoots, drives and runs picks, no efficiency), PCA to
        `ARCHETYPE_PCS`, a tied Gaussian mixture of `ARCHETYPE_K`, named by
        profile. Players under `ARCHETYPE_MIN_ATTEMPTS` are `low volume`."""
        from sklearn.decomposition import PCA
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        agg = self.season.aggregates
        canonical = self.season.players.select(player_id="playerId", pid="canonicalId")

        def per_player(table: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
            # `total` rows (traded players) would count a player twice.
            return (
                table.filter(pl.col("team_name") != "total")
                .join(canonical, on="player_id", how="left")
                .with_columns(pid=pl.coalesce("pid", "player_id"))
                .group_by("pid")
                .agg(pl.col(columns).sum())
            )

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
        shots = agg.shots.with_columns(
            distanceSum=pl.col("avg_attempts_distance") * pl.col("attempts")
        )
        table = (
            per_player(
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
                per_player(
                    agg.drives, ["total_drives", "blowby_count", *ends.values()]
                ),
                on="pid",
                how="left",
            )
            .join(
                per_player(agg.picks, ["handler_total_picks", "screener_total_picks"]),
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
        X = StandardScaler().fit_transform(style.to_numpy())
        Z = PCA(ARCHETYPE_PCS, random_state=0).fit_transform(X)
        gmm = GaussianMixture(
            ARCHETYPE_K, covariance_type="tied", n_init=10, random_state=0
        ).fit(Z)
        probs = gmm.predict_proba(Z)
        labels = probs.argmax(1)
        # Names follow the profile, not the cluster number, so they survive a refit.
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
            self.season.players.select(
                "playerId", pid=pl.coalesce("canonicalId", "playerId")
            )
            .join(fitted, on="pid", how="left")
            .with_columns(pl.col("archetype").fill_null("low volume"))
            .select("playerId", "archetype", "confidence")
            .sort("playerId")
        )

    # ------------------------------------------------------------------ shots

    def shots(self) -> pl.DataFrame:
        """Every located field-goal attempt with what the Game and Shot views show.

        Where (`x`, `y`, `zone`, `three`), who (`shooterId`, `shooterName`,
        `offTeamId`, `defTeamId`), when (`period`, `gameClock`, `shotClock`, the
        latter read the frame before a reset as `ShotFeatures.tempo` does), the
        result (`outcome`, `points`: field-goal points, free throws left out),
        SkillCorner's `shotQuality` as P(make), how it was taken (`complexShotType`,
        `dribblesBefore`, `releaseTime` on the ball, the last `passerId` and
        `passerName`, `assisted` only on makes); and the
        defence at the release from tracking: `closestDist` in feet,
        `closestDefId` and `closestDefTime`, the defender quickest to the shooter
        by `time_to_reach`, and `pressureMax`, the strongest NBA pressure on the
        shooter. The tracking columns are null when the release is not in play
        or has no decoded matchups.
        """
        f = self.features
        loc = pl.col("location")
        x, y = loc.list.get(0), loc.list.get(1)
        base = f.shots.select(
            shotId="id",
            gameId="gameId",
            period="period",
            startFrame="startFrame",
            gameClock="startGameClock",
            possessionId="possessionId",
            chanceId="chanceId",
            offTeamId="offTeamId",
            defTeamId="defTeamId",
            shooterId="shooterId",
            x=x,
            y=y,
            zone=court_zone(x, y).cast(pl.String),
            three="three",
            outcome="outcome",
            shotType="shotType",
            complexShotType="complexShotType",
            dribblesBefore="dribblesBefore",
            releaseTime="releaseTime",
            assisted="assisted",
            passerId="passerId",
            contestLevel="contestLevel",
            shotQuality=pl.col("shotQuality") / 100,
        ).with_columns(
            points=pl.when(~pl.col("outcome"))
            .then(0)
            .when("three")
            .then(3)
            .otherwise(2)
            .cast(pl.Int8),
        )
        # The defender quickest to the shooter. `_defence` is one row per defender
        # per shot with `time` by `time_to_reach`; a candidate to make public.
        closest = (
            f._defence.sort("shotId", "time")
            .group_by("shotId", maintain_order=True)
            .first()
            .select("shotId", closestDefId="playerId", closestDefTime="time")
        )
        in_play = self.handle.ball.select(
            "gameId", "period", startFrame="frameIdx", inPlay="inPlay"
        ).collect()
        return (
            base.join(
                self.players.select(shooterId="playerId", shooterName="name"),
                on="shooterId",
                how="left",
            )
            .join(
                self.players.select(passerId="playerId", passerName="name"),
                on="passerId",
                how="left",
            )
            .join(in_play, on=["gameId", "period", "startFrame"], how="left")
            .join(f.tempo.select("shotId", "shotClock"), on="shotId", how="left")
            .join(
                f.pressure.select("shotId", "closestDist", "pressureMax"),
                on="shotId",
                how="left",
            )
            .join(closest, on="shotId", how="left")
            .sort("gameId", "period", "startFrame")
        )

    def teamstats(self) -> pl.DataFrame:
        """Per-team per-game box-score ratings and rim/midrange shooting, with
        `rating` / `oppRating` (points per 100 possessions scored / allowed),
        `net` and `pace` (possessions per 40 minutes)."""
        ratings = team_ratings(box_score(self.handle))
        location = pl.col("location")
        zone_shots = self.handle.field_goal_attempts.select(
            "gameId",
            teamId="offTeamId",
            zone=court_zone(location.list.get(0), location.list.get(1)).cast(pl.String),
            outcome="outcome",
        )
        midrange = pl.col("zone").is_in(
            tuple(zone for zone in COURT_ZONES if zone.endswith("two"))
        )
        zones = zone_shots.group_by("gameId", "teamId").agg(
            rimFgm=pl.when(pl.col("zone") == "ra")
            .then(pl.col("outcome").cast(pl.UInt32))
            .otherwise(0)
            .sum(),
            rimFga=(pl.col("zone") == "ra").sum(),
            midrangeFgm=pl.when(midrange)
            .then(pl.col("outcome").cast(pl.UInt32))
            .otherwise(0)
            .sum(),
            midrangeFga=midrange.sum(),
        )
        return (
            ratings.join(zones, on=["gameId", "teamId"], how="left")
            .with_columns(
                rimPct=pl.col("rimFgm") / pl.col("rimFga"),
                midrangePct=pl.col("midrangeFgm") / pl.col("midrangeFga"),
            )
            .select(
                "gameId",
                "teamId",
                "fgm",
                "fga",
                "fgPct",
                "fg3m",
                "fg3a",
                "fg3Pct",
                "rimFgm",
                "rimFga",
                "efg",
                "tovPct",
                "orbPct",
                "ftRate",
                "rimPct",
                "midrangeFgm",
                "midrangeFga",
                "midrangePct",
                "rating",
                "oppRating",
                "net",
                "pace",
            )
            .sort("gameId", "teamId")
        )

    def typicals(self) -> pl.DataFrame:
        """What the Shot view compares against: medians per zone over every shot.

        One row per `COURT_ZONES` zone plus `all`: `shots`, `closestDefTime`,
        `pressureMax`, `shotClock`, `shotQuality`. A zone with fewer than
        `MIN_ZONE_SHOTS` takes the `all` medians and is marked `pooled`.
        """
        shots = self.read("shots")
        cols = ["closestDefTime", "pressureMax", "shotClock", "shotQuality"]
        medians = [pl.col(c).median() for c in cols]
        overall = shots.select(*medians, zone=pl.lit("all"), shots=pl.len())
        zones = (
            pl.DataFrame({"zone": list(COURT_ZONES)})
            .join(
                shots.group_by("zone").agg(*medians, shots=pl.len()),
                on="zone",
                how="left",
            )
            .with_columns(pl.col("shots").fill_null(0))
        )
        pooled = pl.col("shots") < MIN_ZONE_SHOTS
        filled = zones.with_columns(
            *[
                pl.when(pooled)
                .then(pl.lit(overall[c][0]))
                .otherwise(pl.col(c))
                .alias(c)
                for c in cols
            ],
            pooled=pooled,
        )
        order = ["zone", "shots", *cols, "pooled"]
        return pl.concat(
            [
                filled.select(order),
                overall.with_columns(pooled=pl.lit(False)).select(order),
            ]
        )

    def quarters(self) -> pl.DataFrame:
        """Quality taken and allowed, per team per game per period, for the Game
        view's line: `taken`, `allowed` (mean `shotQuality`), `takenShots`,
        `allowedShots`, and `typical`, the mean over every shot of that period in
        every game."""
        shots = self.read("shots").filter(pl.col("shotQuality").is_not_null())
        taken = shots.group_by("gameId", "period", teamId="offTeamId").agg(
            taken=pl.col("shotQuality").mean(), takenShots=pl.len()
        )
        allowed = shots.group_by("gameId", "period", teamId="defTeamId").agg(
            allowed=pl.col("shotQuality").mean(), allowedShots=pl.len()
        )
        typical = shots.group_by("period").agg(typical=pl.col("shotQuality").mean())
        return (
            taken.join(
                allowed, on=["gameId", "period", "teamId"], how="full", coalesce=True
            )
            .join(typical, on="period", how="left")
            .with_columns(pl.col("takenShots", "allowedShots").fill_null(0))
            .sort("gameId", "teamId", "period")
        )

    # --------------------------------------------------------------- timeline

    def timeline(self) -> pl.DataFrame:
        """`Tracked.timeline` with `playerName`, a plain `label` per event
        (`_LABELS`: a pick's location and coverage, a drive's end, a pass's
        completion, a shot's result) and `partnerId`, the event's second
        participant (`_PARTNERS`); both null where a table has none."""
        available = self.handle.cache.event_tables()
        labels = [
            self.handle.events(table).select("id", label=expr)
            for table, (needs, expr) in _LABELS.items()
            if table in available
            and set(needs) <= set(self.handle.events(table).columns)
        ]
        label = (
            pl.concat(labels)
            if labels
            else pl.DataFrame(
                {"id": [], "label": []}, schema={"id": pl.String, "label": pl.String}
            )
        )
        partners = []
        for table, candidates in _PARTNERS.items():
            if table not in available:
                continue
            columns = self.handle.events(table).columns
            if column := next((c for c in candidates if c in columns), None):
                partners.append(
                    self.handle.events(table).select(
                        "id", partnerId=pl.col(column).cast(pl.Int32)
                    )
                )
        partner = (
            pl.concat(partners)
            if partners
            else pl.DataFrame(
                {"id": [], "partnerId": []},
                schema={"id": pl.String, "partnerId": pl.Int32},
            )
        )
        return (
            self.handle.timeline.join(
                self.players.select(playerId="playerId", playerName="name"),
                on="playerId",
                how="left",
            )
            .join(label, on="id", how="left")
            .join(partner, on="id", how="left")
            .with_columns(pl.col("type").cast(pl.String))
        )

    def score(self) -> pl.DataFrame:
        """Every point scored: made shots and free throws, each with its team, the
        frame the ball arrives and the `period` and `gameClock` then, so a running
        score is a sum up to a frame or a moment of the game. From the event
        tables, not `timeline`, whose `offTeamId` can be null."""
        shots = self.handle.events("shots").filter("outcome")
        free_throws = self.handle.events("free_throws").filter("outcome")
        return pl.concat(
            [
                shots.select(
                    "gameId",
                    "offTeamId",
                    "endFrame",
                    "period",
                    gameClock="endGameClock",
                    points=pl.when("three").then(3).otherwise(2),
                ),
                free_throws.select(
                    "gameId",
                    "offTeamId",
                    "endFrame",
                    "period",
                    "gameClock",
                    points=pl.lit(1),
                ),
            ],
            how="vertical_relaxed",
        ).sort("gameId", "endFrame")

    # ---------------------------------------------------------------- chances

    def chances(self) -> pl.DataFrame:
        """One row per chance, the play a coach means: a possession survives an
        offensive rebound, a chance ends at the shot or turnover and a new one
        starts at the putback. What the Play view draws beside the court.

        Keys (`chanceId`, `possessionId`, `gameId`, `period`), `offTeamId`,
        `defTeamId`, `startFrame`, `endFrame`, `startGameClock` and `endGameClock`
        read from the ball frames, `points` (field-goal points of its shots plus
        made free throws from the timeline), `transition` and `startType` where
        shipped; `phases`, the runs of `Playbook.phases` as a list of
        `(startFrame, endFrame, phase)`; `alignments`, the segments of
        `Playbook.alignments` in its sets as `(setId, startFrame, endFrame,
        alignment)`, null alignment while unstructured; `actions`,
        `action_sequences` as `(setId, frameIdx, action)`. A list is null where
        the chance has nothing of that kind. The possession's opening race from
        `Playbook.transitions` (`toFrontcourt`, `defenceSet`, `raceWon`,
        `attackersAhead`, `defendersAhead`, `advantage`) on each of its chances:
        a putback before the defence is set is still in transition. Needs `shots` and `timeline`.
        """
        table = self.handle.events("chances")
        optional = [c for c in ("transition", "startType") if c in table.columns]
        keys = ["gameId", "period"]
        clock = self.handle.ball.select(*keys, "frameIdx", "gameClock").collect()
        chances = (
            table.select(
                *optional,
                chanceId="id",
                possessionId="possessionId",
                gameId="gameId",
                period="period",
                offTeamId="offTeamId",
                defTeamId="defTeamId",
                startFrame="startFrame",
                endFrame="endFrame",
            )
            .join(
                clock.select(*keys, startFrame="frameIdx", startGameClock="gameClock"),
                on=[*keys, "startFrame"],
                how="left",
            )
            .join(
                clock.select(*keys, endFrame="frameIdx", endGameClock="gameClock"),
                on=[*keys, "endFrame"],
                how="left",
            )
        )
        field_goals = (
            self.read("shots").group_by("chanceId").agg(fg=pl.col("points").sum())
        )
        free_throws = (
            self.read("timeline")
            .filter(pl.col("type") == "free_throw", pl.col("label") == "made")
            .group_by("chanceId")
            .agg(ft=pl.len())
        )
        cid, phase = pl.col("chanceId"), pl.col("phase")
        new = ((phase != phase.shift()) | (cid != cid.shift())).fill_null(True)
        phases = (
            self.plays.phases()
            .collect()
            .filter(cid.is_not_null())
            .sort("gameId", "period", "frameIdx")
            .with_columns(run=new.cum_sum())
            .group_by("chanceId", "run")
            .agg(
                startFrame=pl.col("frameIdx").min(),
                endFrame=pl.col("frameIdx").max(),
                phase=phase.first().cast(pl.String),
            )
            .sort("chanceId", "startFrame")
            .group_by("chanceId", maintain_order=True)
            .agg(phases=pl.struct("startFrame", "endFrame", "phase"))
        )
        by_set = self.sets.select("setId", "chanceId")
        alignments = (
            self.plays.alignments()
            .collect()
            .join(by_set, on="setId")
            .sort("chanceId", "startFrame")
            .group_by("chanceId", maintain_order=True)
            .agg(
                alignments=pl.struct(
                    "setId",
                    "startFrame",
                    "endFrame",
                    pl.col("alignment").cast(pl.String),
                )
            )
        )
        events = {
            t: self.handle.events(t)
            for t in ACTION_TABLES
            if t in self.handle.cache.event_tables()
        }
        actions = (
            action_sequences(self.sets, events)
            .join(by_set, on="setId")
            .sort("chanceId", "frameIdx")
            .group_by("chanceId", maintain_order=True)
            .agg(
                actions=pl.struct("setId", "frameIdx", pl.col("action").cast(pl.String))
            )
        )
        race = (
            self.plays.transitions()
            .collect()
            .drop("gameId", "period", "offTeamId", "startFrame")
        )
        opening = (
            chances.select("chanceId", "possessionId")
            .join(race, on="possessionId")
            .drop("possessionId")
        )
        return (
            chances.join(field_goals, on="chanceId", how="left")
            .join(free_throws, on="chanceId", how="left")
            .with_columns(
                points=(pl.col("fg").fill_null(0) + pl.col("ft").fill_null(0)).cast(
                    pl.Int8
                )
            )
            .drop("fg", "ft")
            .join(phases, on="chanceId", how="left")
            .join(alignments, on="chanceId", how="left")
            .join(actions, on="chanceId", how="left")
            .join(opening, on="chanceId", how="left")
            .sort("gameId", "period", "startFrame")
        )

    # ----------------------------------------------------------------- frames

    def frames(self) -> None:
        """`frames/{gameId}.parquet`: every player on every `_PLAYBACK_STEP`-th
        frame, oriented, with the ball attached, in `FRAME_COLUMNS`, plus two
        model columns for the Play view, both null out of play: `ballPressure`
        on every row, the strongest `Matchups.pressure` on the ball handler; and
        `laneOpen` on the handler's teammates, no defender beats a pass to any
        point of the lane (`Control.lane_interception`). Both are computed on
        every tracking frame, so velocity and smoothing see 25 Hz, then thinned.
        Frames in no possession are dropped by `orient`; the Play view never
        needs them. Written per game, so no two games' tracking is held at once."""
        folder = self.out / "frames"
        folder.mkdir(exist_ok=True)
        for game_id in self.season.game_ids:
            game = self.season.game(game_id)
            oriented = orient(game.tracking, game.signs)
            play = oriented.filter("inPlay").with_columns(gameId=pl.lit(game_id))
            pressure = (
                Matchups(play)
                .pressure()
                .filter(pl.col("frameIdx") % _PLAYBACK_STEP == 0)
                .join(
                    play.select("period", "frameIdx", "ballHandlerId").unique(),
                    on=["period", "frameIdx"],
                )
                .filter(pl.col("attackerId") == pl.col("ballHandlerId"))
                .group_by("period", "frameIdx")
                .agg(ballPressure=pl.col("pressure").max())
            )
            lanes = (
                Control(play)
                .lane_interception()
                .filter(pl.col("frameIdx") % _PLAYBACK_STEP == 0)
                .select(
                    "period",
                    "frameIdx",
                    playerId="receiverId",
                    laneOpen=pl.col("laneMargin") <= 0,
                )
            )
            (
                oriented.filter(pl.col("frameIdx") % _PLAYBACK_STEP == 0)
                .select(*FRAME_COLUMNS)
                .with_columns(pl.col("jersey").cast(pl.String))
                .join(pressure, on=["period", "frameIdx"], how="left")
                .join(lanes, on=["period", "frameIdx", "playerId"], how="left")
                .sort("period", "frameIdx", "teamId", "playerId")
                .collect()
                .write_parquet(
                    folder / f"{game_id}.parquet", compression="zstd", statistics=True
                )
            )
            log.info("frames: game %d", game_id)

    # ---------------------------------------------------------------- release

    def release(self) -> pl.DataFrame:
        """Every player at each shot's release: `shotId`, `playerId`, `teamId`,
        `attack`, `shooter`, `x`, `y` oriented, `vx`, `vy` ending at the release,
        and for defenders `distToShooter` and `timeToReach` by `time_to_reach`;
        for the shooter's teammates `laneOpen`, no defender beats a pass from the
        shooter to any point of the lane (`Control.lane_interception`).

        From `ShotFeatures._players_at_release` and `_defence`, the same rows the
        feature blocks aggregate; candidates to make public. The lanes are read
        `K_VELOCITY` frames (0.12 s) before the release: velocity is centred, so
        on the window's last frame it is 0.
        """
        f = self.features
        shooters = f._shooters
        defence = f._defence.select(
            "shotId", "playerId", distToShooter="dist", timeToReach="time"
        )
        passer = shooters.select(eventId="shotId", ballHandlerId="shooterId").lazy()
        lanes = (
            Control(
                f._last(2 * K_VELOCITY)
                .join(passer, on="eventId")
                .with_columns(ballDefenderId=pl.lit(None, pl.Int64))
            )
            .lane_interception()
            .join(
                f._frames.lazy().select("eventId", "frameIdx", "frameOffset").unique(),
                on=["eventId", "frameIdx"],
            )
            .filter(pl.col("frameOffset") == -K_VELOCITY)
            .select(
                shotId="eventId",
                playerId="receiverId",
                laneOpen=pl.col("laneMargin") <= 0,
            )
            .collect()
        )
        return (
            f._players_at_release.select(
                "shotId", "playerId", "teamId", "offTeamId", "x", "y", "vx", "vy"
            )
            .join(shooters, on="shotId")
            .join(defence, on=["shotId", "playerId"], how="left")
            .join(lanes, on=["shotId", "playerId"], how="left")
            .select(
                "shotId",
                "playerId",
                "teamId",
                attack=pl.col("teamId") == pl.col("offTeamId"),
                shooter=pl.col("playerId") == pl.col("shooterId"),
                x="x",
                y="y",
                vx="vx",
                vy="vy",
                distToShooter="distToShooter",
                timeToReach="timeToReach",
                laneOpen="laneOpen",
            )
            .sort("shotId", "attack", "playerId", descending=[False, True, False])
        )

    # ---------------------------------------------------------------- similar

    def similar(self) -> pl.DataFrame:
        """Plays like this one: each set's `SIMILAR_K` nearest by `set_distances`.

        One row per set per neighbour: `setId`, `chanceId`, `rank` (1 the
        nearest), `otherId`, `otherChanceId`, `distance` in feet. Sets with no
        signature (no labelled frame, or under a second) have no rows.
        """
        sig = self.plays.signatures().collect()
        d = set_distances(sig)
        both = pl.concat(
            [d, d.select(setId="otherId", otherId="setId", distance="distance")]
        )
        by_set = self.sets.select("setId", "chanceId")
        return (
            both.sort("setId", "distance")
            .group_by("setId", maintain_order=True)
            .head(SIMILAR_K)
            .with_columns(rank=pl.int_range(1, pl.len() + 1).over("setId"))
            .join(by_set, on="setId")
            .join(
                by_set.select(otherId="setId", otherChanceId="chanceId"), on="otherId"
            )
            .select("setId", "chanceId", "rank", "otherId", "otherChanceId", "distance")
            .sort("setId", "rank")
        )


#: Every table, in build order: each depends only on the ones before it.
TABLES: dict[str, Callable[[Build], pl.DataFrame | None]] = {
    "games": Build.games,
    "teams": Build.teams,
    "players": Build.players_by_game,
    "archetypes": Build.archetypes,
    "shots": Build.shots,
    "teamstats": Build.teamstats,
    "typicals": Build.typicals,
    "quarters": Build.quarters,
    "timeline": Build.timeline,
    "score": Build.score,
    "chances": Build.chances,
    "frames": Build.frames,
    "release": Build.release,
    "similar": Build.similar,
}


def build(b: Build, only: Iterable[str] | None = None, *, force: bool = False) -> None:
    """Write the chosen tables, skipping those already on disk unless `force`."""
    wanted = list(only) if only else list(TABLES)
    if unknown := sorted(set(wanted) - set(TABLES)):
        raise ValueError(f"unknown tables {unknown}; choose from {list(TABLES)}")
    for name, make in TABLES.items():
        if name not in wanted:
            continue
        done = (
            (b.out / "frames").is_dir() if name == "frames" else b.path(name).exists()
        )
        if done and not force:
            log.info("%s: present, skipped (--force to rebuild)", name)
            continue
        started = time.perf_counter()
        table = make(b)
        if table is not None:
            table.write_parquet(b.path(name), compression="zstd")
            log.info(
                "%s: %d rows (%.1fs)", name, table.height, time.perf_counter() - started
            )
        else:
            log.info("%s: written (%.1fs)", name, time.perf_counter() - started)
    _report(b)


def _report(b: Build) -> None:
    """The counts DATA.md pins, so a drifted build is visible at once."""
    if not b.path("shots").exists():
        return
    shots = b.read("shots")
    log.info(
        "shots: %d located attempts (DATA.md: 1,322); %d without a release in play; "
        "%d without pressure (DATA.md: 102 without matchups)",
        shots.height,
        shots["inPlay"].fill_null(False).not_().sum(),
        shots["pressureMax"].null_count(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the coaching interface's tables."
    )
    parser.add_argument(
        "--cache", help="kairoskit cache; default: $kairoskit_CACHE or ./cache"
    )
    parser.add_argument("--out", help="where to write; default: <cache>/app")
    parser.add_argument(
        "--only", nargs="+", metavar="TABLE", help=f"one or more of {list(TABLES)}"
    )
    parser.add_argument(
        "--force", action="store_true", help="rebuild tables that exist"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from kairoskit.paths import cache as locate_cache

    s = season(locate_cache(args.cache))
    b = Build(season=s, out=Path(args.out) if args.out else s.cache.root / "app")
    build(b, args.only, force=args.force)
    print(b.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

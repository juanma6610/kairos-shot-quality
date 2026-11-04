"""Precompute what the coaching interface reads: `cache/app/*.parquet`.

    uv run python -m app.build                 # every table, into $ACBKIT_CACHE/app
    uv run python -m app.build --only shots    # one table
    uv run python -m app.build --force         # rebuild tables that exist

The app never touches tracking: each view reads one or two of the tables below,
built once here from `acbkit`. Every number a view shows is in a column of these.

| table | one row per |
|---|---|
| `games` / `teams` | tracked game / team |
| `shots` | field-goal attempt with a location, with `xfg` out of fold |
| `teamstats` | team per game: box-score rates and rim/midrange shooting |
| `typicals` | court zone: medians the Shot view compares against |
| `quarters` | team per game per period: quality taken and allowed |
| `timeline` | event, with a plain `label` |
| `chances` | chance: clock, points, phase runs, alignment segments, actions |
| `frames/{gameId}` | player per frame at `PLAYBACK_HZ`, oriented |
| `release` | player per shot at the release, with motion and time to the shooter |
| `control` | shot: `p_attack` on the disc around the shooter |
| `similar` | set: its `SIMILAR_K` nearest sets by `set_distances` |

The shot-quality fit needs scikit-learn (the `analysis` group); the library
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

import numpy as np
import polars as pl

from acbkit.court import COURT_ZONES
from acbkit.features import BLOCKS, ShotFeatures, xy
from acbkit.load import Season, Tracked, season
from acbkit.models.control import CONTROL_KAPPA, p_attack
from acbkit.models.playbook import (
    ACTION_TABLES,
    Playbook,
    action_sequences,
    set_distances,
)
from acbkit.models.space import court_zone
from acbkit.teamstats import box_score
from acbkit.teamstats import ratings as team_ratings
from acbkit.window import orient

log = logging.getLogger("app.build")

#: Playback rate of `frames`, in frames a second: every second tracking frame.
PLAYBACK_HZ = 12.5
_PLAYBACK_STEP = 2
#: Fewest shots a zone needs for its own typicals; below it, the zone takes the
#: medians over every shot.
MIN_ZONE_SHOTS = 20
#: Feet around the shooter that `control` covers, on a 1 ft grid: `SPACE_RADIUS`
#: in `acbkit.features`, the outer contest ring.
DISC_RADIUS = 6.0
#: Nearest sets kept per set in `similar`.
SIMILAR_K = 5
#: Shot-quality mimic, as exp2: gradient boosting on every `ShotFeatures` block
#: with SkillCorner's `shotQuality` as the target, predicted leave-one-game-out.
XFG_PARAMS = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "random_state": 0,
}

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
_DISC = np.array(
    [
        (dx, dy)
        for dx in range(-int(DISC_RADIUS), int(DISC_RADIUS) + 1)
        for dy in range(-int(DISC_RADIUS), int(DISC_RADIUS) + 1)
        if dx * dx + dy * dy <= DISC_RADIUS**2
    ],
    dtype=float,
)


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

    # ------------------------------------------------------------------ shots

    def shots(self) -> pl.DataFrame:
        """Every located field-goal attempt with what the Game and Shot views show.

        Where (`x`, `y`, `zone`, `three`), who (`shooterId`, `shooterName`,
        `offTeamId`, `defTeamId`), when (`period`, `gameClock`, `shotClock`, the
        latter read the frame before a reset as `ShotFeatures.tempo` does), the
        result (`outcome`, `points`: field-goal points, free throws left out),
        SkillCorner's `shotQuality` and ours, `xfg`, both as P(make); and the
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
            .join(in_play, on=["gameId", "period", "startFrame"], how="left")
            .join(f.tempo.select("shotId", "shotClock"), on="shotId", how="left")
            .join(
                f.pressure.select("shotId", "closestDist", "pressureMax"),
                on="shotId",
                how="left",
            )
            .join(closest, on="shotId", how="left")
            .join(self._xfg(), on="shotId", how="left")
            .sort("gameId", "period", "startFrame")
        )

    def teamstats(self) -> pl.DataFrame:
        """Per-team per-game box-score ratings and rim/midrange shooting."""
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
            )
            .sort("gameId", "teamId")
        )

    def _xfg(self) -> pl.DataFrame:
        """Our shot quality, out of fold: `shotId`, `xfg`.

        exp2's mimic: gradient boosting on every `ShotFeatures` block with
        `shotQuality` as the target, held out leave-one-game-out, so a game's
        predictions come from a model that never saw it. Shots without a
        `shotQuality` get none.
        """
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

        f = self.features
        table = f.table(*BLOCKS)
        quality = (
            table.select("shotId")
            .join(
                f.shots.select(shotId="id", q=pl.col("shotQuality") / 100),
                on="shotId",
                how="left",
            )["q"]
            .to_numpy()
        )
        X, _, groups, names = xy(table)
        known = np.isfinite(quality)
        log.info(
            "xfg: %d shots with shotQuality, %d features, %d games",
            known.sum(),
            len(names),
            len(np.unique(groups[known])),
        )
        pred = np.full(len(quality), np.nan)
        pred[known] = cross_val_predict(
            HistGradientBoostingRegressor(**XFG_PARAMS),
            X[known],
            quality[known],
            groups=groups[known],
            cv=LeaveOneGroupOut(),
        )
        return pl.DataFrame({"shotId": table["shotId"], "xfg": np.clip(pred, 0.0, 1.0)})

    def typicals(self) -> pl.DataFrame:
        """What the Shot view compares against: medians per zone over every shot.

        One row per `COURT_ZONES` zone plus `all`: `shots`, `closestDefTime`,
        `pressureMax`, `shotClock`, `shotQuality`, `xfg`. A zone with fewer than
        `MIN_ZONE_SHOTS` takes the `all` medians and is marked `pooled`.
        """
        shots = self.read("shots")
        cols = ["closestDefTime", "pressureMax", "shotClock", "shotQuality", "xfg"]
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
        the chance has nothing of that kind. Needs `shots` and `timeline`.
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
            .sort("gameId", "period", "startFrame")
        )

    # ----------------------------------------------------------------- frames

    def frames(self) -> None:
        """`frames/{gameId}.parquet`: every player on every `_PLAYBACK_STEP`-th
        frame, oriented, with the ball attached, in `FRAME_COLUMNS`. Frames in
        no possession are dropped by `orient`; the Play view never needs them.
        Written per game, lazily, so no game's tracking is held whole."""
        folder = self.out / "frames"
        folder.mkdir(exist_ok=True)
        for game_id in self.season.game_ids:
            game = self.season.game(game_id)
            (
                orient(game.tracking, game.signs)
                .filter(pl.col("frameIdx") % _PLAYBACK_STEP == 0)
                .select(*FRAME_COLUMNS)
                .with_columns(pl.col("jersey").cast(pl.String))
                .sort("period", "frameIdx", "teamId", "playerId")
                .sink_parquet(
                    folder / f"{game_id}.parquet", compression="zstd", statistics=True
                )
            )
            log.info("frames: game %d", game_id)

    # ---------------------------------------------------------------- release

    def release(self) -> pl.DataFrame:
        """Every player at each shot's release: `shotId`, `playerId`, `teamId`,
        `attack`, `shooter`, `x`, `y` oriented, `vx`, `vy` ending at the release,
        and for defenders `distToShooter` and `timeToReach` by `time_to_reach`.

        From `ShotFeatures._players_at_release` and `_defence`, the same rows the
        feature blocks aggregate; candidates to make public.
        """
        f = self.features
        shooters = f._shooters
        defence = f._defence.select(
            "shotId", "playerId", distToShooter="dist", timeToReach="time"
        )
        return (
            f._players_at_release.select(
                "shotId", "playerId", "teamId", "offTeamId", "x", "y", "vx", "vy"
            )
            .join(shooters, on="shotId")
            .join(defence, on=["shotId", "playerId"], how="left")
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
            )
            .sort("shotId", "attack", "playerId", descending=[False, True, False])
        )

    def control(self) -> pl.DataFrame:
        """The shaded disc of the Shot view: `shotId`, `discX`, `discY`, `pAttack`,
        lists over the 1 ft points within `DISC_RADIUS` of the shooter, `p_attack`
        with every player's velocity at the release. Shots whose release frame
        has one team only, or no shooter row, are left out."""
        rel = self.read("release").sort("shotId", "playerId")
        rows = []
        for (shot_id,), p in rel.group_by("shotId", maintain_order=True):
            me = p.filter("shooter")
            if me.is_empty() or p["attack"].all() or not p["attack"].any():
                continue
            sx, sy = me["x"][0], me["y"][0]
            cells = _DISC + [sx, sy]
            frame = {c: p[c].to_numpy() for c in ("x", "y", "vx", "vy", "teamId")}
            frame["offTeamId"] = me["teamId"][0]
            rows.append(
                {
                    "shotId": shot_id,
                    "discX": cells[:, 0].tolist(),
                    "discY": cells[:, 1].tolist(),
                    "pAttack": p_attack(frame, cells, CONTROL_KAPPA).tolist(),
                }
            )
        return pl.DataFrame(rows)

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
    "shots": Build.shots,
    "teamstats": Build.teamstats,
    "typicals": Build.typicals,
    "quarters": Build.quarters,
    "timeline": Build.timeline,
    "chances": Build.chances,
    "frames": Build.frames,
    "release": Build.release,
    "control": Build.control,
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
        "%d without pressure (DATA.md: 102 without matchups); xfg on %d",
        shots.height,
        shots["inPlay"].fill_null(False).not_().sum(),
        shots["pressureMax"].null_count(),
        shots["xfg"].is_not_null().sum(),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the coaching interface's tables."
    )
    parser.add_argument(
        "--cache", help="acbkit cache; default: $ACBKIT_CACHE or ./cache"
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

    from acbkit.paths import cache as locate_cache

    s = season(locate_cache(args.cache))
    b = Build(season=s, out=Path(args.out) if args.out else s.cache.root / "app")
    build(b, args.only, force=args.force)
    print(b.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

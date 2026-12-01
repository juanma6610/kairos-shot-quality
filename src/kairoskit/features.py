"""Shots as a model-ready table: one row per shot, features in named blocks.

The tabular counterpart of a graph converter. The library builds the features;
which ones to use, which model, and how to validate it is the caller's job:

>>> f = ShotFeatures(season.tracked)
>>> table = f.table("geometry", "shot_type", "contest", "tempo")
>>> X, y, groups, names = xy(table)        # groups = gameId, for leave-one-game-out

Each block is a property returning a `DataFrame` keyed by `shotId`, so adding a
family of features is adding a property. Only what is known **at the release**
goes in: no block reads a frame after `shots.startFrame`, and the outcome
appears only in `table`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import polars as pl

from kairoskit.court import (
    CORNER_THREES,
    FIBA,
    PAINT_ZONES,
    angle_to_hoop,
    distance,
    distance_to_hoop,
)
from kairoskit.load import Tracked
from kairoskit.models.control import CONTROL_KAPPA, Control, p_attack
from kairoskit.models.kinematics import (
    K_ACCELERATION,
    K_VELOCITY,
    Kinematics,
    time_to_reach,
)
from kairoskit.models.matchups import Matchups
from kairoskit.models.model import IS_ATTACK
from kairoskit.models.playbook import Playbook
from kairoskit.models.space import LANE_OPEN_DISTANCE, Space, to_segment
from kairoskit.window import FPS, orient

__all__ = ["BLOCKS", "MIN_LEVEL_SHOTS", "SPACE_RADIUS", "ShotFeatures", "xy"]

#: Every block `ShotFeatures.table` can join, in the order it joins them.
BLOCKS = (
    "geometry",
    "shot_type",
    "contest",
    "tempo",
    "pressure",
    "rim",
    "kinematics",
    "space",
    "gravity",
    "context",
    "structure",
)


#: Frames before the release at which `_players_at_release` reads acceleration, so
#: its centred difference (`K_ACCELERATION` on velocity, itself `K_VELOCITY`) ends there.
_ACCELERATION_LAG = K_VELOCITY + K_ACCELERATION
#: Fewest shots a text value needs in `xy` to get its own column.
MIN_LEVEL_SHOTS = 20
#: Feet around the shooter over which `space` averages court control: the outer of
#: `pressure`'s contest rings (2 / 4 / 6 ft). Convention.
SPACE_RADIUS = 6.0
_REACH = int(SPACE_RADIUS)
#: Offsets of a 1 ft grid inside `SPACE_RADIUS`, the shooter's spot included.
_DISC = np.array(
    [
        (dx, dy)
        for dx in range(-_REACH, _REACH + 1)
        for dy in range(-_REACH, _REACH + 1)
        if dx * dx + dy * dy <= SPACE_RADIUS**2
    ],
    dtype=float,
)
#: The tracking columns `_frames` keeps: everything the tracking blocks read.
_FRAME_COLUMNS = (
    "eventId",
    "gameId",
    "period",
    "frameIdx",
    "frameOffset",
    "offTeamId",
    "teamId",
    "playerId",
    "x",
    "y",
    "sign",
    "inPlay",
    "ballHandlerId",
    "ballX",
    "ballY",
    "guardingId",
)
#: Seconds before the release that `_frames` holds.
_HELP_BEFORE = 4.0
#: The action tables `ShotFeatures._actions` reads for `context`.
_ACTION_TABLES = (
    "picks",
    "handoffs",
    "off_ball_screens",
    "drives",
    "posts",
    "isolations",
    "passes",
)


@dataclass(frozen=True)
class ShotFeatures:
    """Features for every box-score field-goal attempt with a location.

    Pass `season.tracked` for every tracked game, or a `Game` for one.
    `attempts`, rows of the handle's `shots`, describes those instead: every
    attempt, say, fouled misses included (they are not box-score attempts).
    """

    handle: Tracked = field(repr=False)
    attempts: pl.DataFrame | None = field(default=None, repr=False, compare=False)

    @cached_property
    def shots(self) -> pl.DataFrame:
        """The attempts described: `attempts`, else the field goal attempts, with
        a tracked location."""
        shots = (
            self.handle.field_goal_attempts if self.attempts is None else self.attempts
        )
        return shots.filter(pl.col("location").is_not_null())

    @cached_property
    def _shooters(self) -> pl.DataFrame:
        """`shotId` and `shooterId`, for the blocks that pick the shooter out."""
        return self.shots.select(shotId="id", shooterId="shooterId")

    def table(self, *blocks: str) -> pl.DataFrame:
        """`shotId`, `gameId`, `outcome` and the named blocks, one row per shot.

        Raises
        ------
        ValueError
            If a name is not in `BLOCKS`.
        """
        if unknown := [b for b in blocks if b not in BLOCKS]:
            raise ValueError(f"unknown blocks {unknown}. Available: {list(BLOCKS)}")
        shot_features = self.shots.select(
            shotId="id", gameId="gameId", outcome="outcome"
        )
        for block in blocks:
            shot_features = shot_features.join(
                getattr(self, block), on="shotId", how="left"
            )
        return shot_features

    @cached_property
    def geometry(self) -> pl.DataFrame:
        """Where the shot was taken from.

        `distance` to the hoop in feet; `x` and `absY` from `location`; `angle` in
        degrees off the line through the hoop along the court, 0 straight on and
        90 along the baseline; `three`.

        `location` is the shooter's tracking position at release. Near the corner
        line a few shots differ; the shipped `location` agrees with `three`, so it
        is the one used.
        """
        x, y = pl.col("location").list.get(0), pl.col("location").list.get(1).abs()
        return self.shots.select(
            shotId="id",
            distance="distance",
            x=x,
            absY=y,
            angle=angle_to_hoop(x, y),
            three="three",
        )

    @cached_property
    def shot_type(self) -> pl.DataFrame:
        """What kind of shot, as SkillCorner labels it: `shotType`,
        `complexShotType`, `catchAndShoot`, `createdFromPaint`."""
        return self.shots.select(
            shotId="id",
            shotType="shotType",
            complexShotType="complexShotType",
            catchAndShoot="catchAndShoot",
            createdFromPaint="createdFromPaint",
        )

    @cached_property
    def contest(self) -> pl.DataFrame:
        """The shipped contest: `closestDefDist` in feet and `contestLevel`.

        `blocked` is folded into `plus`: a blocked shot always misses, so as a
        level of its own it is the outcome.
        """
        return self.shots.select(
            shotId="id",
            closestDefDist="closestDefDist",
            contestLevel=pl.col("contestLevel").replace("blocked", "plus"),
        )

    @cached_property
    def tempo(self) -> pl.DataFrame:
        """When in the possession: `shotClock`, `releaseTime` (catch to release,
        seconds), `dribblesBefore`, `period`, `gameClock` at release, and
        `transition` from the shot's chance. `releaseTime` and `dribblesBefore`
        are null for shots without a touch (tips, putbacks).

        `shotClock` is the time the shooter had.
        """
        chances = self._chances.select(chanceId="id", transition="transition")
        before = self.handle.ball.select(
            "gameId",
            "period",
            startFrame=pl.col("frameIdx") + 1,
            clockBefore="shotClock",
        ).collect()
        reset = pl.col("shotClock") >= 24.0 - 1e-6
        return (
            self.shots.join(chances, on="chanceId", how="left")
            .join(
                before,
                on=["gameId", "period", "startFrame"],
                how="left",
                maintain_order="left",
            )
            .select(
                shotId="id",
                shotClock=pl.when(reset)
                .then(pl.col("clockBefore").cast(pl.Float64).round(2))
                .otherwise("shotClock"),
                releaseTime="releaseTime",
                dribblesBefore="dribblesBefore",
                period="period",
                gameClock="startGameClock",
                transition="transition",
            )
        )

    # --------------------------------------------------------------- tracking

    @cached_property
    def _frames(self) -> pl.DataFrame:
        """Every player in the last `_HELP_BEFORE` seconds up to each release,
        oriented, in the `_FRAME_COLUMNS` the blocks use: tracking is read once and
        every tracking block slices this by `frameOffset` (0 at the release, never
        above it)."""
        return (
            self.handle.event_windows(self.shots, before=_HELP_BEFORE)
            .select(_FRAME_COLUMNS)
            .collect()
        )

    def _last(self, frames: int) -> pl.LazyFrame:
        """The last `frames` frames before each release, and the release."""
        return self._frames.lazy().filter(pl.col("frameOffset") >= -frames)

    @cached_property
    def _players_at_release(self) -> pl.DataFrame:
        """Every player at each shot's release: one row per player per shot.

        `x`, `y` at the release frame, oriented; `vx`, `vy` from `K_VELOCITY`
        frames earlier and `ax`, `ay` from `_ACCELERATION_LAG` frames earlier, so
        each centred difference ends at the release. One `Kinematics` pass gives both.
        Missing motion (a window cut short) is 0.
        """
        unmasked = (
            self._last(2 * _ACCELERATION_LAG)
            .with_columns(isDetected=pl.lit(True))
            .drop("predError", strict=False)
        )
        motion = (
            Kinematics(unmasked)
            .acceleration()
            .filter(pl.col("frameOffset").is_in([-K_VELOCITY, -_ACCELERATION_LAG]))
            .select("eventId", "playerId", "frameOffset", "vx", "vy", "ax", "ay")
            .collect()
        )
        velocity = motion.filter(pl.col("frameOffset") == -K_VELOCITY).select(
            "eventId", "playerId", "vx", "vy"
        )
        accel = motion.filter(pl.col("frameOffset") == -_ACCELERATION_LAG).select(
            "eventId", "playerId", "ax", "ay"
        )
        return (
            self._frames.filter(pl.col("frameOffset") == 0)
            .join(velocity, on=["eventId", "playerId"], how="left")
            .join(accel, on=["eventId", "playerId"], how="left")
            .with_columns(
                (pl.col(c) * pl.col("sign")).fill_null(0.0)
                for c in ("vx", "vy", "ax", "ay")
            )
            .rename({"eventId": "shotId"})
        )

    @cached_property
    def _defence(self) -> pl.DataFrame:
        """Each defender against the shooter at the release; see `_defence_table`."""
        return _defence_table(self._players_at_release, self._shooters)

    @cached_property
    def pressure(self) -> pl.DataFrame:
        """The defence on the shooter at the release, from tracking.

        Where the defenders are, from `_defence`: `closestDist` and
        `secondDist` in feet, `closestAngle` (degrees between the closest
        defender and the hoop, seen from the shooter: 0 squarely in front, 180
        behind), `within2` / `within4` / `within6` (defenders that close), and
        `contestTime` / `secondContestTime`, the two shortest
        `kinematics.time_to_reach` to the shooter, in seconds, with each
        defender's velocity.

        How hard they press, from `Matchups.pressure` (NBA's Defensive Pressure
        Score, 0 to 1 per defender): `pressureMax`, the strongest defender's, and
        `pressureSum`, all five's — help included. Null when the release frame is
        not in play.
        """
        release = self.shots.select(
            eventId="id", frameIdx="startFrame", attackerId="shooterId"
        )
        scores = (
            Matchups(self._last(2 * K_VELOCITY))
            .pressure()
            .join(release.lazy(), on=["eventId", "frameIdx", "attackerId"])
            .group_by(shotId="eventId")
            .agg(
                pressureMax=pl.col("pressure").max(),
                pressureSum=pl.col("pressure").sum(),
            )
            .collect()
        )
        return _contest(self._defence).join(scores, on="shotId", how="left")

    @cached_property
    def rim(self) -> pl.DataFrame:
        """Rim protection at the release, from tracking.

        `Space.paint_protection` on the release frame: the rim protector — the
        defender nearest the hoop — and `rimDist`, their distance to it in feet;
        `inKey` and `inRestricted`, defenders in the key and the restricted area.
        Tied to the shot, from `_defence`: `rimToShooter`, the protector's distance
        to the shooter in feet, and `rimTime`, their `time_to_reach` to the shooter
        in seconds; `between`, defenders on the way, between the shooter and the
        hoop and within `LANE_OPEN_DISTANCE` (3 ft) of that line.

        Help, from `Matchups.help_defense` on all of `_frames`: `rimHelp`,
        `ballHelp`, `manHelp`, the defenders off their man toward each. Null
        where matchups are not decoded — anyone outside the attacking half
        (mostly transition) or the release not in play.
        """
        release = self.shots.select(eventId="id", frameIdx="startFrame")
        toward = pl.col("toward")
        help_ = (
            Matchups(self._frames.lazy())
            .help_defense()
            .join(release.lazy(), on=["eventId", "frameIdx"])
            .group_by(shotId="eventId")
            .agg(
                rimHelp=(toward == "rim").sum(),
                ballHelp=(toward == "ball").sum(),
                manHelp=(toward == "man").sum(),
            )
            .collect()
        )
        paint = (
            Space(self._last(0))
            .paint_protection()
            .collect()
            .rename({"eventId": "shotId"})
        )
        return _rim_protection(paint, self._defence).join(
            help_, on="shotId", how="left"
        )

    @cached_property
    def kinematics(self) -> pl.DataFrame:
        """How the shooter and the closest defender are moving at the release.

        In ft/s and ft/s^2, split along the shot line (shooter
        to hoop: positive toward the hoop) and across it (unsigned): the
        shooter's `shooterAlong`, `shooterAcross`, `shooterAccelAlong`,
        `shooterAccelAcross`, and `shooterDrift`, `shooterAcross` signed: positive
        drifting to the shooter's own left as they face the hoop, negative to their
        right (attacking, a team's left is +y); the closest defender's `closestAlong`,
        `closestAcross`, `closestAccelAlong`, `closestAccelAcross`; and
        `closingSpeed`, how fast that defender closes on the shooter (positive
        approaching). Velocity and acceleration are `_players_at_release`'s, both ending at
        the release.
        """
        return _motion(self._defence)

    @cached_property
    def space(self) -> pl.DataFrame:
        """The floor at the release: team shapes and who controls the shooter's space.

        From `Space` on the release frame: `offHull` and `defHull`, each team's
        convex hull area in square feet, and `hullRatio`, offence over defence;
        `offSpread`, `defSpread`, mean feet from the team's centroid; `offWidth`,
        the offence's extent across the court; `cornerAttackers` and
        `paintAttackers`, attackers in the corner threes and in the key (restricted
        area included).

        From `Control`: `shooterVoronoi`, the shooter's Voronoi cell in the
        attacking half, in square feet; `spaceAround`, the mean probability the
        attack reaches a point within `SPACE_RADIUS` of the shooter first
        (`Control`'s arrival times and `CONTROL_KAPPA`), and `rimControl`, the
        same at the hoop. Both use each player's velocity from `_players_at_release`.
        """
        at = self._last(0)
        floor = Space(at)
        team = ["gameId", "period", "frameIdx", "eventId", "teamId", "offTeamId"]
        shape = (
            floor.convex_hull()
            .join(floor.spread(), on=team)
            .join(floor.length_width(), on=team)
            .select(
                "eventId",
                "hullArea",
                "spread",
                "width",
                attack=IS_ATTACK,
            )
            .collect()
        )
        off, dfn = shape.filter("attack"), shape.filter(~pl.col("attack"))
        zone = pl.col("courtZone")
        zones = (
            floor.player_zones()
            .filter(IS_ATTACK)
            .group_by("eventId")
            .agg(
                cornerAttackers=zone.is_in(CORNER_THREES).sum(),
                paintAttackers=zone.is_in(PAINT_ZONES).sum(),
            )
            .collect()
        )
        shooters = self._shooters.select(eventId="shotId", playerId="shooterId")
        voronoi = (
            Control(at)
            .attacking_half_voronoi()
            .join(shooters.lazy(), on=["eventId", "playerId"])
            .select("eventId", shooterVoronoi="voronoiArea")
            .collect()
        )
        return (
            off.select(
                "eventId", offHull="hullArea", offSpread="spread", offWidth="width"
            )
            .join(
                dfn.select("eventId", defHull="hullArea", defSpread="spread"),
                on="eventId",
            )
            .with_columns(hullRatio=pl.col("offHull") / pl.col("defHull"))
            .join(zones, on="eventId", how="left")
            .join(voronoi, on="eventId", how="left")
            .rename({"eventId": "shotId"})
            .join(
                _control_around(self._players_at_release, self._shooters),
                on="shotId",
                how="left",
            )
        )

    @cached_property
    def gravity(self) -> pl.DataFrame:
        """How much defensive attention the shooter and the other attackers draw.

        `Matchups.gravity` at the release: pressure drawn minus the average for
        the attacker's zone, the ball's zone and on or off the ball, in pressure
        units. `shooterGravity`, the shooter's own; `teammatesGravity` and
        `teammatesMaxGravity`, the sum and the largest over the other four —
        attention pulled away from the shot. Positive: more than anyone gets
        there.
        """
        release = self.shots.select(
            eventId="id", frameIdx="startFrame", shooterId="shooterId"
        )
        shooter = pl.col("attackerId") == pl.col("shooterId")
        g = pl.col("gravity")
        drawn = (
            Matchups(self._frames.lazy())
            .gravity()
            .join(release.lazy(), on=["eventId", "frameIdx"])
            .group_by(shotId="eventId")
            .agg(
                shooterGravity=g.filter(shooter).first(),
                teammatesGravity=g.filter(~shooter).sum(),
                teammatesMaxGravity=g.filter(~shooter).max(),
            )
            .collect()
        )
        return self.shots.select(shotId="id").join(drawn, on="shotId", how="left")

    @cached_property
    def _chances(self) -> pl.DataFrame:
        """The shipped chances, read once for `tempo` and `context`."""
        return self.handle.events("chances")

    @cached_property
    def _actions(self) -> dict[str, pl.DataFrame]:
        """Each `_ACTION_TABLES` table, read once: its events in the shot's chance,
        started by the release, each row carrying the shot's `shotId`, `release`,
        `shooterId` and `chanceFrame`.

        By frame as well as by id: some shipped markings carry the wrong chanceId,
        often minutes away, and the frame bound drops them. Passes keep the id alone:
        inbounds start a few seconds before their chance opens and belong to it.
        """
        shots = self.shots.select(
            shotId="id",
            chanceId="chanceId",
            release="startFrame",
            shooterId="shooterId",
        ).join(
            self._chances.select(chanceId="id", chanceFrame="startFrame"),
            on="chanceId",
            how="left",
        )
        return {
            t: self.handle.events(t)
            .drop("shotClock", strict=False)
            .join(shots, on="chanceId")
            .filter(
                pl.col("startFrame") <= pl.col("release"),
                (pl.col("startFrame") >= pl.col("chanceFrame")) | pl.lit(t == "passes"),
            )
            for t in _ACTION_TABLES
        }

    @cached_property
    def _passes(self) -> pl.DataFrame:
        """Completed passes in each shot's chance, caught by the release."""
        return self._actions["passes"].filter(
            "complete", pl.col("endFrame") <= pl.col("release")
        )

    @cached_property
    def _last_pick(self) -> pl.DataFrame:
        """Each shot's last pick, for `context`; shots without one are absent."""
        pick = _last(self._actions["picks"]).select(
            "shotId",
            pickCoverage="bhrDefType",
            screenerCoverage="scrDefType",
            pickLocation="locationType",
            shooterInPick=pl.when(_is_shooter("ballhandlerId"))
            .then(pl.lit("handler"))
            .when(_is_shooter("screenerId"))
            .then(pl.lit("screener"))
            .otherwise(pl.lit("neither")),
            gameId="gameId",
            period="period",
            pickFrame="startFrame",
            release="release",
        )
        return self._seconds_of_play(
            pick, "pickFrame", "release", "secondsSincePick"
        ).drop("gameId", "period", "pickFrame", "release")

    @cached_property
    def _catch(self) -> pl.DataFrame:
        """The last completed pass to each shooter, for `context`; shots without one are absent."""
        catch = _last(self._passes.filter(_is_shooter("receiverId")), "endFrame")
        # The lane of that pass when it was thrown. Velocity there needs K_VELOCITY frames
        # past the throw: still before the shot, since a pass is caught before it is shot.
        throw = catch.select("id", "gameId", "period", "startFrame", "offTeamId")
        lane = (
            Control(
                self.handle.event_windows(
                    throw, before=K_VELOCITY / FPS, after=K_VELOCITY / FPS
                )
            )
            .lane_interception()
            .join(
                catch.lazy().select(
                    eventId="id",
                    frameIdx="startFrame",
                    passerId="passerId",
                    receiverId="receiverId",
                    shotId="shotId",
                ),
                on=["eventId", "frameIdx", "passerId", "receiverId"],
            )
            .select("shotId", passLaneMargin="laneMargin")
            .collect()
        )
        return catch.select(
            "shotId",
            passDistance="distance",
            kickOut=pl.col("passerRegion").is_in(PAINT_ZONES),
        ).join(lane, on="shotId", how="left")

    @cached_property
    def context(self) -> pl.DataFrame:
        """The play behind the shot, from the shipped event tables.

        Only actions in the shot's own chance that start at or before the
        release, read by how they started. Nothing after the release.

        Actions before the shot (0/1): `hadPick`, `hadHandoff`,
        `hadOffBallScreen`, `hadDrive`, `hadPost`, `hadIso`.

        The last pick: `pickCoverage` (the handler's defender), `screenerCoverage`,
        `pickLocation`, `shooterInPick` (handler / screener / neither), all `no pick`
        without one, and `secondsSincePick`.

        How the shooter got the ball: `passDistance` of the last completed pass
        to them and `kickOut`, that pass thrown from the restricted area or key;
        `passLaneMargin`, `Control.lane_interception` on that pass as it was thrown
        — the best lead any defender had on the ball, in seconds, positive when one
        could cut it (null without a pass, or on a throw with no ball handler);
        `offScreen` (cutter of an off-ball screen), `shooterDrove` and `blowby`
        (their own drive, finished by the release), `postUp`, `isolation`,
        `assistOpp`.

        The possession so far: `passesBefore` (completed), `chanceSeconds`, and
        `chanceStart`, how the chance began (`FGORB` / `FTORB` mark putbacks).

        `chanceSeconds` and `secondsSincePick` are seconds of play, `_seconds_of_play`:
        stoppages inside the chance (fouls, timeouts, out of bounds) are left out.
        Counting every frame would let a long stoppage run a chance far past the shot clock.
        """
        a = self._actions
        drives = a["drives"].filter(
            _is_shooter("ballhandlerId"), pl.col("endFrame") <= pl.col("release")
        )
        table = (
            self.shots.select(
                shotId="id",
                gameId="gameId",
                period="period",
                chanceId="chanceId",
                release="startFrame",
                assistOpp="assistOpp",
            )
            .with_columns(
                hadPick=_has(a["picks"]),
                hadHandoff=_has(a["handoffs"]),
                hadOffBallScreen=_has(a["off_ball_screens"]),
                hadDrive=_has(a["drives"]),
                hadPost=_has(a["posts"]),
                hadIso=_has(a["isolations"]),
                offScreen=_has(a["off_ball_screens"].filter(_is_shooter("cutterId"))),
                shooterDrove=_has(drives),
                blowby=_has(drives.filter("blowby")),
                postUp=_has(a["posts"].filter(_is_shooter("ballhandlerId"))),
                isolation=_has(a["isolations"].filter(_is_shooter("ballhandlerId"))),
            )
            .join(self._last_pick, on="shotId", how="left")
            .join(self._catch, on="shotId", how="left")
            .join(
                self._passes.group_by("shotId").agg(passesBefore=pl.len()),
                on="shotId",
                how="left",
            )
            .join(
                self._chances.select(
                    chanceId="id", chanceFrame="startFrame", chanceStart="startType"
                ),
                on="chanceId",
                how="left",
            )
            # A missing pick or pass is "none of them", except for its numbers.
            .with_columns(
                pl.col(
                    "pickCoverage", "screenerCoverage", "pickLocation", "shooterInPick"
                ).fill_null("no pick"),
                pl.col("kickOut").fill_null(False),
                pl.col("passesBefore").fill_null(0),
            )
        )
        # A shot can start its chance just after the release (a tip-in on the rebound's
        # frame, a backwards chance): no possession time yet, so 0.
        return (
            self._seconds_of_play(table, "chanceFrame", "release", "chanceSeconds")
            .with_columns(pl.col("chanceSeconds").clip(0.0))
            .drop("gameId", "period", "chanceId", "release", "chanceFrame")
        )

    @cached_property
    def _played(self) -> pl.DataFrame:
        """In-play frames before each frame, per game and period, from the ball
        table: `played`. See `_seconds_of_play`."""
        live = pl.col("inPlay").cast(pl.Int32)
        return (
            self.handle.ball.select("gameId", "period", "frameIdx", "inPlay")
            .sort("gameId", "period", "frameIdx")
            .select(
                "gameId",
                "period",
                "frameIdx",
                played=(live.cum_sum() - live).over("gameId", "period"),
            )
            .collect()
        )

    def _seconds_of_play(
        self, table: pl.DataFrame, start: str, end: str, name: str
    ) -> pl.DataFrame:
        """`table` with `name`: seconds in play from frame `start` to frame `end`, in
        the row's game and period — the in-play frames between them over `FPS`."""
        key = ["gameId", "period"]

        def at(t: pl.DataFrame, frame: str, out: str) -> pl.DataFrame:
            # As of: a frame missing from the ball table (between court frames) takes
            # the count of the last frame before it — nothing in play in between.
            played = self._played.select(
                *key, pl.col("frameIdx").alias(frame), pl.col("played").alias(out)
            )
            return t.sort(frame).join_asof(
                played.sort(frame),
                on=frame,
                by=key,
                strategy="backward",
                check_sortedness=False,
            )

        # A start before the period's first tracked frame (a chance begun before
        # tracking starts) has no play counted before it: 0.
        return (
            at(at(table, start, "_start"), end, "_end")
            .with_columns(
                ((pl.col("_end") - pl.col("_start").fill_null(0)) / FPS).alias(name)
            )
            .drop("_start", "_end")
        )

    @cached_property
    def structure(self) -> pl.DataFrame:
        """The play's structure just before the shot, from `Playbook` on every game.

        Read on the frame before the release: at the release itself `phases` is
        already `finish` on some shots. `phase`: transition / advance / set / late /
        finish (an earlier shot in the same chance), null off play. `alignment`:
        the offence's alignment segment, `unstructured` in a set where no template
        fits, `no set` outside a half-court set.
        """
        before = self.shots.select(
            shotId="id",
            gameId="gameId",
            period="period",
            frameIdx=pl.col("startFrame") - 1,
        )
        plays = Playbook(orient(self.handle.tracking, self.handle.signs))
        phases = (
            plays.phases().select("gameId", "period", "frameIdx", "phase").collect()
        )
        segments = (
            plays.alignments()
            .select("gameId", "period", "alignment", "startFrame", "endFrame")
            .collect()
        )
        aligned = before.join_where(
            segments,
            pl.col("gameId") == pl.col("gameId_right"),
            pl.col("period") == pl.col("period_right"),
            pl.col("frameIdx").is_between("startFrame", "endFrame"),
        ).select(
            "shotId",
            alignment=pl.col("alignment").cast(pl.String).fill_null("unstructured"),
        )
        return (
            before.join(phases, on=["gameId", "period", "frameIdx"], how="left")
            .join(aligned, on="shotId", how="left")
            .select(
                "shotId", "phase", alignment=pl.col("alignment").fill_null("no set")
            )
        )


def _is_shooter(column: str) -> pl.Expr:
    """True where `column` names the row's shooter."""
    return pl.col(column) == pl.col("shooterId")


def _last(table: pl.DataFrame, frame: str = "startFrame") -> pl.DataFrame:
    """Each shot's latest event in `table`."""
    return table.sort(frame).group_by("shotId").last()


def _has(table: pl.DataFrame) -> pl.Expr:
    """True for the shots with at least one event in `table`."""
    return pl.col("shotId").is_in(table["shotId"].implode())


def _defence_table(release: pl.DataFrame, shooters: pl.DataFrame) -> pl.DataFrame:
    """Each defender against the shooter at the release: one row per defender per shot.

    `release` is `ShotFeatures._players_at_release`; `shooters` maps `shotId` to
    `shooterId`. Every per-defender quantity the blocks aggregate is computed
    here, once: `dist` and `time` (`time_to_reach`) to the shooter, `hoop` (to the
    hoop), `angle` (degrees between defender and hoop seen from the shooter),
    `onTheWay` (between shooter and hoop, within `LANE_OPEN_DISTANCE` of the
    line), `closing` (speed toward the shooter); plus the shooter's own `sx`,
    `sy`, velocity `svx`, `svy`, acceleration `sax`, `say`, and `ux`, `uy`, the
    unit vector from shooter to hoop.
    """
    length = distance(pl.col("x"), pl.col("y"), FIBA.hoop_x, FIBA.hoop_y)
    shooter = (
        release.join(shooters, on="shotId")
        .filter(pl.col("playerId") == pl.col("shooterId"))
        .select(
            "shotId",
            sx="x",
            sy="y",
            svx="vx",
            svy="vy",
            sax="ax",
            say="ay",
            ux=(FIBA.hoop_x - pl.col("x")) / length,
            uy=(FIBA.hoop_y - pl.col("y")) / length,
        )
    )
    x, y, sx, sy = pl.col("x"), pl.col("y"), pl.col("sx"), pl.col("sy")
    along, off = to_segment(x, y, sx, sy, FIBA.hoop_x, FIBA.hoop_y, clip=False)
    dist = distance(x, y, sx, sy)
    return (
        release.filter(~IS_ATTACK)
        .join(shooter, on="shotId")
        .with_columns(
            dist=dist,
            time=time_to_reach(x, y, pl.col("vx"), pl.col("vy"), sx, sy),
            hoop=distance_to_hoop(x, y),
            angle=(((x - sx) * pl.col("ux") + (y - sy) * pl.col("uy")) / dist)
            .clip(-1.0, 1.0)
            .arccos()
            .degrees(),
            onTheWay=(along > 0) & (along < 1) & (off <= LANE_OPEN_DISTANCE),
            closing=((sx - x) * pl.col("vx") + (sy - y) * pl.col("vy")) / dist,
        )
    )


def _contest(defence: pl.DataFrame) -> pl.DataFrame:
    """Where the defenders are, per shot, from a `_defence_table`: `closestDist`, `secondDist`,
    `closestAngle`, `within2` / `within4` / `within6`, `contestTime`, `secondContestTime` (see
    `ShotFeatures.pressure`)."""
    near = pl.col("dist").sort()
    return defence.group_by("shotId").agg(
        closestDist=near.get(0),
        secondDist=near.get(1),
        closestAngle=pl.col("angle").sort_by("dist").first(),
        within2=(pl.col("dist") <= 2).sum(),
        within4=(pl.col("dist") <= 4).sum(),
        within6=(pl.col("dist") <= 6).sum(),
        contestTime=pl.col("time").sort().get(0),
        secondContestTime=pl.col("time").sort().get(1),
    )


def _rim_protection(paint: pl.DataFrame, defence: pl.DataFrame) -> pl.DataFrame:
    """The rim protector against the shooter, per shot: `Space.paint_protection` rows keyed by `shotId`
    (`rimProtectorId`, `rimDist`, `inKey`, `inRestricted`) with, from a `_defence_table`, the protector's
    `rimToShooter` and `rimTime` and `between`, defenders on the way (see `ShotFeatures.rim`)."""
    protector = defence.select(
        "shotId", rimProtectorId="playerId", rimToShooter="dist", rimTime="time"
    )
    between = defence.group_by("shotId").agg(between=pl.col("onTheWay").sum())
    return (
        paint.join(protector, on=["shotId", "rimProtectorId"], how="left")
        .join(between, on="shotId", how="left")
        .select(
            "shotId",
            "rimDist",
            "rimToShooter",
            "rimTime",
            "inKey",
            "inRestricted",
            "between",
        )
    )


def _motion(defence: pl.DataFrame) -> pl.DataFrame:
    """The shooter's and the closest defender's motion along and across the shot line, per shot, from a
    `_defence_table` (see `ShotFeatures.kinematics`)."""
    ux, uy = pl.col("ux"), pl.col("uy")
    along = lambda a, b: pl.col(a) * ux + pl.col(b) * uy
    # Toward the shooter's left: facing the hoop along (ux, uy), their left is (uy, -ux).
    drift = lambda a, b: pl.col(a) * uy - pl.col(b) * ux
    across = lambda a, b: drift(a, b).abs()
    return (
        defence.sort("dist")
        .group_by("shotId")
        .first()  # the closest defender
        .select(
            "shotId",
            shooterAlong=along("svx", "svy"),
            shooterAcross=across("svx", "svy"),
            shooterDrift=drift("svx", "svy"),
            shooterAccelAlong=along("sax", "say"),
            shooterAccelAcross=across("sax", "say"),
            closestAlong=along("vx", "vy"),
            closestAcross=across("vx", "vy"),
            closestAccelAlong=along("ax", "ay"),
            closestAccelAcross=across("ax", "ay"),
            closingSpeed="closing",
        )
    )


def _control_around(
    players: pl.DataFrame, shooters: pl.DataFrame, kappa: float = CONTROL_KAPPA
) -> pl.DataFrame:
    """`spaceAround` and `rimControl` per shot (see `ShotFeatures.space`): court
    control evaluated only at the `_DISC` points around the shooter and the hoop,
    not over the whole court grid. Every shot has its ten players, so they are
    sorted once and read as arrays of ten."""
    p = (
        players.join(shooters, on="shotId")
        .sort("shotId", "playerId")
        .with_columns(shooter=pl.col("playerId") == pl.col("shooterId"))
    )
    ids = p["shotId"].unique(maintain_order=True)
    ten = lambda c: p[c].to_numpy().reshape(len(ids), -1)
    x, y, vx, vy, team, me = (
        ten("x"),
        ten("y"),
        ten("vx"),
        ten("vy"),
        ten("teamId"),
        ten("shooter"),
    )
    offence = ten("offTeamId")[:, 0]
    hoop = np.array([[FIBA.hoop_x, FIBA.hoop_y]])
    around, rim = np.empty(len(ids)), np.empty(len(ids))
    for i in range(len(ids)):
        cells = np.vstack([_DISC + [x[i][me[i]][0], y[i][me[i]][0]], hoop])
        frame = {
            "x": x[i],
            "y": y[i],
            "vx": vx[i],
            "vy": vy[i],
            "teamId": team[i],
            "offTeamId": offence[i],
        }
        control = p_attack(frame, cells, kappa)
        around[i], rim[i] = control[:-1].mean(), control[-1]
    return pl.DataFrame({"shotId": ids, "spaceAround": around, "rimControl": rim})


def xy(
    table: pl.DataFrame,
    label: str = "outcome",
    *,
    min_level: int = MIN_LEVEL_SHOTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """A `ShotFeatures.table` as arrays for scikit-learn and the like.

    Returns `X` (float, text columns one-hot with a column for null, booleans as
    0/1, other nulls as NaN), `y` (0/1), `groups` (`gameId`, for leave-one-game-out)
    and the feature names, in `X`'s column order.

    A text value on fewer than `min_level` shots of `table` becomes `rare`, so
    rare values (ice, blitz) pool instead of making near-empty columns, and get
    their own once the data has enough. It counts shots, never outcomes.
    """
    features = table.drop("shotId", "gameId", label)
    text = [
        c
        for c, t in features.schema.items()
        if t in (pl.String, pl.Categorical, pl.Enum)
    ]
    features = features.with_columns(pl.col(text).cast(pl.String))
    for c in text:
        rare = (
            features[c]
            .value_counts()
            .filter(pl.col("count") < min_level)[c]
            .drop_nulls()
        )
        features = features.with_columns(
            pl.when(pl.col(c).is_in(rare.implode()))
            .then(pl.lit("rare"))
            .otherwise(pl.col(c))
            .alias(c)
        )
    features = features.to_dummies(text) if text else features
    features = features.with_columns(pl.all().cast(pl.Float64))
    return (
        features.to_numpy(),
        table[label].cast(pl.Int8).to_numpy(),
        table["gameId"].to_numpy(),
        features.columns,
    )

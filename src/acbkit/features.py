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

from acbkit.court import FIBA, distance, distance_to_hoop, in_paint, in_restricted_area
from acbkit.load import Tracked
from acbkit.models.control import CONTROL_SCALE, Control, _p_attack
from acbkit.models.kinematics import (
    K_ACCELERATION,
    K_VELOCITY,
    Kinematics,
    time_to_reach,
)
from acbkit.models.matchups import Matchups
from acbkit.models.playbook import Playbook
from acbkit.models.space import LANE_OPEN_DISTANCE, Space, _to_segment
from acbkit.window import FPS, orient

__all__ = ["BLOCKS", "MIN_LEVEL_SHOTS", "SPACE_RADIUS", "ShotFeatures", "xy"]

#: Every block `ShotFeatures.table` can join, in the order it joins them.
BLOCKS = ("geometry", "shot_type", "contest", "tempo",
          "pressure", "rim", "kinematics", "space", "gravity", "context", "structure")

#: Frames before the release at which acceleration is read: its centred difference
#: of velocity (`K_ACCELERATION` a side, each velocity `K_VELOCITY` a side) then
#: ends at the release. 0.2 s.
_ACCELERATION_LAG = K_VELOCITY + K_ACCELERATION
#: Fewest shots a text value needs in `xy` to get its own column; rarer values become
#: `rare` in that table only, so a value grows its own column as data arrives.
#: Convention: the floor exp1 used for residual groups. Counts shots, not outcomes.
MIN_LEVEL_SHOTS = 20
#: Feet around the shooter over which `space` averages court control: the outer of
#: `pressure`'s contest rings (2 / 4 / 6 ft). Convention.
SPACE_RADIUS = 6.0
#: Offsets of a 1 ft grid inside `SPACE_RADIUS`: 113 points, the shooter's spot included.
_DISC = np.array([(dx, dy) for dx in range(-6, 7) for dy in range(-6, 7) if dx * dx + dy * dy <= SPACE_RADIUS ** 2],
                 dtype=float)
#: The tracking columns `_frames` keeps: what the blocks and the models they call
#: read. The other 16 (clocks, possession ids, jersey, detection, ball height...)
_FRAME_COLUMNS = ("eventId", "gameId", "period", "frameIdx", "frameOffset", "offTeamId", "teamId",
                  "playerId", "x", "y", "sign", "inPlay", "ballHandlerId", "ballX", "ballY", "guardingId")
#: Seconds before the release that `_frames` holds: the longest any block reads,
#: `help_defense`, whose matchups need a primary man from about 2 s of play. 2 s and
#: 4 s give the same help at release (680 vs 682 rim helpers).
_HELP_BEFORE = 4.0


@dataclass(frozen=True)
class ShotFeatures:
    """Features for every box-score field-goal attempt with a location.

    Pass `season.tracked` for every tracked game, or a `Game` for one.
    """

    handle: Tracked = field(repr=False)

    @cached_property
    def shots(self) -> pl.DataFrame:
        """Field goal attempts with a tracked location"""
        return self.handle.field_goal_attempts.filter(pl.col("location").is_not_null())

    def table(self, *blocks: str) -> pl.DataFrame:
        """`shotId`, `gameId`, `outcome` and the named blocks, one row per shot.

        Raises
        ------
        ValueError
            If a name is not in `BLOCKS`.
        """
        if unknown := [b for b in blocks if b not in BLOCKS]:
            raise ValueError(f"unknown blocks {unknown}. Available: {list(BLOCKS)}")
        out = self.shots.select(shotId="id", gameId="gameId", outcome="outcome")
        for block in blocks:
            out = out.join(getattr(self, block), on="shotId", how="left")
        return out

    # ---------------------------------------------------------------- shipped

    @cached_property
    def geometry(self) -> pl.DataFrame:
        """Where the shot was taken from.

        `distance` to the hoop in feet; `x` and `absY` from `location`, oriented
        so the hoop is at x = -40.75 and folded left onto right; `angle` in
        degrees off the line through the hoop along the court, 0 straight on and
        90 along the baseline; `three`.

        `location` is the shooter's tracking position at release.
        Some small exceptions next to the corner three point line, use the shipped
        location, which agrees with `three`.
        """
        x, y = pl.col("location").list.get(0), pl.col("location").list.get(1).abs()
        return self.shots.select(
            shotId="id", distance="distance", x=x, absY=y,
            angle=pl.arctan2(y, x - FIBA.hoop_x).degrees(), three="three")

    @cached_property
    def shot_type(self) -> pl.DataFrame:
        """What kind of shot, as SkillCorner labels it: `shotType`,
        `complexShotType`, `catchAndShoot`, `createdFromPaint`."""
        return self.shots.select(shotId="id", shotType="shotType", complexShotType="complexShotType",
                                 catchAndShoot="catchAndShoot", createdFromPaint="createdFromPaint")

    @cached_property
    def contest(self) -> pl.DataFrame:
        """The shipped contest: `closestDefDist` in feet and `contestLevel`.

        `blocked` is folded into `plus`: a blocked shot always misses, so as a
        level of its own it is the outcome.
        """
        return self.shots.select(shotId="id", closestDefDist="closestDefDist",
                                 contestLevel=pl.col("contestLevel").replace("blocked", "plus"))

    @cached_property
    def tempo(self) -> pl.DataFrame:
        """When in the possession: `shotClock`, `releaseTime` (catch to release,
        seconds), `dribblesBefore`, `period`, `gameClock` at release, and
        `transition` from the shot's chance. `releaseTime` and `dribblesBefore`
        are null for shots without a touch (tips, putbacks)."""
        chances = self.handle.events("chances").select(chanceId="id", transition="transition")
        return (self.shots
                .join(chances, on="chanceId", how="left")
                .select(shotId="id", shotClock="shotClock", releaseTime="releaseTime",
                        dribblesBefore="dribblesBefore", period="period",
                        gameClock="startGameClock", transition="transition"))

    # --------------------------------------------------------------- tracking

    @cached_property
    def _frames(self) -> pl.DataFrame:
        """Every player in the last `_HELP_BEFORE` seconds up to each release,
        oriented, in the `_FRAME_COLUMNS` the blocks use: tracking is read once and
        every tracking block slices this by `frameOffset` (0 at the release, never
        above it)."""
        return self.handle.event_windows(self.shots, before=_HELP_BEFORE).select(_FRAME_COLUMNS).collect()

    def _last(self, frames: int) -> pl.LazyFrame:
        """The last `frames` frames before each release, and the release."""
        return self._frames.lazy().filter(pl.col("frameOffset") >= -frames)

    @cached_property
    def _players_at_release(self) -> pl.DataFrame:
        """Every player at each shot's release: one row per player per shot.

        `x`, `y` at the release frame, oriented; `vx`, `vy` from `K_VELOCITY`
        frames earlier and `ax`, `ay` from `_ACCELERATION_LAG` frames earlier, so
        each centred difference ends at the release — taken at the release itself
        it would read the shot's aftermath. One `Kinematics` pass gives both.
        Missing motion (a window cut short) is 0.
        """
        unmasked = (self._last(2 * _ACCELERATION_LAG)
                    .with_columns(isDetected=pl.lit(True)).drop("predError", strict=False))
        motion = (Kinematics(unmasked).acceleration()                   # camera frame
                  .filter(pl.col("frameOffset").is_in([-K_VELOCITY, -_ACCELERATION_LAG]))
                  .select("eventId", "playerId", "frameOffset", "vx", "vy", "ax", "ay")
                  .collect())
        velocity = motion.filter(pl.col("frameOffset") == -K_VELOCITY).select("eventId", "playerId", "vx", "vy")
        accel = motion.filter(pl.col("frameOffset") == -_ACCELERATION_LAG).select("eventId", "playerId", "ax", "ay")
        return (self._frames.filter(pl.col("frameOffset") == 0)
                .join(velocity, on=["eventId", "playerId"], how="left")
                .join(accel, on=["eventId", "playerId"], how="left")
                .with_columns((pl.col(c) * pl.col("sign")).fill_null(0.0) for c in ("vx", "vy", "ax", "ay"))
                .rename({"eventId": "shotId"}))

    @cached_property
    def _defence(self) -> pl.DataFrame:
        """Each defender against the shooter at the release; see `_defence_table`."""
        return _defence_table(self._players_at_release, self.shots.select(shotId="id", shooterId="shooterId"))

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
        release = self.shots.select(eventId="id", frameIdx="startFrame", attackerId="shooterId")
        scores = (Matchups(self._last(2 * K_VELOCITY)).pressure()
                  .join(release.lazy(), on=["eventId", "frameIdx", "attackerId"])
                  .group_by(shotId="eventId")
                  .agg(pressureMax=pl.col("pressure").max(), pressureSum=pl.col("pressure").sum())
                  .collect())
        near = pl.col("dist").sort()
        return (self._defence.group_by("shotId")
                .agg(closestDist=near.get(0), secondDist=near.get(1),
                     closestAngle=pl.col("angle").sort_by("dist").first(),
                     within2=(pl.col("dist") <= 2).sum(), within4=(pl.col("dist") <= 4).sum(),
                     within6=(pl.col("dist") <= 6).sum(),
                     contestTime=pl.col("time").sort().get(0),
                     secondContestTime=pl.col("time").sort().get(1))
                .join(scores, on="shotId", how="left"))

    @cached_property
    def rim(self) -> pl.DataFrame:
        """Rim protection at the release, from tracking.

        The rim protector — the defender nearest the hoop — from `_defence`:
        `rimDist` to the hoop and `rimToShooter` to the shooter in feet, and
        `rimTime`, their `time_to_reach` to the shooter in seconds. `inKey` and
        `inRestricted`: defenders in the key and the restricted area. `between`:
        defenders on the way, between the shooter and the hoop and within
        `LANE_OPEN_DISTANCE` (3 ft) of that line.

        Help, from `Matchups.help_defense` on all of `_frames`: `rimHelp`,
        `ballHelp`, `manHelp`, the defenders off their man toward each. Null
        where matchups are not decoded — anyone outside the attacking half
        (mostly transition) or the release not in play: 102 of 1,322 shots.
        """
        release = self.shots.select(eventId="id", frameIdx="startFrame")
        toward = pl.col("toward")
        help_ = (Matchups(self._frames.lazy()).help_defense()
                 .join(release.lazy(), on=["eventId", "frameIdx"])
                 .group_by(shotId="eventId")
                 .agg(rimHelp=(toward == "rim").sum(), ballHelp=(toward == "ball").sum(),
                      manHelp=(toward == "man").sum())
                 .collect())
        x, y = pl.col("x"), pl.col("y")
        protector = pl.col("hoop").arg_min()
        return (self._defence.group_by("shotId")
                .agg(rimDist=pl.col("hoop").min(),
                     rimToShooter=pl.col("dist").get(protector),
                     rimTime=pl.col("time").get(protector),
                     inKey=in_paint(x, y).sum(), inRestricted=in_restricted_area(x, y).sum(),
                     between=pl.col("onTheWay").sum())
                .join(help_, on="shotId", how="left"))

    @cached_property
    def kinematics(self) -> pl.DataFrame:
        """How the shooter and the closest defender are moving at the release.

        In ft/s and ft/s^2, split along the shot line (shooter
        to hoop: positive toward the hoop) and across it (unsigned): the
        shooter's `shooterAlong`, `shooterAcross`, `shooterAccelAlong`,
        `shooterAccelAcross`; the closest defender's `closestAlong`,
        `closestAcross`, `closestAccelAlong`, `closestAccelAcross`; and
        `closingSpeed`, how fast that defender closes on the shooter (positive
        approaching). Velocity and acceleration are `_players_at_release`'s, both ending at
        the release.
        """
        ux, uy = pl.col("ux"), pl.col("uy")
        along = lambda a, b: pl.col(a) * ux + pl.col(b) * uy
        across = lambda a, b: (pl.col(a) * uy - pl.col(b) * ux).abs()
        return (self._defence.sort("dist").group_by("shotId").first()          # the closest defender
                .select("shotId",
                        shooterAlong=along("svx", "svy"), shooterAcross=across("svx", "svy"),
                        shooterAccelAlong=along("sax", "say"), shooterAccelAcross=across("sax", "say"),
                        closestAlong=along("vx", "vy"), closestAcross=across("vx", "vy"),
                        closestAccelAlong=along("ax", "ay"), closestAccelAcross=across("ax", "ay"),
                        closingSpeed="closing"))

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
        (`Control`'s arrival times and `CONTROL_SCALE`), and `rimControl`, the
        same at the hoop. Both use each player's velocity from `_players_at_release`.
        """
        at = self._last(0)
        team = ["gameId", "period", "frameIdx", "eventId", "teamId", "offTeamId"]
        shape = (Space(at).convex_hull().join(Space(at).spread(), on=team)
                 .join(Space(at).length_width(), on=team)
                 .select("eventId", "hullArea", "spread", "width",
                         attack=pl.col("teamId") == pl.col("offTeamId"))
                 .collect())
        off, dfn = shape.filter("attack"), shape.filter(~pl.col("attack"))
        zone = pl.col("courtZone")
        zones = (Space(at).player_zones().filter(pl.col("teamId") == pl.col("offTeamId"))
                 .group_by("eventId")
                 .agg(cornerAttackers=zone.is_in(["left corner three", "right corner three"]).sum(),
                      paintAttackers=zone.is_in(["ra", "key"]).sum())
                 .collect())
        shooters = self.shots.select(eventId="id", playerId="shooterId")
        voronoi = (Control(at).attacking_half_voronoi().join(shooters.lazy(), on=["eventId", "playerId"])
                   .select("eventId", shooterVoronoi="voronoiArea").collect())
        return (off.select("eventId", offHull="hullArea", offSpread="spread", offWidth="width")
                .join(dfn.select("eventId", defHull="hullArea", defSpread="spread"), on="eventId")
                .with_columns(hullRatio=pl.col("offHull") / pl.col("defHull"))
                .join(zones, on="eventId", how="left")
                .join(voronoi, on="eventId", how="left")
                .rename({"eventId": "shotId"})
                .join(_control_around(self._players_at_release, self.shots.select(shotId="id", shooterId="shooterId")),
                      on="shotId", how="left"))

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
        release = self.shots.select(eventId="id", frameIdx="startFrame", shooterId="shooterId")
        shooter = pl.col("attackerId") == pl.col("shooterId")
        g = pl.col("gravity")
        drawn = (Matchups(self._frames.lazy()).gravity()
                 .join(release.lazy(), on=["eventId", "frameIdx"])
                 .group_by(shotId="eventId")
                 .agg(shooterGravity=g.filter(shooter).first(), teammatesGravity=g.filter(~shooter).sum(),
                      teammatesMaxGravity=g.filter(~shooter).max())
                 .collect())
        return self.shots.select(shotId="id").join(drawn, on="shotId", how="left")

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
        could cut it (null without a pass, or on the 25 throws with no ball handler);
        `offScreen` (cutter of an off-ball screen), `shooterDrove` and `blowby`
        (their own drive, finished by the release), `postUp`, `isolation`,
        `assistOpp`.

        The possession so far: `passesBefore` (completed), `chanceSeconds`, and
        `chanceStart`, how the chance began (`FGORB` / `FTORB` mark putbacks).
        """
        rel = self.shots.select(shotId="id", chanceId="chanceId", release="startFrame", shooterId="shooterId")
        release, shooter = pl.col("release"), lambda c: pl.col(c) == pl.col("shooterId")
        # Each action table once: its events in the shot's chance, started by the release.
        events = {t: self.handle.events(t).drop("shotClock", strict=False).join(rel, on="chanceId")
                     .filter(pl.col("startFrame") <= release)
                  for t in ("picks", "handoffs", "off_ball_screens", "drives", "posts", "isolations",
                            "passes")}

        def last(table: pl.DataFrame, frame: str = "startFrame") -> pl.DataFrame:
            """Each shot's latest event in `table`."""
            return table.sort(frame).group_by("shotId").last()

        def has(table: pl.DataFrame) -> pl.Expr:
            """True for the shots with at least one event in `table`."""
            return pl.col("shotId").is_in(table["shotId"].implode())

        drives = events["drives"].filter(shooter("ballhandlerId"), pl.col("endFrame") <= release)
        passes = events["passes"].filter("complete", pl.col("endFrame") <= release)
        pick = last(events["picks"]).select(
            "shotId", pickCoverage="bhrDefType", screenerCoverage="scrDefType", pickLocation="locationType",
            shooterInPick=pl.when(shooter("ballhandlerId")).then(pl.lit("handler"))
                            .when(shooter("screenerId")).then(pl.lit("screener")).otherwise(pl.lit("neither")),
            secondsSincePick=(release - pl.col("startFrame")) / FPS)
        catch = last(passes.filter(shooter("receiverId")), "endFrame")
        # The lane of that pass when it was thrown. Velocity there needs K_VELOCITY frames
        # past the throw: still before the shot, since a pass is caught before it is shot.
        throw = catch.select("id", "gameId", "period", "startFrame", "offTeamId")
        lane = (Control(self.handle.event_windows(throw, before=K_VELOCITY / FPS, after=K_VELOCITY / FPS))
                .lane_interception()
                .join(catch.lazy().select(eventId="id", frameIdx="startFrame", passerId="passerId",
                                          receiverId="receiverId", shotId="shotId"),
                      on=["eventId", "frameIdx", "passerId", "receiverId"])
                .select("shotId", passLaneMargin="laneMargin")
                .collect())
        catch = catch.select("shotId", passDistance="distance",
                             kickOut=pl.col("passerRegion").is_in(["ra", "key"])).join(lane, on="shotId", how="left")
        chances = self.handle.events("chances").select(chanceId="id", chanceFrame="startFrame",
                                                       chanceStart="startType")
        return (self.shots.select(shotId="id", chanceId="chanceId", release="startFrame", assistOpp="assistOpp")
                .with_columns(hadPick=has(events["picks"]), hadHandoff=has(events["handoffs"]),
                              hadOffBallScreen=has(events["off_ball_screens"]), hadDrive=has(events["drives"]),
                              hadPost=has(events["posts"]), hadIso=has(events["isolations"]),
                              offScreen=has(events["off_ball_screens"].filter(shooter("cutterId"))),
                              shooterDrove=has(drives), blowby=has(drives.filter("blowby")),
                              postUp=has(events["posts"].filter(shooter("ballhandlerId"))),
                              isolation=has(events["isolations"].filter(shooter("ballhandlerId"))))
                .join(pick, on="shotId", how="left")
                .join(catch, on="shotId", how="left")
                .join(passes.group_by("shotId").agg(passesBefore=pl.len()), on="shotId", how="left")
                .join(chances, on="chanceId", how="left")
                # A missing pick or pass is "none of them", except for its numbers.
                .with_columns(pl.col("pickCoverage", "screenerCoverage", "pickLocation", "shooterInPick")
                                .fill_null("no pick"),
                              pl.col("kickOut").fill_null(False),
                              pl.col("passesBefore").fill_null(0),
                              # 3 shots start their chance just after the release (tip-ins on the
                              # rebound's frame, one backwards chance): no possession time yet, so 0.
                              chanceSeconds=((release - pl.col("chanceFrame")) / FPS).clip(0.0))
                .drop("chanceId", "release", "chanceFrame"))

    @cached_property
    def structure(self) -> pl.DataFrame:
        """The play's structure just before the shot, from `Playbook` on every game.

        Read on the frame before the release: at the release itself `phases` is
        already `finish` on some shots. `phase`: transition / advance / set / late /
        finish (an earlier shot in the same chance), null off play. `alignment`:
        the offence's alignment segment, `unstructured` in a set where no template
        fits, `no set` outside a half-court set.

        Neither reads past the release: a set ends at its shot, and the race that
        decides `transition` is settled once the ball is in the frontcourt, where
        every shot is taken. About 5 s and 2 GB for all ten games.
        """
        before = self.shots.select(shotId="id", gameId="gameId", period="period",
                                   frameIdx=pl.col("startFrame") - 1)
        plays = Playbook(orient(self.handle.tracking, self.handle.signs))
        phases = plays.phases().select("gameId", "period", "frameIdx", "phase").collect()
        segments = plays.alignments().select("gameId", "period", "alignment", "startFrame", "endFrame").collect()
        aligned = (before.join_where(segments, pl.col("gameId") == pl.col("gameId_right"),
                                     pl.col("period") == pl.col("period_right"),
                                     pl.col("frameIdx").is_between("startFrame", "endFrame"))
                   .select("shotId", alignment=pl.col("alignment").cast(pl.String).fill_null("unstructured")))
        return (before.join(phases, on=["gameId", "period", "frameIdx"], how="left")
                .join(aligned, on="shotId", how="left")
                .select("shotId", "phase", alignment=pl.col("alignment").fill_null("no set")))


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
    shooter = (release.join(shooters, on="shotId")
                      .filter(pl.col("playerId") == pl.col("shooterId"))
                      .select("shotId", sx="x", sy="y", svx="vx", svy="vy", sax="ax", say="ay",
                              ux=(FIBA.hoop_x - pl.col("x")) / length,
                              uy=(FIBA.hoop_y - pl.col("y")) / length))
    x, y, sx, sy = pl.col("x"), pl.col("y"), pl.col("sx"), pl.col("sy")
    along, off = _to_segment("x", "y", sx, sy, FIBA.hoop_x, FIBA.hoop_y, clip=False)
    dist = distance(x, y, sx, sy)
    return (release.filter(pl.col("teamId") != pl.col("offTeamId"))
                   .join(shooter, on="shotId")
                   .with_columns(dist=dist,
                                 time=time_to_reach(x, y, pl.col("vx"), pl.col("vy"), sx, sy),
                                 hoop=distance_to_hoop(x, y),
                                 angle=(((x - sx) * pl.col("ux") + (y - sy) * pl.col("uy")) / dist)
                                       .clip(-1.0, 1.0).arccos().degrees(),
                                 onTheWay=(along > 0) & (along < 1) & (off <= LANE_OPEN_DISTANCE),
                                 closing=((sx - x) * pl.col("vx") + (sy - y) * pl.col("vy")) / dist))


def _control_around(players: pl.DataFrame, shooters: pl.DataFrame,
                    scale: float = CONTROL_SCALE) -> pl.DataFrame:
    """`spaceAround` and `rimControl` per shot (see `ShotFeatures.space`): court
    control evaluated only at the `_DISC` points around the shooter and the hoop,
    not over the whole court grid. Every shot has its ten players, so they are
    sorted once and read as arrays of ten."""
    p = (players.join(shooters, on="shotId")
                .sort("shotId", "playerId")
                .with_columns(shooter=pl.col("playerId") == pl.col("shooterId")))
    ids = p["shotId"].unique(maintain_order=True)
    ten = lambda c: p[c].to_numpy().reshape(len(ids), -1)
    x, y, vx, vy, team, me = ten("x"), ten("y"), ten("vx"), ten("vy"), ten("teamId"), ten("shooter")
    offence = ten("offTeamId")[:, 0]
    hoop = np.array([[FIBA.hoop_x, FIBA.hoop_y]])
    around, rim = np.empty(len(ids)), np.empty(len(ids))
    for i in range(len(ids)):
        cells = np.vstack([_DISC + [x[i][me[i]][0], y[i][me[i]][0]], hoop])
        frame = {"x": x[i], "y": y[i], "vx": vx[i], "vy": vy[i], "teamId": team[i], "offTeamId": offence[i]}
        control = _p_attack(frame, cells, scale)
        around[i], rim[i] = control[:-1].mean(), control[-1]
    return pl.DataFrame({"shotId": ids, "spaceAround": around, "rimControl": rim})


def xy(table: pl.DataFrame, label: str = "outcome", *, min_level: int = MIN_LEVEL_SHOTS,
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
    text = [c for c, t in features.schema.items() if t in (pl.String, pl.Categorical, pl.Enum)]
    features = features.with_columns(pl.col(text).cast(pl.String))
    for c in text:
        rare = features[c].value_counts().filter(pl.col("count") < min_level)[c].drop_nulls()
        features = features.with_columns(pl.when(pl.col(c).is_in(rare.implode())).then(pl.lit("rare"))
                                           .otherwise(pl.col(c)).alias(c))
    features = features.to_dummies(text) if text else features
    features = features.with_columns(pl.all().cast(pl.Float64))
    return (features.to_numpy(), table[label].cast(pl.Int8).to_numpy(),
            table["gameId"].to_numpy(), features.columns)

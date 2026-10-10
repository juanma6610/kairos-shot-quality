"""What happens around a shot's rebound: who crashes, who gets back, who has position.

`Rebounding` takes shot windows — every frame from each shot's release to
`REBOUND_WINDOW` seconds after, oriented to the shooting team's attack, so the
hoop and "back" mean the same throughout:

>>> r = Rebounding(game.event_windows(shots, after=REBOUND_WINDOW))

and answers, each a tidy table:

Where everyone is, one row per player per shot
    `positioning`: distance to the hoop at release and when the ball arrives,
    whether an attacker is crashing, and whether a defender has boxed them out.
How many commit, one row per shot
    `crash`: attackers within `CRASH_RADIUS` when the ball arrives.
How many got back, one row per defensive rebound
    `balance`: the shooting team's players deeper than `FAR_DISTANCE` when the
    rebound is taken.

The shot and rebound tables say when the ball arrives (`shots.endFrame`), who
shot, and when the rebound came (`rebounds.startFrame`); the frames say where
everyone was. Thresholds were set from where rebounds are actually taken, not
fitted on what they predict, so the offensive-rebound and transition rates
quoted below are independent checks.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from acbkit.court import FAR_DISTANCE, FIBA, distance, distance_to_hoop
from acbkit.models.model import Model
from acbkit.models.space import _to_segment

__all__ = ["BOX_OUT_LINE", "BOX_OUT_REACH", "CRASH_RADIUS", "REBOUND_WINDOW", "Rebounding"]

#: Seconds after release a window must reach to hold the rebound: 99% of field-goal
#: rebounds come within 6.3 s (median 2.0 s). Pass it to `event_windows(after=...)`.
REBOUND_WINDOW = 6.5
#: Feet from the hoop, when the ball arrives, inside which an attacker is crashing.
#: Where rebounds are taken from: 82% of rebounders are within it at arrival
#: (74% within 10 ft, 91% within 15). Offensive-rebound rate by crashers (non-shooting
#: attackers inside it), 0 to 3: 15%, 26%, 32%, 42%. How fast an attacker moves in
#: during the flight predicts nothing (25-32% at every count), so it is not used.
CRASH_RADIUS = 12.0
#: A defender boxes an attacker out when nearer the hoop, within `BOX_OUT_REACH` of
#: them, and within this many feet of the line from the attacker to the hoop. A
#: boxed attacker inside `CRASH_RADIUS` gets the offensive rebound 12% of the time,
#: a free one 17% — the right way, but the intervals overlap (850 attackers).
BOX_OUT_LINE = 2.0
#: Feet between attacker and defender for a box-out: in contact range. Convention.
BOX_OUT_REACH = 6.0


@dataclass(frozen=True)
class Rebounding(Model):
    """Crashing, balance and position around field-goal rebounds.

    Needs shot windows from `event_windows`, which orient every frame of a
    window to the shot's attacking team and carry its `eventId`:

    >>> Rebounding(season.tracked.event_windows(shots, after=REBOUND_WINDOW)).crash(shots)
    """

    requires = ("gameId", "period", "frameIdx", "eventId", "playerId", "teamId", "offTeamId",
                "x", "y", "sign")
    crash_radius = CRASH_RADIUS
    box_out_line = BOX_OUT_LINE
    box_out_reach = BOX_OUT_REACH

    def positioning(self, shots: pl.DataFrame) -> pl.LazyFrame:
        """Where every player is at a shot's release and when the ball arrives.

        One row per player per shot in the windows: `shotId`, `playerId`,
        `teamId`, `attacker`, `shooter`, `releaseDistance` and `arrivalDistance`
        to the hoop in feet; for attackers other than the shooter, `crashing`
        (inside `crash_radius` at arrival) and, when crashing, `boxedOut` (a
        defender nearer the hoop, within `box_out_reach` of them and
        `box_out_line` of their line to the hoop). `shots` is the shots table:
        its `endFrame` is when the ball arrives.
        """
        at = (shots.lazy().select(eventId="id", releaseFrame=pl.col("startFrame").cast(pl.Int32),
                                  arrivalFrame=pl.col("endFrame").cast(pl.Int32),
                                  shooterId=pl.col("shooterId").cast(pl.Int32)))
        f = (self.frames.join(at, on="eventId")
             .with_columns(attacker=pl.col("teamId") == pl.col("offTeamId"),
                           hoop=distance_to_hoop(pl.col("x"), pl.col("y"))))
        release = (f.filter(pl.col("frameIdx") == pl.col("releaseFrame"))
                   .select("eventId", "playerId", releaseDistance="hoop"))
        arrival = f.filter(pl.col("frameIdx") == pl.col("arrivalFrame"))
        defenders = arrival.filter(~pl.col("attacker")).select("eventId", dx="x", dy="y", dHoop="hoop")
        _, line = _to_segment("dx", "dy", pl.col("x"), pl.col("y"), FIBA.hoop_x, FIBA.hoop_y)
        gap = distance(pl.col("dx"), pl.col("dy"), pl.col("x"), pl.col("y"))
        boxed = (arrival.filter("attacker")
                 .join(defenders, on="eventId")
                 .group_by("eventId", "playerId")
                 .agg(boxedOut=((pl.col("dHoop") < pl.col("hoop")) & (gap <= self.box_out_reach)
                                & (line <= self.box_out_line)).any()))
        return (arrival
                .select("eventId", "gameId", "period", "playerId", "teamId", "attacker",
                        shooter=pl.col("playerId") == pl.col("shooterId"), arrivalDistance="hoop")
                .join(release, on=["eventId", "playerId"], how="left")
                .join(boxed, on=["eventId", "playerId"], how="left")
                .with_columns(crashing=pl.when(pl.col("attacker") & ~pl.col("shooter"))
                                       .then(pl.col("arrivalDistance") <= self.crash_radius))
                .with_columns(boxedOut=pl.when("crashing").then("boxedOut"))
                .select(shotId="eventId", gameId="gameId", period="period", playerId="playerId",
                        teamId="teamId", attacker="attacker", shooter="shooter",
                        releaseDistance="releaseDistance", arrivalDistance="arrivalDistance",
                        crashing="crashing", boxedOut="boxedOut")
                .sort("shotId", "attacker", "playerId", descending=[False, True, False]))

    def crash(self, shots: pl.DataFrame) -> pl.LazyFrame:
        """How many attackers commit to the glass on each shot.

        One row per shot: `shotId`, `offTeamId`, `crashers` (non-shooting
        attackers inside `crash_radius` when the ball arrives), `boxedOut` (of
        those, how many a defender has boxed out) and `defendersInside` (defenders
        inside the same radius).
        """
        p = self.positioning(shots)
        inside = pl.col("arrivalDistance") <= self.crash_radius
        return (p.group_by("shotId")
                .agg(offTeamId=pl.col("teamId").filter("attacker").first(),
                     crashers=pl.col("crashing").sum(),
                     boxedOut=pl.col("boxedOut").sum(),
                     defendersInside=(~pl.col("attacker") & inside).sum())
                .sort("shotId"))

    def balance(self, rebounds: pl.DataFrame) -> pl.LazyFrame:
        """How many of the shooting team were back when the defence took the rebound.

        One row per defensive field-goal rebound inside the windows: `reboundId`,
        `shotId`, `back` (shooting-team players deeper than `FAR_DISTANCE`, 10 m,
        from the hoop they attacked) and `deepest` (the furthest one's distance).
        After a defensive rebound the next chance is transition 48% of the time
        with nobody back, 38% with one, 26% with two.
        """
        at = (rebounds.lazy().filter("fgReb", "rebounded", "defensive")
              .select(reboundId="id", eventId="shotId", reboundFrame=pl.col("startFrame").cast(pl.Int32)))
        return (self.frames.join(at, on="eventId")
                .filter(pl.col("frameIdx") == pl.col("reboundFrame"), pl.col("teamId") == pl.col("offTeamId"))
                .with_columns(hoop=distance_to_hoop(pl.col("x"), pl.col("y")))
                .group_by("reboundId", "eventId")
                .agg(back=(pl.col("hoop") > FAR_DISTANCE).sum(), deepest=pl.col("hoop").max())
                .select("reboundId", shotId="eventId", back="back", deepest="deepest")
                .sort("shotId"))

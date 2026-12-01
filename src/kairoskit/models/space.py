"""Space models: all ten players at one instant.

`Space` takes oriented frames and answers four kinds of question, each a
tidy `LazyFrame`:

Team shape, one row per frame per team
    `centroid`, `spread`, `convex_hull`, `length_width`.
Where each player is, one row per player per frame
    `player_zones`, `centroid_distance`
    and `zone_occupancy` (time and visits per zone, in play only).
Who protects the rim, one row per frame
    `paint_protection`: the defender nearest the hoop and how many defenders
    are in the key and the restricted area.
Who is near whom
    `nearest`, one row per player per frame: nearest opponent and teammate.
    `passing_lanes`, one row per lane per frame: how close the nearest defender
    is to each line from the ball handler to a teammate, and whether it is open.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.spatial import ConvexHull, QhullError

from kairoskit.court import (
    COURT_ZONES,
    FAR_DISTANCE,
    FIBA,
    Court,
    Num,
    distance,
    distance_to_hoop,
    in_paint,
    in_restricted_area,
    is_corner,
    is_middle,
    is_three,
)
from kairoskit.models.model import IS_ATTACK, Model, ball_handler
from kairoskit.window import FPS

__all__ = ["LANE_OPEN_DISTANCE", "Space", "court_zone", "lane_pairs", "to_segment"]

#: A passing lane is open when no defender stands within this many feet of it:
#: about an arm's reach. A convention, by distance only; `Control.lane_interception`
#: scores lanes by who can reach them before the ball.
LANE_OPEN_DISTANCE = 3.0

_HULL = pl.Struct(
    {"hullArea": pl.Float64, "hullX": pl.List(pl.Float64), "hullY": pl.List(pl.Float64)}
)


@dataclass(frozen=True)
class Space(Model):
    """Team shape and player to player relations, frame by frame.

    Needs oriented frames — `game.event_windows`, `game.clock_window` — so that
    "attacking half" and "distance to the hoop" mean the same for every team.
    """

    requires = (
        "gameId",
        "period",
        "frameIdx",
        "playerId",
        "teamId",
        "offTeamId",
        "x",
        "y",
        "sign",
    )

    # ------------------------------------------------------------ team shape

    def centroid(self) -> pl.LazyFrame:
        """Each team's mean position per frame: one row per frame per team."""
        return self._per_team(
            centroidX=pl.col("x").mean(), centroidY=pl.col("y").mean()
        )

    def spread(self) -> pl.LazyFrame:
        """Mean distance of a team's players from its centroid, per frame per team."""
        x, y = pl.col("x"), pl.col("y")
        return self._per_team(spread=distance(x, y, x.mean(), y.mean()).mean())

    def length_width(self) -> pl.LazyFrame:
        """Extent of the team along and across the court, per frame per team."""
        return self._per_team(
            length=pl.col("x").max() - pl.col("x").min(),
            width=pl.col("y").max() - pl.col("y").min(),
        )

    def convex_hull(self) -> pl.LazyFrame:
        """Each team's convex hull per frame: one row per frame per team.

        `hullArea` is the area the five players enclose, in square feet;
        `hullX` and `hullY` are its corners in drawing order, for `viz.hull`.
        Players standing in a line, or on top of each other, enclose nothing:
        `hullArea` is 0 and the corners are the players as given.

        Computed one team-frame at a time with `scipy.spatial.ConvexHull`, so it
        costs far more than `centroid` — slice the frames first.
        """
        return (
            self._per_team(x=pl.col("x"), y=pl.col("y"))
            .with_columns(
                hull=pl.struct("x", "y").map_elements(
                    _hull, return_dtype=_HULL, strategy="thread_local"
                )
            )
            .unnest("hull")
            .drop("x", "y")
        )

    # -------------------------------------------------- where each player is

    def centroid_distance(self) -> pl.LazyFrame:
        """Each player's distance from their own team's centroid, in feet: one
        row per player per frame. `spread` is its mean over the team; this says
        who is stretching the shape, or who has sagged off it."""
        team = [*self._frame_keys(), "teamId"]
        return self.frames.select(
            *team,
            "playerId",
            "offTeamId",
            centroidDistance=distance(
                pl.col("x"),
                pl.col("y"),
                pl.col("x").mean().over(team),
                pl.col("y").mean().over(team),
            ),
        ).sort(*team, "playerId")

    def player_zones(self) -> pl.LazyFrame:
        """The court zone each player stands in: one row per player per frame.

        `courtZone` uses SkillCorner's shot `region` names (`COURT_ZONES`), measured
        from the hoop the attack is facing — for defenders too, so a defender in
        `key` is in the paint they protect. `inPlay` comes through when the
        frames carry it; filter on it for playing time.
        """
        keys = self._frame_keys()
        play = ["inPlay"] if "inPlay" in self.columns else []
        return self.frames.select(
            *keys,
            "playerId",
            "teamId",
            "offTeamId",
            *play,
            courtZone=court_zone(pl.col("x"), pl.col("y")),
        ).sort(*keys, "teamId", "playerId")

    def zone_occupancy(self) -> pl.LazyFrame:
        """Time and visits per zone in play, per player per game.

        Playing time only, no deadball frames. `seconds` counts the
        in-play frames spent in the zone; `visits` the times the player entered
        it. A visit ends at a change of zone or any break in play, so play
        restarting with the player still in the zone opens a new one.

        Raises
        ------
        ModelError
            If the frames carry no `inPlay`, which the cache stamps on tracking.
        """
        self._cols_required("inPlay", method="zone_occupancy")
        player = self._player_keys()
        entered = (
            (
                (pl.col("courtZone") != pl.col("courtZone").shift())
                | (pl.col("frameIdx").diff() != 1)
            )
            .fill_null(True)
            .over(player)
        )
        return (
            self.player_zones()
            .filter("inPlay")
            .sort(*player, "frameIdx")
            .with_columns(entered=entered)
            .group_by("gameId", "playerId", "teamId", "courtZone")
            .agg(seconds=pl.len() / FPS, visits=pl.col("entered").sum())
            .sort("gameId", "teamId", "playerId", "courtZone")
        )

    # ------------------------------------------------- who protects the rim

    def paint_protection(self) -> pl.LazyFrame:
        """Who protects the rim: one row per frame, for the defending team.

        `rimProtectorId`, the defender nearest the hoop (lower id on a tie), and
        `rimDist`, their distance to it in feet; `inKey` and `inRestricted`, the
        defenders in the key (restricted area included) and in the restricted area.

        Positions only. Help toward the rim is `Matchups.help_defense`'s; measures
        tied to a shot, such as the protector's distance to the shooter, are
        `ShotFeatures.rim`'s, which reads this at the release.
        """
        keys = self._frame_keys()
        x, y = pl.col("x"), pl.col("y")
        return (
            self.frames.filter(~IS_ATTACK)
            .with_columns(hoop=distance_to_hoop(x, y))
            .group_by(*keys, "teamId")
            .agg(
                offTeamId=pl.col("offTeamId").first(),
                rimProtectorId=pl.col("playerId").sort_by("hoop", "playerId").first(),
                rimDist=pl.col("hoop").min(),
                inKey=in_paint(x, y).sum(),
                inRestricted=in_restricted_area(x, y).sum(),
            )
            .sort(*keys)
        )

    # ----------------------------------------------------- who is near whom

    def nearest(self) -> pl.LazyFrame:
        """Each player's nearest opponent and teammate: one row per player per frame.

        `nearestOpponentId` / `nearestOpponentDist` and `nearestTeammateId` /
        `nearestTeammateDist`, in feet. Each player is judged alone, so two
        defenders can share a nearest attacker — a double team — and an open
        attacker can be nobody's nearest; for a one-to-one pairing use matchups.
        Ties go to the lower id, so the result does not depend on row order.

        Pairs every player with the other nine, ten rows per player-frame:
        about 0.4 s per quarter, but slice before running many games.
        """
        keys = self._frame_keys()
        others = self.frames.select(
            *keys, otherId="playerId", otherTeam="teamId", ox="x", oy="y"
        )
        joined = (
            self.frames.join(others, on=keys)
            .filter(pl.col("playerId") != pl.col("otherId"))
            .with_columns(
                d2=(pl.col("x") - pl.col("ox")) ** 2
                + (pl.col("y") - pl.col("oy")) ** 2,
                isOpponent=pl.col("otherTeam") != pl.col("teamId"),
            )
        )
        opp, mate = pl.col("isOpponent"), ~pl.col("isOpponent")

        def closest(among: pl.Expr) -> pl.Expr:
            """The id at the smallest distance, lower id on a tie."""
            return (
                pl.col("otherId")
                .filter(among)
                .sort_by(pl.col("d2").filter(among), pl.col("otherId").filter(among))
                .first()
            )

        return (
            joined.group_by(*keys, "playerId", "teamId")
            .agg(
                nearestOpponentId=closest(opp),
                nearestOpponentDist=pl.col("d2").filter(opp).min().sqrt(),
                nearestTeammateId=closest(mate),
                nearestTeammateDist=pl.col("d2").filter(mate).min().sqrt(),
                offTeamId=pl.col("offTeamId").first(),
            )
            .sort(*keys, "teamId", "playerId")
        )

    def passing_lanes(self) -> pl.LazyFrame:
        """Each passing lane from the ball handler, and the defender nearest it.

        One row per lane per frame with a ball handler: the four lines from
        `ballHandlerId` to each teammate. `laneLength` is passer to receiver;
        `laneDefenderId` the defender nearest the segment between them, lower id
        on a tie; `laneDistance` how far that defender is from it, in feet; and
        `laneT` where along it they are — 0 at the passer, 1 at the receiver, so
        near 1 is a receiver being denied and mid-way a defender in the lane.
        `laneOpen` is true when `laneDistance` exceeds `LANE_OPEN_DISTANCE`.

        The on-ball defender (`ballDefenderId`) is left out. Their distance to the handler is
        pressure on the passer, not a lane.

        Raises
        ------
        ModelError
            If the frames carry no `ballHandlerId` or `ballDefenderId`, which the
            cache stamps on tracking from `touches`.
        """
        self._cols_required("ballHandlerId", "ballDefenderId", method="passing_lanes")
        keys = self._frame_keys()
        on_ball = (pl.col("defenderId") == pl.col("ballDefenderId")).fill_null(False)
        px, py, rx, ry = pl.col("px"), pl.col("py"), pl.col("rx"), pl.col("ry")
        t, d = to_segment(pl.col("dx"), pl.col("dy"), px, py, rx, ry)
        lane = [*keys, "passerId", "receiverId"]
        return (
            lane_pairs(self.frames, keys)
            .filter(~on_ball)
            .with_columns(t=t, d=d)
            .sort(*lane, "d", "defenderId")
            .group_by(lane, maintain_order=True)
            .agg(
                offTeamId=pl.col("offTeamId").first(),
                laneLength=distance(px, py, rx, ry).first(),
                laneDefenderId=pl.col("defenderId").first(),
                laneDistance=pl.col("d").first(),
                laneT=pl.col("t").first(),
            )
            .with_columns(laneOpen=pl.col("laneDistance") > LANE_OPEN_DISTANCE)
            .sort(lane)
        )

    # ------------------------------------------------------------- internal helpers

    def _per_team(self, **aggs: pl.Expr) -> pl.LazyFrame:
        """`aggs` over each team on each frame: one row per frame per team."""
        team = [*self._frame_keys(), "teamId"]
        return (
            self.frames.group_by(team)
            .agg(**aggs, offTeamId=pl.col("offTeamId").first())
            .sort(team)
        )


def lane_pairs(
    frames: pl.LazyFrame, keys: list[str], carry: tuple[str, ...] = ()
) -> pl.LazyFrame:
    """Every defender against every passing lane: one row per lane per defender per frame.

    A lane runs from `ballHandlerId` at `(px, py)` to a teammate, `receiverId`
    at `(rx, ry)`; the defender, `defenderId`, stands at `(dx, dy)`. Frames with
    the ball in the air have no handler and no rows. Teams come from the
    handler's own `teamId`, so a frame at a possession boundary cannot swap who
    is passing. `carry` names more of the defender's columns to bring along,
    such as velocity.
    """
    held = frames.filter(pl.col("ballHandlerId").is_not_null()).with_columns(
        passerId="ballHandlerId",
        passTeam=ball_handler("teamId", keys),
        px=ball_handler("x", keys),
        py=ball_handler("y", keys),
    )

    receivers = held.filter(
        (pl.col("teamId") == pl.col("passTeam"))
        & (pl.col("playerId") != pl.col("passerId"))
    ).select(
        *keys,
        "offTeamId",
        "ballDefenderId",
        "passerId",
        "px",
        "py",
        receiverId="playerId",
        rx="x",
        ry="y",
    )
    defenders = held.filter(pl.col("teamId") != pl.col("passTeam")).select(
        *keys, *carry, defenderId="playerId", dx="x", dy="y"
    )
    return receivers.join(defenders, on=keys)


def to_segment(
    px: pl.Expr, py: pl.Expr, ax: Num, ay: Num, bx: Num, by: Num, *, clip: bool = True
) -> tuple[pl.Expr, pl.Expr]:
    """Where along the segment A to B point P falls, 0 at A and 1 at B, and how
    far P is from it, in feet. Unclipped, the distance is to the infinite line.
    P is an expression; A and B expressions or numbers."""
    lx, ly = bx - ax, by - ay
    length2 = lx**2 + ly**2
    t = (
        pl.when(length2 > 0)
        .then(((px - ax) * lx + (py - ay) * ly) / length2)
        .otherwise(0.0)
    )
    if clip:
        t = t.clip(0.0, 1.0)
    return t, distance(px, py, ax + t * lx, ay + t * ly)


def court_zone(x: pl.Expr, y: pl.Expr, court: Court = FIBA) -> pl.Expr:
    """The court zone at `(x, y)`, as an Enum of `COURT_ZONES`.

    For tracking frames, which have no label. Shots ship their own `region`;
    use it. Attack-normalised coordinates. Reproduces `region` on nearly every
    located shot. Order matters:
    the backcourt first, then far threes, the restricted area inside the key,
    then two or three by side and angle. Left is positive y.
    """
    side = pl.when(y > 0).then(pl.lit("left ")).otherwise(pl.lit("right "))
    part = (
        pl.when(is_corner(x, y, court))
        .then(side + "corner")
        .when(is_middle(x, y, court))
        .then(pl.lit("middle"))
        .otherwise(side + "wing")
    )
    three = is_three(x, y, court)
    return (
        pl.when(x > 0)
        .then(pl.lit("backcourt"))
        .when(three & (distance_to_hoop(x, y, court) > FAR_DISTANCE))
        .then(pl.lit("far"))
        .when(in_restricted_area(x, y, court))
        .then(pl.lit("ra"))
        .when(in_paint(x, y, court))
        .then(pl.lit("key"))
        .when(three)
        .then(part + " three")
        .otherwise(part + " two")
        .cast(pl.Enum(COURT_ZONES))
    )


def _hull(team: dict) -> dict:
    """Area and ordered corners of one team's players on one frame."""
    points = np.column_stack([team["x"], team["y"]])
    try:
        hull = ConvexHull(points)
    except QhullError:  # collinear or coincident players
        return {"hullArea": 0.0, "hullX": list(team["x"]), "hullY": list(team["y"])}
    corners = points[hull.vertices]  # counter-clockwise in 2-D
    return {
        "hullArea": float(hull.volume),
        "hullX": corners[:, 0].tolist(),
        "hullY": corners[:, 1].tolist(),
    }

"""Space models: all ten players at one instant.

- Team centroid
- Nearest opponent / teammate
- Court zone occupancy
- Spread / stretch index
- Convex hull
- Voronoi space control
- Court control
- Time to reach
- Offensive spacing
- Passing lanes
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.spatial import ConvexHull, QhullError, Voronoi

from acbkit.court import (
    COURT_ZONES,
    FAR_DISTANCE,
    FIBA,
    Court,
    distance_to_hoop,
    in_paint,
    in_restricted_area,
    is_corner,
    is_middle,
    is_three,
)
from acbkit.models.kinematics import REACTION_TIME, TOP_SPEED, Kinematics, time_to_reach
from acbkit.models.model import Model, ModelError
from acbkit.window import FPS

__all__ = ["CONTROL_SCALE", "GRID_STEP", "Space", "zone"]

#: Grid for the time-based models, in feet: about 1 ft cells tiling the court
#: exactly (92 x 49), so areas sum to its 4,520.84 ft^2. On Voronoi, where the
#: exact answer is known, a 1 ft grid is off by a median 1.8 ft^2 per player.
GRID_STEP = 1.0
_NX, _NY = round(FIBA.length / GRID_STEP), round(FIBA.width / GRID_STEP)
_GX, _GY = (np.meshgrid((np.arange(_NX) + 0.5) * FIBA.length / _NX - FIBA.x_limit,
                        (np.arange(_NY) + 0.5) * FIBA.width / _NY - FIBA.y_limit))
_GRID = np.column_stack([_GX.ravel(), _GY.ravel()])
_CELL_AREA = FIBA.length * FIBA.width / (_NX * _NY)
_HALF = _GRID[:, 0] < 0                         # the attacking half: 46 of 92 columns

#: Court control's uncertainty, in seconds: how sharply an arrival-time lead
#: becomes control, P(attack) = 1 / (1 + exp(-(T_defence - T_attack) / s)).
#: Fitted by maximum likelihood on who won 629 rebounds, from both teams'
#: fastest arrival at the rebound spot at release (`scripts/sweep_control.py`).
#: That fit also needs a defence advantage — 67/33 at equal times, box-outs —
#: which is rebound-specific and stays out of court control: forced to 50/50,
#: the model does worse than the base rate. Football uses about 0.45 s.
CONTROL_SCALE = 0.37

_HULL = pl.Struct({"hullArea": pl.Float64,
                   "hullX": pl.List(pl.Float64), "hullY": pl.List(pl.Float64)})
    
@dataclass(frozen=True)
class Space(Model):
    """Team shape and player to player relations, frame by frame.

    Needs oriented frames — `game.event_windows`, `game.clock_window` — so that
    "attacking half" and "distance to the hoop" mean the same for every team.

    """
    
    #: Override in a subclass to experiment, as `Kinematics` does with its ks.
    control_scale = CONTROL_SCALE
    requires = ("gameId", "period", "frameIdx", "playerId", "teamId", "offTeamId",
                "x", "y", "sign")

    def centroid(self) -> pl.LazyFrame:
        """Each team's mean position per frame: one row per frame per team.

        """
        team = [*self._frame_keys(), "teamId"]
        return (self.frames
                .group_by(team)
                .agg(centroidX=pl.col("x").mean(), centroidY=pl.col("y").mean(),
                     offTeamId=pl.col("offTeamId").first())
                .sort(team))

    def spread(self) -> pl.LazyFrame:
        """Mean distance of a team's players from its centroid, per frame per team."""
        team = [*self._frame_keys(), "teamId"]
        return (self.frames
                .group_by(team)
                .agg(spread=((pl.col("x") - pl.col("x").mean()) ** 2
                             + (pl.col("y") - pl.col("y").mean()) ** 2).sqrt().mean(),
                     offTeamId=pl.col("offTeamId").first())
                .sort(team))

    def convex_hull(self) -> pl.LazyFrame:
        """Each team's convex hull per frame: one row per frame per team.

        `hullArea` is the area the five players enclose, in square feet;
        `hullX` and `hullY` are its corners in drawing order, for `viz.hull`.
        Players standing in a line, or on top of each other, enclose nothing:
        `hullArea` is 0 and the corners are the players as given.

        Computed one team-frame at a time with `scipy.spatial.ConvexHull`, so it
        costs far more than `centroid` — slice the frames first.
        """
        team = [*self._frame_keys(), "teamId"]
        return (self.frames
                .group_by(team)
                .agg(pl.col("x"), pl.col("y"), offTeamId=pl.col("offTeamId").first())
                .with_columns(hull=pl.struct("x", "y").map_elements(
                    _hull, return_dtype=_HULL, strategy="thread_local"))
                .unnest("hull")
                .drop("x", "y")
                .sort(team))

    def length_width(self) -> pl.LazyFrame:
        """Extent of the team along and across the court"""
        team = [*self._frame_keys(), "teamId"]
        return (self.frames.group_by(team)
                .agg(length=pl.col("x").max()-pl.col("x").min(), 
                     width=pl.col("y").max()-pl.col("y").min(), 
                     offTeamId=pl.col("offTeamId").first())
                .sort(team)
        )

    def voronoi(self) -> pl.LazyFrame:
        """Each player's Voronoi cell on the full court: one row per player per frame.

        A cell is the part of the court nearer that player than any other, by
        straight-line distance, clipped exactly to the court lines. `voronoiArea`
        is its area in square feet; the ten cells tile the court, 4,520.84 ft^2.
        `cellX` and `cellY` are its corners in drawing order, for `viz.voronoi`.
        A team's control is the sum of its players' areas — callers aggregate.

        A player out of bounds is moved
        onto the nearest court line: they still control the space nearest them.

        About 1.4 ms per frame: slice first. Every shot frame of the ten games
        takes seconds; a whole game takes minutes.
        """
        return self._voronoi(-FIBA.x_limit, FIBA.x_limit, -FIBA.y_limit, FIBA.y_limit)

    def attacking_half_voronoi(self) -> pl.LazyFrame:
        """Voronoi cells clipped to the attacking half: x from the baseline to 0.

        A player beyond halfway, in transition, is
        moved onto the halfway line like one out of bounds, and keeps a cell
        along it. Same columns and cost as `voronoi`.
        """
        return self._voronoi(-FIBA.x_limit, 0.0, -FIBA.y_limit, FIBA.y_limit)

    def _voronoi(self, x0: float, x1: float, y0: float, y1: float) -> pl.LazyFrame:
        keys = self._frame_keys()
        cell = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "voronoiArea": pl.Float64,
                          "cellX": pl.List(pl.Float64), "cellY": pl.List(pl.Float64)})
        return (self.frames
                .group_by(keys)
                .agg("playerId", "teamId", "x", "y", offTeamId=pl.col("offTeamId").first())
                .with_columns(cells=pl.struct("playerId", "teamId", "x", "y").map_elements(
                    lambda f: _cells(f, x0, x1, y0, y1), return_dtype=pl.List(cell)))
                .drop("playerId", "teamId", "x", "y")
                .explode("cells")
                .unnest("cells")
                .with_columns(pl.col("playerId", "teamId").cast(pl.Int32))
                .sort(*keys, "teamId", "playerId"))

    def _with_velocity(self) -> pl.LazyFrame:
        """The frames with oriented `vx`, `vy`, in ft/s.

        Differenced in the camera frame by `Kinematics`, then flipped by each
        frame's own sign — never differenced from oriented positions, where every
        change of possession is a court-length jump. Every position is used, as
        Voronoi uses them: masking undetected frames suits load, not space.
        Where velocity cannot be had — the ends of a run of frames — it is 0.
        """
        keys = [*self._frame_keys(), "playerId"]
        unmasked = self.frames.with_columns(isDetected=pl.lit(True)).drop("predError", strict=False)
        v = Kinematics(unmasked).velocity().select(*keys, "vx", "vy")
        return (self.frames
                .join(v, on=keys, how="left")
                .with_columns((pl.col(c) * pl.col("sign")).fill_null(0.0) for c in ("vx", "vy")))

    def dominant_region(self) -> pl.LazyFrame:
        """Each player's dominant region: the court they would reach first.

        Voronoi by time instead of distance — `kinematics.time_to_reach`, with
        current velocity, `REACTION_TIME` and `TOP_SPEED`, both measured on these
        players — so a player running somewhere already owns more of it. One row
        per player per frame: `regionArea` in square feet; the ten tile the full
        court, 4,520.84 ft^2. Players standing still get back their Voronoi cells,
        to within the grid.

        On a `GRID_STEP` grid: about 0.2 ms per frame plus velocity. Slice first.
        """
        keys = self._frame_keys()
        region = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "regionArea": pl.Float64})
        return (self._with_velocity()
                .group_by(keys)
                .agg("playerId", "teamId", "x", "y", "vx", "vy", offTeamId=pl.col("offTeamId").first())
                .with_columns(region=pl.struct("playerId", "teamId", "x", "y", "vx", "vy")
                              .map_elements(_regions, return_dtype=pl.List(region)))
                .drop("playerId", "teamId", "x", "y", "vx", "vy")
                .explode("region")
                .unnest("region")
                .with_columns(pl.col("playerId", "teamId").cast(pl.Int32))
                .sort(*keys, "teamId", "playerId"))

    def court_control(self) -> pl.LazyFrame:
        """How much of the court each team controls, as a probability per point.

        At every grid point, each team's fastest arrival by `time_to_reach`; the
        lead becomes a probability, P(attack) = 1 / (1 + exp(-(T_def - T_att) / s))
        with s = `control_scale`. Spearman's form without the ball — never
        detected here. One row per frame per team: `controlArea`, the expected
        area in square feet; the two teams sum to the court, 4,520.84 ft^2.

        A hard version of `dominant_region` summed per team: as s -> 0 they agree.
        """
        return self._control(np.ones(len(_GRID), dtype=bool))

    def attacking_half_control(self) -> pl.LazyFrame:
        """`court_control` over the attacking half only: the space the offence
        plays in. The two teams sum to 2,260.42 ft^2."""
        return self._control(_HALF)

    def _control(self, where: np.ndarray) -> pl.LazyFrame:
        keys = self._frame_keys()
        team = pl.Struct({"teamId": pl.Int64, "controlArea": pl.Float64})
        scale = self.control_scale
        return (self._with_velocity()
                .group_by(keys)
                .agg("teamId", "x", "y", "vx", "vy", offTeamId=pl.col("offTeamId").first())
                .with_columns(control=pl.struct("teamId", "offTeamId", "x", "y", "vx", "vy")
                              .map_elements(lambda f: _control(f, where, scale),
                                            return_dtype=pl.List(team)))
                .drop("teamId", "x", "y", "vx", "vy")
                .explode("control")
                .unnest("control")
                .with_columns(pl.col("teamId").cast(pl.Int32))
                .sort(*keys, "teamId"))

    def zones(self) -> pl.LazyFrame:
        """The court zone each player stands in: one row per player per frame.

        `zone` uses SkillCorner's shot `region` names (`COURT_ZONES`), measured
        from the hoop the attack is facing — for defenders too, so a defender in
        `key` is in the paint they protect. `inPlay` comes through when the
        frames carry it; filter on it for playing time.
        """
        keys = self._frame_keys()
        play = ["inPlay"] if "inPlay" in self.columns else []
        return (self.frames
                .select(*keys, "playerId", "teamId", "offTeamId", *play,
                        zone=zone(pl.col("x"), pl.col("y")))
                .sort(*keys, "teamId", "playerId"))

    def zone_occupancy(self) -> pl.LazyFrame:
        """Time and visits per zone in play, per player per game.

        Playing time only: frames with the clock stopped — free throws, fouls,
        inbound set-ups, 29% of court time — are left out. `seconds` counts the
        in-play frames spent in the zone; `visits` the times the player entered
        it. A visit ends at a change of zone or any break in play, so play
        restarting with the player still in the zone opens a new one.

        Raises
        ------
        ModelError
            If the frames carry no `inPlay`, which the cache stamps on tracking.
        """
        if "inPlay" not in self.columns:
            raise ModelError(
                "zone_occupancy needs `inPlay` to keep playing time only; "
                "tracking from `game.tracking` or `season.tracked.tracking` carries it.")
        player = self._player_keys()
        entered = ((pl.col("zone") != pl.col("zone").shift())
                   | (pl.col("frameIdx").diff() != 1)).fill_null(True).over(player)
        return (self.zones()
                .filter("inPlay")
                .sort(*player, "frameIdx")
                .with_columns(entered=entered)
                .group_by("gameId", "playerId", "teamId", "zone")
                .agg(seconds=pl.len() / FPS, visits=pl.col("entered").sum())
                .sort("gameId", "teamId", "playerId", "zone"))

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
        others = self.frames.select(*keys, otherId="playerId", otherTeam="teamId",
                                    ox="x", oy="y")
        joined = (self.frames
                  .join(others, on=keys)
                  .filter(pl.col("playerId") != pl.col("otherId"))
                  .with_columns(
                      d2=(pl.col("x") - pl.col("ox")) ** 2 + (pl.col("y") - pl.col("oy")) ** 2,
                      isOpponent=pl.col("otherTeam") != pl.col("teamId")))
        opp, mate = pl.col("isOpponent"), ~pl.col("isOpponent")

        def closest(among: pl.Expr) -> pl.Expr:
            """The id at the smallest distance, lower id on a tie."""
            return (pl.col("otherId").filter(among)
                    .sort_by(pl.col("d2").filter(among), pl.col("otherId").filter(among))
                    .first())

        return (joined
                .group_by(*keys, "playerId", "teamId")
                .agg(nearestOpponentId=closest(opp),
                     nearestOpponentDist=pl.col("d2").filter(opp).min().sqrt(),
                     nearestTeammateId=closest(mate),
                     nearestTeammateDist=pl.col("d2").filter(mate).min().sqrt(),
                     offTeamId=pl.col("offTeamId").first())
                .sort(*keys, "teamId", "playerId"))

def _hull(team: dict) -> dict:
    """Area and ordered corners of one team's players on one frame.

    In 2-D, SciPy's `ConvexHull.volume` is the area and `.area` the perimeter.
    """
    points = np.column_stack([team["x"], team["y"]])
    try:
        hull = ConvexHull(points)
    except QhullError:                          # collinear or coincident players
        return {"hullArea": 0.0, "hullX": list(team["x"]), "hullY": list(team["y"])}
    corners = points[hull.vertices]             # counter-clockwise in 2-D
    return {"hullArea": float(hull.volume),
            "hullX": corners[:, 0].tolist(), "hullY": corners[:, 1].tolist()}
        


def _cells(frame: dict, x0: float, x1: float, y0: float, y1: float) -> list[dict]:
    """Voronoi cells of one frame's players, clipped to the box [x0, x1] x [y0, y1].

    Mirroring every player across the four sides of the box makes the original
    cells finite and bounds them by the box exactly, with no clipping library.
    Players outside the box are first moved onto its edge, a hair inside, since
    the mirror trick needs every point in the box.
    """
    eps = 1e-6
    p = np.column_stack([np.clip(frame["x"], x0 + eps, x1 - eps),
                         np.clip(frame["y"], y0 + eps, y1 - eps)])
    fx, fy = np.array([-1.0, 1.0]), np.array([1.0, -1.0])
    mirrored = np.vstack([p, p * fx + [2 * x0, 0], p * fx + [2 * x1, 0],
                          p * fy + [0, 2 * y0], p * fy + [0, 2 * y1]])
    try:
        vor = Voronoi(mirrored)
    except QhullError:                          # coincident players: no tiling
        return [{"playerId": pid, "teamId": tid, "voronoiArea": None, "cellX": None, "cellY": None}
                for pid, tid in zip(frame["playerId"], frame["teamId"])]
    out = []
    for i, (pid, tid) in enumerate(zip(frame["playerId"], frame["teamId"])):
        poly = vor.vertices[vor.regions[vor.point_region[i]]]
        c = poly - poly.mean(axis=0)            # cells are convex: sort by angle
        poly = poly[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        out.append({"playerId": pid, "teamId": tid, "voronoiArea": float(area),
                    "cellX": x.tolist(), "cellY": y.tolist()})
    return out


def zone(x: pl.Expr, y: pl.Expr, court: Court = FIBA) -> pl.Expr:
    """The court zone at `(x, y)`, as an Enum of `COURT_ZONES`.

    For tracking frames, which have no label. Shots ship their own `region`;
    use it. Attack-normalised coordinates. Reproduces `region` on 98.6% of the
    1,433 located shots. Order matters:
    the backcourt first, then far threes, the restricted area inside the key,
    then two or three by side and angle. Left is positive y.
    """
    side = pl.when(y > 0).then(pl.lit("left ")).otherwise(pl.lit("right "))
    part = (pl.when(is_corner(x, y, court)).then(side + "corner")
              .when(is_middle(x, y, court)).then(pl.lit("middle"))
              .otherwise(side + "wing"))
    three = is_three(x, y, court)
    return (pl.when(x > 0).then(pl.lit("backcourt"))
              .when(three & (distance_to_hoop(x, y, court) > FAR_DISTANCE)).then(pl.lit("far"))
              .when(in_restricted_area(x, y, court)).then(pl.lit("ra"))
              .when(in_paint(x, y, court)).then(pl.lit("key"))
              .when(three).then(part + " three")
              .otherwise(part + " two")
              .cast(pl.Enum(COURT_ZONES)))


def _regions(frame: dict) -> list[dict]:
    """Grid cells each player reaches first, as areas. Ties go to the first player."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    ex, ey = x + vx * REACTION_TIME, y + vy * REACTION_TIME
    # time_to_reach on every cell for every player; the reaction term is common to
    # all, so the nearest coasting point wins.
    dist = np.hypot(_GRID[:, None, 0] - ex[None, :], _GRID[:, None, 1] - ey[None, :])
    owned = np.bincount((REACTION_TIME + dist / TOP_SPEED).argmin(axis=1), minlength=len(x))
    return [{"playerId": pid, "teamId": tid, "regionArea": float(n * _CELL_AREA)}
            for pid, tid, n in zip(frame["playerId"], frame["teamId"], owned)]



def _control(frame: dict, where: np.ndarray, scale: float) -> list[dict]:
    """Each team's expected area over the grid cells in `where`."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    teams = np.asarray(frame["teamId"])
    grid = _GRID[where]
    t = time_to_reach(x[None, :], y[None, :], vx[None, :], vy[None, :],
                      grid[:, None, 0], grid[:, None, 1])           # cells x players
    attack = teams == frame["offTeamId"]
    first = lambda mask: t[:, mask].min(axis=1) if mask.any() else np.full(len(grid), np.inf)
    lead = first(~attack) - first(attack)                            # > 0: attack first
    p_attack = 1 / (1 + np.exp(-np.clip(lead / scale, -50, 50)))
    out = {int(frame["offTeamId"]): float(p_attack.sum() * _CELL_AREA)}
    for tid in np.unique(teams[~attack]):
        out[int(tid)] = float((1 - p_attack).sum() * _CELL_AREA)
    return [{"teamId": tid, "controlArea": area} for tid, area in out.items()]

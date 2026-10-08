"""Who owns the court: Voronoi, dominant regions and court control.

`Control` takes oriented frames, like `Space`, and splits the court among the
players in three ways, from geometry to physics to probability, and races the
ball to its passing lanes:

`voronoi`, `attacking_half_voronoi`
    The nearest player owns each point. Exact cells, clipped to the court lines.
`dominant_region`
    The first player to arrive owns each point, by `kinematics.arrival_time`:
    Fujimura and Sugihara's motion model, with momentum. On a `GRID_STEP` grid.
`control_surface`, `court_control`, `attacking_half_control`
    Each team's arrival-time lead as a probability of owning each point, with
    `CONTROL_SCALE` fitted on who got there first. On the same grid: per point,
    or summed per team.
`lane_interception`
    Which defender can beat a pass to each passing lane from the ball handler,
    by `kinematics.time_to_reach` against the ball at `PASS_SPEED`.

All run per frame in numpy and scipy: about 1 ms a frame for Voronoi, about
25 ms for the grid models plus velocity. Slice to the frames you need first.
Velocity comes from `Kinematics` in the camera frame and is flipped by each
frame's sign: never differenced from oriented positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.spatial import QhullError, Voronoi

from acbkit.court import FIBA, distance, grid
from acbkit.models.kinematics import (
    REACTION_TIME,
    TOP_SPEED,
    arrival_time,
    oriented_velocity,
    time_to_reach,
)
from acbkit.models.model import Model
from acbkit.models.space import lane_pairs

__all__ = ["CONTROL_SCALE", "GRID_STEP", "PASS_SPEED", "Control"]

#: Grid for the time-based models, in feet: about 1 ft cells tiling the court
#: exactly (92 x 49), so areas sum to its 4,520.84 ft^2. On Voronoi, where the
#: exact answer is known, a 1 ft grid is off by a median 1.8 ft^2 per player.
GRID_STEP = 1.0
_GRID, _CELL_AREA, _ = grid(GRID_STEP)
_HALF = _GRID[:, 0] < 0                         # the attacking half: 46 of 92 columns


#: PROVISIONAL. Court control's uncertainty, in seconds: how sharply an
#: arrival-time lead becomes control,
#: P(attack) = 1 / (1 + exp(-(T_defence - T_attack) / s)). Maximum likelihood on
#: 95,109 contests: random points, and which team's player came within 3 ft of
#: each first in the next 3 s (`scripts/sweep_control.py`). Held-out log-loss
#: 0.519, against 0.688 for the base rate and 0.624 with Spearman's motion. But
#: nobody is racing for a random point, so this scores where players were
#: already heading, not who would win a race to it. It also depends on the watch:
#: 0.25 s over 2 s, 0.63 s over 5 s. Real contests (629 rebounds) are too few to
#: pin it down. Refit when there are enough. At equal times the attack gets there
#: first 60% of the time; that is left out so the two teams stay symmetric.
CONTROL_SCALE = 0.38

#: How fast a pass travels, in ft/s: `distance` over release to catch, median
#: of the 3,743 completed live-ball passes (p25 41.8, p75 62.4). `distance` is
#: exactly passer at release to receiver at the catch. Inbounds are left out:
#: the clock is stopped and the passer waits.
PASS_SPEED = 51.6


@dataclass(frozen=True)
class Control(Model):
    """Who owns which part of the court, frame by frame.

    Needs oriented frames — `game.event_windows`, `game.clock_window` — so the
    attacking half is the same half for every team.
    """

    #: Override in a subclass to experiment.
    control_scale = CONTROL_SCALE
    requires = ("gameId", "period", "frameIdx", "playerId", "teamId", "offTeamId", "x", "y", "sign")

    def voronoi(self) -> pl.LazyFrame:
        """Each player's Voronoi cell on the full court: one row per player per frame.

        A cell is the part of the court nearer that player than any other, by
        straight line distance, clipped exactly to the court lines. `voronoiArea`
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
        cell = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "voronoiArea": pl.Float64,
                          "cellX": pl.List(pl.Float64), "cellY": pl.List(pl.Float64)})
        return self._per_frame(self.frames, ["playerId", "teamId", "x", "y"],
                               lambda f: _voronoi_cells(f, x0, x1, y0, y1), cell)

    def dominant_region(self) -> pl.LazyFrame:
        """Each player's dominant region: the court they would reach first.

        Voronoi by time instead of distance — `kinematics.arrival_time`, with
        current velocity: Fujimura and Sugihara's (2005) dominant region. One
        row per player per frame: `regionArea` in square feet.

        On a `GRID_STEP` grid: about 25 ms per frame plus velocity. Slice first.
        """
        region = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "regionArea": pl.Float64})
        return self._per_frame(oriented_velocity(self.frames, self._frame_keys()),
                               ["playerId", "teamId", "x", "y", "vx", "vy"], _dominant_regions, region)

    def control_surface(self) -> pl.LazyFrame:
        """Who controls each point of the court: the map behind `court_control`.

        At every grid point, each team's fastest arrival by `arrival_time`; the
        lead becomes a probability, P(attack) = 1 / (1 + exp(-(T_def - T_att) / s))
        with s = `control_scale`. Spearman's form, without the ball — never
        detected here. One row per frame per grid point: `gridX`, `gridY` and
        `pAttack`; the defence has the rest. Draw a frame with `viz.control`,
        or filter to the points you care about: the rim, a shot's spot.

        4,508 rows a frame: slice first.
        """
        cell = pl.Struct({"gridX": pl.List(pl.Float64), "gridY": pl.List(pl.Float64),
                          "pAttack": pl.List(pl.Float64)})
        scale = self.control_scale

        def kernel(f: dict) -> list[dict]:
            return [{"gridX": _GRID[:, 0].tolist(), "gridY": _GRID[:, 1].tolist(),
                     "pAttack": _p_attack(f, _GRID, scale).tolist()}]
        return (self._per_frame(oriented_velocity(self.frames, self._frame_keys()), ["teamId", "x", "y", "vx", "vy"],
                                kernel, cell, by=())
                .explode("gridX", "gridY", "pAttack"))

    def court_control(self) -> pl.LazyFrame:
        """How much of the court each team controls: `control_surface` summed.

        One row per frame per team: `controlArea`, the expected area in square
        feet; the two teams sum to the court, 4,520.84 ft^2. A soft version of
        `dominant_region` summed per team: as s -> 0 they agree.
        """
        return self._control(np.ones(len(_GRID), dtype=bool))

    def attacking_half_control(self) -> pl.LazyFrame:
        """`court_control` over the attacking half only: the space the offence
        plays in. The two teams sum to 2,260.42 ft^2."""
        return self._control(_HALF)

    def lane_interception(self) -> pl.LazyFrame:
        """Which defender can cut each passing lane, and by how much.

        One row per lane per frame with a ball handler, the lanes of
        `Space.passing_lanes`. For every defender and every point along the lane,
        the ball arrives after `distance / PASS_SPEED` and the defender after
        `kinematics.time_to_reach`, with their current velocity. `laneMargin` is
        the best lead any defender has on the ball, in seconds:
        positive, a defender gets to some point of the lane first, and the lane
        is not open. `laneInterceptorId` is that defender and `laneInterceptT`
        where they get there, 0 at the passer and 1 at the receiver.

        Every defender counts, the on-ball one too: standing at the passer,
        the ball is past them before they react, so time leaves them out on its own.

        The best point has a closed form. The margin is the ball's time, linear in
        the distance along the lane, minus a distance to a point, convex in it, so it
        has a single peak: where the defender's run, at `TOP_SPEED`, keeps pace
        with the ball.

        Needs velocity, so pad windows by a few frames (`K_VELOCITY` each side);
        a single frame gets velocity 0, as in `dominant_region`.

        Raises
        ------
        ModelError
            If the frames carry no `ballHandlerId`, which the cache stamps on
            tracking from `touches`.
        """
        self._cols_required("ballHandlerId", method="lane_interception")
        keys = self._frame_keys()
        lane = [*keys, "passerId", "receiverId"]
        dx, dy, vx, vy = pl.col("dx"), pl.col("dy"), pl.col("vx"), pl.col("vy")
        length = distance(pl.col("px"), pl.col("py"), pl.col("rx"), pl.col("ry"))
        ux = pl.when(length > 0).then((pl.col("rx") - pl.col("px")) / length).otherwise(0.0)
        uy = pl.when(length > 0).then((pl.col("ry") - pl.col("py")) / length).otherwise(0.0)
        # Where the defender coasts to while reacting, along the lane and off it.
        ex = dx + vx * REACTION_TIME - pl.col("px")
        ey = dy + vy * REACTION_TIME - pl.col("py")
        along, off = ex * ux + ey * uy, (ex * uy - ey * ux).abs()
        k = TOP_SPEED / PASS_SPEED
        s = (along + off * k / (1 - k ** 2) ** 0.5).clip(0.0, length)
        margin = s / PASS_SPEED - time_to_reach(dx, dy, vx, vy, pl.col("px") + ux * s,
                                                pl.col("py") + uy * s)
        return (lane_pairs(oriented_velocity(self.frames, self._frame_keys()), keys, carry=("vx", "vy"))
                .with_columns(margin=margin,
                              t=pl.when(length > 0).then(s / length).otherwise(0.0))
                .sort(*lane, pl.col("margin"), "defenderId", descending=[False] * len(lane) + [True, False])
                .group_by(lane, maintain_order=True)
                .agg(offTeamId=pl.col("offTeamId").first(),
                     laneLength=length.first(),
                     laneInterceptorId=pl.col("defenderId").first(),
                     laneMargin=pl.col("margin").first(),
                     laneInterceptT=pl.col("t").first())
                .sort(lane))

    def _control(self, where: np.ndarray) -> pl.LazyFrame:
        team = pl.Struct({"teamId": pl.Int64, "controlArea": pl.Float64})
        scale = self.control_scale
        return self._per_frame(oriented_velocity(self.frames, self._frame_keys()), ["teamId", "x", "y", "vx", "vy"],
                               lambda f: _control_areas(f, where, scale), team, by=("teamId",))

    # ------------------------------------------------------------- internal helpers

    def _per_frame(self, frames: pl.LazyFrame, columns: list[str], kernel,
                   dtype: pl.Struct, by: tuple[str, ...] = ("teamId", "playerId"),
                   ) -> pl.LazyFrame:
        """Run a numpy `kernel` on each frame's players; one row per `by` per frame.

        The kernel gets a dict of `columns` as lists, plus the frame's `offTeamId`,
        and returns one `dtype` row per player or team.
        """
        keys = self._frame_keys()
        return (frames
                .group_by(keys)
                .agg(*columns, offTeamId=pl.col("offTeamId").first())
                .with_columns(out=pl.struct(*columns, "offTeamId")
                              .map_elements(kernel, return_dtype=pl.List(dtype)))
                .drop(*columns)
                .explode("out")
                .unnest("out")
                .with_columns(pl.col(c).cast(pl.Int32) for c in by)
                .sort(*keys, *by))

def _voronoi_cells(frame: dict, x0: float, x1: float, y0: float, y1: float) -> list[dict]:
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


def _arrivals(frame: dict, cells: np.ndarray) -> np.ndarray:
    """`arrival_time` of every player at every cell: cells x players."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    return arrival_time(x, y, vx, vy, cells[:, 0:1], cells[:, 1:2])


def _dominant_regions(frame: dict) -> list[dict]:
    """Grid cells each player reaches first, as areas. Ties go to the first player."""
    owned = np.bincount(_arrivals(frame, _GRID).argmin(axis=1), minlength=len(frame["x"]))
    return [{"playerId": pid, "teamId": tid, "regionArea": float(n * _CELL_AREA)}
            for pid, tid, n in zip(frame["playerId"], frame["teamId"], owned)]



def _p_attack(frame: dict, cells: np.ndarray, scale: float) -> np.ndarray:
    """P(attack) at each cell, from each team's fastest arrival."""
    t = _arrivals(frame, cells)
    attack = np.asarray(frame["teamId"]) == frame["offTeamId"]
    first = lambda mask: t[:, mask].min(axis=1) if mask.any() else np.full(len(cells), np.inf)
    lead = first(~attack) - first(attack)                            # > 0: attack first
    return 1 / (1 + np.exp(-np.clip(lead / scale, -50, 50)))


def _control_areas(frame: dict, where: np.ndarray, scale: float) -> list[dict]:
    """Each team's expected area over the grid cells in `where`."""
    teams = np.asarray(frame["teamId"])
    attack = teams == frame["offTeamId"]
    p_attack = _p_attack(frame, _GRID[where], scale)
    out = {int(frame["offTeamId"]): float(p_attack.sum() * _CELL_AREA)}
    for tid in np.unique(teams[~attack]):
        out[int(tid)] = float((1 - p_attack).sum() * _CELL_AREA)
    return [{"teamId": tid, "controlArea": area} for tid, area in out.items()]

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
    The probability the attack reaches each point first, with each arrival
    uncertain in proportion to its time (`CONTROL_KAPPA`, fitted on who got
    there first). On the same grid: per point, or summed per team.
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
from functools import cached_property

import numpy as np
import polars as pl
from scipy.spatial import QhullError, Voronoi
from scipy.special import ndtr

from kairoskit.court import FIBA, distance, grid
from kairoskit.models.kinematics import (
    REACTION_TIME,
    TOP_SPEED,
    arrival_time,
    oriented_velocity,
    time_to_reach,
)
from kairoskit.models.model import Model, ModelError
from kairoskit.models.space import lane_pairs

__all__ = ["CONTROL_KAPPA", "GRID_STEP", "PASS_SPEED", "Control", "p_attack"]

#: Grid for the time-based models, in feet: about 1 ft cells tiling the court
#: exactly, so areas sum to the court's. Convention; its error against exact
#: Voronoi is in DATA.md.
GRID_STEP = 1.0
_GRID, _CELL_AREA, _ = grid(GRID_STEP)
_HALF = _GRID[:, 0] < 0  # the attacking half: 46 of 92 columns
#: What the court-control kernels read from each frame's players.
_TEAM_MOTION = ["teamId", "x", "y", "vx", "vy"]


#: PROVISIONAL. Court control's uncertainty: each player's arrival time is normal
#: about `arrival_time`, with sd `CONTROL_KAPPA` times it — the further the point,
#: the less sure the arrival. Maximum likelihood on random-point contests
#: (`sweep_control.py`, unpublished); refit on real contests when there are enough.
#: Evidence in DATA.md.
CONTROL_KAPPA = 0.26

#: How fast a pass travels, in ft/s: the median `distance` over release to catch
#: of completed live-ball passes, inbounds left out. Evidence in DATA.md.
PASS_SPEED = 51.6


@dataclass(frozen=True)
class Control(Model):
    """Who owns which part of the court, frame by frame.

    Needs oriented frames — `game.event_windows`, `game.clock_window` — so the
    attacking half is the same half for every team.
    """

    #: Override in a subclass to experiment.
    control_kappa = CONTROL_KAPPA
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

    @cached_property
    def _players_with_velocity(self) -> pl.LazyFrame:
        """`frames` with each player's oriented velocity, for the time based models."""
        return oriented_velocity(self.frames, self._frame_keys())

    def voronoi(self) -> pl.LazyFrame:
        """Each player's Voronoi cell on the full court: one row per player per frame.

        A cell is the part of the court nearer that player than any other, by
        straight line distance, clipped exactly to the court lines. `voronoiArea`
        is its area in square feet; the ten cells tile the court, 4,520.84 ft^2.
        `cellX` and `cellY` are its corners in drawing order, for `viz.voronoi`.
        A team's control is the sum of its players' areas — callers aggregate.

        A player out of bounds is moved
        onto the nearest court line: they still control the space nearest them.

        About 1.4 ms per frame: slice first. Thousands of frames take seconds;
        a whole game takes minutes.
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
        cell = pl.Struct(
            {
                "playerId": pl.Int32,
                "teamId": pl.Int32,
                "voronoiArea": pl.Float64,
                "cellX": pl.List(pl.Float64),
                "cellY": pl.List(pl.Float64),
            }
        )
        return self._per_frame(
            self.frames,
            ["playerId", "teamId", "x", "y"],
            lambda f: _voronoi_cells(f, x0, x1, y0, y1),
            cell,
        )

    def dominant_region(self) -> pl.LazyFrame:
        """Each player's dominant region: the court they would reach first.

        Voronoi by time instead of distance — `kinematics.arrival_time`, with
        current velocity: Fujimura and Sugihara's (2005) dominant region. One
        row per player per frame: `regionArea` in square feet.

        On a `GRID_STEP` grid: about 25 ms per frame plus velocity. Slice first.
        """
        region = pl.Struct(
            {"playerId": pl.Int32, "teamId": pl.Int32, "regionArea": pl.Float64}
        )
        return self._per_frame(
            self._players_with_velocity,
            ["playerId", "teamId", "x", "y", "vx", "vy"],
            _dominant_regions,
            region,
        )

    def control_surface(self) -> pl.LazyFrame:
        """Who controls each point of the court: the map behind `court_control`.

        At every grid point, the probability the attack gets there first: every
        player's `arrival_time`, uncertain by `control_kappa` times itself, and
        each team's first arrival by Clark's minimum (`p_attack`). Without the
        ball. One row per frame per grid point: `gridX`, `gridY` and
        `pAttack`; the defence has the rest. Draw a frame with `viz.control`,
        or filter to the points you care about: the rim, a shot's spot.

        4,508 rows a frame: slice first.
        """
        cell = pl.Struct(
            {
                "gridX": pl.List(pl.Float64),
                "gridY": pl.List(pl.Float64),
                "pAttack": pl.List(pl.Float64),
            }
        )
        kappa = self.control_kappa

        def kernel(f: dict) -> list[dict]:
            return [
                {
                    "gridX": _GRID[:, 0].tolist(),
                    "gridY": _GRID[:, 1].tolist(),
                    "pAttack": p_attack(f, _GRID, kappa).tolist(),
                }
            ]

        return self._per_frame(
            self._players_with_velocity, _TEAM_MOTION, kernel, cell, by=()
        ).explode("gridX", "gridY", "pAttack", empty_as_null=False)

    def court_control(self) -> pl.LazyFrame:
        """How much of the court each team controls: `control_surface` summed.

        One row per frame per team: `controlArea`, the expected area in square
        feet; the two teams sum to the court, 4,520.84 ft^2. A soft version of
        `dominant_region` summed per team: as kappa -> 0 they agree.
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
        speed_ratio = TOP_SPEED / PASS_SPEED
        if speed_ratio >= 1:
            raise ModelError(
                f"lane_interception needs the ball faster than a player: TOP_SPEED "
                f"{TOP_SPEED:.1f} ft/s is not below PASS_SPEED {PASS_SPEED} ft/s."
            )
        keys = self._frame_keys()
        lane = [*keys, "passerId", "receiverId"]
        dx, dy, vx, vy = pl.col("dx"), pl.col("dy"), pl.col("vx"), pl.col("vy")
        px, py, rx, ry = pl.col("px"), pl.col("py"), pl.col("rx"), pl.col("ry")
        length = distance(px, py, rx, ry)
        has_length = length > 0
        ux = pl.when(has_length).then((rx - px) / length).otherwise(0.0)
        uy = pl.when(has_length).then((ry - py) / length).otherwise(0.0)
        # Where the defender coasts to while reacting, from the passer: along the lane and off it.
        coast_x = dx + vx * REACTION_TIME - px
        coast_y = dy + vy * REACTION_TIME - py
        along, off = coast_x * ux + coast_y * uy, (coast_x * uy - coast_y * ux).abs()
        # Feet along the lane where the defender's lead on the ball peaks.
        meet = (along + off * speed_ratio / (1 - speed_ratio**2) ** 0.5).clip(
            0.0, length
        )
        margin = meet / PASS_SPEED - time_to_reach(
            dx, dy, vx, vy, px + ux * meet, py + uy * meet
        )
        return (
            lane_pairs(self._players_with_velocity, keys, carry=("vx", "vy"))
            .with_columns(
                margin=margin, t=pl.when(has_length).then(meet / length).otherwise(0.0)
            )
            .sort(
                *lane,
                pl.col("margin"),
                "defenderId",
                descending=[False] * len(lane) + [True, False],
            )
            .group_by(lane, maintain_order=True)
            .agg(
                offTeamId=pl.col("offTeamId").first(),
                laneLength=length.first(),
                laneInterceptorId=pl.col("defenderId").first(),
                laneMargin=pl.col("margin").first(),
                laneInterceptT=pl.col("t").first(),
            )
            .sort(lane)
        )

    def _control(self, where: np.ndarray) -> pl.LazyFrame:
        team = pl.Struct({"teamId": pl.Int32, "controlArea": pl.Float64})
        kappa = self.control_kappa
        return self._per_frame(
            self._players_with_velocity,
            _TEAM_MOTION,
            lambda f: _control_areas(f, where, kappa),
            team,
            by=("teamId",),
        )

    # ------------------------------------------------------------- internal helpers

    def _per_frame(
        self,
        frames: pl.LazyFrame,
        columns: list[str],
        kernel,
        dtype: pl.Struct,
        by: tuple[str, ...] = ("teamId", "playerId"),
    ) -> pl.LazyFrame:
        """Run a numpy `kernel` on each frame's players; one row per `by` per frame.

        The kernel gets a dict of `columns` as lists, plus the frame's `offTeamId`,
        and returns one `dtype` row per player or team.
        """
        keys = self._frame_keys()
        return (
            frames.group_by(keys)
            .agg(*columns, offTeamId=pl.col("offTeamId").first())
            .with_columns(
                out=pl.struct(*columns, "offTeamId").map_elements(
                    kernel, return_dtype=pl.List(dtype)
                )
            )
            .drop(*columns)
            .explode("out", empty_as_null=False)
            .unnest("out")
            .sort(*keys, *by)
        )


def _voronoi_cells(
    frame: dict, x0: float, x1: float, y0: float, y1: float
) -> list[dict]:
    """Voronoi cells of one frame's players, clipped to the box [x0, x1] x [y0, y1].

    Mirroring every player across the four sides of the box makes the original
    cells finite and bounds them by the box exactly, with no clipping library.
    Players outside the box are first moved onto its edge, a hair inside, since
    the mirror trick needs every point in the box.
    """
    eps = 1e-6
    p = np.column_stack(
        [
            np.clip(frame["x"], x0 + eps, x1 - eps),
            np.clip(frame["y"], y0 + eps, y1 - eps),
        ]
    )
    fx, fy = np.array([-1.0, 1.0]), np.array([1.0, -1.0])
    mirrored = np.vstack(
        [
            p,
            p * fx + [2 * x0, 0],
            p * fx + [2 * x1, 0],
            p * fy + [0, 2 * y0],
            p * fy + [0, 2 * y1],
        ]
    )
    try:
        vor = Voronoi(mirrored)
    except QhullError:  # coincident players: no tiling
        return [
            {
                "playerId": pid,
                "teamId": tid,
                "voronoiArea": None,
                "cellX": None,
                "cellY": None,
            }
            for pid, tid in zip(frame["playerId"], frame["teamId"])
        ]
    out = []
    for i, (pid, tid) in enumerate(zip(frame["playerId"], frame["teamId"])):
        poly = vor.vertices[vor.regions[vor.point_region[i]]]
        c = poly - poly.mean(axis=0)  # cells are convex: sort by angle
        poly = poly[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        out.append(
            {
                "playerId": pid,
                "teamId": tid,
                "voronoiArea": float(area),
                "cellX": x.tolist(),
                "cellY": y.tolist(),
            }
        )
    return out


def _arrivals(frame: dict, cells: np.ndarray) -> np.ndarray:
    """`arrival_time` of every player at every cell: cells x players."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    return arrival_time(x, y, vx, vy, cells[:, 0:1], cells[:, 1:2])


def _dominant_regions(frame: dict) -> list[dict]:
    """Grid cells each player reaches first, as areas. Ties go to the first player."""
    owned = np.bincount(
        _arrivals(frame, _GRID).argmin(axis=1), minlength=len(frame["x"])
    )
    return [
        {"playerId": pid, "teamId": tid, "regionArea": float(n * _CELL_AREA)}
        for pid, tid, n in zip(frame["playerId"], frame["teamId"], owned)
    ]


def p_attack(
    frame: dict, cells: np.ndarray, kappa: float = CONTROL_KAPPA
) -> np.ndarray:
    """P(attack) at each point of `cells`: the chance an attacker arrives first.

    The arithmetic behind `Control.control_surface`, for any points, not just the
    grid. `frame` is one frame's players as lists — `teamId`, `x`, `y`, `vx`,
    `vy` — plus that frame's `offTeamId`; `cells` an (n, 2) array of points in
    feet. Each arrival is normal about `arrival_time` T with sd `kappa` * T;
    each team's first arrival is moment-matched by Clark's minimum; returns n
    probabilities, Phi((first_def - first_att) / sqrt(sd_att^2 + sd_def^2)).
    """
    t = _arrivals(frame, cells)
    attack = np.asarray(frame["teamId"]) == frame["offTeamId"]
    if not attack.any() or attack.all():
        return np.full(len(cells), float(attack.any()))
    sd = kappa * np.maximum(t, 1e-3)  # a player on the point: sd > 0
    ma, sa = _clark_min(t[:, attack], sd[:, attack])
    md, sdd = _clark_min(t[:, ~attack], sd[:, ~attack])
    return ndtr((md - ma) / np.sqrt(sa**2 + sdd**2))


def _clark_min(mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the first of independent normal arrivals, one per column:
    Clark (1961), folding in one player at a time."""
    m1, s1 = mu[:, 0], sd[:, 0]
    for i in range(1, mu.shape[1]):
        m2, s2 = mu[:, i], sd[:, i]
        a = np.sqrt(s1**2 + s2**2)
        alpha = (m1 - m2) / a
        phi, big = np.exp(-(alpha**2) / 2) / np.sqrt(2 * np.pi), ndtr(alpha)
        m = m1 * (1 - big) + m2 * big - a * phi
        second = (
            (m1**2 + s1**2) * (1 - big) + (m2**2 + s2**2) * big - (m1 + m2) * a * phi
        )
        m1, s1 = m, np.sqrt(np.maximum(second - m**2, 0.0))
    return m1, s1


def _control_areas(frame: dict, where: np.ndarray, kappa: float) -> list[dict]:
    """Each team's expected area over the grid cells in `where`."""
    teams = np.asarray(frame["teamId"])
    attack = teams == frame["offTeamId"]
    p = p_attack(frame, _GRID[where], kappa)
    out = {int(frame["offTeamId"]): float(p.sum() * _CELL_AREA)}
    for tid in np.unique(teams[~attack]):
        out[int(tid)] = float((1 - p).sum() * _CELL_AREA)
    return [{"teamId": tid, "controlArea": area} for tid, area in out.items()]

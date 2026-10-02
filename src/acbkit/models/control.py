"""Who owns the court: Voronoi, dominant regions and court control.

`Control` takes oriented frames, like `Space`, and splits the court among the
players in three ways, from geometry to physics to probability:

`voronoi`, `attacking_half_voronoi`
    The nearest player owns each point. Exact cells, clipped to the court lines.
`dominant_region`
    The first player to arrive owns each point, by `kinematics.time_to_reach`
    with current velocity. On a `GRID_STEP` grid.
`court_control`, `attacking_half_control`
    Each team's arrival-time lead as a probability of owning each point, with
    `CONTROL_SCALE` fitted on rebounds. On the same grid.

All run per frame in numpy and scipy: about 1 ms a frame for Voronoi, a fraction
of that for the grid models plus velocity. Slice to the frames you need first.
Velocity comes from `Kinematics` in the camera frame and is flipped by each
frame's sign: never differenced from oriented positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.spatial import QhullError, Voronoi

from acbkit.court import FIBA, grid
from acbkit.models.kinematics import REACTION_TIME, TOP_SPEED, Kinematics, time_to_reach
from acbkit.models.model import Model

__all__ = ["CONTROL_SCALE", "GRID_STEP", "Control"]

#: Grid for the time-based models, in feet: about 1 ft cells tiling the court
#: exactly (92 x 49), so areas sum to its 4,520.84 ft^2. On Voronoi, where the
#: exact answer is known, a 1 ft grid is off by a median 1.8 ft^2 per player.
GRID_STEP = 1.0
_GRID, _CELL_AREA, _ = grid(GRID_STEP)
_HALF = _GRID[:, 0] < 0                         # the attacking half: 46 of 92 columns


 ##Decide if i want to keeo or delete
#: Court control's uncertainty, in seconds: how sharply an arrival-time lead
#: becomes control, P(attack) = 1 / (1 + exp(-(T_defence - T_attack) / s)).
#: Fitted by maximum likelihood on who won 629 rebounds, from both teams'
#: fastest arrival at the rebound spot at release (`scripts/sweep_control.py`).
#: That fit also needs a defence advantage — 67/33 at equal times, box-outs —
#: which is rebound-specific and stays out of court control: forced to 50/50,
#: the model does worse than the base rate. Football uses about 0.45 s.
CONTROL_SCALE = 0.37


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
        cell = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "voronoiArea": pl.Float64,
                          "cellX": pl.List(pl.Float64), "cellY": pl.List(pl.Float64)})
        return self._per_frame(self.frames, ["playerId", "teamId", "x", "y"],
                               lambda f: _voronoi_cells(f, x0, x1, y0, y1), cell)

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
        region = pl.Struct({"playerId": pl.Int64, "teamId": pl.Int64, "regionArea": pl.Float64})
        return self._per_frame(self._with_velocity(),
                               ["playerId", "teamId", "x", "y", "vx", "vy"], _dominant_regions, region)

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
        team = pl.Struct({"teamId": pl.Int64, "controlArea": pl.Float64})
        scale = self.control_scale
        return self._per_frame(self._with_velocity(), ["teamId", "x", "y", "vx", "vy"],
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
                .with_columns(pl.col(*by).cast(pl.Int32))
                .sort(*keys, *by))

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


def _dominant_regions(frame: dict) -> list[dict]:
    """Grid cells each player reaches first, as areas. Ties go to the first player."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    ex, ey = x + vx * REACTION_TIME, y + vy * REACTION_TIME
    # time_to_reach on every cell for every player; the reaction term is common to
    # all, so the nearest coasting point wins.
    dist = np.hypot(_GRID[:, None, 0] - ex[None, :], _GRID[:, None, 1] - ey[None, :])
    owned = np.bincount((REACTION_TIME + dist / TOP_SPEED).argmin(axis=1), minlength=len(x))
    return [{"playerId": pid, "teamId": tid, "regionArea": float(n * _CELL_AREA)}
            for pid, tid, n in zip(frame["playerId"], frame["teamId"], owned)]



def _control_areas(frame: dict, where: np.ndarray, scale: float) -> list[dict]:
    """Each team's expected area over the grid cells in `where`."""
    x, y, vx, vy = (np.asarray(frame[c], dtype=float) for c in ("x", "y", "vx", "vy"))
    teams = np.asarray(frame["teamId"])
    cells = _GRID[where]
    t = time_to_reach(x[None, :], y[None, :], vx[None, :], vy[None, :],
                      cells[:, None, 0], cells[:, None, 1])           # cells x players
    attack = teams == frame["offTeamId"]
    first = lambda mask: t[:, mask].min(axis=1) if mask.any() else np.full(len(cells), np.inf)
    lead = first(~attack) - first(attack)                            # > 0: attack first
    p_attack = 1 / (1 + np.exp(-np.clip(lead / scale, -50, 50)))
    out = {int(frame["offTeamId"]): float(p_attack.sum() * _CELL_AREA)}
    for tid in np.unique(teams[~attack]):
        out[int(tid)] = float((1 - p_attack).sum() * _CELL_AREA)
    return [{"teamId": tid, "controlArea": area} for tid, area in out.items()]

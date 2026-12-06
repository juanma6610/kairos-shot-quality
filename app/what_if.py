"""What if a defender, or the shooter, had stood somewhere else at the release?

A positions-only model of SkillCorner's `shotQuality`, fitted in the app from the
`shots` and `release` tables the build already writes, then asked about moved
players. Inputs: where the shooter is, the five defenders relative to the shooter
and the hoop, and the shot type (fixed in a what-if). Teammates are not inputs:
measured 2026-12-05, seven spacing features (nearest teammate, teammates beyond
the arc and near the rim, how tightly each is guarded, how spread the four are)
added 0.000 held-out R² (90%: -0.011 to +0.011, resampling games) once the
defenders are known; whatever spacing does shows in where the defenders stand.

Measured 2026-12-05 on 1,321 shots, leave-one-game-out: R² 0.62 on the logit (the
README's geometry + closest defender + shot type rung, from positions alone). Every
distance feature is monotone, so a defender closer to the shooter never raises the
quality; predictions average `JITTER_DRAWS` jittered copies of the moved players,
which cut the largest jump per half foot from 16 to 6 points (p95). Closest
defender 2 ft closer: median -4 points of quality, 2 ft further: +4.

The answer is anchored on SkillCorner's number: the model's change between the
real and the moved positions, added on the logit to the shot's own `shotQuality`,
so the what-if starts at the tile's value and never contradicts it.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import streamlit as st

from app import data
from kairoskit.court import FIBA
from kairoskit.models.kinematics import arrival_time

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingRegressor

__all__ = [
    "DEFENDER_STEP",
    "REACH_SECONDS",
    "SHOOTER_STEP",
    "quality",
    "reachable",
    "warm",
]

#: How far each defender's closeness is felt, in ft: the decay of the smooth
#: "defenders nearby" and "defenders in front" sums. Convention.
CLOSENESS_FT = 6.0
#: A defender may move where `arrival_time` (Fujimura-Sugihara, from their
#: position and velocity at the release) gets them within the shooter's time on
#: the ball (`releaseTime`, the time the defence had to react), clipped to this
#: range in seconds, as databallpy's optimiser bounds moves by time to
#: intercept. Convention.
REACH_SECONDS = (0.5, 2.0)
#: The shooter may step this far, in ft: a step in, a step back, a slide along the
#: arc, with the shot type unchanged. Convention.
SHOOTER_STEP = 9.0
#: A defender may always move this far, in ft, in any direction from their real
#: spot, whatever their momentum: a step to change direction, the reach
#: `space.LANE_OPEN_DISTANCE` calls an arm's length. Convention.
DEFENDER_STEP = 3.0
#: Jittered copies averaged per prediction, and their spread in ft.
JITTER_DRAWS, JITTER_FT = 25, 1.0
#: Fewest shots a `complexShotType` needs to be its own level in the model.
MIN_TYPE_SHOTS = 20
_MONOTONE = [0, 0, 0, 1, 1, 1, -1, -1, 1, 0]


def _features(sx, sy, dx, dy, type_code: int) -> np.ndarray:
    """Rows of features for shooters at `sx`, `sy` (n) and defenders `dx`, `dy`
    (n x 5): distance to the hoop, sideline offset, depth, the three nearest
    defenders' distances, closeness in front (between shooter and hoop), closeness
    overall, the nearest defender to the hoop, the shot type."""
    sx, sy = np.atleast_1d(sx).astype(float), np.atleast_1d(sy).astype(float)
    dx, dy = np.atleast_2d(dx).astype(float), np.atleast_2d(dy).astype(float)
    hx, hy = FIBA.hoop_x - sx, FIBA.hoop_y - sy
    to_hoop = np.hypot(hx, hy)
    ox, oy = dx - sx[:, None], dy - sy[:, None]
    d = np.hypot(ox, oy)
    near = np.sort(d, axis=1)
    cos = (ox * hx[:, None] + oy * hy[:, None]) / (d * to_hoop[:, None] + 1e-6)
    w = np.exp(-d / CLOSENESS_FT)
    return np.column_stack(
        [
            to_hoop,
            np.abs(sy),
            sx,
            near[:, 0],
            near[:, 1],
            near[:, 2],
            (w * np.clip(cos, 0, 1)).sum(axis=1),
            w.sum(axis=1),
            np.hypot(dx - FIBA.hoop_x, dy - FIBA.hoop_y).min(axis=1),
            np.full(len(sx), type_code, dtype=float),
        ]
    )


@st.cache_resource(show_spinner=False)
def warm() -> threading.Thread:
    """Fit `_model` in a background thread, once per process, so it is ready by
    the first what-if move instead of costing it importing scikit-learn and the
    fit. Called after the page is drawn, so it never delays a view."""
    thread = threading.Thread(target=_model, name="what-if-warm", daemon=True)
    thread.start()
    return thread


@st.cache_resource(show_spinner=False)
def _model() -> tuple[HistGradientBoostingRegressor, dict[str, int]]:
    """The model, fitted once per process on every shot with a quality, a shooter
    and five defenders at the release (about a second), and the shot-type codes."""
    shots = data.table("shots").filter(pl.col("shotQuality").is_between(0.005, 0.995))
    counts = shots["complexShotType"].value_counts()
    common = counts.filter(pl.col("count") >= MIN_TYPE_SHOTS)["complexShotType"]
    types = {t: i for i, t in enumerate(sorted(common.drop_nulls().to_list()))}
    release = data.table("release")
    # One row per usable shot: exactly one shooter and five defenders at the release.
    defenders = (
        release.group_by("shotId")
        .agg(
            shooters=pl.col("shooter").sum(),
            dx=pl.col("x").filter(~pl.col("attack")),
            dy=pl.col("y").filter(~pl.col("attack")),
        )
        .filter(pl.col("shooters") == 1, pl.col("dx").list.len() == 5)
    )
    usable = shots.join(defenders, on="shotId").sort("shotId")
    codes = np.array(
        [types.get(t, len(types)) for t in usable["complexShotType"]], dtype=float
    )
    rows = _features(
        usable["x"].to_numpy(),
        usable["y"].to_numpy(),
        np.vstack(usable["dx"].to_numpy()),
        np.vstack(usable["dy"].to_numpy()),
        0,
    )
    rows[:, 9] = codes
    q = usable["shotQuality"].to_numpy()
    targets = np.log(q / (1 - q))
    from sklearn.ensemble import HistGradientBoostingRegressor  # 1.1 s: only here

    model = HistGradientBoostingRegressor(
        max_iter=600,
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=20,
        categorical_features=[9],
        monotonic_cst=_MONOTONE,
        random_state=0,
    )
    return model.fit(rows, targets), types


def _logit(
    shot: dict, shooter: tuple[float, float], defenders: np.ndarray, moved: np.ndarray
) -> float:
    """The model's logit for these positions, averaged over jittered copies of
    the moved players (`moved`: which of shooter + five defenders moved)."""
    model, types = _model()
    rng = np.random.default_rng(0)  # the same jitter for every call: changes cancel
    jitter = rng.normal(0, JITTER_FT, (JITTER_DRAWS, 6, 2)) * moved[None, :, None]
    sx = shooter[0] + jitter[:, 0, 0]
    sy = shooter[1] + jitter[:, 0, 1]
    dx = defenders[None, :, 0] + jitter[:, 1:, 0]
    dy = defenders[None, :, 1] + jitter[:, 1:, 1]
    code = types.get(shot["complexShotType"], len(types))
    return float(model.predict(_features(sx, sy, dx, dy, code)).mean())


def quality(
    shot: dict, release: pl.DataFrame, moves: dict[int, tuple[float, float]]
) -> float | None:
    """SkillCorner's `shotQuality` for the shot, moved by what the model says the
    `moves` (playerId -> new court x, y) change. None when the release lacks a
    shooter and five defenders, or the shot has no quality."""
    q = shot["shotQuality"]
    shooter = release.filter("shooter")
    defenders = release.filter(~pl.col("attack")).sort("playerId")
    if q is None or shooter.height != 1 or defenders.height != 5:
        return None
    sid = shooter["playerId"][0]
    before_s = (float(shooter["x"][0]), float(shooter["y"][0]))
    before_d = defenders.select("x", "y").to_numpy().astype(float)
    after_s = moves.get(sid, before_s)
    after_d = np.array(
        [moves.get(p, tuple(xy)) for p, xy in zip(defenders["playerId"], before_d)]
    )
    moved = np.array(
        [sid in moves] + [p in moves for p in defenders["playerId"]], dtype=float
    )
    if not moved.any():
        return q
    change = _logit(shot, after_s, after_d, moved) - _logit(
        shot, before_s, before_d, moved
    )
    q = min(max(q, 1e-4), 1 - 1e-4)
    return float(1 / (1 + np.exp(-(np.log(q / (1 - q)) + change))))


def reachable(
    shot: dict, player: dict, is_shooter: bool, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    """Which court points `xs`, `ys` the player may be moved to: the shooter within
    `SHOOTER_STEP`, a defender where they could arrive within the shooter's time on
    the ball, clipped to `REACH_SECONDS`, or within `DEFENDER_STEP` any way."""
    if is_shooter:
        return np.hypot(xs - player["x"], ys - player["y"]) <= SHOOTER_STEP
    seconds = float(np.clip(shot["releaseTime"] or REACH_SECONDS[0], *REACH_SECONDS))
    t = arrival_time(
        player["x"], player["y"], player["vx"] or 0.0, player["vy"] or 0.0, xs, ys
    )
    step = np.hypot(xs - player["x"], ys - player["y"]) <= DEFENDER_STEP
    return (t <= seconds) | step

"""Player kinematics: distance covered, velocity and acceleration
Acceleration/deceleration efforts, change of directions, individualized
speed zones, playerLoad2D, metabolic power and per-minute rates.
References
----------
   [1] Rojas-Valverde, D., Gómez-Carmona, C., Rico-González, M., &
   Pino-Ortega, J. (2022). Propuesta para la clasificación de las zonas
   de velocidad en baloncesto: Un nuevo criterio basado en los máximos
   valores registrados. *MHSalud*, 19(2), 11-24.
   https://doi.org/10.15359/mhs.19-2.2
   [2] Boyd, L. J., Ball, K., & Aughey, R. J. (2011). The reliability of
   MinimaxX accelerometers for measuring physical activity in Australian
   football. *International Journal of Sports Physiology and Performance*,
   6(3), 311-321. https://doi.org/10.1123/ijspp.6.3.311
   [3] Osgnach, C., Poser, S., Bernardini, R., Rinaldo, R., & di Prampero,
   P. E. (2010). Energy cost and metabolic power in elite soccer: a new match
   analysis approach. *Medicine & Science in Sports & Exercise*, 42(1),
   170-178. https://doi.org/10.1249/MSS.0b013e3181ae5cfd
   [4] Minetti, A. E., Moia, C., Roi, G. S., Susta, D., & Ferretti, G. (2002).
   Energy cost of walking and running at extreme uphill and downhill slopes.
   *Journal of Applied Physiology*, 93(3), 1039-1046.
   https://doi.org/10.1152/japplphysiol.01177.2001
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl

from kairoskit.court import FT_PER_M, distance
from kairoskit.models.model import Model
from kairoskit.window import FPS

__all__ = [
    "ACCELERATION_TIME",
    "ARRIVAL_STEPS",
    "COD_MIN_SPEED",
    "EFFORT_MIN_FRAMES",
    "EFFORT_THRESHOLD",
    "K_ACCELERATION",
    "K_VELOCITY",
    "MAX_EQUIVALENT_SLOPE",
    "MAX_PRED_ERROR",
    "PEAK_FRAMES",
    "PROFILE_MIN_FRAMES",
    "PROFILE_MIN_QUARTERS",
    "REACTION_TIME",
    "SPEED_ZONES",
    "TOP_SPEED",
    "G",
    "Kinematics",
    "arrival_time",
    "oriented_velocity",
    "time_to_reach",
]

# Measured by `sweep_kinematics.py` (unpublished), by the rules in its docstring; rerun it
# before changing these. Evidence in DATA.md.
#: Half-width of the velocity difference, in frames. Best agreement with
#: SkillCorner's own `speed`.
K_VELOCITY = 3
#: Half-width of the acceleration difference on velocity, in frames. The smallest
#: that keeps implausible accelerations (above ~10 m/s^2) under 1 in 10,000 frames.
K_ACCELERATION = 2
#: Frames with a larger predError, in feet, are masked as well as undetected ones.
#: The threshold that keeps the most frames under the same acceleration ceiling.
MAX_PRED_ERROR = 4.0

# Effort definitions: conventions, not measurements.
#: High-intensity threshold on `dSpeed`: 3 m/s^2, in ft/s^2.
EFFORT_THRESHOLD = 3.0 * FT_PER_M
#: Shortest effort, in frames (0.2 s): drops runs that only flicker across the
#: threshold. It does not remove spikes, so prefer `speedChange` to `peak`.
EFFORT_MIN_FRAMES = 5
#: Changes of direction count only above this speed: 1 m/s, in ft/s. Below it the
#: heading is noise or a pivot on the spot.
COD_MIN_SPEED = 1.0 * FT_PER_M

# Individualised speed zones (Rojas-Valverde et al. [1]_): each player's mean
# maximum speed M and the SD of those maxima, zones bounded at M - 3SD, M - 2SD,
# M - SD and M. The method resolves the top end of the speed range, not all of it.
#: The zones, slowest first.
SPEED_ZONES = ("standing-walking-jogging", "low", "moderate", "high", "sprint")
#: A maximum is the peak of speed averaged over this many frames (0.52 s), not one
#: frame, which tracking spikes push beyond any human.
PEAK_FRAMES = 13
#: Observed frames a quarter needs for its maximum to count: a minute. Maxima are
#: per quarter, not per game, while most players appear in a single tracked game.
PROFILE_MIN_FRAMES = 60 * FPS
#: Fewest usable quarters for an SD; below it a player's zones come back null
#: rather than borrowing one.
PROFILE_MIN_QUARTERS = 3

#: Standard gravity in ft/s^2: PlayerLoad counts acceleration in g.
G = 32.174

# Metabolic power (di Prampero's equivalent slope, Osgnach et al. [3]_): speeding up
# costs what running uphill at slope dSpeed / g costs, read off Minetti's
# polynomial [4]_. A convention, not a measurement.
#: Largest |equivalent slope|: the range Minetti measured (-0.45 to +0.45). Beyond
#: it the polynomial is an extrapolation, so the slope is clipped.
MAX_EQUIVALENT_SLOPE = 0.45

# Reach: how long a player needs to get somewhere. Measured by
# `sweep_reach.py` (unpublished): the model must explain where players really went.
#: Seconds a player keeps their current velocity before turning toward a target:
#: the shortest at which one top speed explains real moves at every horizon.
REACTION_TIME = 0.07
#: Speed toward the target after reacting: 5.26 m/s, in ft/s. Explains 99% of real
#: moves; how fast players typically get somewhere, not how fast they can run.
TOP_SPEED = 5.26 * FT_PER_M
#: PROVISIONAL. Fujimura and Sugihara's time constant for `arrival_time`, in
#: seconds: from rest a player reaches 63% of TOP_SPEED in this time. Fitted on
#: random-point contests (`sweep_control.py`, unpublished), which favour long values;
#: refit on real contests when there are enough.
ACCELERATION_TIME = 1.4
#: Bisection steps in `arrival_time`: 10 s / 2^12, 2.4 ms of precision. A
#: speed/precision trade-off against 16 steps.
ARRIVAL_STEPS = 12


@dataclass(frozen=True)
class Kinematics(Model):
    """Distance, velocity and acceleration of players.

    Takes camera frame or oriented frames, whole games or event windows.
    Velocity and acceleration mask undetected frames and those whose predError
    exceeds `max_pred_error`: those positions are SkillCorner's interpolation
    between two real detections, not an observation, so a difference that
    reaches one is left null.
    """

    requires = ("gameId", "period", "frameIdx", "playerId", "teamId", "x", "y")
    # Unannotated, so constants rather than constructor arguments. To experiment,
    # subclass and override — as `sweep_kinematics.py` (unpublished) does.
    k_velocity = K_VELOCITY
    k_acceleration = K_ACCELERATION
    max_pred_error = MAX_PRED_ERROR
    effort_threshold = EFFORT_THRESHOLD
    effort_min_frames = EFFORT_MIN_FRAMES
    cod_min_speed = COD_MIN_SPEED
    peak_frames = PEAK_FRAMES
    profile_min_frames = PROFILE_MIN_FRAMES
    profile_min_quarters = PROFILE_MIN_QUARTERS

    @cached_property
    def frames_by_segment(self) -> pl.LazyFrame:
        """The frames in the camera frame, sorted, with a `segment` id.

        A segment is a run of consecutive frames for one player — in one event,
        when the frames are windows. It ends at every `frameIdx` gap: dead ball,
        a tracking dropout, a substitution. The id is unique across the whole
        frame, so differencing over `segment` alone never crosses a gap.
        """
        frames = self.frames
        if "sign" in self.columns:
            # Undo `orient`: the sign is +/-1, so multiplying again restores it.
            flip = [c for c in ("x", "y", "ballX", "ballY") if c in self.columns]
            frames = frames.with_columns(pl.col(flip) * pl.col("sign")).drop("sign")
        keys = self._player_keys()
        frames = frames.sort(*keys, "frameIdx").with_columns(
            segment=(pl.col("frameIdx").diff().over(keys) != 1)
            .fill_null(True)
            .cum_sum()
        )
        return frames

    def player_distance(self) -> pl.LazyFrame:
        """Feet covered by each player in each game: `distance`.

        Overlapping event windows count their shared frames once per event.
        """
        return self.frames_by_segment.group_by("gameId", "playerId", "teamId").agg(
            distance=_step("x", "y").sum()
        )

    def team_distance(self) -> pl.LazyFrame:
        """Feet covered by each team in each game."""
        return (
            self.player_distance()
            .group_by("gameId", "teamId")
            .agg(pl.col("distance").sum())
        )

    def _bad(self) -> pl.Expr:
        """True on frames whose position is too uncertain to differentiate."""
        bad = pl.lit(False)
        if "isDetected" in self.columns:
            bad = bad | ~pl.col("isDetected")
        if self.max_pred_error is not None and "predError" in self.columns:
            bad = bad | (pl.col("predError") > self.max_pred_error)
        return bad

    def _central(self, col: str, k: int, mask: bool = False) -> pl.Expr:
        """Centred difference over +/-k frames, evaluated within a segment.

        Null if any value in the window is null — not just the two endpoints the
        difference reads, or it would bridge a gap shorter than the window. With
        `mask`, frames flagged by `_bad` enter as null. The column itself is left
        untouched.
        """
        c = (
            pl.when(self._bad()).then(None).otherwise(pl.col(col))
            if mask
            else pl.col(col)
        )
        valid = c.is_null().cast(pl.UInt8).rolling_max(2 * k + 1, center=True) == 0

        dt = 2 * k / FPS
        diff = (c.shift(-k) - c.shift(k)) / dt
        return pl.when(valid).then(diff).over("segment")

    def velocity(self) -> pl.LazyFrame:
        """Per-frame velocity in ft/s.

        `vx`, `vy` are in the camera frame. Null for the first and last k frames
        of every segment, and within k frames of any frame flagged by `_bad` — a
        gap is reported as unknown, never bridged. `x` and `y` are returned as
        they came. `trackedSpeed` is the computed one; SkillCorner's `speed` is left alongside.
        """
        return self.frames_by_segment.with_columns(
            vx=self._central("x", self.k_velocity, mask=True),
            vy=self._central("y", self.k_velocity, mask=True),
        ).with_columns(trackedSpeed=_norm(pl.col("vx"), pl.col("vy")))

    def acceleration(self) -> pl.LazyFrame:
        """Per-frame acceleration.

        `accel` is the magnitude of the acceleration vector, so it includes the
        centripetal part: a player cutting hard at constant speed has a large
        `accel`. Use it for load.

        `dSpeed` is the signed rate of change of speed. It is zero for that same
        turning player, positive when speeding up, negative when slowing down.
        Use it for acceleration and deceleration efforts.

        `aPerp` is the sideways part, the one that bends the path: positive turning
        left, negative turning right, null when standing still. Use it for changes
        of direction. The two split `accel`: accel^2 = dSpeed^2 + aPerp^2, up to
        smoothing.

        `metabolicPower` is in W/kg, after Osgnach et al. [3]_: speed in m/s times
        the energy cost of running at the equivalent slope `dSpeed / g`, clipped to
        `MAX_EQUIVALENT_SLOPE`. Flat running costs 3.6 J/kg/m; there is no terrain
        factor (Osgnach's 1.29 is for grass). It models running only: standing is
        0, walking is overestimated, and turning is free, since only `dSpeed`
        enters. It was built for forward running in soccer, not basketball: jumps
        and lateral shuffles cost nothing here, since tracking has no vertical axis
        and the model sees only a slow sideways move. Read it as a proxy for load,
        not an energy measurement.
        """
        return (
            self.velocity()
            .with_columns(
                ax=self._central("vx", self.k_acceleration),
                ay=self._central("vy", self.k_acceleration),
                dSpeed=self._central("trackedSpeed", self.k_acceleration),
            )
            .with_columns(
                accel=_norm(pl.col("ax"), pl.col("ay")),
                aPerp=pl.when(pl.col("trackedSpeed") > 0).then(
                    (pl.col("vx") * pl.col("ay") - pl.col("vy") * pl.col("ax"))
                    / pl.col("trackedSpeed")
                ),
                metabolicPower=_metabolic_power(
                    pl.col("trackedSpeed"), pl.col("dSpeed")
                ),
            )
        )

    def accelerations(self) -> pl.LazyFrame:
        """High-intensity accelerations: `dSpeed` above `effort_threshold` for at
        least `effort_min_frames`. One row per effort, with `speedChange` (ft/s),
        `meanRate` and `peak` (ft/s^2); see `_runs` for the rest."""
        return _runs(
            self.acceleration(),
            pl.col("dSpeed") > self.effort_threshold,
            self.effort_min_frames,
            **_speed_summary(),
        )

    def decelerations(self) -> pl.LazyFrame:
        """High-intensity decelerations: `dSpeed` below `-effort_threshold` for at
        least `effort_min_frames`. `speedChange`, `meanRate` and `peak` are negative."""
        return _runs(
            self.acceleration(),
            pl.col("dSpeed") < -self.effort_threshold,
            self.effort_min_frames,
            **_speed_summary(),
        )

    def changes_of_direction(self) -> pl.LazyFrame:
        """High-intensity changes of direction: sideways acceleration `aPerp` above
        `effort_threshold`, moving faster than `cod_min_speed`, for at least
        `effort_min_frames`.

        Same threshold as accelerations: pushing 3 m/s^2 sideways takes the same
        force as pushing it forwards. `headingChange` is the turn made during the
        effort, in degrees, positive left; `meanRate` and `peak` are `aPerp` in
        ft/s^2. Prefer `headingChange`: most spikes left in the data are sideways,
        and a sum over the run shrugs them off where `peak` does not.
        """
        on = (pl.col("aPerp").abs() > self.effort_threshold) & (
            pl.col("trackedSpeed") > self.cod_min_speed
        )
        omega = pl.col("aPerp") / pl.col("trackedSpeed")  # rad/s
        return _runs(
            self.acceleration(),
            on,
            self.effort_min_frames,
            headingChange=(omega.sum() / FPS).degrees(),
            meanRate=pl.col("aPerp").mean(),
            peak=_peak("aPerp"),
        )

    def speed_profile(self) -> pl.DataFrame:
        """Each player's mean maximum speed `M` and its spread `SD`, in ft/s.

        One maximum per quarter with at least `profile_min_frames` of observed
        speed, each the peak of speed averaged over `peak_frames`. `quarters` is
        how many went in; below `profile_min_quarters`, `SD` is null.

        Built from whatever frames this model holds, so build it from all the
        tracked games — `Kinematics(season.tracked.tracking).speed_profile()` —
        and pass it to `speed_zones` for any slice. A profile from a window would
        take that window's peak for the player's maximum.
        """
        peak = pl.col("trackedSpeed").rolling_mean(self.peak_frames, center=True)
        return (
            self.velocity()
            .with_columns(_peak=peak.over("segment"))
            .group_by("gameId", "period", "playerId")
            .agg(vmax=pl.col("_peak").max(), observed=pl.col("trackedSpeed").count())
            .filter(pl.col("observed") >= self.profile_min_frames)
            .group_by("playerId")
            .agg(quarters=pl.len(), M=pl.col("vmax").mean(), SD=pl.col("vmax").std())
            .with_columns(
                SD=pl.when(pl.col("quarters") >= self.profile_min_quarters).then("SD")
            )
            .sort("playerId")
            .collect()
        )

    def speed_zones(self, profile: pl.DataFrame) -> pl.LazyFrame:
        """Time and distance per individualised speed zone, per player per game.
            Individualised speed zones after Rojas-Valverde et al [1]_.

        `profile` is `speed_profile()` over all tracked games. Zones follow `SPEED_ZONES`,
        bounded at M - 3SD, M - 2SD, M - SD and M; `seconds` counts frames with an
        observed speed, `distance` is their speed times time, in feet. A player with
        no usable profile keeps their time under a null `speedZone`.
        """
        M, SD, v = pl.col("M"), pl.col("SD"), pl.col("trackedSpeed")
        zone = pl.when(SD.is_null()).then(None)
        for name, n_sd in zip(
            SPEED_ZONES[:0:-1], range(4)
        ):  # sprint from M, high from M - SD, ...
            zone = zone.when(v >= M - n_sd * SD).then(pl.lit(name))
        zone = zone.otherwise(pl.lit(SPEED_ZONES[0]))
        return (
            self.velocity()
            .filter(v.is_not_null())
            .join(
                profile.lazy().select("playerId", "M", "SD"), on="playerId", how="left"
            )
            .with_columns(speedZone=zone.cast(pl.Enum(SPEED_ZONES)))
            .group_by("gameId", "playerId", "teamId", "speedZone")
            .agg(seconds=pl.len() / FPS, distance=v.sum() / FPS)
            .sort("gameId", "playerId", "speedZone")
        )

    def workload_summary(self) -> pl.LazyFrame:
        """Workload per player per game, with rates per playing minute.

        Totals cover all court time; rates cover play only (`inPlay`).

        - `courtMinutes`: on court, ball live or dead.
        - `playingMinutes`: clock running; `distancePerMin` divides by it.
        - `observedPlayingMinutes`: playing minutes with an acceleration; effort
          and load rates divide by it, since only there can they be seen.

        `playerLoad2D` is Catapult's PlayerLoad [2]_ without the vertical axis:
        sum of sqrt(dax^2 + day^2) / 100, acceleration in g, frame to frame.
        Catapult reads 100 Hz accelerometers, foot strikes included; this reads
        smoothed 25 Hz positions, so its values are far smaller and not
        comparable — it ranks players within this dataset, and it moves with
        `k_acceleration` more than any other metric here.

        `metabolicEnergy` is `metabolicPower` summed over time, in J/kg;
        `metabolicPowerMean` is its mean in play, in W/kg, over observed playing
        minutes.

        Raises
        ------
        ModelError
            If the frames carry no `inPlay`, which the cache stamps on tracking.
        """
        self._cols_required("inPlay", method="workload_summary")
        keys = ["gameId", "playerId", "teamId"]
        play, seen = pl.col("inPlay"), pl.col("observedPlayingMinutes")
        frames_per_minute = FPS * 60.0
        step, load = pl.col("_step"), pl.col("_load")

        out = (
            self.acceleration()
            .with_columns(
                _step=_step("x", "y"),
                _load=_step("ax", "ay") * (1.0 / (G * 100.0)),
                _energy=pl.col("metabolicPower") / FPS,
            )
            .group_by(keys)
            .agg(
                courtMinutes=pl.len() / frames_per_minute,
                playingMinutes=play.sum() / frames_per_minute,
                observedPlayingMinutes=(play & pl.col("accel").is_not_null()).sum()
                / frames_per_minute,
                distance=step.sum(),
                playerLoad2D=load.sum(),
                metabolicEnergy=pl.col("_energy").sum(),
                _playDistance=step.filter(play).sum(),
                _playLoad=load.filter(play).sum(),
                _playEnergy=pl.col("_energy").filter(play).sum(),
            )
        )
        efforts = {
            "accelerations": self.accelerations(),
            "decelerations": self.decelerations(),
            "changesOfDirection": self.changes_of_direction(),
        }
        for name, runs in efforts.items():
            out = out.join(
                runs.group_by(keys).agg(
                    pl.len().alias(name), play.sum().alias(f"_play_{name}")
                ),
                on=keys,
                how="left",
            )
        return (
            out.with_columns(
                distancePerMin=pl.col("_playDistance") / pl.col("playingMinutes"),
                playerLoad2DPerMin=pl.col("_playLoad") / seen,
                metabolicPowerMean=pl.col("_playEnergy") / (seen * 60.0),
                **{name: pl.col(name).fill_null(0) for name in efforts},
                **{
                    f"{name}PerMin": pl.col(f"_play_{name}").fill_null(0) / seen
                    for name in efforts
                },
            )
            .drop(pl.selectors.starts_with("_"))
            .sort(keys)
        )


def _metabolic_power(speed: pl.Expr, d_speed: pl.Expr) -> pl.Expr:
    """W/kg from speed (ft/s) and its rate of change (ft/s^2): Minetti's energy cost
    at the equivalent slope, times the equivalent mass, times speed in m/s."""
    es = (d_speed / G).clip(-MAX_EQUIVALENT_SLOPE, MAX_EQUIVALENT_SLOPE)
    cost = 155.4 * es**5 - 30.4 * es**4 - 43.3 * es**3 + 46.3 * es**2 + 19.5 * es + 3.6
    return cost * (es**2 + 1).sqrt() * speed / FT_PER_M


def _norm(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Length of the vector `(a, b)`."""
    return (a**2 + b**2).sqrt()


def _step(a: str, b: str) -> pl.Expr:
    """How far the point `(a, b)` moved since the previous frame of its segment;
    null on a segment's first frame."""
    return _norm(pl.col(a).diff(), pl.col(b).diff()).over("segment")


def _peak(col: str) -> pl.Expr:
    """The value of largest magnitude, sign kept."""
    return pl.col(col).get(pl.col(col).abs().arg_max())


def _speed_summary() -> dict[str, pl.Expr]:
    return {
        "speedChange": pl.col("trackedSpeed").last() - pl.col("trackedSpeed").first(),
        "meanRate": pl.col("dSpeed").mean(),
        "peak": _peak("dSpeed"),
    }


def _runs(
    frames: pl.LazyFrame, on: pl.Expr, min_frames: int, **summary: pl.Expr
) -> pl.LazyFrame:
    """Runs of consecutive frames where `on` holds, one row per run.

    A run never crosses a segment, and a null in `on` ends it: an effort that
    passes through a masked frame is split, not bridged. Columns: the player and
    game keys, `startFrame` and `endFrame` (inclusive, like the event tables, so a
    run can go straight into `kairoskit.window.windows`), `frames`, `duration` in
    seconds, `inPlay` (the run started with the ball live) when the frames carry
    it, and one column per `summary` expression, aggregated over the run.
    A `peak` is sensitive to single-frame spikes; a sum or a mean is not.

    A run is the part of a manoeuvre above the threshold, not the whole of it:
    smoothing ramps its edges below. One second at a steady 4 m/s^2 comes back
    as 0.8 s gaining 3.2 m/s, with `meanRate` the true 4 m/s^2.
    """
    names = frames.collect_schema().names()
    keys = [
        c for c in ("gameId", "period", "playerId", "teamId", "eventId") if c in names
    ]
    return (
        frames.with_columns(_on=on.fill_null(False))
        .with_columns(
            _run=(pl.col("_on") != pl.col("_on").shift())
            .fill_null(True)
            .cum_sum()
            .over("segment")
        )
        .filter("_on")
        .group_by("segment", "_run", *keys)
        .agg(
            startFrame=pl.col("frameIdx").first(),
            endFrame=pl.col("frameIdx").last(),
            frames=pl.len(),
            **({"inPlay": pl.col("inPlay").first()} if "inPlay" in names else {}),
            **summary,
        )
        .filter(pl.col("frames") >= min_frames)
        .with_columns(duration=pl.col("frames") / FPS)
        .drop("segment", "_run")
        .sort(*keys, "startFrame")
    )


def oriented_velocity(frames: pl.LazyFrame, keys: list[str]) -> pl.LazyFrame:
    """Oriented frames with `vx`, `vy` added, in ft/s, in the same frame as `x`, `y`.

    Differenced in the camera frame by `Kinematics`, then flipped by each
    frame's own sign — never differenced from oriented positions, where every
    change of possession is a court-length jump. Every position is used:
    masking undetected frames suits load, not space or pressure. Where velocity
    cannot be had — the ends of a run of frames — it is 0, so pad windows by
    `K_VELOCITY` frames either side.

    `keys` identify a frame, as `Model._frame_keys` gives them.
    """
    player = [*keys, "playerId"]
    unmasked = frames.with_columns(isDetected=pl.lit(True)).drop(
        "predError", strict=False
    )
    v = Kinematics(unmasked).velocity().select(*player, "vx", "vy")
    return frames.join(v, on=player, how="left").with_columns(
        (pl.col(c) * pl.col("sign")).fill_null(0.0) for c in ("vx", "vy")
    )


def time_to_reach(
    x,
    y,
    vx,
    vy,
    tx,
    ty,
    *,
    reaction: float = REACTION_TIME,
    top_speed: float = TOP_SPEED,
):
    """Seconds for a player at `(x, y)`, moving at `(vx, vy)`, to reach `(tx, ty)`.

    The player coasts on their current velocity for `reaction` seconds, then runs
    straight to the target at `top_speed` — Spearman's motion model, with both
    constants measured on these players.

    """
    ex, ey = x + vx * reaction, y + vy * reaction
    return reaction + distance(ex, ey, tx, ty) / top_speed


def arrival_time(
    x,
    y,
    vx,
    vy,
    tx,
    ty,
    *,
    tau: float = ACCELERATION_TIME,
    top_speed: float = TOP_SPEED,
    horizon: float = 10.0,
    steps: int = ARRIVAL_STEPS,
) -> np.ndarray:
    """Seconds for a player at `(x, y)`, moving at `(vx, vy)`, to reach `(tx, ty)`.

    Fujimura and Sugihara's (2005) motion model: the player accelerates toward
    the target against a resistance, dv/dt = (top_speed * u - v) / tau, so they
    carry their momentum and cannot turn or speed up at once. Where they can be
    after t seconds is a disc: centre (x, y) + (vx, vy) * g, radius
    top_speed * (t - g), with g = tau * (1 - exp(-t / tau)). The arrival time is
    when the disc first covers the target, found by bisection.

    Numpy arrays that broadcast, not polars expressions. Targets out of reach
    within `horizon` seconds get `horizon`. Bisection finds *a* crossing, not
    always the first: a point a fast player would run through and overshoot can
    get the later time; rare, and it seldom changes who arrives first.
    """
    x, y, vx, vy, tx, ty = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (x, y, vx, vy, tx, ty))
    )
    dx, dy = tx - x, ty - y
    lo, hi = np.zeros(dx.shape), np.full(dx.shape, horizon)
    for _ in range(steps):  # horizon / 2^steps
        t = (lo + hi) / 2
        g = tau * (1 - np.exp(-t / tau))
        inside = (dx - vx * g) ** 2 + (dy - vy * g) ** 2 <= (top_speed * (t - g)) ** 2
        hi, lo = np.where(inside, t, hi), np.where(inside, lo, t)
    return hi


#
# TODO
# Speed profile per game, as the method intends, once players appear in enough
# tracked games (>= PROFILE_MIN_QUARTERS each): one maximum per game instead of
# per quarter. While most players have a single game, `speed_profile`
# groups by quarter; switch the first `group_by` to ("gameId", "playerId") and
# raise PROFILE_MIN_FRAMES to a game's worth. Rerun the zone-share integration
# test afterwards — its numbers will move.

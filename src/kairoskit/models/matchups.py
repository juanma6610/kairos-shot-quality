"""Who guards whom, and how well.

`Matchups` takes oriented frames. Each defender row carries
`guardingId`, the attacker SkillCorner assigns them from `matchups` table.
On top of it, four kinds of question, each a tidy `LazyFrame`:

Who guards whom, one row per defender per frame or per pairing
    `assignments` (our own reading of the defence: Franks et al.'s HMM with a
    primary-matchup prior, a check on `guardingId`) and `time_matrix` (seconds
    each defender spent on each attacker).
How the pairing changes, one row per event
    `switches` (a defender's attacker changes)
    `double_teams` (two defenders on one attacker).
How tight it is, one row per defender per attacker per frame
    `pressure` (NBA's Defensive Pressure Score: seven parts, 0 to 1, and the
    pairing that maximises the defence's total) and `reach_times` (seconds each
    defender needs to reach each attacker, after Bekkers' Pressing Intensity).
How attackers bend the defence, one row per player per frame
    `displacement` (how far each defender stands from where the model expects them),
    `help_defense` (a defender off their man toward the ball, the rim or another
    attacker) and `gravity` (how much more pressure an attacker draws than
    expected where they and the ball are, after NBA's Gravity).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from kairoskit.court import COURT_ZONES, FIBA, distance, distance_to_hoop, in_paint
from kairoskit.models.kinematics import COD_MIN_SPEED, oriented_velocity, time_to_reach
from kairoskit.models.model import (
    IS_ATTACK,
    PER_SIDE,
    Model,
    ModelError,
    ball,
    ball_handler,
    best_pairing,
    viterbi,
    window_sum,
)
from kairoskit.models.space import LANE_OPEN_DISTANCE, court_zone, to_segment
from kairoskit.window import FPS

__all__ = [
    "BEHIND_PENALTY",
    "GUARD_SIGMA",
    "GUARD_WEIGHTS",
    "HELP_TOWARD",
    "OFF_PRIMARY_COST",
    "PRESSURE_HALF",
    "PRESSURE_SMOOTHING",
    "PRESSURE_WEIGHTS",
    "STAY_RATE",
    "SWITCH_WINDOW",
    "Matchups",
    "expected_pressure",
]

# Chosen by `sweep_matchups.py` (unpublished).
#: Where a defender guarding attacker k stands: GUARD_WEIGHTS . (O_k, B, H), the
#: attacker, the ball and the hoop. Franks et al. (2015), fitted on the NBA.
GUARD_WEIGHTS = (0.62, 0.11, 0.27)
#: Spread of defenders about that spot, in feet, widened by sqrt(5) because 25
#: frames a second are not 25 independent looks. The 5 is calibrated with the two
#: below to match `guardingId`'s switch and double rates, never on agreement.
#: Evidence in DATA.md.
GUARD_SIGMA = 3.6 * 5**0.5
#: Chance a defender is on the same attacker next frame: `guardingId`'s own
#: rate over consecutive half-court frames.
STAY_RATE = 0.9984
#: Cost of being off one's primary matchup, in nats per second: help that
#: lasts shorter than the window does not pay it, so it is not a new matchup.
OFF_PRIMARY_COST = 16.0
#: Seconds either side over which a defender's primary matchup is counted: the
#: shortest pairing that counts as a switch rather than help.
SWITCH_WINDOW = 2.0

# Defensive pressure, after NBA's Defensive Pressure Score.
# Chosen by `sweep_pressure.py` (unpublished).
#: Each distance-like part scores 2^(-value / half): 1 at zero, 0.5 at its median
#: over SkillCorner's matchups.
#: `distance` and `basketLine` in feet, `speedDiff` in ft/s, the rest ratios.
PRESSURE_HALF = {
    "distance": 7.245,
    "relative": 0.338,
    "lane": 0.171,
    "basketLine": 2.395,
    "speedDiff": 1.767,
}
#: How much each part counts. Equal: NBA's weights are not published.
PRESSURE_WEIGHTS = {
    "absoluteDistance": 1.0,
    "relativeDistance": 1.0,
    "passingLane": 1.0,
    "basketLine": 1.0,
    "playersBetween": 1.0,
    "speedDifference": 1.0,
    "movementDirection": 1.0,
}
#: Factor on `basketLine` for a defender further from the hoop than their man.
BEHIND_PENALTY = 0.5
#: Frames the combined score is averaged over, centred: 0.2 s.
PRESSURE_SMOOTHING = 5

#: What a helping defender has gone to, in `help_defense`.
HELP_TOWARD = ("ball", "rim", "man")

#: Players on court. The decoders' arrays hold each frame's defenders first, then its attackers.
_ON_COURT = 2 * PER_SIDE


@dataclass(frozen=True)
class Matchups(Model):
    """Who guards whom, how tightly, and how attackers bend the defence, frame by frame.

    Needs oriented frames carrying `guardingId`, as tracking from the cache does:

    >>> Matchups(game.clock_window(4, "2:00", "0:00"))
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
        "guardingId",
    )
    #: Override in a subclass to experiment, as `sweep_matchups.py` (unpublished) does.
    guard_weights = GUARD_WEIGHTS
    guard_sigma = GUARD_SIGMA
    stay_rate = STAY_RATE
    off_primary_cost = OFF_PRIMARY_COST
    switch_window = SWITCH_WINDOW
    pressure_half = PRESSURE_HALF
    pressure_weights = PRESSURE_WEIGHTS
    behind_penalty = BEHIND_PENALTY
    pressure_smoothing = PRESSURE_SMOOTHING

    @cached_property
    def _live(self) -> pl.LazyFrame:
        """In-play frames with the ball at `bx`, `by`: the handler's position while
        someone holds it, else the extrapolated ball."""
        bx, by = ball(self._frame_keys())
        return self.frames.filter("inPlay").with_columns(bx=bx, by=by)

    @cached_property
    def _live_with_velocity(self) -> pl.LazyFrame:
        """In-play frames with each player's oriented velocity, `vx`, `vy`."""
        return oriented_velocity(self.frames.filter("inPlay"), self._frame_keys())

    # --------------------------------------------------------- who guards whom

    def assignments(self) -> pl.LazyFrame:
        """Who each defender is guarding, inferred from positions alone.

        One row per defender per decoded frame: `assignedId`, the attacker they guard,
        and `primaryId`, their man over the surrounding `switch_window`; the two
        differ while a defender helps or doubles. Calibrated to `guardingId`'s
        switch and double rates, never on agreement with it
        (`sweep_matchups.py`, unpublished).

        Franks et al.'s (2015) HMM: each defender is a chain over the five
        attackers, standing near mu_k = `guard_weights` . (O_k, B, H) and staying
        with probability `stay_rate`, decoded by Viterbi. It is decoded twice,
        the second time charging `off_primary_cost` per second off the primary
        matchup found by the first, so brief help is not read as a switch. B is
        the ball handler, else the extrapolated ball.

        Decodes only in-play frames with all ten players in the attacking half,
        five a side.
        Constants were calibrated on the same frames (`sweep_matchups.py`, unpublished).
        Every stoppage restarts the chains. Other frames get no row, not a null
        one: join back to tracking with `how="left"`. Looks ahead, so after the
        fact, not live. Collects the frames: about 1 s a game.
        """
        self._cols_required(
            "inPlay", "ballHandlerId", "ballX", "ballY", method="assignments"
        )
        keys = self._frame_keys()
        f = self._half_court_frames()
        defenders = f.filter(~pl.col("attack")).select(
            *keys, "playerId", "teamId", "offTeamId"
        )
        if f.is_empty():
            return defenders.with_columns(
                assignedId=pl.lit(None, pl.Int32), primaryId=pl.lit(None, pl.Int32)
            ).lazy()
        n = len(f) // _ON_COURT
        x, y, ids = (
            f[c].to_numpy().reshape(n, _ON_COURT) for c in ("x", "y", "playerId")
        )
        head = f[::_ON_COURT]  # one row per frame
        run, stint = _chain_breaks(head, ids, keys)
        k, primary = self._decode(
            np.stack([x, y], axis=-1), head.select("bx", "by").to_numpy(), run, stint
        )
        attackers = ids[:, PER_SIDE:]
        return defenders.with_columns(
            assignedId=pl.Series(
                np.take_along_axis(attackers, k, 1).ravel(), dtype=pl.Int32
            ),
            primaryId=pl.Series(
                np.take_along_axis(attackers, primary, 1).ravel(), dtype=pl.Int32
            ),
        ).lazy()

    def _half_court_frames(self) -> pl.DataFrame:
        """The frames `assignments` decodes, collected: in play, all ten players in the
        attacking half, five a side, the ball known. Sorted by frame, each frame's
        defenders first, then its attackers, as `attack` says."""
        keys = self._frame_keys()
        live = self._live.select(
            *keys, "playerId", "teamId", "offTeamId", "x", "y", "ballX", "bx", "by"
        )
        half_court = (
            live.group_by(keys)
            .agg(
                halfCourt=(pl.col("x").max() < 0)
                & (pl.len() == _ON_COURT)
                & (IS_ATTACK.sum() == PER_SIDE)
                & pl.col("ballX").is_not_null().all()
            )
            .filter("halfCourt")
        )
        return (
            live.join(half_court, on=keys)
            .with_columns(attack=IS_ATTACK)
            .sort(*keys, "attack", "playerId")
            .collect()
        )

    def time_matrix(self) -> pl.LazyFrame:
        """Seconds each defender spent on each attacker, per game, in play only.

        One row per game per defender-attacker pair: `seconds`. Built on
        `guardingId`, so it covers only the frames passed in.
        """
        self._cols_required("inPlay", method="time_matrix")
        return (
            self.frames.filter("inPlay", pl.col("guardingId").is_not_null())
            .group_by(
                "gameId", "teamId", defenderId="playerId", attackerId="guardingId"
            )
            .agg(seconds=pl.len() / FPS)
            .sort(
                "gameId",
                "defenderId",
                "seconds",
                "attackerId",
                descending=[False, False, True, False],
            )
        )

    # ------------------------------------------------- how the pairing changes

    def switches(self) -> pl.LazyFrame:
        """The moments a defender's attacker changes within a possession.

        One row per switch: `defPlayerId`, `fromPlayerId`, `toPlayerId` and the
        `frameIdx` it happens on, from `guardingId`, with its `possessionId`. A
        change across a possession boundary is a new possession, not a switch —
        even when the same team keeps the ball; frames with no
        `guardingId` are skipped, so a change is measured against the last known
        attacker. A screen-and-switch is two rows, one per defender. In-play
        frames only.
        """
        self._cols_required("inPlay", "possessionId", method="switches")
        group = self._group_keys()
        defender = [*group, "possessionId", "playerId"]
        return (
            self._live_defence()
            .with_columns(
                fromPlayerId=pl.col("guardingId")
                .shift()
                .over(defender, order_by="frameIdx")
            )
            .filter(
                pl.col("fromPlayerId").is_not_null(),
                pl.col("guardingId") != pl.col("fromPlayerId"),
            )
            .select(
                *group,
                "possessionId",
                "frameIdx",
                defPlayerId="playerId",
                fromPlayerId="fromPlayerId",
                toPlayerId="guardingId",
            )
            .sort(*group, "frameIdx", "defPlayerId")
        )

    def double_teams(self) -> pl.LazyFrame:
        """Runs of frames on which two or more defenders guard the same attacker.

        One row per double team: `attackerId`, `defenders` (sorted ids, a list
        so a triple fits), `startFrame` and `endFrame`, from `guardingId`. A gap
        in frames, or a defender joining or leaving, starts a new one. No
        minimum length: filter on `endFrame - startFrame` if you want one.
        In-play frames only, as `switches`: a stoppage ends a double team.
        """
        self._cols_required("inPlay", method="double_teams")
        group = self._group_keys()
        pair = [*group, "guardingId"]
        # Most attackers have one defender: drop them before building lists.
        doubled = (
            self._live_defence()
            .filter(pl.len().over(*group, "frameIdx", "guardingId") >= 2)
            .group_by(*group, "frameIdx", "guardingId")
            .agg(defenders=pl.col("playerId").sort())
        )
        new = (
            (pl.col("frameIdx").diff() != 1)
            | (pl.col("defenders") != pl.col("defenders").shift())
        ).fill_null(True)
        return (
            doubled.with_columns(run=new.cum_sum().over(pair, order_by="frameIdx"))
            .group_by(*pair, "run")
            .agg(
                defenders=pl.col("defenders").first(),
                startFrame=pl.col("frameIdx").min(),
                endFrame=pl.col("frameIdx").max(),
            )
            .select(
                *group,
                attackerId="guardingId",
                defenders="defenders",
                startFrame="startFrame",
                endFrame="endFrame",
            )
            .sort(*group, "startFrame", "attackerId")
        )

    # --------------------------------------------------------- how tight it is

    def pressure(self) -> pl.LazyFrame:
        """How much pressure each defender puts on each attacker, 0 to 1.

        One row per defender per attacker per frame, 25 a frame: the seven parts
        of NBA's Defensive Pressure Score, each 0 to 1, high is tight —

        `absoluteDistance`, `relativeDistance`
            Distance to the attacker, and that over the attacker's distance to
            the hoop: far from the basket, sagging off is guarding.
        `passingLane`
            Distance to the lane from the ball handler to the attacker, over its
            length. Null for the handler and while the ball is in the air; the
            pressure averages the parts it has.
        `basketLine`
            Distance to the line from the attacker to the hoop, halved
            (`behind_penalty`) when further from the hoop than the attacker.
            NBA measures to the line between the two baskets; between man and
            basket keeps it a pair score.
        `playersBetween`
            0 when another attacker stands on the line between the two — a
            screen — else 1.
        `speedDifference`
            How far apart their speeds are.
        `movementDirection`
            How closely their directions of travel agree, weighed by the slower
            one's speed: below `COD_MIN_SPEED` a heading is noise and counts less.

        The distance-like parts are 2^(-value / `pressure_half`). `pressure` is
        their `pressure_weights` mean, smoothed over `pressure_smoothing` frames;
        `matched` marks the one-to-one pairing that maximises the defence's total
        pressure on each frame — so each attacker has one matched defender, and
        the pairs off it show help and doubles. The pairing is never tuned on
        `guardingId` (`sweep_pressure.py`, unpublished); for who guards whom, use
        `assignments`, which is built for it.

        In-play frames only: with the clock stopped nobody is guarding. Needs
        velocity, so pad windows by a few frames; velocity and smoothing both
        stop at any gap in frames, a stoppage included. Collects the frames.
        """
        self._cols_required("inPlay", "ballHandlerId", method="pressure")

        def half(c: str) -> pl.Expr:
            """1 at zero, 0.5 at the typical matchup's value."""
            return 0.5 ** (pl.col(c) / self.pressure_half[c])

        reach = (pl.col("slower") / COD_MIN_SPEED).clip(0.0, 1.0)
        parts = {
            "absoluteDistance": half("distance"),
            "relativeDistance": half("relative"),
            "passingLane": half("lane"),
            "basketLine": half("basketLine")
            * pl.when("behind").then(self.behind_penalty).otherwise(1.0),
            "playersBetween": pl.when("screened").then(0.0).otherwise(1.0),
            "speedDifference": half("speedDiff"),
            "movementDirection": 1
            - reach * (1 - pl.col("headingCos").fill_nan(1.0).fill_null(1.0)) / 2,
        }
        w = self.pressure_weights
        total = pl.sum_horizontal(pl.col(c) * w[c] for c in parts)
        weight = pl.sum_horizontal(pl.col(c).is_not_null() * w[c] for c in parts)
        keys = self._frame_keys()
        pair = [*self._group_keys(), "defenderId", "attackerId"]
        p = (
            self._pressure_pairs()
            .select(*keys, "defenderId", "attackerId", "teamId", "offTeamId", **parts)
            .with_columns(pressure=total / weight)
            .sort(*pair, "frameIdx")
            # A run of consecutive frames: smoothing never reaches across a gap.
            .with_columns(
                stretch=(pl.col("frameIdx").diff() != 1)
                .fill_null(True)
                .cum_sum()
                .over(pair)
            )
            .with_columns(
                pl.col("pressure")
                .rolling_mean(self.pressure_smoothing, center=True, min_samples=1)
                .over(*pair, "stretch")
            )
            .drop("stretch")
            .sort(*keys, "defenderId", "attackerId")
            .collect()
        )
        if (p.group_by(keys).len()["len"] != PER_SIDE**2).any():
            raise ModelError("pressure needs five players a side on every frame.")
        score = (
            p["pressure"].to_numpy().reshape(-1, PER_SIDE, PER_SIDE)
        )  # frame x def x att
        _, best = best_pairing(-score)  # frame x def -> att
        matched = (np.arange(PER_SIDE) == best[:, :, None]).ravel()
        return p.with_columns(matched=pl.Series(matched)).lazy()

    def reach_times(self) -> pl.LazyFrame:
        """How long each defender needs to reach each attacker, in seconds.

        One row per defender per attacker per frame, 25 a frame: `timeToReach`
        by `kinematics.time_to_reach` — the defender coasts on their velocity for
        `REACTION_TIME`, then runs at `TOP_SPEED` to where the attacker is now.
        Bekkers' (2024) time to intercept, with constants measured on these
        players, and no probability: its sigmoid would need a constant nobody
        has measured here.

        The attacker is a fixed target; their own movement is ignored.
        `TOP_SPEED` holds to about 2 s, so long times are
        rough. In-play frames only, as `pressure`. Needs velocity: pad windows
        by `K_VELOCITY` frames, or a single frame gets velocity 0.
        """
        self._cols_required("inPlay", method="reach_times")
        keys = self._frame_keys()
        frames = self._live_with_velocity
        attackers = frames.filter(IS_ATTACK).select(
            *keys, attackerId="playerId", ax="x", ay="y"
        )
        return (
            frames.filter(~IS_ATTACK)
            .select(
                *keys,
                "teamId",
                "offTeamId",
                "x",
                "y",
                "vx",
                "vy",
                defenderId="playerId",
            )
            .join(attackers, on=keys)
            .select(
                *keys,
                "defenderId",
                "attackerId",
                "teamId",
                "offTeamId",
                timeToReach=time_to_reach(
                    pl.col("x"),
                    pl.col("y"),
                    pl.col("vx"),
                    pl.col("vy"),
                    pl.col("ax"),
                    pl.col("ay"),
                ),
            )
            .sort(*keys, "defenderId", "attackerId")
        )

    # ------------------------------------------ how attackers bend the defence

    def displacement(self) -> pl.LazyFrame:
        """How far each defender stands from where they would normally guard.

        One row per defender per frame with a `guardingId`: `normalX`, `normalY`,
        the spot `guard_weights` . (their man, the ball, the hoop) — Franks et
        al.'s guarding position, the same one `assignments` decodes around;
        `gap`, the distance to their man; and `extra`, the distance from that
        spot, in feet. `extra` near 0 is ordinary guarding; large is a defender
        who has left it — helping, doubling, or beaten.

        The ball is the handler's position while someone holds it, else the
        extrapolated ball, as in `assignments`. In-play frames only: with the
        clock stopped nobody is guarding.
        """
        self._cols_required(
            "inPlay", "ballHandlerId", "ballX", "ballY", method="displacement"
        )
        keys = self._frame_keys()
        live = self._live
        men = live.select(*keys, guardingId="playerId", ox="x", oy="y")
        normal_x, normal_y = self._normal_spot("ox", "oy")
        return (
            live.filter(pl.col("guardingId").is_not_null())
            .join(men, on=[*keys, "guardingId"])
            .with_columns(normalX=normal_x, normalY=normal_y)
            .select(
                *keys,
                "playerId",
                "teamId",
                "offTeamId",
                "guardingId",
                "normalX",
                "normalY",
                gap=distance(pl.col("x"), pl.col("y"), pl.col("ox"), pl.col("oy")),
                extra=distance(
                    pl.col("x"), pl.col("y"), pl.col("normalX"), pl.col("normalY")
                ),
            )
            .sort(*keys, "playerId")
        )

    def help_defense(self) -> pl.LazyFrame:
        """A defender leaving their man to help on the ball, the rim or another attacker.

        One row per defender per frame `assignments` decodes: its `assignedId`
        and `primaryId`, `helping`, and `toward` —

        `ball`
            Off their primary man and on the ball handler: help on the ball, a
            double team when the handler's own defender stays.
        `rim`
            In the paint while their normal spot for their primary man — the
            `guard_weights` spot of `displacement` — is outside it. The spot leans
            toward the hoop, so a defender of a baseline attacker normally stands in
            the paint: that is guarding, not help. Needs no change of `assignedId`,
            which often stays on the man while the defender sags. Not while
            guarding the ball handler: sagging off the ball is a coverage, not help.
        `man`
            Off their primary man onto another attacker.

        Null when not helping. Ball comes first, then rim. Help that lasts past
        `switch_window` moves `primaryId` too, and is a switch instead; help under
        about 0.6 s is not decoded at all.
        """
        keys = self._frame_keys()
        where = self._live.select(
            *keys, "playerId", "x", "y", "ballHandlerId", "bx", "by"
        )
        primary = where.select(*keys, primaryId="playerId", px="x", py="y")
        normal_x, normal_y = self._normal_spot("px", "py")
        off_man = pl.col("assignedId") != pl.col("primaryId")
        on_ball = pl.col("assignedId") == pl.col("ballHandlerId")
        rim = (
            in_paint(pl.col("x"), pl.col("y"))
            & ~in_paint(normal_x, normal_y)
            & (pl.col("primaryId") != pl.col("ballHandlerId")).fill_null(True)
        )
        toward = (
            pl.when(off_man & on_ball.fill_null(False))
            .then(pl.lit("ball"))
            .when(rim)
            .then(pl.lit("rim"))
            .when(off_man)
            .then(pl.lit("man"))
            .cast(pl.Enum(HELP_TOWARD))
        )
        return (
            self.assignments()
            .join(where, on=[*keys, "playerId"])
            .join(primary, on=[*keys, "primaryId"])
            .with_columns(toward=toward)
            .select(
                *keys,
                "playerId",
                "teamId",
                "offTeamId",
                "assignedId",
                "primaryId",
                helping=pl.col("toward").is_not_null(),
                toward="toward",
            )
            .sort(*keys, "playerId")
        )

    def gravity(self) -> pl.LazyFrame:
        """How much more defensive pressure an attacker draws than expected.

        One row per attacker per frame `assignments` decodes: `drawn`, the
        `pressure` of their matched defender, plus that of any defender helping on
        the ball (`help_defense`) when they hold it; `expectedPressure`, the average
        `drawn` over the tracked games for their court zone and the ball's, on
        or off the ball; and `gravity`, the difference — positive, the defence pays
        them more attention than anyone would get there. On and off the ball apart,
        as NBA splits Gravity: a handler draws more than a teammate in the same spot.

        In pressure units. Due to low data do not rate
        players: use it per frame, per possession or per shot.

        Measured against `expected_pressure`.
        """
        zones = ["attackerZone", "ballZone", "onBall"]
        return (
            self._drawn_pressure()
            .lazy()
            .join(expected_pressure().lazy(), on=zones, how="left")
            .with_columns(gravity=pl.col("drawn") - pl.col("expectedPressure"))
        )

    # -------------------------------------------------------- internal helpers

    def _decode(
        self, xy: np.ndarray, ball_xy: np.ndarray, run: np.ndarray, stint: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Attacker index per defender per frame, and the primary one.

        `xy` is frames x ten players (defenders first) x 2. Pass one decodes the
        plain HMM; its primaries set the off-primary cost for pass two.
        """
        g_o, g_b, g_h = self.guard_weights
        mu = (
            g_o * xy[:, PER_SIDE:]
            + g_b * ball_xy[:, None]
            + g_h * np.array([FIBA.hoop_x, FIBA.hoop_y])
        )  # frames x att x 2
        log_e = -((xy[:, :PER_SIDE, None] - mu[:, None]) ** 2).sum(-1) / (
            2 * self.guard_sigma**2
        )
        window = round(self.switch_window * FPS)
        primary = _primaries(viterbi(log_e, run, self.stay_rate), stint, window)
        off = np.where(
            np.arange(PER_SIDE) == primary[:, :, None],
            0.0,
            -self.off_primary_cost / FPS,
        )
        return viterbi(log_e + off, run, self.stay_rate), primary

    def _live_defence(self) -> pl.LazyFrame:
        """In-play defender rows with a guarded attacker."""
        return self.frames.filter(
            "inPlay", ~IS_ATTACK, pl.col("guardingId").is_not_null()
        )

    def _normal_spot(self, ox: str, oy: str) -> tuple[pl.Expr, pl.Expr]:
        """Where a defender normally guards the attacker at `(ox, oy)`:
        `guard_weights` . (attacker, ball, hoop), Franks et al.'s spot. Needs `bx`, `by`."""
        g_o, g_b, g_h = self.guard_weights
        return (
            g_o * pl.col(ox) + g_b * pl.col("bx") + g_h * FIBA.hoop_x,
            g_o * pl.col(oy) + g_b * pl.col("by") + g_h * FIBA.hoop_y,
        )

    def _pressure_pairs(self) -> pl.LazyFrame:
        """The raw measures behind `pressure`: one row per defender per attacker
        per frame, 25 a frame, before any is turned into a score.

        `distance` defender to attacker; `relative`, that over the attacker's
        distance to the hoop; `lane`, the defender's distance to the passing lane
        from the ball handler to the attacker over the lane's length, null for the
        handler and while the ball is in the air; `basketLine`, the defender's
        distance to the attacker-to-hoop line, and `behind` whether the defender is
        further from the hoop than the attacker; `screened`, another attacker
        within `LANE_OPEN_DISTANCE` of the line between the two; `speedDiff`, the
        difference in speed, and `headingCos` and `slower`, the cosine between
        their directions of travel and the slower one's speed.
        """
        keys = self._frame_keys()
        frames = self._live_with_velocity
        attackers = (
            frames.with_columns(hx=ball_handler("x", keys), hy=ball_handler("y", keys))
            .filter(IS_ATTACK)
            .select(
                *keys,
                "hx",
                "hy",
                "ballHandlerId",
                attackerId="playerId",
                ax="x",
                ay="y",
                avx="vx",
                avy="vy",
            )
        )
        defenders = frames.filter(~IS_ATTACK).select(
            *keys,
            "teamId",
            "offTeamId",
            defenderId="playerId",
            dx="x",
            dy="y",
            dvx="vx",
            dvy="vy",
        )
        a_speed = (pl.col("avx") ** 2 + pl.col("avy") ** 2).sqrt()
        d_speed = (pl.col("dvx") ** 2 + pl.col("dvy") ** 2).sqrt()
        to_hoop = to_segment(
            pl.col("dx"),
            pl.col("dy"),
            pl.col("ax"),
            pl.col("ay"),
            FIBA.hoop_x,
            FIBA.hoop_y,
        )
        to_lane = to_segment(
            pl.col("dx"),
            pl.col("dy"),
            pl.col("hx"),
            pl.col("hy"),
            pl.col("ax"),
            pl.col("ay"),
        )
        hoop_distance = distance_to_hoop(pl.col("ax"), pl.col("ay"))
        lane_length = distance(pl.col("hx"), pl.col("hy"), pl.col("ax"), pl.col("ay"))
        pairs = (
            defenders.join(attackers, on=keys)
            .with_columns(
                distance=distance(
                    pl.col("dx"), pl.col("dy"), pl.col("ax"), pl.col("ay")
                ),
                lane=pl.when(pl.col("attackerId") != pl.col("ballHandlerId")).then(
                    to_lane[1] / lane_length
                ),
                basketLine=to_hoop[1],
                behind=distance_to_hoop(pl.col("dx"), pl.col("dy")) > hoop_distance,
                speedDiff=(a_speed - d_speed).abs(),
                headingCos=(
                    pl.col("avx") * pl.col("dvx") + pl.col("avy") * pl.col("dvy")
                )
                / (a_speed * d_speed),
                slower=pl.min_horizontal(a_speed, d_speed),
            )
            .with_columns(relative=pl.col("distance") / hoop_distance.clip(1.0))
        )
        # Another attacker standing on the line between the defender and their man.
        others = attackers.select(*keys, otherId="attackerId", ox="ax", oy="ay")
        t, d = to_segment(
            pl.col("ox"),
            pl.col("oy"),
            pl.col("dx"),
            pl.col("dy"),
            pl.col("ax"),
            pl.col("ay"),
            clip=False,
        )
        pair = [*keys, "defenderId", "attackerId"]
        screened = (
            pairs.select(*pair, "dx", "dy", "ax", "ay")
            .join(others, on=keys)
            .filter(pl.col("otherId") != pl.col("attackerId"))
            .group_by(pair)
            .agg(screened=((t > 0) & (t < 1) & (d < LANE_OPEN_DISTANCE)).any())
        )
        return (
            pairs.join(screened, on=pair)
            .select(
                *pair,
                "teamId",
                "offTeamId",
                "distance",
                "relative",
                "lane",
                "basketLine",
                "behind",
                "screened",
                "speedDiff",
                "headingCos",
                "slower",
            )
            .sort(pair)
        )

    def _drawn_pressure(self) -> pl.DataFrame:
        """The pressure each attacker draws on each frame, with their zone and the ball's."""
        self._cols_required(
            "inPlay", "ballHandlerId", "ballX", "ballY", method="gravity"
        )
        keys = self._frame_keys()
        where = self._live.select(
            *keys, "ballHandlerId", "bx", "by", attackerId="playerId", ax="x", ay="y"
        )
        # Set-defence frames only, where `assignments` says who is helping.
        helping = self.help_defense().select(
            *keys, defenderId="playerId", assignedId="assignedId", toward="toward"
        )
        counts = pl.col("matched") | (
            (pl.col("toward") == "ball")
            & (pl.col("attackerId") == pl.col("assignedId"))
        )
        return (
            self.pressure()
            .join(helping, on=[*keys, "defenderId"])
            .group_by(*keys, "attackerId")
            .agg(
                pl.col("offTeamId").first(),
                drawn=pl.col("pressure").filter(counts).sum(),
            )
            .join(where, on=[*keys, "attackerId"])
            .select(
                *keys,
                "attackerId",
                "offTeamId",
                onBall=(pl.col("attackerId") == pl.col("ballHandlerId")).fill_null(
                    False
                ),
                attackerZone=court_zone(pl.col("ax"), pl.col("ay")),
                ballZone=court_zone(pl.col("bx"), pl.col("by")),
                drawn="drawn",
            )
            .sort(*keys, "attackerId")
            .collect()
        )


def expected_pressure() -> pl.DataFrame:
    """The pressure an attacker draws on average, given where they and the ball are.

    One row per attacker zone, ball zone and `onBall`: `expectedPressure`, the
    mean `drawn` over the tracked games — the baseline `Matchups.gravity`
    measures against. NBA's Expected Defensive Pressure Score, by zone instead
    of a learned model. Ships with the package (`expected_pressure.csv`, built
    by `sweep_gravity.py` (unpublished)); zone pairs with too little play have none.
    """
    zone = pl.Enum(COURT_ZONES)
    return pl.read_csv(
        files("kairoskit.models") / "expected_pressure.csv",
        schema_overrides={"attackerZone": zone, "ballZone": zone},
    ).select("attackerZone", "ballZone", "onBall", "expectedPressure")


def _chain_breaks(
    head: pl.DataFrame, ids: np.ndarray, keys: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Where the HMM chains restart, as a chain id per frame.

    `head` has one row per frame, `ids` each frame's ten player ids. `run` breaks
    at a gap in frames, a change of lineup or a new game or period: the chains
    `viterbi` decodes. `stint` breaks only at a change of lineup, game or period:
    where `_primaries` restarts its counts.
    """
    same_lineup = (ids[1:] == ids[:-1]).all(1)
    for c in keys:
        if c != "frameIdx":
            same_lineup &= head[c].to_numpy()[1:] == head[c].to_numpy()[:-1]
    next_frame = np.diff(head["frameIdx"].to_numpy()) == 1
    run = np.concatenate([[0], np.cumsum(~(same_lineup & next_frame))])
    stint = np.concatenate([[0], np.cumsum(~same_lineup)])
    return run, stint


def _primaries(k: np.ndarray, stint: np.ndarray, window: int) -> np.ndarray:
    """Each defender's primary attacker per frame: most frames together within
    `window` frames either side, inside the stint, matched one-to-one.

    The counts change slowly, so the matching is solved only on frames whose
    counts differ from the frame before and carried forward otherwise.
    """
    counts = window_sum(
        np.eye(PER_SIDE, dtype=np.int32)[k], stint, window
    )  # frames x def x att
    new = np.ones(len(k), dtype=bool)
    new[1:] = (counts[1:] != counts[:-1]).any((1, 2))
    solved = np.array([linear_sum_assignment(-c)[1] for c in counts[new]])
    return solved[np.cumsum(new) - 1]

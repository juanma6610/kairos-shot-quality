"""What the offence is running: phase, alignment and similar plays.

`Playbook` takes oriented frames and answers three kinds of question, each built
on the one before, each a tidy `LazyFrame`:

Which phase the possession is in, one row per frame
    `phases` (advance, transition, set, late clock, finish) and `sets`, one row per
    half-court set: the stretch an alignment is read from.
How the offence lines up, one row per set
    `alignments` (5-out, horns, 1-4 high, ...), by matching the five attackers
    to templates of points on the court, and `roles` (which template point each
    attacker took).
Which plays look alike
    `signatures` (each set as the five attackers' paths in role order, plus the
    ball), compared by DTW in the free functions `set_distances`, `nearest`
    and `clusters`.

SkillCorner ships the actions inside a play (`picks`, `handoffs`,
`off_ball_screens`, ...), not the phase, the alignment they start from, nor
which plays are alike. Labels are read from positions alone: there is no ground
truth to fit them on, so templates and thresholds are conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numba
import numpy as np
import polars as pl

from kairoskit.court import spots
from kairoskit.models.model import (
    _PAIRINGS,
    IS_ATTACK,
    PER_SIDE,
    Model,
    ball,
    best_pairing,
    viterbi,
    window_sum,
)
from kairoskit.window import FPS, stamp_spans

__all__ = [
    "ACTIONS",
    "ACTION_TABLES",
    "ALIGNMENTS",
    "DTW_BAND",
    "FIT_SIGMA",
    "LATE_CLOCK",
    "LEVEL_WITH_BALL",
    "LOOSE_FIT",
    "MIN_SIGNATURE_SECONDS",
    "OFF_PRIMARY_COST",
    "PAIRING_SAMPLES",
    "PHASES",
    "PRIMARY_WINDOW",
    "SIGNATURE_HZ",
    "STAY_RATE",
    "TEMPLATES",
    "Playbook",
    "action_sequences",
    "clusters",
    "nearest",
    "set_distances",
]

#: Phases of a possession, in the order they can happen.
PHASES = ("transition", "advance", "set", "late", "finish")
#: Shot clock, in seconds, under which a set becomes late clock. Convention.
LATE_CLOCK = 7.0
#: Feet behind the ball an attacker may be and still count as ahead of it in
#: `transitions`, so the handler counts. Convention.
LEVEL_WITH_BALL = 1.0

#: Each alignment as five of `court.spots`; `L` is positive y. The mirror image
#: (y flipped) is tried too, so `4-out 1-in` covers both sides.
TEMPLATES = {
    "5-out": ("top", "wing L", "wing R", "corner L", "corner R"),
    "4-out 1-in": ("top", "wing L", "wing R", "corner R", "block L"),
    "3-out 2-in": ("top", "wing L", "wing R", "block L", "block R"),
    "horns": ("top", "elbow L", "elbow R", "corner L", "corner R"),
    "1-4 high": ("top", "elbow L", "elbow R", "high wing L", "high wing R"),
    "1-4 low": ("top", "block L", "block R", "corner L", "corner R"),
    "box": ("top", "elbow L", "elbow R", "block L", "block R"),
    "stack": ("top", "block L", "high block L", "block R", "high block R"),
}
#: Alignments `alignments` can name.
ALIGNMENTS = tuple(TEMPLATES)


#: `TEMPLATES` as spot names, alignments x (as is, mirrored) x five spots — a
#: mirrored spot swaps L and R, `top` stays — and as points from `court.spots`,
#: alignments x (as is, mirrored) x five spots x (x, y).
_SPOT_NAMES = np.array(
    [
        [names, [n.translate(str.maketrans("LR", "RL")) for n in names]]
        for names in TEMPLATES.values()
    ]
)
_TEMPLATE_POINTS = np.array(
    [[[spots()[n] for n in side] for side in both] for both in _SPOT_NAMES]
)
# An HMM over the alignments, decoded twice as `Matchups.assignments` is.
# Chosen by `sweep_playbook.py` (unpublished); no ground truth, so judged on what the
# labels do: how much set time stays unstructured, how often sets change
# alignment, and how well alignments separate pick locations (Cramer's V with
# `picks.locationType`). Evidence in DATA.md.
#: RMS feet past which no alignment fits and a frame is unstructured: the
#: unstructured state's cost. Tighter is more telling but leaves most of the
#: set unlabelled.
LOOSE_FIT = 10.0
#: Spread of each attacker about their spot, in feet: evidence for an alignment
#: is -5 cost^2 / (2 FIT_SIGMA^2). Sets how much one frame counts; larger merges
#: real changes. Fitted, not measured.
FIT_SIGMA = 8.0
#: Chance an alignment holds into the next frame; results barely move around it.
STAY_RATE = 0.999
#: Seconds either side over which a frame's primary alignment is counted, as
#: `Matchups`' `SWITCH_WINDOW`.
PRIMARY_WINDOW = 2.0
#: Cost of being off the primary alignment, in nats per second: a near-tied
#: template (5-out, 4-out 1-in, horns share spots) must fit clearly better to
#: break in.
OFF_PRIMARY_COST = 8.0

#: Samples a second in a signature: one every 0.2 s, over which an attacker's
#: offset from their spot barely changes. DTW costs grow with the square of the
#: length. Convention.
SIGNATURE_HZ = 5
#: Sets shorter than this get no signature: they would otherwise be "identical"
#: to each other. Longer cut-offs lose sets without changing the neighbours.
MIN_SIGNATURE_SECONDS = 1.0
#: Sakoe-Chiba band of `set_distances`: how far, as a share of the longer set,
#: the warping may stray from the diagonal: the same neighbours as no band, in
#: half the time.
DTW_BAND = 0.2
#: Points along each set, evenly spaced over its own length, on which two sets'
#: attackers are paired before DTW. Convention.
PAIRING_SAMPLES = 10

#: The shipped event tables whose events are a set's actions: what the offence
#: runs from its alignment. Not passes or dribbles (every play has several),
#: closeouts (the defence's) or shots (how it ends).
ACTION_TABLES = (
    "picks",
    "handoffs",
    "off_ball_screens",
    "drives",
    "posts",
    "isolations",
)
#: An action as `action_sequences` names it: picks and handoffs by where
#: (`locationType`), the rest by kind.
ACTIONS = (
    "pick middle",
    "pick wing",
    "pick stepUp",
    "handoff middle",
    "handoff wing",
    "handoff stepUp",
    "off-ball screen",
    "drive",
    "post",
    "isolation",
)
#: A signature's paths: the attackers in role order, then the ball.
_BALL_SLOT = PER_SIDE
_PATHS = PER_SIDE + 1


@dataclass(frozen=True)
class Playbook(Model):
    """Phase, alignment and similar plays, from positions alone.

    Needs oriented frames, so every set attacks the hoop at negative x:

    >>> Playbook(game.clock_window(1, "10:00", "0:00")).phases()
    """

    #: Override in a subclass to experiment, as `sweep_playbook.py` (unpublished) does.
    loose_fit = LOOSE_FIT
    fit_sigma = FIT_SIGMA
    stay_rate = STAY_RATE
    primary_window = PRIMARY_WINDOW
    off_primary_cost = OFF_PRIMARY_COST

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
        "inPlay",
        "gameClock",
        "shotClock",
        "possessionId",
        "chanceId",
        "ballState",
        "ballHandlerId",
        "ballX",
        "ballY",
    )

    # ------------------------------------------------------------------ phase

    def phases(self) -> pl.LazyFrame:
        """The phase of play on every in-play frame with a team in possession.

        One row per frame: `offTeamId`, `possessionId`, `chanceId` and `phase`, an
        Enum of `PHASES`. Each possession starts with a race: the ball to the
        frontcourt against the defence getting all five into their half.

        `transition`, every frame before the defence is first set, when the ball
        starts in the backcourt and wins the race — from the rebound or steal.
        `advance`, the ball in the backcourt otherwise;
        `set`, the ball in the frontcourt after the defence is set;
        `late`, a set with the shot clock under `LATE_CLOCK`;
        `finish`, from the chance's first `shot` frame to its end
        the rebound or the inbound after a make, not part of the set.
        Join `chances` on `chanceId` for how it ended; `transitions` times the race.
        """
        keys, group = self._frame_keys(), self._group_keys()
        possession, chance = [*group, "possessionId"], [*group, "chanceId"]
        defence_set = (
            pl.col("frameIdx").filter(pl.col("back") == PER_SIDE).min().over(possession)
        )
        racing = pl.col("frameIdx") < defence_set.fill_null(
            pl.col("frameIdx").max() + 1
        )
        starts_back = (pl.col("bx").sort_by("frameIdx").first() > 0).over(possession)
        ball_won = starts_back & (racing & (pl.col("bx") <= 0)).any().over(possession)
        first_shot = (
            pl.col("frameIdx").filter(pl.col("ballState") == "shot").min().over(chance)
        )
        phase = (
            pl.when(
                pl.col("chanceId").is_not_null() & (pl.col("frameIdx") >= first_shot)
            )
            .then(pl.lit("finish"))
            .when(racing & ball_won)
            .then(pl.lit("transition"))
            .when(pl.col("bx") > 0)
            .then(pl.lit("advance"))
            .when(pl.col("shotClock") < LATE_CLOCK)
            .then(pl.lit("late"))
            .otherwise(pl.lit("set"))
            .cast(pl.Enum(PHASES))
        )
        return (
            self._race()
            .with_columns(phase=phase)
            .select(*keys, "offTeamId", "possessionId", "chanceId", "phase")
            .sort(keys)
        )

    def transitions(self) -> pl.LazyFrame:
        """The race that opens each possession, one row per possession.

        `gameId`, `period`, `possessionId`, `offTeamId`, `startFrame` (its first
        in-play frame), then, in seconds of play from it (in-play frames only):
        `toFrontcourt`, until the ball (handler, else extrapolated) first crosses
        half court, x = 0; `defenceSet`, until all five defenders are first in
        their half; each null if it never happens. `raceWon`, the ball starts in
        the backcourt and crosses first: the possession opens with `phases`'
        `transition`. A ball already over (`toFrontcourt` 0) runs no race.

        As the ball crosses, `attackersAhead` and `defendersAhead` count the
        players closer to the hoop than the ball — an attacker within
        `LEVEL_WITH_BALL` feet of level counts, so the handler does — and
        `advantage` is attackers minus defenders: +1 or more is an odd-man rush
        (3-on-2 is `attackersAhead` 3, `defendersAhead` 2). Null if the ball
        never crosses. Frames with no `possessionId` are left out.
        """
        group = self._group_keys()
        possession = [*group, "possessionId"]
        step = pl.int_range(pl.len()).over(possession)
        crossed, set_ = pl.col("bx") <= 0, pl.col("back") == PER_SIDE
        return (
            self._race()
            .filter(pl.col("possessionId").is_not_null())
            .sort(*group, "frameIdx")
            .with_columns(step=step)
            .group_by(possession)
            .agg(
                pl.col("offTeamId").first(),
                startFrame=pl.col("frameIdx").min(),
                toFrontcourt=pl.col("step").filter(crossed).first() / FPS,
                defenceSet=pl.col("step").filter(set_).first() / FPS,
                attackersAhead=pl.col("attackersAhead").filter(crossed).first(),
                defendersAhead=pl.col("defendersAhead").filter(crossed).first(),
            )
            .with_columns(
                raceWon=(pl.col("toFrontcourt") > 0).fill_null(False)
                & (
                    pl.col("defenceSet").is_null()
                    | (pl.col("toFrontcourt") < pl.col("defenceSet"))
                ),
                advantage=pl.col("attackersAhead").cast(pl.Int8)
                - pl.col("defendersAhead").cast(pl.Int8),
            )
            .select(
                *possession,
                "offTeamId",
                "startFrame",
                "toFrontcourt",
                "defenceSet",
                "raceWon",
                "attackersAhead",
                "defendersAhead",
                "advantage",
            )
            .sort(*group, "startFrame")
        )

    def _race(self) -> pl.LazyFrame:
        """One row per in-play frame with a team in possession: what `phases` and
        `transitions` read the race from. The ball's x as `bx`; `back`, defenders
        in their half; `attackersAhead` / `defendersAhead`, players closer to the
        hoop than the ball (attackers within `LEVEL_WITH_BALL` of level count)."""
        keys = self._frame_keys()
        bx, _ = ball(keys)
        x, defender = pl.col("x"), ~IS_ATTACK
        return (
            self.frames.filter("inPlay", pl.col("offTeamId").is_not_null())
            .with_columns(bx=bx)
            .group_by(keys)
            .agg(
                pl.col(
                    "offTeamId",
                    "possessionId",
                    "chanceId",
                    "shotClock",
                    "ballState",
                    "bx",
                ).first(),
                back=(defender & (x < 0)).sum(),
                attackersAhead=(IS_ATTACK & (x < pl.col("bx") + LEVEL_WITH_BALL)).sum(),
                defendersAhead=(defender & (x < pl.col("bx"))).sum(),
            )
        )

    def sets(self) -> pl.LazyFrame:
        """Half-court sets: one row per unbroken run of `set` and `late` frames.

        `setId` (`set-{gameId}-{period}-{startFrame}`), `gameId`, `period`,
        `offTeamId`, `possessionId`, `chanceId`, `startFrame` and `endFrame`, both
        in the set. A set ends at the shot (`finish`), when its chance ends, when
        the ball goes back to the backcourt, or when the clock stops; frames in no
        chance are in no set. Join `chances` on `chanceId` for how it ended.
        """
        group = self._group_keys()
        new = (pl.col("frameIdx").diff() != 1) | (
            pl.col("chanceId") != pl.col("chanceId").shift()
        )
        return (
            self.phases()
            .filter(
                pl.col("phase").is_in(["set", "late"]), pl.col("chanceId").is_not_null()
            )
            .with_columns(
                run=new.fill_null(True).cum_sum().over(group, order_by="frameIdx")
            )
            .group_by(*group, "run")
            .agg(
                pl.col("offTeamId", "possessionId", "chanceId").first(),
                startFrame=pl.col("frameIdx").min(),
                endFrame=pl.col("frameIdx").max(),
            )
            .select(
                pl.format("set-{}-{}-{}", "gameId", "period", "startFrame").alias(
                    "setId"
                ),
                *group,
                "offTeamId",
                "possessionId",
                "chanceId",
                "startFrame",
                "endFrame",
            )
            .sort(*group, "startFrame")
        )

    # -------------------------------------------------------------- alignment

    def alignments(self) -> pl.LazyFrame:
        """How the offence lines up through each set, as segments.

        One row per segment: `setId`, `alignment` (an Enum of `ALIGNMENTS`, null
        while no template fits), `mirrored`, `startFrame`, `endFrame` and `cost`,
        the segment's mean RMS feet to its template. A set that goes 5-out into
        horns is two rows.

        An HMM over the alignments plus an unstructured state, one chain per set,
        decoded by Viterbi twice as `Matchups.assignments` is. A frame's evidence
        for an alignment is how well its five attackers fit the template — RMS
        feet to its spots under the best pairing, mirror image included — with
        `fit_sigma` feet of spread; unstructured costs `loose_fit`. Alignments
        hold with probability `stay_rate`. The second pass charges
        `off_primary_cost` per second off each frame's primary — the alignment
        the first pass held most over `primary_window` seconds either side — so a
        near-tied template must fit clearly better to break in.
        """
        group = self._group_keys()
        f, _, _ = self._decoded
        return (
            f.group_by(*group, "setId", "segment")
            .agg(
                pl.col("alignment").first(),
                mirrored=pl.col("mirrored").mean() > 0.5,
                startFrame=pl.col("frameIdx").min(),
                endFrame=pl.col("frameIdx").max(),
                cost=pl.col("cost").mean(),
            )
            .select(
                "setId",
                *group,
                "alignment",
                mirrored=pl.when(pl.col("alignment").is_not_null()).then("mirrored"),
                startFrame="startFrame",
                endFrame="endFrame",
                cost="cost",
            )
            .sort(*group, "startFrame")
            .lazy()
        )

    def roles(self) -> pl.LazyFrame:
        """Which spot of its alignment each attacker took, segment by segment.

        One row per attacker per named segment of `alignments`: `setId`,
        `startFrame`, `alignment`, `mirrored`, `playerId`, `spot` (a name from
        `court.spots`, on the side the player stood) and `slot` (0-4, the spot's
        place in `TEMPLATES`, the same whichever side). The same slot is the
        same role in every segment of that alignment, mirrored or not.

        One pairing per segment — the one that fits all its frames best — so
        two players crossing for a moment do not swap roles. Unstructured
        segments have no roles.
        """
        group = self._group_keys()
        f, xy, players = self._decoded
        named = f["alignment"].is_not_null().to_numpy()
        f, xy, players = f.filter(named), xy[named], players[named]
        firsts = np.flatnonzero(np.diff(f["segment"].to_numpy(), prepend=-1))
        segments = f.group_by("segment", maintain_order=True).agg(
            pl.col("setId", *group, "alignment").first(),
            startFrame=pl.col("frameIdx").min(),
            mirrored=pl.col("mirrored").mean() > 0.5,
        )
        template = segments["alignment"].to_physical().to_numpy()
        side = segments["mirrored"].to_numpy().astype(int)  # 0 as is, 1 mirrored
        at = _TEMPLATE_POINTS[template, side]  # segments x spot x (x, y)
        d = (
            (
                xy[:, :, None]
                - np.repeat(at, np.diff(np.append(firsts, len(f))), 0)[:, None]
            )
            ** 2
        ).sum(-1)
        _, slot = best_pairing(np.add.reduceat(d, firsts))  # segments x player
        spot = np.take_along_axis(_SPOT_NAMES[template, side], slot, 1)
        return (
            segments.select("setId", *group, "startFrame", "alignment", "mirrored")
            .select(pl.all().gather(np.repeat(np.arange(len(segments)), PER_SIDE)))
            .with_columns(
                playerId=pl.Series(players[firsts].ravel(), dtype=pl.Int32),
                spot=pl.Series(spot.ravel(), dtype=pl.String),
                slot=pl.Series(slot.ravel(), dtype=pl.Int8),
            )
            .lazy()
        )

    @cached_property
    def _decoded(self) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        """What `alignments` and `roles` share, computed once per `Playbook`: one
        row per set frame with its keys, `setId`, `alignment` (null while
        unstructured), `mirrored`, `cost` and `segment` (numbered across sets);
        and the ball, `bx`, `by`; and the five attackers' positions and ids per
        frame, sorted by id."""
        keys, group = self._frame_keys(), self._group_keys()
        sets = self.sets().select(*group, "setId", "startFrame", "endFrame")
        bx, by = ball(keys)
        attackers = (
            self.frames.filter("inPlay")
            .with_columns(bx=bx, by=by)  # while all ten are in the rows
            .filter(IS_ATTACK)
            .select(*keys, "offTeamId", "gameClock", "playerId", "x", "y", "bx", "by")
        )
        f = (
            stamp_spans(attackers, sets, closed="both", by=tuple(group))
            .filter(pl.col("setId").is_not_null(), pl.len().over(keys) == PER_SIDE)
            .sort(*group, "frameIdx", "playerId")
            .collect()
        )
        xy = f.select("x", "y").to_numpy().reshape(-1, PER_SIDE, 2)
        players = f["playerId"].to_numpy().reshape(-1, PER_SIDE)
        f = f[::PER_SIDE].select(*keys, "setId", "offTeamId", "gameClock", "bx", "by")
        cost, mirrored = _fit(xy)
        n, k = cost.shape
        costs = np.column_stack(
            [cost, np.full(n, self.loose_fit)]
        )  # last: unstructured
        # RMS back to a sum of squares over the attackers, as a normal log-likelihood.
        log_e = (-PER_SIDE * costs**2 / (2 * self.fit_sigma**2))[
            :, None
        ]  # frames x 1 chain x states
        new_set = (f["setId"] != f["setId"].shift()).fill_null(True).to_numpy()
        run = np.cumsum(new_set) - 1
        first = viterbi(log_e, run, self.stay_rate)[:, 0]
        held = window_sum(
            np.eye(k + 1, dtype=np.int32)[first], run, round(self.primary_window * FPS)
        )
        off = np.where(
            np.arange(k + 1) == held.argmax(1)[:, None],
            0.0,
            -self.off_primary_cost / FPS,
        )
        state = viterbi(log_e + off[:, None], run, self.stay_rate)[:, 0]
        t, named = np.minimum(state, k - 1), state < k
        rows = np.arange(n)
        return (
            f.with_columns(
                alignment=pl.Series(state).replace_strict(
                    dict(enumerate(ALIGNMENTS)),
                    default=None,
                    return_dtype=pl.Enum(ALIGNMENTS),
                ),
                mirrored=pl.Series(mirrored[rows, t]),
                cost=pl.Series(
                    np.where(named, cost[rows, t], cost.min(1, initial=np.inf))
                ),
                segment=pl.Series(
                    np.cumsum(new_set | (np.diff(state, prepend=-1) != 0)) - 1
                ),
            ),
            xy,
            players,
        )

    # ------------------------------------------------------------- retrieval

    def signatures(self) -> pl.LazyFrame:
        """Each set as six paths, comparable across sets: the five attackers in
        role order, and the ball.

        One row per set per sample per path: `setId`, the frame's keys,
        `offTeamId`, `gameClock`, `sample` (`SIGNATURE_HZ` a second from the set's start), `slot` (0-4 the
        attackers' `roles`, 5 the ball), `x`, `y`, and the set's `alignment` and
        `anchorFrame`. The whole set, any length: compare with DTW
        (`set_distances`), which allows for the same play run faster or slower.

        Who is which slot comes from the set's anchor, its best-fitting
        labelled frame — where the offence settles into shape, just before the
        action. A set whose anchor segment is mirrored is flipped, so every
        signature is on the template's own side. Sets with no labelled frame have
        no roles
        and no signature, nor do sets under `MIN_SIGNATURE_SECONDS`.
        """
        group = self._group_keys()
        f, xy, players = self._decoded
        step = round(FPS / SIGNATURE_HZ)
        start = pl.col("frameIdx").min().over("setId")
        anchors = (
            f.filter(pl.col("alignment").is_not_null())
            .with_columns(startFrame=pl.col("frameIdx").min().over("segment"))
            .sort("cost")
            .group_by("setId", maintain_order=True)
            .first()
            .select("setId", "startFrame", anchorFrame="frameIdx")
        )
        slots = (
            self.roles()
            .collect()
            .join(anchors, on=["setId", "startFrame"])
            .select("setId", "playerId", "slot", "alignment", "mirrored", "anchorFrame")
        )
        sampled = ((pl.col("frameIdx") - start) % step == 0).alias("sampled")
        f = f.with_columns(sampled, sample=(pl.col("frameIdx") - start) // step)
        keep = f["sampled"].to_numpy()
        frame = f.filter("sampled").select(
            "setId", *group, "offTeamId", "frameIdx", "gameClock", "sample", "bx", "by"
        )
        paths = pl.concat(
            [
                frame.drop("bx", "by")
                .select(pl.all().gather(np.repeat(np.arange(len(frame)), PER_SIDE)))
                .with_columns(
                    playerId=pl.Series(players[keep].ravel(), dtype=pl.Int32),
                    x=pl.Series(xy[keep, :, 0].ravel()),
                    y=pl.Series(xy[keep, :, 1].ravel()),
                )
                .join(slots, on=["setId", "playerId"])
                .drop("playerId"),
                frame.rename({"bx": "x", "by": "y"})
                .join(
                    slots.select(
                        "setId", "alignment", "mirrored", "anchorFrame"
                    ).unique("setId"),
                    on="setId",
                )
                .with_columns(slot=pl.lit(_BALL_SLOT, pl.Int8)),
            ],
            how="diagonal_relaxed",
        )
        return (
            paths.filter(
                pl.col("sample").max().over("setId") + 1
                >= MIN_SIGNATURE_SECONDS * SIGNATURE_HZ
            )
            .with_columns(
                y=pl.when("mirrored").then(-pl.col("y")).otherwise(pl.col("y"))
            )
            .select(
                "setId",
                *group,
                "offTeamId",
                "frameIdx",
                "gameClock",
                "sample",
                "slot",
                "x",
                "y",
                "alignment",
                "anchorFrame",
            )
            .sort(*group, "setId", "sample", "slot")
            .lazy()
        )


def _fit(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How well five attackers (`xy`, frames x 5 x 2) fit each alignment: RMS feet
    to its spots under the best pairing, the better of as is and mirrored, and
    whether mirrored was better. Both frames x alignments."""
    points, mirror = _TEMPLATE_POINTS[:, 0], _TEMPLATE_POINTS[:, 1]
    # A symmetric template is its own mirror image: only the others are scored twice.
    lopsided = [
        i
        for i in range(len(points))
        if {*map(tuple, points[i])} != {*map(tuple, mirror[i])}
    ]
    targets = np.concatenate([points, mirror[lopsided]])
    sq = np.empty((len(xy), len(targets)))
    for i in range(0, len(xy), 2048):  # in chunks: frames x templates x 5 x 5 is large
        d = ((xy[i : i + 2048, None, :, None] - targets[None, :, None]) ** 2).sum(-1)
        sq[i : i + 2048] = best_pairing(d)[0]
    k = len(points)
    plain, flipped = sq[:, :k], sq[:, :k].copy()
    flipped[:, lopsided] = sq[:, k:]
    return np.sqrt(np.minimum(plain, flipped) / PER_SIDE), flipped < plain


def action_sequences(
    sets: pl.DataFrame, events: dict[str, pl.DataFrame]
) -> pl.DataFrame:
    """The actions inside each set, in order.

    One row per action: `setId`, `frameIdx` where it starts, and `action`, an
    Enum of `ACTIONS`. `sets` is `Playbook.sets`; `events` maps each of
    `ACTION_TABLES` to its table, as the handles give them:

    >>> action_sequences(sets, {t: season.tracked.events(t) for t in ACTION_TABLES})

    Meant as a filter for `nearest` and `clusters` — the plays that ran the
    same actions — not as a distance: added to `set_distances`, it groups plays
    by league-wide habits and makes a set's nearest less often its own team's.

    Raises
    ------
    ValueError
        If `events` names a table that is not in `ACTION_TABLES`.
    """
    if unknown := set(events) - set(ACTION_TABLES):
        raise ValueError(
            f"{sorted(unknown)} are not action tables; use {ACTION_TABLES}."
        )
    names = {"picks": "pick ", "handoffs": "handoff "}
    named = {
        "off_ball_screens": "off-ball screen",
        "drives": "drive",
        "posts": "post",
        "isolations": "isolation",
    }
    found = pl.concat(
        [
            table.lazy().select(
                "gameId",
                "period",
                frameIdx="startFrame",
                action=pl.lit(names[name]) + pl.col("locationType")
                if name in names
                else pl.lit(named[name]),
            )
            for name, table in events.items()
        ]
    )
    spans = sets.lazy().select("gameId", "period", "setId", "startFrame", "endFrame")
    return (
        stamp_spans(found, spans, closed="both", by=("gameId", "period"))
        .filter(pl.col("setId").is_not_null(), pl.col("action").is_not_null())
        .select("setId", "frameIdx", action=pl.col("action").cast(pl.Enum(ACTIONS)))
        .sort("setId", "frameIdx", "action")
        .collect()
    )


def set_distances(signatures: pl.DataFrame) -> pl.DataFrame:
    """How far apart every two sets are, by dynamic time warping.

    One row per pair of sets, each pair once: `setId`, `otherId`, `distance`,
    the mean feet between corresponding paths (the five attackers, and the
    ball) along the cheapest way to line the two sets up in time (within
    `DTW_BAND`) — so the same play run faster or slower stays close. Takes
    `Playbook.signatures`, pooled over any number of games.

    Which attacker corresponds to which is decided per pair, not by role slot:
    the cheapest of the 120 pairings over `PAIRING_SAMPLES` points along each
    set. So a play matches itself whatever alignment label each instance got —
    labels flicker between near-tied templates — and the mirror image is just
    the other set flipped, the pairing finding which side is which. The smaller
    of the two. Against slot-by-slot matching, a set's nearest from another game
    is more often its own team's.
    """
    sets, xy, offsets = _paths(signatures)
    i, j = np.triu_indices(len(sets), 1)
    distance = _pairwise_dtw(xy, offsets)
    return pl.DataFrame(
        {
            "setId": sets["setId"].gather(i),
            "otherId": sets["setId"].gather(j),
            "distance": distance,
        }
    )


def nearest(signatures: pl.DataFrame, set_id: str, k: int = 10) -> pl.DataFrame:
    """The `k` sets most like `set_id`, closest first, and where to find them on film.

    One row per set: `setId`, `gameId`, `period`, `offTeamId`, `startFrame` and
    `gameClock` at the set's start, its `alignment`, and `distance` as
    `set_distances` measures it. Compares the one set with every other, not
    every pair.

    To ask for plays like this one that ran the same actions, pass only those
    sets' signatures — the ones whose `action_sequences` match the query's.

    Raises
    ------
    KeyError
        If `set_id` has no signature: sets with no labelled frame have none.
    """
    sets, xy, offsets = _paths(signatures)
    found = sets["setId"].index_of(set_id)
    if found is None:
        raise KeyError(
            f"{set_id!r} has no signature; sets with no labelled frame have none. "
            f"Pick one from `signatures['setId']`."
        )
    distance = _one_to_all(xy[offsets[found] : offsets[found + 1]], xy, offsets)
    return (
        sets.with_columns(distance=pl.Series(distance))
        .filter(pl.col("setId") != set_id)
        .sort("distance")
        .head(k)
    )


def _paths(signatures: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """What the DTW comparisons need from `Playbook.signatures`: one row per set
    (where it is on film, and its alignment); every set's samples stacked, samples
    x 6 paths x (x, y); and where each set's samples start."""
    sig = signatures.sort("setId", "sample", "slot")
    group = [c for c in ("gameId", "period", "eventId") if c in sig.columns]
    sets = (
        sig.filter(pl.col("slot") == 0)
        .group_by("setId", maintain_order=True)
        .first()
        .select(
            "setId",
            *group,
            "offTeamId",
            startFrame="frameIdx",
            gameClock="gameClock",
            alignment="alignment",
        )
    )
    samples = (
        sig.group_by("setId", maintain_order=True).len()["len"].to_numpy() // _PATHS
    )
    xy = sig.select("x", "y").to_numpy().astype(np.float64).reshape(-1, _PATHS, 2)
    return sets, xy, np.r_[0, np.cumsum(samples)]


@numba.njit(cache=False)
def _pairing(a: np.ndarray, b: np.ndarray, flip: float) -> np.ndarray:
    """Which of b's paths goes with each of a's: the cheapest of the 120 pairings
    of the five attackers over `PAIRING_SAMPLES` points spread along each set; the
    ball (5) stays with the ball. b's y is multiplied by `flip`."""
    n, m = len(a), len(b)
    cost = np.zeros((PER_SIDE, PER_SIDE))
    for s in range(PAIRING_SAMPLES):
        i, j = (
            s * (n - 1) // (PAIRING_SAMPLES - 1),
            s * (m - 1) // (PAIRING_SAMPLES - 1),
        )
        for p in range(PER_SIDE):
            for q in range(PER_SIDE):
                dx, dy = a[i, p, 0] - b[j, q, 0], a[i, p, 1] - flip * b[j, q, 1]
                cost[p, q] += np.sqrt(dx * dx + dy * dy)
    best, choice = np.inf, 0
    for k in range(len(_PAIRINGS)):
        total = 0.0
        for p in range(PER_SIDE):
            total += cost[p, _PAIRINGS[k, p]]
        if total < best:
            best, choice = total, k
    pair = np.full(_PATHS, _BALL_SLOT)
    pair[:PER_SIDE] = _PAIRINGS[choice]
    return pair


@numba.njit(cache=False)
def _dtw(
    a: np.ndarray, b: np.ndarray, pair: np.ndarray, flip: float, band: float
) -> float:
    """DTW between two sets' paths (samples x 6 x 2), a's path p against b's
    `pair[p]` with b's y times `flip`, the warping kept within `band` (a share of
    the longer set; 0 for none) of the diagonal. Mean feet per path per step."""
    n, m = len(a), len(b)
    width = n + m if band == 0 else max(abs(n - m), int(np.ceil(band * max(n, m))))
    prev, cur = np.full(m + 1, np.inf), np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur[:] = np.inf
        centre = i * m / n
        for j in range(
            max(1, int(centre) - width), min(m, int(np.ceil(centre)) + width) + 1
        ):
            step = 0.0
            for p in range(_PATHS):
                q = pair[p]
                dx, dy = (
                    a[i - 1, p, 0] - b[j - 1, q, 0],
                    a[i - 1, p, 1] - flip * b[j - 1, q, 1],
                )
                step += np.sqrt(dx * dx + dy * dy)
            cur[j] = step + min(prev[j], cur[j - 1], prev[j - 1])
        prev, cur = cur, prev
    return prev[m] / (n + m) / _PATHS


@numba.njit(cache=False)
def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """`set_distances` for one pair: paired, as played and flipped, the smaller."""
    d = np.inf
    for flip in (1.0, -1.0):
        d = min(d, _dtw(a, b, _pairing(a, b, flip), flip, DTW_BAND))
    return d


@numba.njit(parallel=True, cache=False)
def _pairwise_dtw(xy: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """`_distance` for every pair i < j, in `np.triu_indices` order."""
    k = len(offsets) - 1
    out = np.empty(k * (k - 1) // 2)
    for i in numba.prange(k):
        a = xy[offsets[i] : offsets[i + 1]]
        first = i * k - i * (i + 1) // 2
        for j in range(i + 1, k):
            out[first + j - i - 1] = _distance(a, xy[offsets[j] : offsets[j + 1]])
    return out


@numba.njit(parallel=True, cache=False)
def _one_to_all(a: np.ndarray, xy: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """`_distance` from one set's paths `a` to every set."""
    k = len(offsets) - 1
    out = np.empty(k)
    for j in numba.prange(k):
        out[j] = _distance(a, xy[offsets[j] : offsets[j + 1]])
    return out


def clusters(signatures: pl.DataFrame, n: int) -> pl.DataFrame:
    """Sets grouped into `n` families of similar plays, each represented by a real set.

    One row per set: where it is on film (as `nearest`), `cluster` (0 the largest),
    `medoid`, the set that represents its family — the one closest in total to
    the rest, a clip to watch — and `distance` to it, as `set_distances`
    measures it. k-medoids (PAM): a greedy start, each medoid the one that cuts
    the total distance most, then members to their nearest medoid and each
    medoid to its most central member until nothing moves. Deterministic.
    """
    sets, xy, offsets = _paths(signatures)
    k = len(sets)
    square = np.zeros((k, k))
    i, j = np.triu_indices(k, 1)
    square[i, j] = _pairwise_dtw(xy, offsets)
    square += square.T
    medoids = [int(square.sum(1).argmin())]
    while len(medoids) < n:  # greedy start: biggest cut in total distance
        closest = square[:, medoids].min(1)
        medoids.append(int(np.maximum(closest[:, None] - square, 0).sum(0).argmax()))
    while True:
        member = square[:, medoids].argmin(1)
        moved = [
            int(
                np.flatnonzero(member == c)[
                    square[np.ix_(member == c, member == c)].sum(1).argmin()
                ]
            )
            for c in range(n)
        ]
        if moved == medoids:
            break
        medoids = moved
    size = np.bincount(member, minlength=n)
    rank = np.argsort(
        np.argsort(-size, kind="stable"), kind="stable"
    )  # cluster 0 is the largest
    return sets.with_columns(
        cluster=pl.Series(rank[member], dtype=pl.Int32),
        medoid=sets["setId"].gather(np.array(medoids)[member]),
        distance=pl.Series(square[np.arange(k), np.array(medoids)[member]]),
    ).sort("cluster", "distance")

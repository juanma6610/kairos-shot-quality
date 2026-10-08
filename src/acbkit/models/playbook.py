"""What the offence is running: phase, alignment and similar plays.

`Playbook` takes oriented frames and answers three kinds of question, each built
on the one before, each a tidy `LazyFrame`:

Which phase the possession is in, one row per frame
    `phases` (transition, advance, set, late clock) and `sets`, one row per
    half-court set: the stretch an alignment is read from.
How the offence lines up, one row per set
    `alignments` (5-out, horns, 1-4 high, ...), by matching the five attackers
    to templates of points on the court, and `roles` (which template point each
    attacker took).
Which plays look alike, one row per set
    `signatures` (the five attackers' paths, ordered by role), compared by the
    free functions `set_distances`, `nearest` and `clusters`.

SkillCorner ships the actions inside a play (`picks`, `handoffs`,
`off_ball_screens`, ...), not the phase, the alignment they start from, nor
which plays are alike. Labels are read from positions alone: there is no ground
truth to fit them on, so templates and thresholds are conventions.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from acbkit.models.model import Model

__all__ = ["ALIGNMENTS", "LATE_CLOCK", "PHASES", "SIGNATURE_SECONDS", "Playbook",
           "clusters", "nearest", "set_distances"]

#: Phases of a possession, in the order they can happen.
PHASES = ("transition", "advance", "set", "late")
#: Shot clock, in seconds, under which a set becomes late clock. Convention.
LATE_CLOCK = 7.0

#: Alignments `alignments` can name; each a template of five points on the court
#: (corners, wings, elbows, blocks, ...) placed from `FIBA`'s lines.
ALIGNMENTS = ("5-out", "4-out 1-in", "3-out 2-in", "horns", "1-4 high", "1-4 low",
              "box", "stack")

#: Seconds of a set, from its start, that a signature covers. Provisional.
SIGNATURE_SECONDS = 6.0


@dataclass(frozen=True)
class Playbook(Model):
    """Phase, alignment and similar plays, from positions alone.

    Needs oriented frames, so every set attacks the hoop at negative x:

    >>> Playbook(game.clock_window(1, "10:00", "0:00")).phases()
    """

    requires = ("gameId", "period", "frameIdx", "playerId", "teamId", "offTeamId",
                "x", "y", "sign", "inPlay", "shotClock", "ballHandlerId", "ballX", "ballY")

    # ------------------------------------------------------------------ phase

    def phases(self) -> pl.LazyFrame:
        """The phase of play on every in-play frame with a team in possession.

        One row per frame: `offTeamId` and `phase`, an Enum of `PHASES`.

        `transition`, the offence attacks before the defence has five back;
        `advance`, the ball comes up the court against a defence already back;
        `set`, all ten in the half court; `late`, a set with the shot clock under
        `LATE_CLOCK`. Check: `transition` against the shipped `chances.transition`.
        """
        raise NotImplementedError

    def sets(self) -> pl.LazyFrame:
        """Half-court sets: one row per unbroken run of `set` frames.

        `gameId`, `period`, `offTeamId`, `setId`, `startFrame`, `endFrame`. A set
        ends when the possession does or play leaves the half court.
        """
        raise NotImplementedError

    # -------------------------------------------------------------- alignment

    def alignments(self) -> pl.LazyFrame:
        """How the offence lines up at the start of each set.

        One row per set: `alignment`, an Enum of `ALIGNMENTS`, `cost`, the summed
        squared distance of the five attackers to its points, and `mirrored`,
        whether it fit better left to right. Check: the first pick of a `horns`
        set is in the middle (`picks.locationType`).
        """
        raise NotImplementedError

    def roles(self) -> pl.LazyFrame:
        """Which point of its set's alignment each attacker took.

        One row per attacker per set: `setId`, `playerId`, `slot` (0-4, the
        template point, mirrored with the alignment). The same slot is the same
        role in every set of that alignment.
        """
        raise NotImplementedError

    # ------------------------------------------------------------- retrieval

    def signatures(self) -> pl.LazyFrame:
        """Each set's first `SIGNATURE_SECONDS`, comparable across sets.

        One row per set: the five attackers' paths ordered by `roles`, resampled
        to a fixed length, so player k of one set corresponds to player k of
        another.
        """
        raise NotImplementedError


def set_distances(signatures: pl.DataFrame) -> pl.DataFrame:
    """How far apart every two sets are: summed distance between their paths,
    the smaller of as played and mirrored.

    One row per pair of sets: `setId`, `otherId`, `distance`.
    """
    raise NotImplementedError


def nearest(signatures: pl.DataFrame, set_id: int, k: int = 10) -> pl.DataFrame:
    """The `k` sets most like `set_id`, closest first, with where to find them on
    film: `gameId`, `period`, `startFrame`, `gameClock`, `distance`.
    """
    raise NotImplementedError


def clusters(signatures: pl.DataFrame, n: int) -> pl.DataFrame:
    """Sets grouped into `n` families of similar plays.

    One row per set: `setId`, `cluster`, and `medoid`, the set that best
    represents its cluster.
    """
    raise NotImplementedError

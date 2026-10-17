"""Event -> the tracking frames around it.

* `window` takes *one* event and returns the frames spanning it, optionally
  padded. Use it to inspect or draw a single play.
* `windows` takes *many* events and returns the frames around each of them, or
  each one's whole span. This is what builds a modelling table: one row per
  player per frame per event.

`orient` puts either result into the attacking team's frame.
"""

from __future__ import annotations

from typing import Literal

import polars as pl

__all__ = [
    "FPS",
    "OVERTIME_SECONDS",
    "PERIOD_SECONDS",
    "WindowError",
    "clock_seconds",
    "fill_attacking_team",
    "orient",
    "period_seconds",
    "stamp_spans",
    "window",
    "windows",
]

#: Tracking frame rate, measured against `gameClock`.
FPS = 25

#: What the game clock starts at. FIBA plays 10-minute quarters and 5-minute overtimes.
PERIOD_SECONDS = 600.0
OVERTIME_SECONDS = 300.0


class WindowError(ValueError):
    """An event span or a clock reading cannot be used."""


def period_seconds(period: int) -> float:
    """What the clock starts at in `period`. Anything above the fourth is overtime."""
    if period < 1:
        raise WindowError(f"period {period} does not exist; periods start at 1.")
    return PERIOD_SECONDS if period <= 4 else OVERTIME_SECONDS


def clock_seconds(t: str | float) -> float:
    """Game-clock seconds from `"m:ss"` as shown on the clock, or a plain number.

    The dataset's `gameClock` counts down, so a reading is time *remaining* and
    needs no conversion: `"2:30"` is 150.0, which is what both the broadcast and
    the parquet say. Seconds may be fractional — the clock ticks in 1/25 s steps,
    not whole seconds — so `"4:59.5"` is 299.5. A number passes straight through.

    Raises
    ------
    WindowError
        If a string is neither `"m:ss"` nor a bare number of seconds.
    """
    if not isinstance(t, str):
        return float(t)
    minutes, sep, seconds = t.partition(":")
    try:
        return int(minutes) * 60 + float(seconds) if sep else float(minutes)
    except ValueError:
        raise WindowError(
            f'cannot read {t!r} as a game clock. Give "m:ss" as shown on the '
            f'clock ("2:30"), or seconds remaining (150).'
        ) from None


def window(
    tracking: pl.LazyFrame,
    event: dict,
    *,
    before: float = 0.0,
    after: float = 0.0,
) -> pl.LazyFrame:
    """The frames spanning one event, padded by `before`/`after` seconds.

    Restricted to the event's own `gameId` when it carries one, so this is safe on
    tracking pooled across games as well as on a single game's frames. An event
    that names its own `offTeamId` overrides the frames', as in `windows`.
    """
    lo, hi = event["startFrame"], event["endFrame"]
    if lo is None or hi is None:
        raise WindowError(
            f"{event.get('id', '<event>')!r} has no span: "
            f"startFrame={lo}, endFrame={hi}. Incomplete passes never arrive."
        )
    if lo > hi:
        raise WindowError(
            f"{event.get('id', '<event>')!r} spans backwards: {lo} > {hi}. "
            f"Some chances ship this way; filter them or use the frames directly."
        )
    frames = tracking.filter(
        pl.col("period") == event["period"],
        pl.col("frameIdx").is_between(
            lo - round(before * FPS), hi + round(after * FPS)
        ),
    )
    # `frameIdx` restarts every period, so it only identifies a frame *within* a game
    if event.get("gameId") is not None:
        frames = frames.filter(pl.col("gameId") == event["gameId"])
    # The frame's attacking team comes from the possession, wrong on the frame that ends one
    if event.get("offTeamId") is not None:
        frames = frames.with_columns(
            offTeamId=pl.lit(event["offTeamId"], dtype=pl.Int32)
        )
    return frames


def windows(
    tracking: pl.LazyFrame,
    events: pl.DataFrame,
    *,
    before: float = 0.0,
    after: float = 0.0,
    frame: str | None = "startFrame",
) -> pl.LazyFrame:
    """The frames around N events: one row per player per frame per event.

    Parameters
    ----------
    frame
        Which frame of each event to centre on. `startFrame` is release for a
        shot; `endFrame` is the catch for a pass. None takes each event's whole
        span, `startFrame` to `endFrame`, as `window` does for one; `frameOffset`
        then counts from `startFrame`, and an event with no span is dropped.
    before, after
        Padding in **seconds** either side of that frame, or of the span when
        `frame` is None. The default of zero
        gives a single snapshot per event, which is what the at-release features
        need (`closestDefDist`, `contested`). Widen it for anything involving
        motion — closing speed, shooter velocity, whether a defender was
        recovering — which a single frame cannot express.

    Notes
    -----
    `frameOffset` is always present: 0 at the event's own frame (`startFrame`
    when `frame` is None), negative before it. Read it rather than assuming, because a window is **clipped by
    the data**, not padded — an event near the start of a period, or one whose
    padding reaches into dead-ball frames, comes back short and the join says
    nothing about it. Differencing first-to-last without checking `frameOffset`
    divides by an interval you did not get.

    Besides `frameOffset`, the result carries `eventId` and `eventFrameIdx` — the
    event's own centring frame, so `frameIdx - eventFrameIdx == frameOffset` and
    neither has to be recovered by re-joining the events. Every other event column
    is dropped; join it back on `eventId` if you need it.

    `offTeamId` is present whenever either the events or the frames name an
    attacking team, the event's taking precedence. Without it on either side the
    result cannot be oriented and `orient` will refuse it.
    """
    lo, hi = round(before * FPS), round(after * FPS)
    first, last = ("startFrame", "endFrame") if frame is None else (frame, frame)
    has_event_offense = "offTeamId" in events.columns

    expanded = (
        events.lazy()
        .select(
            *(["offTeamId"] if has_event_offense else []),
            eventId="id",
            gameId="gameId",
            period="period",
            eventFrameIdx=first,
            frameIdx=pl.int_ranges(
                pl.col(first) - lo, pl.col(last) + hi + 1, dtype=pl.Int32
            ),
        )
        .explode("frameIdx", empty_as_null=False)
        .with_columns(frameOffset=pl.col("frameIdx") - pl.col("eventFrameIdx"))
    )

    joined = expanded.join(tracking, on=["gameId", "period", "frameIdx"], how="inner")

    if has_event_offense and "offTeamId_right" in joined.collect_schema().names():
        joined = joined.with_columns(
            offTeamId=pl.coalesce("offTeamId", "offTeamId_right")
        ).drop("offTeamId_right")
    return joined


def fill_attacking_team(frames: pl.LazyFrame) -> pl.LazyFrame:
    """Give possession-less frames the attacking team of the nearest possession.

    Frames before a period's first possession and after its last fall in no
    possession; possessions run back to back, so there is no gap in between. `orient`
    drops them, because a frame with no attacking team has no attack-normalised
    form. This fills them in so they survive.

    That is a **convention, not a recovery**. The sign depends only on
    `(period, teamId)` and is constant for a whole period, so choosing a sign for
    such a frame is choosing whose perspective to render it from, not recovering a
    lost fact. The nearest possession in the same period is a defensible choice: the
    frames after a period's last possession are its immediate aftermath — little
    clock, stretched by a stopped one — and the ones before the first
    are the tip-off of the possession about to start.

    The fill is confined to `(gameId, period)`, so it can never reach across half
    time, where the sign flips. Frames that already name a team are untouched.

    Use it when the unit of analysis is the clock rather than the possession — a
    last-second window, a period's court coverage. Do not use it to manufacture
    possessions: `chances` and `possessions` say where play actually was.

    **Fill before you filter.** The fill reaches for the nearest possession *in the
    frames it is given*, so a window lying wholly inside a gap has nothing left to
    reach for. Slice a period's last second first and much of it stays unfilled;
    fill first and all of it survives `orient`.
    """
    if "offTeamId" not in frames.collect_schema().names():
        raise WindowError(
            "fill_attacking_team needs an `offTeamId` column to fill; tracking "
            "carries one from the cache."
        )
    return frames.sort("gameId", "period", "frameIdx").with_columns(
        pl.col("offTeamId").forward_fill().backward_fill().over("gameId", "period")
    )


def orient(frames: pl.LazyFrame, signs: pl.DataFrame) -> pl.LazyFrame:
    """Flip x and y into the attacking team's frame.

    An event's coordinates are attack-normalised while tracking stays in the
    camera's frame; the two differ by a sign that is constant per team per half.
    `frames` must carry `offTeamId` — the attacking team, whose sign applies to
    all ten players, not just its own five.

    Frames in no possession are **dropped**: those before a period's first
    possession and after its last — few overall, but much of a period's final
    second, and none of its first. To keep them, lend each
    the nearest possession's team first — a convention, so it stays explicit at
    the call site: ``orient(fill_attacking_team(g.tracking).filter(...), g.signs)``.
    """
    columns = frames.collect_schema().names()
    if "offTeamId" not in columns:
        raise WindowError(
            "orient needs `offTeamId` to know which team is attacking; "
            "join the event's offTeamId onto the frames first."
        )
    signs = signs.lazy().select("gameId", "period", "sign", offTeamId="teamId")
    # The ball is flipped with the players: it shares their frame, and half-oriented
    # coordinates are worse than none. `ballZ` is height, not a court coordinate.
    flip = [c for c in ("x", "y", "ballX", "ballY") if c in columns]
    # Inner, not left: frames with a null `offTeamId` — those at period edges,
    # before the first possession and after the last — belong to no possession and
    # so have no oriented form. A left join would multiply them by a null sign and
    # silently blank their coordinates. `fill_attacking_team` keeps them, by
    # convention rather than by fact.
    return frames.join(
        signs, on=["gameId", "period", "offTeamId"], how="inner"
    ).with_columns(pl.col(c) * pl.col("sign") for c in flip)


def stamp_spans(
    frames: pl.LazyFrame,
    spans: pl.LazyFrame,
    *,
    closed: Literal["left", "both"],
    by: tuple[str, ...] = ("period",),
) -> pl.LazyFrame:
    """Label each frame with the event span it falls in, null where it falls in none.

    `spans` carries `by` (the period, plus `playerId` for a span that belongs to
    one player), `startFrame`, `endFrame` and the columns to stamp.
    An as-of join backwards on `startFrame` finds the latest span to start at or
    before the frame; `closed` says whether its `endFrame` belongs to it — "left"
    when spans abut and `endFrame` is the next one's start, "both" when it is the
    last frame of the span.
    """
    if closed not in ("left", "both"):
        raise WindowError(f"closed must be 'left' or 'both', got {closed!r}.")
    end = pl.col("endFrame")
    inside = pl.col("frameIdx") < end if closed == "left" else pl.col("frameIdx") <= end
    values = [
        c
        for c in spans.collect_schema().names()
        if c not in (*by, "startFrame", "endFrame")
    ]
    # Both sides are sorted on the join key here, so sorted within every `by` group
    # too: polars cannot check that with `by` and would warn on every call.
    return (
        frames.sort("frameIdx")
        .join_asof(
            spans.sort("startFrame"),
            left_on="frameIdx",
            right_on="startFrame",
            by=list(by),
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(pl.when(inside).then(pl.col(c)).alias(c) for c in values)
        .drop("startFrame", "endFrame")
    )

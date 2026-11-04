"""Play view: what did the offence run, and what did the defence do?

The unit is SkillCorner's *chance*, the play a coach means: it ends at the shot
or turnover, and a putback starts a new one. (A possession survives an
offensive rebound, so it can hold two plays.) One figure: the chance replayed
on the full court, and under it a strip in seconds of the play with its events,
phase and alignment, a cursor on the strip moving with the replay, and the
play, pause and slider controls on the strip's own axis, so at any moment the
phase, the event and the alignment are read together. Beside it labels, not
numbers; then the plays most like it, each a click away.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from acbkit.court import FIBA
from app import court, data, nav, palette
from app.palette import clock

#: Playback: every second tracking frame, so 80 ms a step.
FRAME_MS = 80
#: Seconds of trail behind each player, and the playback rate the frames hold.
TRAIL_SECONDS = 1.0
_PLAYBACK_HZ = 12.5
_TRACKING_HZ = 25
MARKER, BALL = 14, 9
#: Tracking frames an instantaneous event stays highlighted: 0.8 s.
_HOLD_FRAMES = 20
#: Events whose participants light up while they happen, and whose names join the
#: clock line while they do (passes light up but stay off the line: too many).
_HIGHLIGHT = (
    "pick",
    "handoff",
    "off_ball_screen",
    "drive",
    "post",
    "isolation",
    "shot",
    "pass",
)
_QUIET = ("pass",)
#: Where the strip's x axis starts, as a share of the figure's width: the lane
#: names and the play and pause buttons sit in the gap to its left.
_STRIP_LEFT = 0.17
#: The strip's lanes on its y axis.
_LANE_EVENTS, _LANE_PHASE, _LANE_ALIGN = 2.55, 1.5, 0.5

#: Timeline events: the actions an offence runs, labelled; the outcomes, marked;
#: the rest (passes, closeouts, free throws) as quiet dots.
_ACTIONS = ("pick", "handoff", "off_ball_screen", "drive", "post", "isolation")
_OUTCOMES = ("shot", "turnover", "foul", "rebound", "timeout")
_PRETTY = {"off_ball_screen": "screen", "free_throw": "free throw"}
#: Phases, in order, each a step of one ramp: later is lighter on the dark surface.
_PHASES = ("transition", "advance", "set", "late", "finish")
_PHASE_FILL = ["#262930", "#2e323a", "#373c45", "#414751", "#4b525d"]
_ALIGNED, _UNSTRUCTURED = "rgba(57, 135, 229, 0.28)", "#2e323a"


def render(s: nav.State) -> None:
    chances = data.table("chances")
    hit = (
        chances.filter(pl.col("chanceId") == s.chance) if s.chance else chances.head(0)
    )
    if hit.is_empty():
        st.warning("No such play. Open one from a shot.")
        if st.button("← Game"):
            nav.go(view="game", chance=None)
        return
    chance = hit.row(0, named=True)
    off, dfn = data.team_name(chance["offTeamId"]), data.team_name(chance["defTeamId"])

    c_back, c_title = st.columns([1, 8])
    if c_back.button("← " + ("Shot" if s.shot else "Game")):
        if s.shot:
            nav.go(view="shot", shot=s.shot, chance=None)
        nav.go(
            view="game", game=chance["gameId"], team=chance["offTeamId"], chance=None
        )
    c_title.subheader(
        f"{off} play · Q{chance['period']} {clock(chance['startGameClock'])}–"
        f"{clock(chance['endGameClock'])} · v {dfn} · {chance['points']} pts"
    )

    frames = _frames(chance)
    events = _events(chance)
    c_court, c_panel = st.columns([3, 1])
    with c_court:
        key = f"replay-{chance['chanceId']}-{st.session_state.get('nonce', 0)}"
        event = st.plotly_chart(
            replay(frames, chance, events),
            on_select="rerun",
            selection_mode="points",
            key=key,
            config={"displayModeBar": False},
            width="stretch",
        )
        if shot_id := _selected_shot(event):
            st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
            nav.go(
                view="shot",
                shot=shot_id,
                game=chance["gameId"],
                team=chance["offTeamId"],
            )
        st.caption(
            "The button plays and pauses; drag the slider to scrub, the cursor on the strip "
            "shows where the replay is. Dotted lines: who guards whom. White rings: the "
            "players in the action under way, named on the clock line. The strip: the "
            "play's events in seconds of play, its phase and its alignment, read from "
            "positions alone. Click a shot to open it."
            + ("" if frames.height else " No tracking in play for this play.")
        )
    with c_panel:
        _panel(chance, events)
    _similar(chance, chances)


# ----------------------------------------------------------------------- data


def _frames(chance: dict) -> pl.DataFrame:
    """The chance's playback frames in play, with names, sorted by frame then
    attack first then player id."""
    names = (
        data.table("players")
        .filter(pl.col("gameId") == chance["gameId"])
        .select("playerId", "name")
    )
    return (
        data.frames(chance["gameId"])
        .filter(pl.col("chanceId") == chance["chanceId"], pl.col("inPlay"))
        .join(names, on="playerId", how="left")
        .with_columns(
            pl.col("name").fill_null(""), attack=pl.col("teamId") == pl.col("offTeamId")
        )
        .sort("frameIdx", "attack", "playerId", descending=[False, True, False])
    )


def _events(chance: dict) -> pl.DataFrame:
    """The chance's events in order, with `seconds` into the play."""
    return (
        data.table("timeline")
        .filter(pl.col("chanceId") == chance["chanceId"])
        .with_columns(
            seconds=(pl.col("startFrame") - chance["startFrame"]) / _TRACKING_HZ,
            pretty=pl.col("type").replace(_PRETTY),
        )
        .sort("startFrame", "type")
    )


# --------------------------------------------------------------------- figure


def replay(frames: pl.DataFrame, chance: dict, events: pl.DataFrame) -> go.Figure:
    """The court above, the strip below, one figure.

    Each animation frame replaces the first six traces: the two teams' trails,
    the matchup lines, the players and the ball, the clock, and the cursor on the
    strip. While an event happens its participants are ringed in white and its
    name joins the clock line. The strip's
    own marks are static traces after those. Frames are plain dicts, not Plotly
    objects, which is what makes a few hundred of them quick, and nothing in a
    frame touches the layout, so the browser need not redraw it.
    """
    fig = court.full_court()
    fig.update_xaxes(domain=[0.0, 1.0])
    fig.update_yaxes(
        domain=[0.28, 1.0],
        range=[-FIBA.y_limit - court.PAD, FIBA.y_limit + court.PAD + 1.0],
    )
    length = (chance["endFrame"] - chance["startFrame"]) / _TRACKING_HZ
    fig.update_layout(
        xaxis2={
            "domain": [_STRIP_LEFT, 1.0],
            "anchor": "y2",
            "range": [-0.3, max(length, 1.0) + 1.2],
            "ticksuffix": " s",
            "showgrid": False,
            "linecolor": palette.AXIS,
            "fixedrange": True,
            "zeroline": False,
            "tickfont": {"size": 10, "color": palette.INK_SECONDARY},
        },
        yaxis2={
            "domain": [0.0, 0.24],
            "anchor": "x2",
            "range": [0.0, 3.4],
            "tickvals": [_LANE_ALIGN, _LANE_PHASE, _LANE_EVENTS],
            "ticktext": ["alignment", "phase", "events"],
            "showgrid": False,
            "fixedrange": True,
            "zeroline": False,
            "tickfont": {"size": 11, "color": palette.INK_SECONDARY},
        },
        height=680,
        margin={"l": 0, "r": 8, "t": 0, "b": 70},
    )

    steps = _steps(frames, chance["startFrame"], events)
    if steps:
        fig.add_traces(steps[0]["data"])
    else:  # nothing to replay: the strip alone, with an empty cursor
        fig.add_traces(
            [
                _trail([], [], palette.ATTACK_DIM),
                _trail([], [], palette.DEFENCE_DIM),
                _matchups([], []),
                _cursor(None),
                _cursor(None),
                _cursor(None),
            ]
        )
    _strip(fig, chance, events)

    if steps:
        fig.update(frames=[{k: v for k, v in f.items() if k != "label"} for f in steps])
        still = {
            "frame": {"duration": 0, "redraw": False},
            "mode": "immediate",
            "transition": {"duration": 0},
        }
        labels = [f["label"] for f in steps]
        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "showactive": True,
                    "active": -1,
                    "x": 0.0,
                    "y": -0.015,
                    "xanchor": "left",
                    "yanchor": "top",
                    "direction": "left",
                    "pad": {"r": 6, "t": 0},
                    "bgcolor": palette.SURFACE,
                    "bordercolor": palette.AXIS,
                    "font": {"color": palette.INK, "family": palette.FONT, "size": 12},
                    # One button: `args` plays, `args2` (its active state) pauses.
                    "buttons": [
                        {
                            "label": "▶ ❚❚",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {"duration": FRAME_MS, "redraw": False},
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                            "args2": [[None], still],
                        },
                    ],
                }
            ],
            sliders=[
                {
                    "x": _STRIP_LEFT,
                    "y": -0.015,
                    "len": 1.0 - _STRIP_LEFT,
                    "xanchor": "left",
                    "yanchor": "top",
                    "pad": {"t": 0, "b": 0},
                    "currentvalue": {"visible": False},
                    "tickcolor": palette.AXIS,
                    "bordercolor": palette.AXIS,
                    "bgcolor": palette.GRID,
                    "activebgcolor": palette.US,
                    "minorticklen": 0,
                    "ticklen": 0,
                    "font": {"size": 10, "color": palette.INK_SECONDARY},
                    "steps": [
                        {
                            "method": "animate",
                            "label": lab if i % max(1, len(labels) // 8) == 0 else "",
                            "args": [[str(i)], still],
                        }
                        for i, lab in enumerate(labels)
                    ],
                }
            ],
        )
    return fig


def _steps(frames: pl.DataFrame, start_frame: int, events: pl.DataFrame) -> list[dict]:
    """One Plotly frame per playback step, as dicts: trails, matchup lines,
    players and ball, the clock, and the strip cursor; plus the step's clock
    `label`. `events` says who to ring and what to name on each step."""
    if frames.is_empty():
        return []
    live = events.filter(pl.col("type").is_in(_HIGHLIGHT))
    e_start = live["startFrame"].to_numpy()
    e_end = np.maximum(
        live["endFrame"].fill_null(live["startFrame"]).to_numpy(),
        e_start + _HOLD_FRAMES,
    )
    e_name = [
        f"{t} {lab}".strip()
        for t, lab in zip(live["pretty"], live["label"].fill_null(""), strict=True)
    ]
    e_quiet = live["type"].is_in(_QUIET).to_numpy()
    e_who = [
        [p for p in pair if p is not None]
        for pair in zip(
            live["playerId"].to_list(),
            live["partnerId"].to_list()
            if "partnerId" in live.columns
            else [None] * live.height,
            strict=True,
        )
    ]
    guard = (
        frames["guardingId"].fill_null(-1).to_numpy()
        if "guardingId" in frames.columns
        else np.full(frames.height, -1)
    )
    trail_n = round(TRAIL_SECONDS * _PLAYBACK_HZ)
    idx = frames["frameIdx"].to_numpy()
    starts = np.flatnonzero(np.diff(idx, prepend=-1))
    ends = np.append(starts[1:], len(idx))
    cols = {
        c: frames[c].to_numpy()
        for c in (
            "playerId",
            "x",
            "y",
            "attack",
            "ballX",
            "ballY",
            "ballZ",
            "gameClock",
            "shotClock",
            "period",
            "ballHandlerId",
            "frameIdx",
        )
    }
    jersey, name = frames["jersey"].to_list(), frames["name"].to_list()
    clock_at = (0.0, FIBA.y_limit + 1.2)  # above the court, inside its padding

    history: dict[int, list[tuple[float, float]]] = {}
    out = []
    for a, b in zip(starts, ends, strict=True):
        pid, x, y, attack = (cols[c][a:b] for c in ("playerId", "x", "y", "attack"))
        trails = {True: ([], []), False: ([], [])}
        for i in range(b - a):
            path = history.setdefault(int(pid[i]), [])
            path.append((float(x[i]), float(y[i])))
            tx, ty = trails[bool(attack[i])]
            tx += [p[0] for p in path[-trail_n:]] + [None]
            ty += [p[1] for p in path[-trail_n:]] + [None]
        handler = cols["ballHandlerId"][a]
        ringed = (
            (pid == handler) if handler is not None else np.zeros(b - a, dtype=bool)
        )
        # Matchups: each defender to the attacker they guard, where both are on court.
        where = {int(pid[i]): (float(x[i]), float(y[i])) for i in range(b - a)}
        mx, my = [], []
        for i in range(b - a):
            g = int(guard[a + i])
            if g >= 0 and g in where:
                mx += [float(x[i]), where[g][0], None]
                my += [float(y[i]), where[g][1], None]
        # Events under way on this frame: their participants light up.
        frame_idx = int(cols["frameIdx"][a])
        active = np.flatnonzero((e_start <= frame_idx) & (frame_idx <= e_end))
        involved = {p for k in active for p in e_who[k]}
        lit = np.isin(pid, list(involved)) if involved else np.zeros(b - a, dtype=bool)
        names = [e_name[k] for k in active if not e_quiet[k]]
        label = f"Q{cols['period'][a]} {clock(float(cols['gameClock'][a]))}"
        shot_clock = cols["shotClock"][a]
        caption = label + (
            f" · shot clock {shot_clock:.0f}"
            if shot_clock is not None and not np.isnan(shot_clock)
            else ""
        )
        if names:
            caption += " · " + " + ".join(dict.fromkeys(names)).upper()
        out.append(
            {
                "name": str(len(out)),
                "label": label,
                "traces": [0, 1, 2, 3, 4, 5],
                "data": [
                    _trail(*trails[True], palette.ATTACK_DIM),
                    _trail(*trails[False], palette.DEFENCE_DIM),
                    _matchups(mx, my),
                    {
                        "type": "scatter",
                        "mode": "markers+text",
                        "x": [*x.tolist(), float(cols["ballX"][a])],
                        "y": [*y.tolist(), float(cols["ballY"][a])],
                        "text": [*jersey[a:b], ""],
                        "textfont": {
                            "color": "#ffffff",
                            "size": 9,
                            "family": palette.FONT,
                        },
                        "marker": {
                            "size": [MARKER + 4 if on else MARKER for on in lit]
                            + [BALL],
                            "color": [
                                palette.ATTACK if t else palette.DEFENCE for t in attack
                            ]
                            + [palette.BALL],
                            "line": {
                                "width": [
                                    4 if on else 3 if r else 1
                                    for on, r in zip(lit, ringed, strict=True)
                                ]
                                + [1],
                                "color": [
                                    palette.INK if on else palette.BALL for on in lit
                                ]
                                + [palette.PAGE],
                            },
                        },
                        "customdata": [
                            f"#{j} {n}"
                            for j, n in zip(jersey[a:b], name[a:b], strict=True)
                        ]
                        + [f"ball · {float(cols['ballZ'][a]):.1f} ft up"],
                        "hovertemplate": "<b>%{customdata}</b><extra></extra>",
                        "showlegend": False,
                    },
                    {
                        "type": "scatter",
                        "mode": "text",
                        "x": [clock_at[0]],
                        "y": [clock_at[1]],
                        "text": [caption],
                        "hoverinfo": "skip",
                        "showlegend": False,
                        "textfont": {
                            "size": 13,
                            "color": palette.INK_SECONDARY,
                            "family": palette.FONT,
                        },
                    },
                    _cursor((int(cols["frameIdx"][a]) - start_frame) / _TRACKING_HZ),
                ],
            }
        )
    return out


def _trail(xs: list, ys: list, color: str) -> dict:
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs,
        "y": ys,
        "line": {"width": 2, "color": color},
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _matchups(xs: list, ys: list) -> dict:
    """Dotted lines from each defender to the attacker they guard."""
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs,
        "y": ys,
        "line": {"width": 1.2, "color": palette.MUTED, "dash": "dot"},
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _cursor(seconds: float | None) -> dict:
    """The replay's position on the strip: a vertical line, or nothing."""
    xs = [seconds, seconds] if seconds is not None else []
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs,
        "y": [0.0, 3.4] if xs else [],
        "xaxis": "x2",
        "yaxis": "y2",
        "line": {"width": 2, "color": palette.INK},
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _strip(fig: go.Figure, chance: dict, events: pl.DataFrame) -> None:
    """The strip's static marks: phase and alignment bands as shapes, events as
    traces, all on the second axes."""

    def band(y0: float, y1: float, spans, fill, label):
        for span in spans or []:
            x0 = (span["startFrame"] - chance["startFrame"]) / _TRACKING_HZ
            x1 = (span["endFrame"] - chance["startFrame"] + 1) / _TRACKING_HZ
            fig.add_shape(
                type="rect",
                xref="x2",
                yref="y2",
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                line={"width": 0},
                fillcolor=fill(span),
                layer="below",
            )
            fig.add_annotation(
                xref="x2",
                yref="y2",
                x=(x0 + x1) / 2,
                y=(y0 + y1) / 2,
                text=label(span),
                showarrow=False,
                font={"size": 10, "color": palette.INK_SECONDARY},
                xanchor="center",
                yanchor="middle",
            )

    band(
        _LANE_PHASE - 0.4,
        _LANE_PHASE + 0.4,
        chance.get("phases"),
        lambda p: (
            _PHASE_FILL[_PHASES.index(p["phase"])]
            if p["phase"] in _PHASES
            else _PHASE_FILL[0]
        ),
        lambda p: p["phase"],
    )
    band(
        _LANE_ALIGN - 0.4,
        _LANE_ALIGN + 0.4,
        chance.get("alignments"),
        lambda a: _ALIGNED if a["alignment"] else _UNSTRUCTURED,
        lambda a: a["alignment"] or "unstructured",
    )

    kinds = (
        (events.filter(pl.col("type").is_in(_ACTIONS)), "circle", palette.INK, True),
        (events.filter(pl.col("type").is_in(_OUTCOMES)), "diamond", palette.THEM, True),
        (
            events.filter(~pl.col("type").is_in(_ACTIONS + _OUTCOMES)),
            "circle",
            palette.MUTED,
            False,
        ),
    )
    for part, symbol, color, labelled in kinds:
        if part.is_empty():
            continue
        text = [
            f"{t}" + (f" {lab}" if lab else "") if labelled else ""
            for t, lab in zip(part["pretty"], part["label"].fill_null(""), strict=True)
        ]
        shot_ids = [
            i if t == "shot" else ""
            for i, t in zip(part["id"], part["type"], strict=True)
        ]
        fig.add_trace(
            go.Scatter(
                x=part["seconds"],
                y=[_LANE_EVENTS] * part.height,
                mode="markers+text",
                text=text,
                xaxis="x2",
                yaxis="y2",
                textposition=["top center", "bottom center"] * (part.height // 2 + 1),
                textfont={"size": 10, "color": palette.INK_SECONDARY},
                marker={
                    "size": 11 if labelled else 7,
                    "symbol": symbol,
                    "color": color,
                    "line": {"width": 1.5, "color": palette.SURFACE},
                },
                customdata=np.column_stack(
                    [
                        part["pretty"].to_numpy(),
                        part["label"].fill_null("").to_numpy(),
                        part["playerName"].fill_null("").to_numpy(),
                        shot_ids,
                    ]
                ),
                hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}<br>%{customdata[2]}"
                "<extra></extra>",
                showlegend=False,
            )
        )


def _selected_shot(event) -> str | None:
    try:
        points = event.selection.points
    except AttributeError:
        return None
    for p in points:
        custom = p.get("customdata")
        if isinstance(custom, (list, tuple)) and len(custom) == 4 and custom[3]:
            return str(custom[3])
    return None


# ---------------------------------------------------------------------- panel


def _panel(chance: dict, events: pl.DataFrame) -> None:
    st.markdown("**Alignment**")
    named = [a for a in (chance.get("alignments") or []) if a["alignment"]]
    if named:
        st.markdown(
            " → ".join(
                f"{a['alignment']} ({(a['endFrame'] - a['startFrame'] + 1) / _TRACKING_HZ:.1f} s)"
                for a in named
            )
        )
    elif chance.get("alignments"):
        st.markdown("unstructured: no template fit")
    else:
        st.markdown("no half-court set")

    st.markdown("**Actions, in order**")
    actions = events.filter(pl.col("type").is_in(_ACTIONS))
    if actions.is_empty():
        st.markdown("none marked")
    for row in actions.iter_rows(named=True):
        who = f" · {row['playerName']}" if row["playerName"] else ""
        st.markdown(
            f"- {row['pretty']}" + (f" {row['label']}" if row["label"] else "") + who
        )

    st.markdown("**Result**")
    outcomes = events.filter(
        pl.col("type").is_in(("shot", "turnover", "foul", "free_throw"))
    )
    if outcomes.is_empty():
        st.markdown("no shot, turnover or foul marked")
    for row in outcomes.iter_rows(named=True):
        who = f" · {row['playerName']}" if row["playerName"] else ""
        st.markdown(
            f"- {row['pretty']}" + (f" {row['label']}" if row["label"] else "") + who
        )


# -------------------------------------------------------------------- similar


def _similar(chance: dict, chances: pl.DataFrame) -> None:
    """The five nearest sets to this play's set, as links."""
    similar = data.table("similar").filter(pl.col("chanceId") == chance["chanceId"])
    st.markdown("**Plays like this one**")
    if similar.is_empty():
        st.caption(
            "No half-court set long enough to compare, or no labelled frame in it."
        )
        return
    others = chances.select(
        otherChanceId="chanceId",
        gameId="gameId",
        period="period",
        offTeamId="offTeamId",
        startGameClock="startGameClock",
        alignments="alignments",
    )
    rows = (
        similar.sort("setId", "rank")
        .join(others, on="otherChanceId", how="left")
        .filter(pl.col("otherChanceId") != chance["chanceId"])
        .unique("otherChanceId", maintain_order=True)
        .head(5)
    )
    for row in rows.iter_rows(named=True):
        named = [a["alignment"] for a in (row["alignments"] or []) if a["alignment"]]
        label = (
            f"{data.team_name(row['offTeamId'])} · Q{row['period']} "
            f"{clock(row['startGameClock'])} · {named[0] if named else 'unstructured'} · "
            f"{row['distance']:.1f} ft apart"
        )
        if st.button(label, key=f"similar-{row['otherChanceId']}"):
            nav.go(
                view="play", chance=row["otherChanceId"], game=row["gameId"], shot=None
            )

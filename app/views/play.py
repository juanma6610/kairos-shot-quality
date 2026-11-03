"""Play view: what did the offence run, and what did the defence do?

The unit is SkillCorner's *chance*, the play a coach means: it ends at the shot
or turnover, and a putback starts a new one. (A possession survives an
offensive rebound, so it can hold two plays.) The chance replayed on the full
court, played and scrubbed in the browser; below it a static timeline of its
events, phase and alignment; beside it labels, not numbers: the alignment the
set settled into, the actions in order with each pick's coverage, the result.
Then the plays most like it, each a click away.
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

#: Timeline events: the actions an offence runs, labelled; the outcomes, marked;
#: the rest (passes, closeouts, free throws) as quiet dots.
_ACTIONS = ("pick", "handoff", "off_ball_screen", "drive", "post", "isolation")
_OUTCOMES = ("shot", "turnover", "foul", "rebound", "timeout")
_PRETTY = {"off_ball_screen": "screen", "free_throw": "free throw"}
#: Phases, in order, each a step of one gray ramp: later is darker.
_PHASES = ("transition", "advance", "set", "late", "finish")
_PHASE_FILL = ["#f0efec", "#e1e0d9", "#d2d1c9", "#c3c2b7", "#aeaca4"]
_ALIGNED, _UNSTRUCTURED = "rgba(42, 120, 214, 0.18)", "#f0efec"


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
        if frames.is_empty():
            st.info("No tracking in play for this play.")
        else:
            st.plotly_chart(
                replay(frames), config={"displayModeBar": False}, width="stretch"
            )
        key = f"timeline-{chance['chanceId']}-{st.session_state.get('nonce', 0)}"
        event = st.plotly_chart(
            timeline(chance, events),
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
            "Play, pause and drag the slider to scrub. Below: the events of the play in "
            "seconds of play; click a shot to open it. Phase and alignment are read from "
            "positions alone."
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


# --------------------------------------------------------------------- replay


def replay(frames: pl.DataFrame) -> go.Figure:
    """The play as an animation: ten players, the ball, one-second trails, the
    ball handler ringed, the clock above. Frames are built as plain dicts, not
    Plotly objects, which is what makes a few hundred of them quick; nothing in
    a frame touches the layout, so the browser need not redraw it."""
    fig = court.full_court()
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
        )
    }
    jersey = frames["jersey"].to_list()
    name = frames["name"].to_list()
    clock_at = (0.0, FIBA.y_limit + 1.2)  # above the court, inside its padding

    history: dict[int, list[tuple[float, float]]] = {}
    plotly_frames, labels = [], []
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
        label = f"Q{cols['period'][a]} {clock(float(cols['gameClock'][a]))}"
        shot_clock = cols["shotClock"][a]
        caption = label + (
            f" · shot clock {shot_clock:.0f}"
            if shot_clock is not None and not np.isnan(shot_clock)
            else ""
        )
        labels.append(label)
        plotly_frames.append(
            {
                "name": str(len(plotly_frames)),
                "data": [
                    _trail(*trails[True], palette.ATTACK_DIM),
                    _trail(*trails[False], palette.DEFENCE_DIM),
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
                            "size": [MARKER] * (b - a) + [BALL],
                            "color": [
                                palette.ATTACK if t else palette.DEFENCE for t in attack
                            ]
                            + [palette.BALL],
                            "line": {
                                "width": [3 if r else 1 for r in ringed] + [1],
                                "color": [palette.BALL] * (b - a) + [palette.INK],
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
                        "textfont": {
                            "size": 13,
                            "color": palette.INK_SECONDARY,
                            "family": palette.FONT,
                        },
                        "hoverinfo": "skip",
                        "showlegend": False,
                    },
                ],
            }
        )

    fig.add_traces(plotly_frames[0]["data"])
    fig.update(frames=plotly_frames)
    still = {
        "frame": {"duration": 0, "redraw": False},
        "mode": "immediate",
        "transition": {"duration": 0},
    }
    fig.update_layout(
        height=470,
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.0,
                "y": -0.04,
                "xanchor": "left",
                "yanchor": "top",
                "direction": "left",
                "pad": {"r": 10, "t": 0},
                "bgcolor": palette.SURFACE,
                "bordercolor": palette.AXIS,
                "font": {"color": palette.INK, "family": palette.FONT},
                "buttons": [
                    {
                        "label": "▶ play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": FRAME_MS, "redraw": False},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {"label": "❚❚ pause", "method": "animate", "args": [[None], still]},
                ],
            }
        ],
        sliders=[
            {
                "x": 0.18,
                "y": -0.04,
                "len": 0.82,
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
        margin={"l": 0, "r": 0, "t": 0, "b": 60},
    )
    fig.update_yaxes(range=[-FIBA.y_limit - court.PAD, FIBA.y_limit + court.PAD + 1.0])
    return fig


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


# ------------------------------------------------------------------- timeline


def timeline(chance: dict, events: pl.DataFrame) -> go.Figure:
    """Three lanes in seconds of the play: events, phase, alignment."""
    length = (chance["endFrame"] - chance["startFrame"]) / _TRACKING_HZ
    fig = go.Figure()

    def band(y0: float, y1: float, spans, fill, label):
        for span in spans or []:
            x0 = (span["startFrame"] - chance["startFrame"]) / _TRACKING_HZ
            x1 = (span["endFrame"] - chance["startFrame"] + 1) / _TRACKING_HZ
            fig.add_shape(
                type="rect",
                x0=x0,
                x1=x1,
                y0=y0,
                y1=y1,
                line={"width": 0},
                fillcolor=fill(span),
                layer="below",
            )
            fig.add_annotation(
                x=(x0 + x1) / 2,
                y=(y0 + y1) / 2,
                text=label(span),
                showarrow=False,
                font={"size": 10, "color": palette.INK_SECONDARY},
                xanchor="center",
                yanchor="middle",
            )

    band(
        1.1,
        1.9,
        chance.get("phases"),
        lambda p: (
            _PHASE_FILL[_PHASES.index(p["phase"])]
            if p["phase"] in _PHASES
            else _PHASE_FILL[0]
        ),
        lambda p: p["phase"],
    )
    band(
        0.1,
        0.9,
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
                y=[2.5] * part.height,
                mode="markers+text",
                text=text,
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
    fig.update_xaxes(
        range=[-0.3, max(length, 1.0) + 1.2],
        ticksuffix=" s",
        showgrid=False,
        linecolor=palette.AXIS,
        fixedrange=True,
        zeroline=False,
    )
    fig.update_yaxes(
        range=[0, 3.3],
        tickvals=[0.5, 1.5, 2.5],
        ticktext=["alignment", "phase", "events"],
        showgrid=False,
        fixedrange=True,
        zeroline=False,
    )
    fig.update_layout(
        height=210,
        margin={"l": 70, "r": 20, "t": 10, "b": 30},
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        font={"family": palette.FONT, "color": palette.INK_SECONDARY},
        dragmode=False,
    )
    return fig


def _selected_shot(event) -> str | None:
    try:
        points = event.selection.points
    except AttributeError:
        return None
    for p in points:
        if (custom := p.get("customdata")) and custom[3]:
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

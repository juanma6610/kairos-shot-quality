"""Play view: what did the offence run, and what did the defence do?

The possession replayed on the full court, played and scrubbed in the browser;
below it a static timeline of its events, phase and alignment; beside it labels,
not numbers: the alignment the set settled into, the actions in order with each
pick's coverage, the result. Then the plays most like it, each a click away.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock

#: Playback: every second tracking frame, so 80 ms a step.
FRAME_MS = 80
#: Seconds of trail behind each player, and the playback rate the frames hold.
TRAIL_SECONDS = 1.0
_PLAYBACK_HZ = 12.5
_TRACKING_HZ = 25
MARKER = 14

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
    possessions = data.table("possessions")
    hit = (
        possessions.filter(pl.col("possessionId") == s.possession)
        if s.possession
        else possessions.head(0)
    )
    if hit.is_empty():
        st.warning("No such possession. Open one from a shot.")
        if st.button("← Game"):
            nav.go(view="game", possession=None)
        return
    poss = hit.row(0, named=True)
    off, dfn = data.team_name(poss["offTeamId"]), _opponent(poss)

    c_back, c_title = st.columns([1, 8])
    if c_back.button("← " + ("Shot" if s.shot else "Game")):
        if s.shot:
            nav.go(view="shot", shot=s.shot, possession=None)
        nav.go(
            view="game", game=poss["gameId"], team=poss["offTeamId"], possession=None
        )
    pts = poss.get("ptsScored")
    c_title.subheader(
        f"{off} possession · Q{poss['period']} {clock(poss.get('startGameClock'))}–"
        f"{clock(poss.get('endGameClock'))} · v {dfn}"
        + (f" · {pts} pts" if pts is not None else "")
    )

    frames = _frames(poss)
    events = _events(poss)
    c_court, c_panel = st.columns([3, 1])
    with c_court:
        if frames.is_empty():
            st.info("No tracking in play for this possession.")
        else:
            st.plotly_chart(
                replay(frames, poss), config={"displayModeBar": False}, width="stretch"
            )
        key = f"timeline-{poss['possessionId']}-{st.session_state.get('nonce', 0)}"
        event = st.plotly_chart(
            timeline(poss, events),
            on_select="rerun",
            selection_mode="points",
            key=key,
            config={"displayModeBar": False},
            width="stretch",
        )
        if shot_id := _selected_shot(event):
            st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
            nav.go(
                view="shot", shot=shot_id, game=poss["gameId"], team=poss["offTeamId"]
            )
        st.caption(
            "Play, pause and drag the slider to scrub. Below: the events of the "
            "possession in seconds of play; click a shot to open it. Phase and "
            "alignment are read from positions alone."
        )
    with c_panel:
        _panel(poss, events)
    _similar(poss, possessions)


# ----------------------------------------------------------------------- data


def _opponent(poss: dict) -> str:
    g = (
        data.table("games")
        .filter(pl.col("gameId") == poss["gameId"])
        .row(0, named=True)
    )
    other = g["awayTeamId"] if g["homeTeamId"] == poss["offTeamId"] else g["homeTeamId"]
    return data.team_name(other)


def _frames(poss: dict) -> pl.DataFrame:
    """The possession's playback frames in play, with names, sorted by frame."""
    names = (
        data.table("players")
        .filter(pl.col("gameId") == poss["gameId"])
        .select("playerId", "name")
    )
    return (
        data.frames(poss["gameId"])
        .filter(pl.col("possessionId") == poss["possessionId"], pl.col("inPlay"))
        .join(names, on="playerId", how="left")
        .with_columns(
            pl.col("name").fill_null(""), attack=pl.col("teamId") == pl.col("offTeamId")
        )
        .sort("frameIdx", "attack", "playerId", descending=[False, True, False])
    )


def _events(poss: dict) -> pl.DataFrame:
    """The possession's events in order, with `seconds` into the possession."""
    return (
        data.table("timeline")
        .filter(pl.col("possessionId") == poss["possessionId"])
        .with_columns(
            seconds=(pl.col("startFrame") - poss["startFrame"]) / _TRACKING_HZ,
            pretty=pl.col("type").replace(_PRETTY),
        )
        .sort("startFrame", "type")
    )


# --------------------------------------------------------------------- replay


def replay(frames: pl.DataFrame, poss: dict) -> go.Figure:
    """The possession as an animation: ten players, the ball, one-second trails,
    the ball handler ringed. Frames are Plotly frames, so the browser plays them."""
    fig = court.full_court()
    trail_n = round(TRAIL_SECONDS * _PLAYBACK_HZ)
    steps = frames.partition_by("frameIdx", maintain_order=True)
    history: dict[int, list[tuple[float, float]]] = {}
    plotly_frames, labels = [], []
    for step in steps:
        head = step.row(0, named=True)
        for pid, x, y in zip(step["playerId"], step["x"], step["y"], strict=True):
            history.setdefault(pid, []).append((x, y))
        traces = []
        for attack, color, dim in (
            (True, palette.ATTACK, palette.ATTACK_DIM),
            (False, palette.DEFENCE, palette.DEFENCE_DIM),
        ):
            side = step.filter(pl.col("attack") == attack)
            tx, ty = [], []
            for pid in side["playerId"]:
                path = history[pid][-trail_n:]
                tx += [p[0] for p in path] + [None]
                ty += [p[1] for p in path] + [None]
            traces.append(
                go.Scatter(
                    x=tx,
                    y=ty,
                    mode="lines",
                    line={"width": 2, "color": dim},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            # Null while the ball is in the air: nobody is ringed.
            handler = (
                np.zeros(side.height, dtype=bool)
                if head["ballHandlerId"] is None
                else (side["playerId"] == head["ballHandlerId"]).to_numpy()
            )
            traces.append(
                go.Scatter(
                    x=side["x"],
                    y=side["y"],
                    mode="markers+text",
                    text=side["jersey"].to_list(),
                    textfont={"color": "#ffffff", "size": 9, "family": palette.FONT},
                    marker={
                        "size": MARKER,
                        "color": color,
                        "line": {
                            "width": np.where(handler, 3, 1),
                            "color": palette.BALL,
                        },
                    },
                    customdata=side["name"].to_list(),
                    hovertemplate="<b>#%{text} %{customdata}</b><extra></extra>",
                    showlegend=False,
                )
            )
        traces.append(
            go.Scatter(
                x=[head["ballX"]],
                y=[head["ballY"]],
                mode="markers",
                showlegend=False,
                marker={
                    "size": 9,
                    "color": palette.BALL,
                    "line": {"width": 1, "color": palette.INK},
                },
                hovertemplate=f"ball · {head['ballZ']:.1f} ft up<extra></extra>",
            )
        )
        label = f"Q{head['period']} {clock(head['gameClock'])}"
        shot_clock = head["shotClock"]
        caption = label + (
            f" · shot clock {shot_clock:.0f}" if shot_clock is not None else ""
        )
        labels.append(label)
        plotly_frames.append(
            go.Frame(
                data=traces,
                name=str(len(plotly_frames)),
                layout=go.Layout(annotations=[_caption(caption)]),
            )
        )

    fig.add_traces(plotly_frames[0].data)
    fig.frames = plotly_frames
    fig.update_layout(
        height=470,
        annotations=[_caption(labels[0])],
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
                                "frame": {"duration": FRAME_MS, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "❚❚ pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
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
                        "args": [
                            [str(i)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    }
                    for i, lab in enumerate(labels)
                ],
            }
        ],
        margin={"l": 0, "r": 0, "t": 26, "b": 60},
    )
    return fig


def _caption(text: str) -> dict:
    return {
        "text": text,
        "x": 0.5,
        "y": 1.0,
        "xref": "paper",
        "yref": "paper",
        "yanchor": "bottom",
        "showarrow": False,
        "font": {"size": 13, "color": palette.INK_SECONDARY},
    }


# ------------------------------------------------------------------- timeline


def timeline(poss: dict, events: pl.DataFrame) -> go.Figure:
    """Three lanes in seconds of the possession: events, phase, alignment."""
    length = (poss["endFrame"] - poss["startFrame"]) / _TRACKING_HZ
    fig = go.Figure()

    def band(y0: float, y1: float, spans, fill, label):
        for span in spans or []:
            x0 = (span["startFrame"] - poss["startFrame"]) / _TRACKING_HZ
            x1 = (span["endFrame"] - poss["startFrame"] + 1) / _TRACKING_HZ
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
        poss.get("phases"),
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
        poss.get("alignments"),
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
                textposition=["top center", "bottom center"][:2]
                * (part.height // 2 + 1),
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


def _panel(poss: dict, events: pl.DataFrame) -> None:
    st.markdown("**Alignment**")
    named = [a for a in (poss.get("alignments") or []) if a["alignment"]]
    if named:
        st.markdown(
            " → ".join(
                f"{a['alignment']} ({(a['endFrame'] - a['startFrame'] + 1) / _TRACKING_HZ:.1f} s)"
                for a in named
            )
        )
    elif poss.get("alignments"):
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
    outcomes = events.filter(pl.col("type").is_in(("shot", "turnover", "foul")))
    if outcomes.is_empty():
        st.markdown("no shot, turnover or foul marked")
    for row in outcomes.iter_rows(named=True):
        who = f" · {row['playerName']}" if row["playerName"] else ""
        st.markdown(
            f"- {row['pretty']}" + (f" {row['label']}" if row["label"] else "") + who
        )


# -------------------------------------------------------------------- similar


def _similar(poss: dict, possessions: pl.DataFrame) -> None:
    """The five nearest sets to each of this possession's sets, as links."""
    similar = data.table("similar").filter(
        pl.col("possessionId") == poss["possessionId"]
    )
    st.markdown("**Plays like this one**")
    if similar.is_empty():
        st.caption(
            "No half-court set long enough to compare, or no labelled frame in it."
        )
        return
    others = possessions.select(
        otherPossessionId="possessionId",
        gameId="gameId",
        period="period",
        offTeamId="offTeamId",
        startGameClock=pl.col("startGameClock")
        if "startGameClock" in possessions.columns
        else pl.lit(None),
        alignments="alignments",
    )
    rows = (
        similar.sort("setId", "rank")
        .join(others, on="otherPossessionId", how="left")
        .filter(pl.col("otherPossessionId") != poss["possessionId"])
        .unique("otherPossessionId", maintain_order=True)
        .head(5)
    )
    for row in rows.iter_rows(named=True):
        named = [a["alignment"] for a in (row["alignments"] or []) if a["alignment"]]
        label = (
            f"{data.team_name(row['offTeamId'])} · Q{row['period']} {clock(row['startGameClock'])}"
            f" · {named[0] if named else 'unstructured'} · {row['distance']:.1f} ft apart"
        )
        if st.button(label, key=f"similar-{row['otherPossessionId']}"):
            nav.go(
                view="play",
                possession=row["otherPossessionId"],
                game=row["gameId"],
                shot=None,
            )

"""Game view: what quality of shot did we take, and allow?

The court shows every attempt of the team under inspection, taken or allowed,
coloured by SkillCorner's shot quality (shipped on every located shot; ours sits
beside it on the Shot view). Four numbers beside it, each against the ten-game
typical or against expectation; one line below, quality by quarter. A click on a
shot opens it.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock, pct

#: Shot quality is drawn on a fixed scale so a colour means the same in every
#: game: P(make) from 0.2 to 0.8 spans the ramp, the rest clips.
QUALITY_RANGE = (0.2, 0.8)
MARKER = 12


def render(s: nav.State) -> None:
    games, shots, quarters = (
        data.table("games"),
        data.table("shots"),
        data.table("quarters"),
    )

    rows = games.sort("dateTime").to_dicts()
    ids = [r["gameId"] for r in rows]
    c_game, c_team, c_side = st.columns([3, 2, 2])
    game_id = ids[
        c_game.selectbox(
            "Game",
            range(len(ids)),
            index=ids.index(s.game) if s.game in ids else 0,
            format_func=lambda i: data.game_label(rows[i]),
        )
    ]
    game = rows[ids.index(game_id)]
    teams = [
        (game["homeTeamId"], game["homeTeamName"]),
        (game["awayTeamId"], game["awayTeamName"]),
    ]
    team_ids = [t for t, _ in teams]
    team_id = teams[
        c_team.radio(
            "Team",
            range(2),
            index=team_ids.index(s.team) if s.team in team_ids else 0,
            format_func=lambda i: teams[i][1],
            horizontal=True,
        )
    ][0]
    side = c_side.radio(
        "Shots",
        ["taken", "allowed"],
        index=0 if s.side == "taken" else 1,
        horizontal=True,
    )
    nav.set_quietly(view="game", game=game_id, team=team_id, side=side)

    in_game = shots.filter(
        pl.col("gameId") == game_id, pl.col("shotQuality").is_not_null()
    )
    taken = in_game.filter(pl.col("offTeamId") == team_id)
    allowed = in_game.filter(pl.col("defTeamId") == team_id)
    typical = shots["shotQuality"].mean()
    opponent = next(name for t, name in teams if t != team_id)

    c_court, c_numbers = st.columns([3, 1])
    with c_court:
        fig = shot_chart(taken if side == "taken" else allowed)
        key = f"shots-{game_id}-{team_id}-{side}-{st.session_state.get('nonce', 0)}"
        event = st.plotly_chart(
            fig,
            on_select="rerun",
            selection_mode="points",
            key=key,
            config={"displayModeBar": False},
            width="stretch",
        )
        if shot_id := _selected(event, taken if side == "taken" else allowed):
            st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
            nav.go(view="shot", shot=shot_id, game=game_id, team=team_id, side=side)

    with c_numbers:
        _numbers(taken, allowed, typical, opponent)

    st.plotly_chart(
        quarter_line(quarters, game_id, team_id),
        config={"displayModeBar": False},
        width="stretch",
    )
    st.caption(
        "Lines: shot quality of attempts taken and allowed each quarter, "
        "mean P(make). Band: the middle half of every team's quarters in the ten games."
    )

    with st.expander("The shots, as a table"):
        st.dataframe(
            _table(taken if side == "taken" else allowed),
            hide_index=True,
            width="stretch",
        )


# --------------------------------------------------------------------- numbers


def _numbers(
    taken: pl.DataFrame, allowed: pl.DataFrame, typical: float, opponent: str
) -> None:
    q_taken, q_allowed = taken["shotQuality"].mean(), allowed["shotQuality"].mean()
    st.metric(
        "Quality of shots taken",
        pct(q_taken),
        _vs_typical(q_taken, typical),
        help="Mean P(make) of the team's attempts, by SkillCorner's shot quality, "
        "against the mean over every shot in the ten tracked games.",
    )
    st.metric(
        "Quality of shots allowed",
        pct(q_allowed),
        _vs_typical(q_allowed, typical),
        delta_color="inverse",
        help=f"The same for {opponent}'s attempts against this team. Lower is better.",
    )
    for label, df, color in (
        ("Points over expectation, for", taken, "normal"),
        ("Points over expectation, against", allowed, "inverse"),
    ):
        scored, expected = _points(df)
        st.metric(
            label,
            f"{scored - expected:+.1f}",
            f"{scored} scored · {expected:.1f} expected",
            delta_color="off",
            help="Field-goal points scored minus the points the shots' quality expected: "
            "P(make) times 2 or 3. Free throws are left out. Positive: made more than the "
            "looks were worth.",
        )
    st.caption(f"{taken.height} attempts taken · {allowed.height} allowed")


def _vs_typical(value: float | None, typical: float) -> str | None:
    if value is None:
        return None
    return f"{100 * (value - typical):+.0f} pts vs typical {pct(typical)}"


def _points(df: pl.DataFrame) -> tuple[int, float]:
    scored = int(df["points"].sum())
    expected = float((df["shotQuality"] * (2 + df["three"].cast(pl.Int8))).sum())
    return scored, expected


# ----------------------------------------------------------------- shot chart


def shot_chart(df: pl.DataFrame) -> go.Figure:
    """Half court, one marker per attempt: filled made, open missed, colour the
    shot quality on `QUALITY_RANGE`."""
    fig = court.half_court()
    fig.update_layout(
        coloraxis={
            "colorscale": palette.QUALITY_SCALE,
            "cmin": QUALITY_RANGE[0],
            "cmax": QUALITY_RANGE[1],
            "colorbar": {
                "title": {"text": "shot quality", "side": "right"},
                "tickformat": ".0%",
                "thickness": 10,
                "len": 0.45,
                "y": 0.72,
                "x": 1.0,
                "outlinewidth": 0,
                "tickfont": {"color": palette.INK_SECONDARY},
            },
        }
    )
    for made, symbol in ((True, "circle"), (False, "circle-open")):
        part = df.filter(pl.col("outcome") == made)
        u, v = court.to_half(part["x"].to_numpy(), part["y"].to_numpy())
        quality = part["shotQuality"].to_numpy()
        marker = {"size": MARKER, "symbol": symbol}
        if made:
            marker |= {
                "color": quality,
                "coloraxis": "coloraxis",
                "line": {"width": 1.5, "color": palette.SURFACE},
            }
        else:
            # An open symbol takes its outline from `marker.color`, which cannot
            # read the colour axis: colour it from the same ramp in Python.
            marker |= {
                "color": palette.quality_colors(quality.tolist(), *QUALITY_RANGE),
                "line": {"width": 2.5},
            }
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="markers",
                marker=marker,
                name="made" if made else "missed",
                showlegend=False,
                customdata=np.column_stack(
                    [
                        part["shotId"].to_numpy(),
                        part["shooterName"].fill_null("").to_numpy(),
                        part["period"].to_numpy(),
                        [clock(c) for c in part["gameClock"].to_list()],
                        part["points"].to_numpy(),
                        quality,
                    ]
                )
                if part.height
                else None,
                hovertemplate="<b>%{customdata[1]}</b><br>Q%{customdata[2]} %{customdata[3]}<br>"
                "quality %{customdata[5]:.0%} · "
                + ("made, %{customdata[4]} pts" if made else "missed")
                + "<extra></extra>",
            )
        )
    for name, symbol in (("made", "circle"), ("missed", "circle-open")):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                showlegend=True,
                hoverinfo="skip",
                marker={
                    "size": MARKER,
                    "symbol": symbol,
                    "color": palette.MUTED,
                    "line": {"width": 2.5, "color": palette.MUTED},
                },
            )
        )
    fig.update_layout(height=560)
    return fig


def _selected(event, df: pl.DataFrame) -> str | None:
    """The `shotId` of a clicked marker, from the selection event, or None."""
    try:
        points = event.selection.points
    except AttributeError:
        return None
    if not points:
        return None
    p = points[0]
    if custom := p.get("customdata"):
        return str(custom[0])
    # Traces 0 and 1 are made and missed, in that order, over the same `df`.
    made = p.get("curve_number") == 0
    part = df.filter(pl.col("outcome") == made)
    i = p.get("point_index", p.get("point_number"))
    return part["shotId"][i] if i is not None and i < part.height else None


def _table(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("period", "gameClock", descending=[False, True]).select(
        quarter=pl.col("period"),
        clock=pl.col("gameClock").map_elements(clock, return_dtype=pl.String),
        shooter="shooterName",
        zone="zone",
        type="shotType",
        result=pl.when("outcome").then(pl.lit("made")).otherwise(pl.lit("missed")),
        points="points",
        quality=(100 * pl.col("shotQuality")).round(0),
        ours=(100 * pl.col("xfg")).round(0),
        defender_ft=pl.col("closestDist").round(1),
    )


# --------------------------------------------------------------- quarter line


def _period_label(p: int) -> str:
    return f"Q{p}" if p <= 4 else f"OT{p - 4}" if p > 5 else "OT"


def quarter_line(quarters: pl.DataFrame, game_id: int, team_id: int) -> go.Figure:
    """Quality taken against quality allowed, per period, on the ten-game band."""
    mine = quarters.filter(
        pl.col("gameId") == game_id, pl.col("teamId") == team_id
    ).sort("period")
    band = (
        quarters.group_by("period")
        .agg(
            lo=pl.col("taken").quantile(0.25),
            hi=pl.col("taken").quantile(0.75),
            typical=pl.col("typical").first(),
        )
        .sort("period")
        .filter(pl.col("period").is_in(mine["period"].implode()))
    )
    labels = [_period_label(p) for p in mine["period"].to_list()]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=band["hi"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=band["lo"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=palette.TYPICAL_BAND,
            name="typical range",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=labels,
            y=band["typical"],
            mode="lines",
            line={"width": 1.5, "color": palette.TYPICAL},
            name="typical",
            hovertemplate="typical %{y:.0%}<extra></extra>",
        )
    )
    for col, n, name, color in (
        ("taken", "takenShots", "taken", palette.US),
        ("allowed", "allowedShots", "allowed", palette.THEM),
    ):
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mine[col],
                mode="lines+markers",
                name=name,
                line={"width": 2, "color": color},
                marker={
                    "size": 9,
                    "color": color,
                    "line": {"width": 2, "color": palette.SURFACE},
                },
                customdata=mine[n].to_numpy(),
                hovertemplate=name + " %{y:.0%} · %{customdata} shots<extra></extra>",
            )
        )
    fig.update_layout(
        height=260,
        margin={"l": 40, "r": 10, "t": 10, "b": 30},
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        font={"family": palette.FONT, "color": palette.INK_SECONDARY},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "x": 0.0,
            "font": {"color": palette.INK_SECONDARY},
            "traceorder": "normal",
        },
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=palette.AXIS, fixedrange=True)
    fig.update_yaxes(
        tickformat=".0%",
        gridcolor=palette.GRID,
        zeroline=False,
        fixedrange=True,
        range=[0.25, 0.75],
        dtick=0.1,
    )
    return fig

"""Game view: both teams' shot quality and results, side by side."""

from __future__ import annotations

import base64
from html import escape
from math import isfinite
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock, pct

TEAM_LOGO_DIR = Path(__file__).resolve().parents[1] / "assets" / "team-logos"

#: Shot quality is drawn on a fixed scale so a colour means the same in every
#: game: P(make) from 0.2 to 0.8 spans the ramp, the rest clips.
QUALITY_RANGE = (0, 1)
MARKER = 12


def render(s: nav.State) -> None:
    games, shots = data.table("games"), data.table("shots")

    rows = games.sort("dateTime").to_dicts()
    ids = [r["gameId"] for r in rows]
    game_index = ids.index(s.game) if s.game in ids else 0
    game_id = ids[game_index]
    game = rows[game_index]
    previous, matchup, following, jump = st.columns(
        [1.2, 5, 1.2, 1.4], vertical_alignment="center"
    )
    if previous.button("← Previous", width="stretch"):
        nav.go(view="game", game=ids[(game_index - 1) % len(ids)], team=None, side=None)
    matchup.markdown(_matchup_scoreboard(game), unsafe_allow_html=True)
    if following.button("Next →", width="stretch"):
        nav.go(view="game", game=ids[(game_index + 1) % len(ids)], team=None, side=None)
    with jump.popover("Jump to game"):
        selected = st.selectbox(
            "Game",
            range(len(ids)),
            index=game_index,
            format_func=lambda i: data.game_label(rows[i]),
        )
        if selected != game_index:
            nav.go(view="game", game=ids[selected], team=None, side=None)

    teams = [
        (game["homeTeamId"], game["homeTeamName"]),
        (game["awayTeamId"], game["awayTeamName"]),
    ]
    nav.set_quietly(view="game", game=game_id, team=None, side=None)

    in_game = shots.filter(
        pl.col("gameId") == game_id, pl.col("shotQuality").is_not_null()
    )
    by_team = [
        (team_id, name, in_game.filter(pl.col("offTeamId") == team_id))
        for team_id, name in teams
    ]
    typical = shots["shotQuality"].mean()
    team_stats = {
        row["teamId"]: row
        for row in data.table("teamstats")
        .filter(pl.col("gameId") == game_id)
        .to_dicts()
    }

    players = data.table("players").filter(pl.col("gameId") == game_id)
    team_columns = st.columns(2, gap="medium", vertical_alignment="top")
    for i, (column, (team_id, name, attempts)) in enumerate(
        zip(team_columns, by_team, strict=True)
    ):
        with column:
            _team_heading(team_id, name)
            _numbers(attempts, typical)
            stats_key = f"team-stats-open-{game_id}-{team_id}"
            stats_open = st.session_state.get(stats_key, False)
            filter_column, stats_button_column = st.columns(
                [4, 1], vertical_alignment="center"
            )
            result_filter = filter_column.segmented_control(
                "Shot results",
                ("All", "Makes", "Misses"),
                default="All",
                key=f"shot-results-{game_id}-{team_id}",
                label_visibility="collapsed",
                width="content",
            )
            stats_button_column.button(
                "Stats −" if stats_open else "Stats +",
                key=f"team-stats-toggle-{game_id}-{team_id}",
                on_click=_toggle_game_context,
                args=(stats_key,),
                width="content",
            )
            chart_attempts = attempts
            if result_filter != "All":
                chart_attempts = attempts.filter(
                    pl.col("outcome") == (result_filter == "Makes")
                )
            fig = shot_chart(chart_attempts, show_scale=i == 1)
            # Remount Plotly when the panel changes the chart's container width.
            key = (
                f"shots-{game_id}-{team_id}-{stats_open}-"
                f"{st.session_state.get('nonce', 0)}"
            )
            if i == 0:
                grade_column, court_column = st.columns(
                    [1.15, 5], gap="small", vertical_alignment="top"
                )
            else:
                court_column, grade_column = st.columns(
                    [5, 1.15], gap="small", vertical_alignment="top"
                )
            grade_column.markdown(
                '<div class="player-grade-label">Top Player Grades Placeholder</div>',
                unsafe_allow_html=True,
            )
            grade_column.markdown(
                _player_leaderboard(
                    _placeholder_grades(
                        players.filter(pl.col("teamId") == team_id)
                    ).head(5)
                ),
                unsafe_allow_html=True,
            )

            with court_column:
                if stats_open:
                    chart_column, stats_column = st.columns(
                        [3.2, 1.35], gap="small", vertical_alignment="top"
                    )
                    with chart_column:
                        event = st.plotly_chart(
                            fig,
                            on_select="rerun",
                            selection_mode="points",
                            key=key,
                            config={"displayModeBar": False},
                            width="stretch",
                        )
                    with stats_column:
                        st.markdown(
                            '<div class="game-context-heading">'
                            f"{_team_logo(team_id, name, width=28)}<strong>Stats</strong>"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(
                            _game_context(team_stats[team_id]),
                            unsafe_allow_html=True,
                        )
                else:
                    event = st.plotly_chart(
                        fig,
                        on_select="rerun",
                        selection_mode="points",
                        key=key,
                        config={"displayModeBar": False},
                        width="stretch",
                    )
            if shot_id := _selected(event, chart_attempts):
                st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
                nav.go(
                    view="shot",
                    shot=shot_id,
                    game=game_id,
                    team=team_id,
                    side="taken",
                )


def _placeholder_grades(players: pl.DataFrame) -> pl.DataFrame:
    rows = [
        {
            "Jersey": row["jersey"],
            "Player": row["name"],
            "Grade": 6.0
            + ((int(row["gameId"]) * 17 + int(row["playerId"]) * 31) % 41) / 10,
        }
        for row in players.to_dicts()
    ]
    return (
        pl.DataFrame(
            rows, schema={"Jersey": pl.String, "Player": pl.String, "Grade": pl.Float64}
        )
        .sort(["Grade", "Player"], descending=[True, False])
        .with_row_index("Rank", offset=1)
    )


def _player_leaderboard(grades: pl.DataFrame) -> str:
    rows = []
    for row in grades.iter_rows(named=True):
        grade = row["Grade"]
        rows.append(
            '<li class="player-grade-row">'
            '<div class="player-grade-identity">'
            f'<span class="player-grade-jersey">#{escape(row["Jersey"])}</span>'
            f"<strong>{escape(row['Player'])}</strong>"
            "</div>"
            f'<strong class="player-grade-value">{grade:.1f}</strong>'
            "</li>"
        )
    return f'<ul class="player-leaderboard">{"".join(rows)}</ul>'


def _team_logo(team_id: int, name: str, *, width: int = 44) -> str:
    logo_path = TEAM_LOGO_DIR / f"{team_id}.png"
    if logo_path.is_file():
        encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        return (
            f'<img src="data:image/png;base64,{encoded}" width="{width}" '
            'alt="Team logo">'
        )
    initials = "".join(word[0] for word in name.split()[:2])
    return f'<span class="team-logo-fallback">{escape(initials)}</span>'


def _matchup_scoreboard(game: dict) -> str:
    home_score, away_score = game["homeScore"], game["awayScore"]
    home_class = " winning" if home_score > away_score else ""
    away_class = " winning" if away_score > home_score else ""
    home_name = escape(game["homeTeamName"])
    away_name = escape(game["awayTeamName"])
    home_logo = _team_logo(game["homeTeamId"], game["homeTeamName"], width=36)
    away_logo = _team_logo(game["awayTeamId"], game["awayTeamName"], width=36)
    return (
        '<div class="matchup-scoreboard">'
        '<div class="matchup-scoreboard-team">'
        '<div class="matchup-team-identity">'
        f"{home_logo}<span><small>HOME</small><strong>{home_name}</strong></span>"
        "</div>"
        f'<strong class="matchup-score{home_class}">{home_score}</strong>'
        "</div>"
        '<span class="matchup-score-separator">–</span>'
        '<div class="matchup-scoreboard-team matchup-away">'
        f'<strong class="matchup-score{away_class}">{away_score}</strong>'
        '<div class="matchup-team-identity">'
        f"<span><small>AWAY</small><strong>{away_name}</strong></span>{away_logo}"
        "</div></div></div>"
    )


def _team_heading(team_id: int, name: str) -> None:
    logo, heading = st.columns([1, 9], vertical_alignment="center")
    logo.markdown(_team_logo(team_id, name), unsafe_allow_html=True)
    heading.subheader(name)


def _toggle_game_context(key: str) -> None:
    st.session_state[key] = not st.session_state.get(key, False)


def _game_context(row: dict) -> str:
    metrics = (
        ("Field goal %", "fgPct", "fgm", "fga"),
        ("3P%", "fg3Pct", "fg3m", "fg3a"),
        ("At rim FG%", "rimPct", "rimFgm", "rimFga"),
        ("Midrange FG%", "midrangePct", "midrangeFgm", "midrangeFga"),
        ("Effective FG%", "efg", None, None),
        ("Turnover rate", "tovPct", None, None),
        ("Offensive rebound rate", "orbPct", None, None),
        ("Free throw rate", "ftRate", None, None),
    )

    cells = []
    for label, rate, made, attempts in metrics:
        sample = ""
        if made and attempts:
            sample = f"<small>{row[made]}/{row[attempts]}</small>"
        cells.append(
            '<div class="game-context-stat">'
            f"<small>{label}</small>"
            f"<strong>{_format_rate(row[rate])}</strong>"
            f"{sample}</div>"
        )
    return f'<div class="game-context-grid">{"".join(cells)}</div>'


def _format_rate(value: float | None) -> str:
    if value is None or not isfinite(value):
        return "—"
    return f"{100 * value:.1f}%"


# --------------------------------------------------------------------- numbers


def _numbers(df: pl.DataFrame, typical: float) -> None:
    quality = df["shotQuality"].mean()
    scored, expected = _points(df)
    c_quality, c_points = st.columns(2)
    c_quality.metric(
        "Mean shot quality",
        pct(quality),
        _vs_typical(quality, typical),
        delta_color="normal",
    )
    c_points.metric(
        "Points over expectation",
        f"{scored - expected:+.1f}",
        f"{scored} scored · {expected:.1f} expected",
        delta_color="normal",
    )


def _vs_typical(value: float | None, typical: float) -> str | None:
    if value is None:
        return None
    return f"{100 * (value - typical):+.0f} pts vs typical {pct(typical)}"


def _points(df: pl.DataFrame) -> tuple[int, float]:
    scored = int(df["points"].sum())
    expected = float((df["shotQuality"] * (2 + df["three"].cast(pl.Int8))).sum())
    return scored, expected


# ----------------------------------------------------------------- shot chart


def shot_chart(df: pl.DataFrame, *, show_scale: bool = True) -> go.Figure:
    """Half court, one marker per attempt: a dot for makes, X for misses."""
    fig = court.half_court()
    if show_scale:
        fig.update_layout(
            coloraxis={
                "colorscale": palette.QUALITY_SCALE,
                "cmin": QUALITY_RANGE[0],
                "cmax": QUALITY_RANGE[1],
                "colorbar": {
                    "title": {"text": "ShotQuality", "side": "right"},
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
    fig.update_layout(showlegend=False, height=520)
    for made, symbol in ((True, "circle"), (False, "x")):
        part = df.filter(pl.col("outcome") == made)
        u, v = court.to_half(part["x"].to_numpy(), part["y"].to_numpy())
        quality = part["shotQuality"].to_numpy()
        marker = {"size": MARKER, "symbol": symbol}
        if show_scale:
            marker |= {"color": quality, "coloraxis": "coloraxis"}
        else:
            marker["color"] = palette.quality_colors(quality.tolist(), *QUALITY_RANGE)
        if made:
            marker["line"] = {"width": 1.5, "color": palette.SURFACE}
        else:
            marker["line"] = {"width": 1.5, "color": palette.SURFACE}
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
                "Quality %{customdata[5]:.0%} · "
                + ("made, %{customdata[4]} pts" if made else "missed")
                + "<extra></extra>",
            )
        )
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

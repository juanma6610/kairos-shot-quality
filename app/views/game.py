"""Game view: both teams' shot quality and results, side by side."""

from __future__ import annotations

import base64
from datetime import datetime
from functools import partial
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
#: game: P(make) from 0 to 1 spans the ramp.
QUALITY_RANGE = (0, 1)
#: The shot charts' height in px; `style.py`'s `.stats-overlay` covers half of it.
CHART_HEIGHT = 600
#: The legend's ticks, in P(make).
QUALITY_TICKS = np.linspace(0.0, 1.0, 11)
MARKER = 12


def render(s: nav.State) -> None:
    games, shots = data.table("games"), data.table("shots")

    rows = games.sort("dateTime").to_dicts()
    ids = [r["gameId"] for r in rows]
    game_index = ids.index(s.game) if s.game in ids else 0
    game_id = ids[game_index]
    game = rows[game_index]
    _game_strip(rows, game_index)
    with st.container(key="game-banner"):
        st.markdown(_matchup_scoreboard(game), unsafe_allow_html=True)
        flow = _flow(game)
        st.plotly_chart(
            _flow_chart(flow, game),
            config={"displayModeBar": False},
            width="stretch",
            key=f"flow-{game_id}",
        )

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
    # The two teams either side of one shot-quality scale, so both charts get
    # the same width.
    left, middle, right = st.columns(
        [1, 0.09, 1], gap="small", vertical_alignment="center"
    )
    middle.markdown(_quality_legend(), unsafe_allow_html=True)
    for i, (column, (team_id, name, attempts)) in enumerate(
        zip((left, right), by_team, strict=True)
    ):
        with column:
            _numbers(attempts, typical, team_id, "home" if i == 0 else "away")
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
                "Close ✕" if stats_open else "Stats",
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
            fig = shot_chart(chart_attempts, team_id)
            key = f"shots-{game_id}-{team_id}-{st.session_state.get('nonce', 0)}"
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
                st.plotly_chart(
                    fig,
                    on_select=partial(
                        _navigate_to_shot,
                        key=key,
                        attempts=chart_attempts,
                        game_id=game_id,
                        team_id=team_id,
                    ),
                    selection_mode="points",
                    key=key,
                    config={"displayModeBar": False},
                    width="stretch",
                )
                if stats_open:  # a panel over the chart, not beside it
                    st.markdown(
                        '<div class="stats-overlay">'
                        '<div class="game-context-heading">'
                        f"{team_logo(team_id, name, width=28)}<strong>Stats</strong>"
                        "</div>"
                        f"{_game_context(team_stats[team_id])}</div>",
                        unsafe_allow_html=True,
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


def logo_uri(team_id: int | None) -> str | None:
    """The team's logo as a data URI, or None when there is no file for it."""
    path = TEAM_LOGO_DIR / f"{team_id}.png"
    if team_id is None or not path.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def court_logo(fig: go.Figure, team_id: int | None) -> None:
    """The team's logo at centre court, in the half of the centre circle on a
    `court.half_court`, faint so it reads as paint on the floor."""
    if (uri := logo_uri(team_id)) is None:
        return
    fig.add_layout_image(
        source=uri,
        xref="x",
        yref="y",
        x=0.0,
        y=-court.CIRCLE_RADIUS / 2,
        sizex=court.CIRCLE_RADIUS * 1.5,
        sizey=court.CIRCLE_RADIUS * 0.85,
        xanchor="center",
        yanchor="middle",
        opacity=0.55,
        layer="above",
    )


def team_logo(team_id: int, name: str, *, width: int = 44) -> str:
    if (uri := logo_uri(team_id)) is not None:
        return f'<img src="{uri}" width="{width}" alt="Team logo">'
    initials = "".join(word[0] for word in name.split()[:2])
    return f'<span class="team-logo-fallback">{escape(initials)}</span>'


def _game_strip(rows: list[dict], current: int) -> None:
    """Every game as a card in date order, the current one lit, with arrows
    either side that wrap. A card is HTML under an invisible button (`style.py`,
    `st-key-gamecard-`), so the whole card is the click target."""
    columns = st.columns(
        [0.45] + [1.0] * len(rows) + [0.45], gap="small", vertical_alignment="center"
    )

    def open_game(i: int) -> None:
        nav.go(view="game", game=rows[i % len(rows)]["gameId"], team=None, side=None)

    if columns[0].button("←", key="game-previous", width="stretch"):
        open_game(current - 1)
    if columns[-1].button("→", key="game-next", width="stretch"):
        open_game(current + 1)
    for i, (column, row) in enumerate(zip(columns[1:-1], rows, strict=True)):
        with column.container(key=f"gamecard-{row['gameId']}"):
            st.markdown(_game_card(row, lit=i == current), unsafe_allow_html=True)
            if st.button("Open", key=f"gamecard-open-{row['gameId']}") and i != current:
                open_game(i)


def _game_card(row: dict, *, lit: bool) -> str:
    """One game in the strip: its date, then each team's logo and score, the
    winner's in the highlight."""
    lines = []
    for side, other in (("home", "away"), ("away", "home")):
        won = row[f"{side}Score"] > row[f"{other}Score"]
        lines.append(
            '<div class="game-card-team">'
            f"{team_logo(row[f'{side}TeamId'], row[f'{side}TeamName'], width=20)}"
            f'<strong class="{"won" if won else ""}">{row[f"{side}Score"]}</strong>'
            "</div>"
        )
    when = datetime.fromisoformat(row["dateTime"]) if row.get("dateTime") else None
    date = f"{when.day} {when:%b}" if when else ""
    return (
        f'<div class="game-card{" lit" if lit else ""}">'
        f"<small>{escape(date)}</small>{''.join(lines)}</div>"
    )


# ----------------------------------------------------------------- game flow

#: Seconds in a quarter and in an overtime period.
_QUARTER, _OVERTIME = 600.0, 300.0


def _elapsed(period: pl.Expr, clock: pl.Expr) -> pl.Expr:
    """Game seconds elapsed at a period and its clock (time remaining)."""
    return (
        pl.when(period <= 4)
        .then((period.cast(pl.Float64) - 1) * _QUARTER + _QUARTER - clock)
        .otherwise(
            4 * _QUARTER + (period.cast(pl.Float64) - 5) * _OVERTIME + _OVERTIME - clock
        )
    )


def _flow(game: dict) -> pl.DataFrame:
    """The margin, home minus away, after every score: `minute` elapsed, `period`,
    `gameClock`, `margin`; starting at 0-0."""
    scored = (
        data.table("score")
        .filter(pl.col("gameId") == game["gameId"])
        .with_columns(seconds=_elapsed(pl.col("period"), pl.col("gameClock")))
        .sort("seconds", "endFrame")
        .with_columns(
            margin=pl.when(pl.col("offTeamId") == game["homeTeamId"])
            .then(pl.col("points"))
            .otherwise(-pl.col("points"))
            .cum_sum()
        )
        .select(
            minute=pl.col("seconds") / 60,
            period="period",
            gameClock="gameClock",
            margin="margin",
        )
    )
    start = pl.DataFrame(
        {"minute": [0.0], "period": [1], "gameClock": [_QUARTER], "margin": [0]},
        schema=scored.schema,
    )
    return pl.concat([start, scored])


def _flow_chart(flow: pl.DataFrame, game: dict) -> go.Figure:
    """The margin through the game, a step line: home's lead shaded above the
    middle in home's colour, away's below in away's, quarters marked. The
    scoreboard carries the same two colours, so it says which team is which."""
    end = max(40.0, float(flow["minute"].max()))
    minute = [*flow["minute"].to_list(), end]
    margin = [*flow["margin"].to_list(), flow["margin"][-1]]
    reach = max(5, max(abs(m) for m in margin)) + 2
    fig = go.Figure()
    for side, color, fill in (
        (1, palette.HOME, palette.HOME_FILL),
        (-1, palette.AWAY, palette.AWAY_FILL),
    ):
        fig.add_trace(
            go.Scatter(
                x=minute,
                y=[max(side * m, 0) * side for m in margin],
                mode="lines",
                line={"shape": "hv", "width": 0},
                fill="tozeroy",
                fillcolor=fill,
                hoverinfo="skip",
                showlegend=False,
            )
        )
    clocks = [
        f"Q{p} {clock(c)}" if p <= 4 else f"OT {clock(c)}"
        for p, c in zip(flow["period"], flow["gameClock"], strict=True)
    ]
    fig.add_trace(
        go.Scatter(
            x=minute,
            y=margin,
            mode="lines",
            line={"shape": "hv", "width": 1.6, "color": palette.INK_SECONDARY},
            customdata=[*clocks, clocks[-1]],
            hovertemplate="%{customdata}<br>margin %{y:+d}<extra></extra>",
            showlegend=False,
        )
    )
    periods = int(flow["period"].max())
    marks = [10.0 * q for q in range(1, 4)] + [40.0 + 5 * k for k in range(periods - 4)]
    for x in marks:
        fig.add_vline(x=x, line={"width": 1, "color": palette.AXIS, "dash": "dot"})
    starts = [0.0, 10.0, 20.0, 30.0] + [40.0 + 5 * k for k in range(periods - 4)]
    names = ["Q1", "Q2", "Q3", "Q4"] + ["OT"] * (periods - 4)
    for x, (lo, name) in enumerate(zip(starts, names, strict=True)):
        hi = starts[x + 1] if x + 1 < len(starts) else end
        fig.add_annotation(
            x=(lo + hi) / 2,
            y=-reach,
            yanchor="bottom",
            text=name,
            showarrow=False,
            font={"size": 10, "color": palette.MUTED, "family": palette.FONT},
        )
    fig.add_hline(y=0, line={"width": 1, "color": palette.AXIS})
    fig.update_xaxes(range=[0, end], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-reach, reach], visible=False, fixedrange=True)
    fig.update_layout(
        height=140,
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        hoverlabel={"bgcolor": palette.RAISED, "font": {"color": palette.INK}},
        dragmode=False,
    )
    return fig


def _matchup_scoreboard(game: dict) -> str:
    home_score, away_score = game["homeScore"], game["awayScore"]
    home_class = " winning" if home_score > away_score else ""
    away_class = " winning" if away_score > home_score else ""
    home_name = escape(game["homeTeamName"])
    away_name = escape(game["awayTeamName"])
    home_logo = team_logo(game["homeTeamId"], game["homeTeamName"], width=36)
    away_logo = team_logo(game["awayTeamId"], game["awayTeamName"], width=36)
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


def _toggle_game_context(key: str) -> None:
    st.session_state[key] = not st.session_state.get(key, False)


#: The ratings that open the stats panel: name, column, format, what it counts.
_RATINGS = (
    ("Offensive rating", "rating", "{:.1f}", "pts scored / 100 poss"),
    ("Defensive rating", "oppRating", "{:.1f}", "pts allowed / 100 poss"),
    ("Net rating", "net", "{:+.1f}", "offensive − defensive"),
    ("Pace", "pace", "{:.0f}", "possessions / 40 min"),
)


def _game_context(row: dict) -> str:
    ratings = [
        '<div class="game-context-stat game-context-rating">'
        f"<small>{label}</small>"
        f"<strong>{fmt.format(row[col]) if row[col] is not None else '–'}</strong>"
        f"<small>{unit}</small></div>"
        for label, col, fmt, unit in _RATINGS
    ]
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
    return f'<div class="game-context-grid">{"".join(ratings + cells)}</div>'


def _format_rate(value: float | None) -> str:
    if value is None or not isfinite(value):
        return "—"
    return f"{100 * value:.1f}%"


# --------------------------------------------------------------------- numbers


def _numbers(df: pl.DataFrame, typical: float, team_id: int, side: str) -> None:
    quality = df["shotQuality"].mean()
    scored, expected = _points(df)
    # Keyed so `style.py` can size these tiles without touching other views'.
    c_quality, c_points = st.container(key=f"team-numbers-{side}-{team_id}").columns(2)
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


def _quality_legend() -> str:
    """The shot-quality scale, upright: high at the top, as `QUALITY_RAMP`."""
    stops = ", ".join(reversed(palette.QUALITY_RAMP))
    ticks = "".join(f"<span>{pct(t)}</span>" for t in reversed(QUALITY_TICKS))
    return (
        '<div class="quality-legend">'
        '<div class="quality-legend-title">Shot quality</div>'
        '<div class="quality-legend-scale">'
        f'<div class="quality-legend-bar" style="background: linear-gradient({stops})"></div>'
        f'<div class="quality-legend-ticks">{ticks}</div>'
        "</div></div>"
    )


def shot_chart(df: pl.DataFrame, team_id: int | None = None) -> go.Figure:
    """Half court, one marker per attempt: a dot for makes, X for misses,
    coloured by shot quality on `QUALITY_RANGE` (the scale sits between the two
    teams' charts, not in either)."""
    fig = court.half_court()
    # Sized to the court's own shape (53.2 × 49.9 ft with its padding) at the
    # width its column usually has (~640 px), so the court fills the box
    # instead of leaving bands beside it; no legend, so no bottom margin.
    fig.update_layout(
        showlegend=False,
        height=CHART_HEIGHT,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    court_logo(fig, team_id)
    for made, symbol in ((True, "circle"), (False, "x")):
        part = df.filter(pl.col("outcome") == made)
        u, v = court.to_half(part["x"].to_numpy(), part["y"].to_numpy())
        quality = part["shotQuality"].to_numpy()
        marker = {
            "size": MARKER,
            "symbol": symbol,
            "color": palette.quality_colors(quality.tolist(), *QUALITY_RANGE),
        }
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


def _navigate_to_shot(
    *, key: str, attempts: pl.DataFrame, game_id: int, team_id: int
) -> None:
    shot_id = _selected(st.session_state[key], attempts)
    if shot_id is None:
        return
    st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
    nav.set_quietly(
        view="shot",
        shot=shot_id,
        game=game_id,
        team=team_id,
        side="taken",
    )

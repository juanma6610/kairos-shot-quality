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
#: The shot charts' height in px: the court's own shape (53.2 × 49.9 ft with its
#: padding) at the ~596 px its panel gives it in a 1920 px window, so no band is
#: left under it; narrower, the spare goes below (`constraintoward`). `style.py`'s
#: `.stats-overlay` covers its lower 340 px.
CHART_HEIGHT = 560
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
        window = st.session_state.get(_window_key(game_id))
        flow_key = f"flow-{game_id}-{st.session_state.get('flow-nonce', 0)}"
        st.plotly_chart(
            _flow_chart(flow, game, window),
            on_select=partial(_pick_window, key=flow_key, game_id=game_id),
            selection_mode="box",
            config={"displayModeBar": False},
            width="stretch",
            key=flow_key,
        )
        _quarters(int(flow["period"].max()), game_id, window)

    teams = [
        (game["homeTeamId"], game["homeTeamName"]),
        (game["awayTeamId"], game["awayTeamName"]),
    ]
    nav.set_quietly(view="game", game=game_id, team=None, side=None)

    in_game = shots.filter(
        pl.col("gameId") == game_id, pl.col("shotQuality").is_not_null()
    )
    in_window = in_game
    if window is not None:
        minute = _elapsed(pl.col("period"), pl.col("gameClock")) / 60
        in_window = in_game.filter(minute.is_between(*window))
    # Tiles and charts alike show the momentum chart's window, if one is picked.
    by_team = [
        (team_id, name, in_window.filter(pl.col("offTeamId") == team_id))
        for team_id, name in teams
    ]
    typical = shots["shotQuality"].mean()
    team_stats = {
        row["teamId"]: row
        for row in data.table("teamstats")
        .filter(pl.col("gameId") == game_id)
        .to_dicts()
    }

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
            _team_shots(i == 0, game_id, team_id, name, attempts, window, team_stats)


@st.fragment
def _team_shots(
    list_left: bool,
    game_id: int,
    team_id: int,
    name: str,
    attempts: pl.DataFrame,
    window: tuple[float, float] | None,
    team_stats: dict,
) -> None:
    """One team's shooters beside its shot chart, the list on the outer side.
    Clicking a shooter shows only their shots; again, everyone's. A fragment,
    so its own clicks (a shooter, the tabs, team stats) rerun only it; the time
    window's chip and a shot clicked change the rest of the page, so those
    rerun the whole app."""
    if st.session_state.pop("shot-picked", False):  # set by `_navigate_to_shot`
        st.rerun()
    pick_key = f"shooter-{game_id}-{team_id}"
    shooter = st.session_state.get(pick_key)
    widths = [1.5, 5] if list_left else [5, 1.5]
    columns = st.columns(widths, gap="small", vertical_alignment="top")
    list_column, court_column = columns if list_left else columns[::-1]
    shooters = _shooters(attempts, game_id)
    with list_column:
        _shooter_list(shooters, game_id, team_id, pick_key, shooter)
    with court_column:
        picked = (
            shooters.filter(pl.col("playerId") == shooter)
            if shooter is not None
            else shooters.head(0)
        )
        _shot_panel(
            game_id,
            team_id,
            name,
            attempts,
            window,
            team_stats,
            pick_key,
            picked.row(0, named=True) if picked.height else None,
        )


def _pick_shooter(key: str, player_id: int | None) -> None:
    """Show only `player_id`'s shots; picking the one shown shows everyone's."""
    st.session_state[key] = (
        None if st.session_state.get(key) == player_id else player_id
    )


def _shot_panel(
    game_id: int,
    team_id: int,
    name: str,
    attempts: pl.DataFrame,
    window: tuple[float, float] | None,
    team_stats: dict,
    pick_key: str,
    shooter: dict | None,
) -> None:
    """One team's shot chart in its panel: the Makes / Misses tabs, the time
    window's and the picked shooter's chips and the team stats button as its
    header, the court under them."""
    stats_key = f"team-stats-open-{game_id}-{team_id}"
    stats_open = st.session_state.get(stats_key, False)
    key = f"shots-{game_id}-{team_id}-{st.session_state.get('nonce', 0)}"
    # Its controls as a header row (`style.py`,
    # `st-key-shot-panel-`), the court straight under them.
    with st.container(key=f"shot-panel-{team_id}"):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            with st.container(horizontal=True, vertical_alignment="center"):
                result_filter = st.segmented_control(
                    "Shot results",
                    ("All", "Makes", "Misses"),
                    default="All",
                    key=f"shot-results-{game_id}-{team_id}",
                    label_visibility="collapsed",
                    width="content",
                )
                if window is not None and st.button(  # its ✕ drawn by `style.py`
                    _window_label(*window),
                    key=f"chip-window-{game_id}-{team_id}",
                    width="content",
                ):
                    _clear_window(game_id)
                    st.rerun()  # the whole page: tiles, both charts, the momentum chart
                if shooter is not None:
                    st.button(
                        f"#{shooter['jersey'] or ''} {_surname(shooter['name'])}",
                        key=f"chip-shooter-{game_id}-{team_id}",
                        on_click=_pick_shooter,
                        args=(pick_key, None),
                        width="content",
                    )
            st.button(
                "Team stats",  # its › or ✕ is drawn by `style.py`, larger
                key=f"stats-link-{'hide' if stats_open else 'show'}"
                f"-{game_id}-{team_id}",
                on_click=_toggle_game_context,
                args=(stats_key,),
                width="content",
            )
        chart_attempts = attempts
        if shooter is not None:
            chart_attempts = chart_attempts.filter(
                pl.col("shooterId") == shooter["playerId"]
            )
        if result_filter != "All":
            chart_attempts = chart_attempts.filter(
                pl.col("outcome") == (result_filter == "Makes")
            )
        st.plotly_chart(
            shot_chart(chart_attempts, team_id),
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


def _shooters(attempts: pl.DataFrame, game_id: int) -> pl.DataFrame:
    """Each player's shooting in `attempts` (this game, in the momentum chart's
    window if one is picked): `made`, `shots`, `quality` (mean shot quality of
    their looks) and `over` (points over expectation, as the tiles, so the
    players add up to the team's). What happened, not a rating: one game is too
    few shots to grade anyone. Most shots first."""
    expected = pl.col("shotQuality") * (2 + pl.col("three").cast(pl.Int8))
    return (
        attempts.group_by(playerId="shooterId")
        .agg(
            shots=pl.len(),
            made=pl.col("outcome").sum(),
            quality=pl.col("shotQuality").mean(),
            over=pl.col("points").sum() - expected.sum(),
        )
        .join(
            data.table("players")
            .filter(pl.col("gameId") == game_id)
            .select("playerId", "jersey", "name"),
            on="playerId",
            how="left",
        )
        .sort("shots", "made", descending=True)
    )


def _surname(name: str | None) -> str:
    return name.split()[-1] if name else ""


def _shooter_list(
    shooters: pl.DataFrame,
    game_id: int,
    team_id: int,
    pick_key: str,
    picked: int | None,
) -> None:
    """The shooters as rows (`_shooter_row`), each under an invisible button
    (`style.py`, `st-key-srow-`), so the whole row picks the shooter."""
    st.markdown(
        '<div class="player-grade-head"><span>Game</span><span>FG</span>'
        "<span>Quality</span><span>POE</span></div>",
        unsafe_allow_html=True,
    )
    for r in shooters.iter_rows(named=True):
        lit = r["playerId"] == picked
        with st.container(
            key=f"srow-{'on' if lit else 'off'}-{game_id}-{team_id}-{r['playerId']}",
            gap=None,
        ):
            st.markdown(_shooter_row(r, lit=lit), unsafe_allow_html=True)
            st.button(
                f"Show only {_surname(r['name'])}'s shots",
                key=f"spick-{game_id}-{team_id}-{r['playerId']}",
                on_click=_pick_shooter,
                args=(pick_key, r["playerId"]),
            )


def _shooter_row(r: dict, *, lit: bool) -> str:
    """One shooter's game: jersey and surname, then made / attempted, the mean
    quality of their looks and points over expectation, coloured by sign."""
    sign = "up" if r["over"] >= 0 else "down"
    return (
        f'<div class="player-grade-row{" lit" if lit else ""}">'
        '<div class="player-grade-identity">'
        f'<span class="player-grade-jersey">#{escape(r["jersey"] or "")}</span>'
        f"<strong>{escape(_surname(r['name']))}</strong>"
        "</div>"
        f'<strong class="player-grade-value">{r["made"]}/{r["shots"]}</strong>'
        f'<strong class="player-grade-value">{pct(r["quality"])}</strong>'
        f'<strong class="player-grade-value {sign}">{r["over"]:+.1f}</strong>'
        "</div>"
    )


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
        return f'<img src="{uri}" width="{width}" alt="Team logo" draggable="false">'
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
            if (
                st.button("Open", key=f"gamecard-open-{row['gameId']}", width="stretch")
                and i != current
            ):
                open_game(i)


def _game_card(row: dict, *, lit: bool) -> str:
    """One game in the strip: its date, then each team's logo and score, the
    winner's in the highlight."""
    lines = []
    for side, other in (("home", "away"), ("away", "home")):
        won = row[f"{side}Score"] > row[f"{other}Score"]
        lines.append(
            '<div class="game-card-team">'
            f"{team_logo(row[f'{side}TeamId'], row[f'{side}TeamName'], width=16)}"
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
#: Minutes between the momentum chart's hover and click targets: 3 s of game.
_TICK = 0.05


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


def _lead(margin: int, game: dict) -> str:
    """Who leads, in their colour: "BAXI Manresa by 5", or "Tied"."""
    if margin == 0:
        return "Tied"
    home = margin > 0
    name = escape(game["homeTeamName" if home else "awayTeamName"])
    color = palette.HOME if home else palette.AWAY
    return f"<span style='color:{color}'>{name} by {abs(margin)}</span>"


def _flow_chart(
    flow: pl.DataFrame, game: dict, window: tuple[float, float] | None = None
) -> go.Figure:
    """The margin through the game, a step line: home's lead shaded above the
    middle in home's colour, away's below in away's, quarters marked. The
    scoreboard carries the same two colours, so it says which team is which.
    Drag across a stretch to pick the shot charts' `window` (minutes elapsed;
    `_quarters` picks a whole one); outside it the chart is dimmed."""
    end = _period_span(int(flow["period"].max()))[1]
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
    fig.add_trace(
        go.Scatter(
            x=minute,
            y=margin,
            mode="lines",
            line={"shape": "hv", "width": 1.6, "color": palette.INK_SECONDARY},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    # What hover lands on: an invisible point every `_TICK` minutes, so it reads
    # the time under the cursor, not the nearest score.
    ticks = np.arange(0.0, end, _TICK)
    at = np.searchsorted(np.asarray(minute), ticks, side="right") - 1
    fig.add_trace(
        go.Scatter(
            x=ticks,
            y=np.asarray(margin)[at],
            mode="markers",
            marker={"size": 8, "opacity": 0},
            selected={"marker": {"opacity": 0}},
            unselected={"marker": {"opacity": 0}},
            customdata=[_clock_at(t) for t in ticks],
            text=[_lead(int(m), game) for m in np.asarray(margin)[at]],
            hovertemplate="<b>%{customdata}</b> · %{text}<br>"
            f"<span style='color:{palette.MUTED};font-size:10px'>"
            "drag across to filter shots</span><extra></extra>",
            meta="inert",  # dragged, not clicked: no pointer (`style.py`)
            showlegend=False,
        )
    )
    periods = int(flow["period"].max())
    marks = [10.0 * q for q in range(1, 4)] + [40.0 + 5 * k for k in range(periods - 4)]
    for x in marks:
        fig.add_vline(x=x, line={"width": 1, "color": palette.AXIS, "dash": "dot"})
    if window is not None:
        for lo, hi in ((0.0, window[0]), (window[1], end)):
            if hi > lo:
                fig.add_vrect(
                    x0=lo,
                    x1=hi,
                    fillcolor=palette.SURFACE,
                    opacity=0.75,
                    line_width=0,
                    layer="above",
                )
    fig.add_hline(y=0, line={"width": 1, "color": palette.AXIS})
    fig.update_xaxes(range=[0, end], visible=False, fixedrange=True)
    fig.update_yaxes(range=[-reach, reach], visible=False, fixedrange=True)
    fig.update_layout(
        height=68,
        margin={"l": 8, "r": 8, "t": 4, "b": 4},
        plot_bgcolor=palette.SURFACE,
        paper_bgcolor=palette.SURFACE,
        hoverlabel={"bgcolor": palette.RAISED, "font": {"color": palette.INK}},
        # Hover reads the time under the cursor; a drag brushes time only.
        hovermode="x",
        dragmode="select",
        selectdirection="h",
        # The drag in the app's green, not Plotly's white.
        newselection={"line": {"color": palette.US, "width": 1.5, "dash": "solid"}},
        activeselection={"fillcolor": palette.US, "opacity": 0.15},
    )
    return fig


# ------------------------------------------------------------- time window


def _window_key(game_id: int) -> str:
    """Session key of the game's shot-chart window, `(start, end)` in minutes."""
    return f"window-{game_id}"


def _period_at(minute: float) -> int:
    """The period a minute elapsed falls in; its last instant counts as its own."""
    if minute < 4 * _QUARTER / 60:
        return int(minute // (_QUARTER / 60)) + 1
    return 5 + int((minute - 4 * _QUARTER / 60) // (_OVERTIME / 60))


def _period_span(period: int) -> tuple[float, float]:
    """A period's first and last minute elapsed."""
    if period <= 4:
        return (period - 1) * _QUARTER / 60, period * _QUARTER / 60
    start = 4 * _QUARTER / 60 + (period - 5) * _OVERTIME / 60
    return start, start + _OVERTIME / 60


def _period_name(period: int) -> str:
    return f"Q{period}" if period <= 4 else "OT" if period == 5 else f"OT{period - 4}"


def _clock_at(minute: float) -> str:
    """A minute elapsed as the broadcast shows it: `Q3 4:12`."""
    period = _period_at(minute)
    if minute == _period_span(period)[0] and period > 1:
        period -= 1  # the buzzer: 0:00 of the period before, not 10:00 of this
    return f"{_period_name(period)} {clock(60 * (_period_span(period)[1] - minute))}"


def _window_label(lo: float, hi: float) -> str:
    """`Q3` for a whole period, else `Q3 4:12 – Q4 9:30`."""
    period = _period_at(lo)
    if (lo, hi) == _period_span(period):
        return _period_name(period)
    return f"{_clock_at(lo)} – {_clock_at(hi)}"


def _pick_window(*, key: str, game_id: int) -> None:
    """A drag across the momentum chart to the window it covers. The chart is
    redrawn under a new key, so Plotly's own selection box gives way to the
    dimming `_flow_chart` draws."""
    box = st.session_state[key].selection.get("box")
    if not box:
        return
    xs = box[0]["x"]
    if max(xs) - min(xs) >= 0.1:  # not a stray drag of a few pixels
        _set_window(game_id, (max(0.0, min(xs)), max(xs)))


def _set_window(game_id: int, window: tuple[float, float] | None) -> None:
    """Show `window`; the one already shown clears instead."""
    state = _window_key(game_id)
    st.session_state[state] = None if st.session_state.get(state) == window else window
    st.session_state["flow-nonce"] = st.session_state.get("flow-nonce", 0) + 1


def _quarters(periods: int, game_id: int, window: tuple[float, float] | None) -> None:
    """The quarter names under the momentum chart, each as wide as its quarter
    there: click one to show only its shots, again to show the game. The one
    shown is lit (`style.py`, `st-key-quarter-on-`)."""
    spans = [_period_span(p) for p in range(1, periods + 1)]
    columns = st.columns([hi - lo for lo, hi in spans], gap=None)
    for period, (column, span) in enumerate(zip(columns, spans, strict=True), 1):
        state = "on" if window == span else "off"
        column.button(
            _period_name(period),
            key=f"quarter-{state}-{game_id}-{period}",
            on_click=_set_window,
            args=(game_id, span),
            width="stretch",
        )


def _clear_window(game_id: int) -> None:
    _set_window(game_id, None)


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
        ("Off. rebound rate", "orbPct", None, None),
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
        help="**Mean shot quality**\n\nThe chance an average shooter makes "
        "the look. This is the team's average look, against the average over all games.",
    )
    # The badge reads "56 FG pts · 68.1 expected", which has no sign for
    # Streamlit to colour by, so the colour and arrow follow the value itself.
    over = scored - expected
    c_points.metric(
        "Points over expectation",
        f"{over:+.1f}",
        f"{scored} FG pts · {expected:.1f} expected",
        delta_color="green" if over >= 0 else "red",
        delta_arrow="up" if over >= 0 else "down",
        help="**Points over expectation**\n\nField-goal points scored minus "
        "what those looks are worth on "
        "average (quality × 2 or 3). Positive: the team made more than its "
        "shots deserved. Free throws are left out.",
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
        "</div>"
        '<div class="quality-legend-key"><span>● made</span><span>✕ missed</span>'
        "<em>Click a shot to analyse it</em></div></div>"
    )


def shot_chart(df: pl.DataFrame, team_id: int | None = None) -> go.Figure:
    """Half court, one marker per attempt: a dot for makes, X for misses,
    coloured by shot quality on `QUALITY_RANGE` (the scale sits between the two
    teams' charts, not in either)."""
    fig = court.half_court()
    # Sized to the court's shape (`CHART_HEIGHT`); no legend, so no bottom margin.
    fig.update_layout(
        showlegend=False,
        height=CHART_HEIGHT,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
    )
    # When the column is narrower than that, the spare height goes below the
    # court, not between it and the controls above.
    fig.update_yaxes(constraintoward="top")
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
    st.session_state["shot-picked"] = True  # `_shot_panel` reruns the app
    nav.set_quietly(
        view="shot",
        shot=shot_id,
        game=game_id,
        team=team_id,
        side="taken",
    )

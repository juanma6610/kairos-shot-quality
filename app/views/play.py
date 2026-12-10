"""Play view: what did the offence run, and what did the defence do?

The unit is SkillCorner's *chance*, the play a coach means: it ends at the shot
or turnover, and a putback starts a new one. (A possession survives an
offensive rebound, so it can hold two plays.) One figure: the chance replayed
on the full court, with aligned event, phase and alignment lanes underneath.
Clicking a lane seeks the replay; the slider scrubs and one Play/Pause toggle
controls the animation. Beside it labels, not numbers; then the plays most like it, each a click away.
"""

from __future__ import annotations

from functools import partial
from html import escape

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock
from app.views.game import team_logo
from app.views.shot import describe, result_badge
from kairoskit.court import FIBA, is_three
from kairoskit.models.control import PASS_SPEED, Control
from kairoskit.models.space import LANE_OPEN_DISTANCE

#: Playback: every second tracking frame, so 80 ms a step.
FRAME_MS = 80
#: Seconds of trail behind each player, and the playback rate the frames hold.
TRAIL_SECONDS = 1.0
_PLAYBACK_HZ = 12.5
_TRACKING_HZ = 25
MARKER, BALL = 22, 7
#: Furthest the ball is drawn from the player holding it, in ft: about the
#: disc's edge at the replay's scale.
_BALL_REACH = 1.3
#: Fastest the drawn ball moves, in ft/s: 1.5x the median pass (`PASS_SPEED`).
#: Back-to-back touches can hand the ball from one player to another between
#: two playback frames with no flight between (309 times in ten games, 103 over
#: 10 ft); capped, it flies there over a few frames instead of teleporting.
#: Passes, shots and dribbles stay under it.
_BALL_MAX_SPEED = 1.5 * PASS_SPEED
#: The shadow under each disc, in ft down and to the right.
SHADOW_OFFSET = 0.35
#: The scoreboard above the court and the phase box below it: their height in
#: ft, the gap to the court, and the half-widths of the board's three blocks and
#: of the box.
BOARD_HEIGHT, BOARD_GAP = 5.5, 0.8
BOARD_CLOCK, BOARD_TEAM, PHASE_HALF = 8.0, 14.0, 30.0
#: The width of each team's score beside the clock.
_BOARD_SCORE = 6.0
#: Court traces each animation frame replaces: court control ×2, passing lanes,
#: trails ×2, matchups, shadows, players, screens, ball trail, ball, scoreboard
#: text, phase text, strip cursor. The optional layers stay in every frame, empty
#: when switched off, so the count never changes.
_N_ANIMATED = 14
#: The optional layers a coach can switch on over the replay.
LAYERS = ("Passing lanes", "Court control")
#: An open lane's funnel is this wide either side at the receiver, as on the
#: Shot view: the reach within which `Space.passing_lanes` puts a defender in it.
FUNNEL_HALF = LANE_OPEN_DISTANCE
#: Screens ship as a single frame. One is drawn, and its players lit, while the
#: screener stands set: slower than `SET_SPEED` ft/s (smoothed over 3 steps),
#: the run holding the slowest step within `_SET_BEFORE` / `_SET_AFTER` tracking
#: frames (0.4 s) of the event's frame, and no further from it: uncapped, sets ran
#: to 3 s and the bar lingered. Screeners move at a median 4.4 ft/s on the frame
#: itself (they slide in; tracking jitters); at 4 ft/s a set is found on 80% of
#: screens (4 games), the rest never stop and get `_SET_FALLBACK` frames each side.
SET_SPEED = 4.0
_SET_BEFORE, _SET_AFTER, _SET_FALLBACK = 10, 10, 10
_SCREEN_TYPES = ("pick", "off_ball_screen")
#: The bar sits this far in front of the screener, this long each side, in ft.
#: Halfway to the defender when closer than twice the offset: the screened
#: defender is a median 3.8 ft from the screener, under 3 ft on a quarter of picks.
SCREEN_OFFSET, SCREEN_HALF = 2.2, 1.8
#: On the floor the ball grows this many px per ft of `ballZ`, so a dribble
#: bounces, up to `DRIBBLE_TOP` ft (dribbles peak near 4); in flight (a shot or
#: pass) it keeps one size and leaves a trail instead.
BALL_GROW, DRIBBLE_TOP = 1.0, 5.0
#: The scrubber's overhang each side, as a share of the plot's width: Plotly's
#: 10 px step inset on a plot about 900 px wide.
_SLIDER_INSET = 0.011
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
#: The strip's lanes on its y axis.
_LANE_EVENTS, _LANE_PHASE, _LANE_ALIGN = 2.5, 1.5, 0.5
#: The pressure lane: `_PRESSURE_FLOOR` at its foot, 1 at its foot +
#: `_PRESSURE_SPAN`. Pressure on the handler sits at 0.61-0.77 (quartiles, one
#: game) and rarely below 0.4, so from 0 the line would look flat.
_LANE_PRESSURE, _PRESSURE_SPAN, _PRESSURE_FLOOR = 3.3, 0.9, 0.4
_LANE_TOP = _LANE_PRESSURE + _PRESSURE_SPAN + 0.1

#: Timeline events: the actions an offence runs, labelled; the outcomes, marked;
#: the passes that set up the shot (the assist and the pass before, as on the
#: Shot view) labelled in the ball's colour; the rest (other passes, closeouts,
#: free throws) as quiet dots.
_ACTIONS = ("pick", "handoff", "off_ball_screen", "drive", "post", "isolation")
_OUTCOMES = ("shot", "turnover", "foul", "rebound", "timeout")
_PRETTY = {"off_ball_screen": "screen", "free_throw": "free throw"}
#: Phases, in order, each a step of one ramp.
_PHASES = ("transition", "advance", "set", "late", "finish")
_PHASE_FILL = palette.PHASE_FILL
#: Shown names where they differ from `Playbook`'s: from the shot on, the play
#: is the fight for the rebound.
_PHASE_NAME = {"finish": "rebound"}
_ALIGNED, _UNSTRUCTURED = palette.ALIGNED, palette.UNSTRUCTURED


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
    events = _events(chance)
    shots = data.table("shots").filter(pl.col("chanceId") == chance["chanceId"])
    shot = (
        shots.sort("startFrame").row(-1, named=True) if not shots.is_empty() else None
    )

    c_title, c_switch = st.columns([8, 1.4], vertical_alignment="center")
    with c_switch:
        nav.switcher(
            "play",
            game=chance["gameId"],
            team=chance["offTeamId"],
            shot=s.shot or (shot["shotId"] if shot else None),
            chance=chance["chanceId"],
        )
    c_title.markdown(
        _play_title(chance, events, shot, off, dfn),
        unsafe_allow_html=True,
    )

    frames = _frames(chance)
    c_court, c_panel = st.columns([3, 1])
    # The layer switches and the replay share one box (style: `st-key-replay-box`);
    # the switches sit in the empty band left of the court, over the ▶ / ❚❚ buttons
    # (`st-key-replay-layers`).
    with c_court, st.container(key="replay-box", gap=None):
        with st.container(key="replay-layers", gap="small"):
            layers = [
                layer
                for layer in LAYERS
                if st.toggle(layer, key=f"layer-{layer.lower().replace(' ', '-')}")
            ]
        step_frames = np.sort(frames["frameIdx"].unique().to_numpy())
        position_key = f"replay-position-{chance['chanceId']}"
        version_key = f"replay-version-{chance['chanceId']}"
        start_at = int(st.session_state.get(position_key, 0))
        version = int(st.session_state.get(version_key, 0))
        key = f"replay-{chance['chanceId']}-{version}"
        st.plotly_chart(
            _cached_replay(
                chance["chanceId"],
                start_at=start_at,
                lanes="Passing lanes" in layers,
                control="Court control" in layers,
            ),
            on_select=partial(
                _seek_replay,
                key=key,
                chance=chance,
                step_frames=step_frames,
                position_key=position_key,
                version_key=version_key,
            ),
            selection_mode="points",
            key=key,
            config={"displayModeBar": False},
            width="stretch",
        )
    with c_panel:
        _panel(frames, events, chance, chances)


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
    """The chance's events in order, with `seconds` into the play, `label` in
    plain words (the data ships camelCase: `stepUp` → `step up`), the second
    participant's `partnerName`, and `key`: "assist" or "pass" on the passes that
    set up a shot of the chance (`_key_passes`), else null."""
    names = (
        data.table("players")
        .filter(pl.col("gameId") == chance["gameId"])
        .select(partnerId="playerId", partnerName="name")
    )
    return (
        data.table("timeline")
        .filter(pl.col("chanceId") == chance["chanceId"])
        .join(names, on="partnerId", how="left")
        .join(_key_passes(chance), on=["type", "startFrame", "playerId"], how="left")
        .with_columns(
            seconds=(pl.col("startFrame") - chance["startFrame"]) / _TRACKING_HZ,
            pretty=pl.coalesce("key", pl.col("type").replace(_PRETTY)),
            label=pl.col("label")
            .str.replace_all(r"([a-z])([A-Z])", "$1 $2")
            .str.to_lowercase(),
        )
        .sort("startFrame", "type")
    )


def _key_passes(chance: dict) -> pl.DataFrame:
    """The assisting pass and the pass before it for each shot of the chance, from
    the `story` table: `type`, `startFrame`, `playerId` (the passer), `key`."""
    shot_ids = data.table("shots").filter(pl.col("chanceId") == chance["chanceId"])[
        "shotId"
    ]
    story = data.table("story").filter(pl.col("shotId").is_in(shot_ids.implode()))
    rows = pl.concat(
        [
            story.select(
                startFrame="assistStart", playerId="assisterId", key=pl.lit("assist")
            ),
            story.select(
                startFrame="beforeStart", playerId="secondId", key=pl.lit("pass")
            ),
        ]
    ).drop_nulls()
    return rows.select(
        type=pl.lit("pass"),
        startFrame=pl.col("startFrame").cast(pl.Int32),
        playerId=pl.col("playerId").cast(pl.Int32),
        key="key",
    ).unique(["startFrame", "playerId"])


def _play_title(
    chance: dict, events: pl.DataFrame, shot: dict | None, off: str, dfn: str
) -> str:
    """Matchup title: the shot in the Shot view's words and its result badge,
    else the play's last event."""
    if shot is None:
        terminal = events.filter(
            pl.col("type").is_in(("turnover", "foul", "free_throw"))
        )
        terminal_event = (
            terminal.row(-1, named=True) if not terminal.is_empty() else None
        )
        title = terminal_event["pretty"].title() if terminal_event else "Possession"
        detail = (
            terminal_event["label"].title()
            if terminal_event
            and terminal_event["type"] == "free_throw"
            and terminal_event["label"]
            else ""
        )
    else:
        title = describe(shot).capitalize()
        detail = None

    return (
        '<div class="play-matchup-title">'
        '<div class="play-matchup-team">'
        f"{team_logo(chance['offTeamId'], off, width=40)}"
        f"<span><small>Attack</small>{escape(off)}</span></div>"
        '<div class="play-matchup-action">'
        f"<strong>{escape(title)}</strong>"
        + (
            f"<small>{escape(detail)}</small>"
            if detail is not None
            else result_badge(shot)
        )
        + "</div>"
        '<div class="play-matchup-team">'
        f"<span><small>Defence</small>{escape(dfn)}</span>"
        f"{team_logo(chance['defTeamId'], dfn, width=40)}</div></div>"
    )


# --------------------------------------------------------------------- figure


@st.cache_resource(max_entries=8, show_spinner=False)
def _cached_replay(
    chance_id: str, *, start_at: int, lanes: bool, control: bool
) -> go.Figure:
    """`replay` for a chance, kept for the next rerun that shows the same one
    (any click elsewhere on the page, a layer toggled back): building it takes
    ~0.35 s, mostly Plotly validating its animation frames. `cache_resource`
    hands back the figure itself, no copy (a `cache_data` copy re-validates,
    ~0.2 s); `st.plotly_chart` only reads it, and nothing else may change it.
    Every input that shapes the figure is in the key."""
    chances = data.table("chances")
    chance = chances.filter(pl.col("chanceId") == chance_id).row(0, named=True)
    return replay(
        _frames(chance),
        chance,
        _events(chance),
        start_at=start_at,
        lanes=lanes,
        control=control,
    )


def replay(
    frames: pl.DataFrame,
    chance: dict,
    events: pl.DataFrame,
    *,
    start_at: int = 0,
    lanes: bool = False,
    control: bool = False,
) -> go.Figure:
    """The court above, the strip below, one figure.

    Each animation frame replaces the first `_N_ANIMATED` traces: when switched
    on, each team's court control and the open passing lanes; the two
    teams' trails, the matchup lines, the players' shadows, the players, the ball,
    the scoreboard's clocks, the phase box's text and the cursor on the strip.
    While an event happens its participants are ringed, a screen gets its bar, and its
    name joins the phase box. The strip's
    own marks are static traces after those. Frames are plain dicts, not Plotly
    objects, which is what makes a few hundred of them quick, and nothing in a
    frame touches the layout, so the browser need not redraw it.
    """
    fig = court.full_court()
    fig.update_xaxes(domain=[0.0, 1.0])
    yl = FIBA.y_limit
    fig.update_yaxes(
        domain=[0.36, 1.0],
        range=[
            -yl - BOARD_GAP - BOARD_HEIGHT - 0.4,
            yl + BOARD_GAP + BOARD_HEIGHT + 0.4,
        ],
    )
    _scoreboard(fig, chance)
    length = max((chance["endFrame"] - chance["startFrame"]) / _TRACKING_HZ, 1.0)
    fig.update_layout(
        xaxis2={
            "domain": [0.0, 1.0],
            "anchor": "y2",
            "range": [0.0, length],
            "ticksuffix": " s",
            "showgrid": True,
            "gridcolor": palette.GRID,
            "linecolor": palette.AXIS,
            "fixedrange": True,
            "zeroline": False,
            "tickfont": {"size": 10, "color": palette.INK_SECONDARY},
        },
        yaxis2={
            "domain": [0.02, 0.33],
            "anchor": "x2",
            "range": [0.0, _LANE_TOP],
            "tickvals": [
                _LANE_ALIGN,
                _LANE_PHASE,
                _LANE_EVENTS,
                _LANE_PRESSURE + _PRESSURE_SPAN / 2,
            ],
            "ticktext": ["ALIGNMENT", "PHASE", "EVENTS", "PRESSURE"],
            "showgrid": False,
            "fixedrange": True,
            "zeroline": False,
            "tickfont": {"size": 10, "color": palette.INK_SECONDARY},
        },
        height=800,
        margin={"l": 78, "r": 8, "t": 0, "b": 86},
    )

    score = data.table("score").filter(pl.col("gameId") == chance["gameId"])
    cells = _control_cells(chance["gameId"], chance["chanceId"]) if control else None
    steps = _steps(frames, chance, events, score, lanes=lanes, cells=cells)
    if steps:
        start_at = min(max(start_at, 0), len(steps) - 1)
        fig.add_traces(steps[start_at]["data"])
    else:  # nothing to replay: the strip alone, with an empty cursor
        start_at = 0
        fig.add_traces([_cursor(None) for _ in range(_N_ANIMATED)])
    step_frames = frames["frameIdx"].unique(maintain_order=True).to_numpy()
    _strip(fig, chance, events, step_frames)
    _pressure_lane(fig, frames, chance)

    if steps:
        still = {
            "frame": {"duration": 0, "redraw": False},
            "mode": "immediate",
            "transition": {"duration": 0},
        }
        # The scrubber: one step per playback interval of the play's time axis,
        # each showing the last frame at or before it, so the bar is linear in
        # time and its grip stays under the strip's cursor.
        secs = (step_frames - chance["startFrame"]) / _TRACKING_HZ
        grid = np.arange(round(length * _PLAYBACK_HZ) + 1) / _PLAYBACK_HZ
        shown = np.clip(
            np.searchsorted(secs, grid, side="right") - 1, 0, len(steps) - 1
        )
        active = int(np.clip(round(secs[start_at] * _PLAYBACK_HZ), 0, len(grid) - 1))
        fig.update_layout(
            updatemenus=[
                {
                    # Play and pause as two buttons: a Plotly button cannot change
                    # its label, so one button could not become ❚❚ while playing.
                    "type": "buttons",
                    "showactive": False,
                    "x": 0.0,
                    "y": 0.445,
                    "xanchor": "left",
                    "yanchor": "middle",
                    "direction": "left",
                    "pad": {"r": 6, "t": 0, "b": 0},
                    "bgcolor": palette.SURFACE,
                    "bordercolor": palette.AXIS,
                    "font": {"color": palette.INK, "family": palette.FONT, "size": 12},
                    "buttons": [
                        {
                            "label": "▶",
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
                        {"label": "❚❚", "method": "animate", "args": [[None], still]},
                    ],
                }
            ],
            sliders=[
                {
                    # Plotly puts the first and last step `stepInset` (10 px) in
                    # from the bar's ends: widened by that, they meet the axis.
                    "x": -_SLIDER_INSET,
                    "len": 1.0 + 2 * _SLIDER_INSET,
                    "y": -0.035,
                    "xanchor": "left",
                    "yanchor": "top",
                    "pad": {"t": 0, "b": 0, "l": 0, "r": 0},
                    "currentvalue": {"visible": False},
                    "bordercolor": palette.AXIS,
                    "borderwidth": 1,
                    "bgcolor": palette.INK_SECONDARY,
                    "activebgcolor": palette.INK,
                    "tickwidth": 0,
                    "ticklen": 0,
                    "minorticklen": 0,
                    "font": {"size": 1, "color": "rgba(0, 0, 0, 0)"},
                    "active": active,
                    "steps": [
                        {
                            "method": "animate",
                            "label": "",
                            "value": str(g),
                            "args": [[str(int(j))], still],
                        }
                        for g, j in enumerate(shown)
                    ],
                }
            ],
        )
    return _Replay(fig, [{k: v for k, v in f.items() if k != "label"} for f in steps])


class _Replay(go.Figure):
    """A figure whose animation frames skip Plotly's validation, which was ~80%
    of building a replay (0.6-1.2 s, a few hundred frames). The frames are the
    plain dicts `_steps` builds, and they serialise to the same JSON as the
    validated ones (checked 2026-12-06 on plays from 1.4 to 28 s, every layer).
    `st.plotly_chart` reads the figure through `to_dict`, so that is where they
    join; `fig.frames` stays empty."""

    def __init__(self, fig: go.Figure, frames: list[dict]) -> None:
        super().__init__(fig.to_dict(), _validate=False)  # validated already
        self._raw_frames = frames

    def to_dict(self) -> dict:
        out = super().to_dict()
        if self._raw_frames:
            out["frames"] = self._raw_frames  # read-only, as the cached figure
        return out


def _steps(
    frames: pl.DataFrame,
    chance: dict,
    events: pl.DataFrame,
    score: pl.DataFrame,
    *,
    lanes: bool = False,
    cells: pl.DataFrame | None = None,
) -> list[dict]:
    """One Plotly frame per playback step, as dicts, the `_N_ANIMATED` traces
    `replay` lists; plus the step's clock `label`. `events` says who to ring and
    what to name on each step, the chance's `phases` what the phase box says, and
    the game's `score` rows each team's points on the scoreboard."""
    if frames.is_empty():
        return []
    start_frame = chance["startFrame"]
    # Each team's running score: points landed by a frame, by binary search.
    landed = {}
    for team in (chance["offTeamId"], chance["defTeamId"]):
        rows = score.filter(pl.col("offTeamId") == team).sort("endFrame")
        landed[team] = (
            rows["endFrame"].to_numpy(),
            np.concatenate([[0], np.cumsum(rows["points"].to_numpy())]),
        )

    def points(team: int, frame: int) -> int:
        ends, total = landed[team]
        return int(total[np.searchsorted(ends, frame, side="right")])

    phases = chance.get("phases") or []
    race = _race_label(chance)
    p_start = np.array([p["startFrame"] for p in phases], dtype=float)
    p_end = np.array([p["endFrame"] for p in phases], dtype=float)
    live = events.filter(pl.col("type").is_in(_HIGHLIGHT))
    e_screen = live["type"].is_in(_SCREEN_TYPES).to_numpy()
    e_start = live["startFrame"].to_numpy().copy()
    e_end = np.maximum(
        live["endFrame"].fill_null(live["startFrame"]).to_numpy(),
        e_start + _HOLD_FRAMES,
    )
    e_name = [
        f"{t} {lab}".strip()
        for t, lab in zip(live["pretty"], live["label"].fill_null(""), strict=True)
    ]
    e_quiet = live["type"].is_in(_QUIET).to_numpy()
    # The ball's flights, release to arrival: it leaves a trail, not growing.
    flights = events.filter(pl.col("type").is_in(("shot", "pass")))
    f_start = flights["startFrame"].to_numpy()
    f_end = flights["endFrame"].fill_null(flights["startFrame"]).to_numpy()
    f_shot = (flights["type"] == "shot").to_numpy()
    ball_path: list[tuple[int, float, float]] = []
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
    for k in np.flatnonzero(e_screen):
        if len(e_who[k]) == 2:
            e_start[k], e_end[k] = _set_window(frames, e_who[k][1], int(e_start[k]))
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
            "laneOpen",
        )
    }
    # Positions to 0.01 ft, through float64: float32's long decimals (40.46711...)
    # are ~40% of the replay's JSON, and nobody sees a third of a millimetre.
    for c in ("x", "y", "ballX", "ballY", "ballZ"):
        cols[c] = np.round(cols[c].astype(np.float64), 2)
    # Court control: each frame's cells, attack and defence, as None-separated
    # rings for one filled trace a team.
    regions: dict[int, dict[bool, tuple[list, list]]] = {}
    if cells is not None:
        for r in cells.iter_rows(named=True):
            xs, ys = regions.setdefault(
                r["frameIdx"], {True: ([], []), False: ([], [])}
            )[r["teamId"] == chance["offTeamId"]]
            xs += [*r["cellX"], r["cellX"][0], None]
            ys += [*r["cellY"], r["cellY"][0], None]
    jersey, name = frames["jersey"].to_list(), frames["name"].to_list()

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
        # Open passing lanes from the handler: a funnel to each open teammate.
        fx, fy = [], []
        at = {int(pid[i]): i for i in range(b - a)}
        held = handler is not None and not np.isnan(handler)  # NaN: ball in the air
        if lanes and held and int(handler) in at:
            h = at[int(handler)]
            for i in range(b - a):
                if not cols["laneOpen"][a + i] or i == h:
                    continue
                dx, dy = x[i] - x[h], y[i] - y[h]
                norm = float(np.hypot(dx, dy)) or 1.0
                ox, oy = -dy / norm * FUNNEL_HALF, dx / norm * FUNNEL_HALF
                fx += [
                    float(x[h]),
                    round(float(x[i] + ox), 2),
                    round(float(x[i] - ox), 2),
                    float(x[h]),
                    None,
                ]
                fy += [
                    float(y[h]),
                    round(float(y[i] + oy), 2),
                    round(float(y[i] - oy), 2),
                    float(y[h]),
                    None,
                ]
        own = regions.get(int(cols["frameIdx"][a]), {True: ([], []), False: ([], [])})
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
        # Screens under way: a bar in front of the screener, across the line to
        # the defender guarding the screened player (else that player).
        sx, sy = [], []
        for k in active:
            if not e_screen[k] or len(e_who[k]) < 2:
                continue
            screened, screener = e_who[k][0], e_who[k][1]
            if screener not in where:
                continue
            target = next(
                (int(pid[i]) for i in range(b - a) if int(guard[a + i]) == screened),
                screened,
            )
            if target not in where:
                continue
            (x0, y0), (x1, y1) = where[screener], where[target]
            dx, dy = x1 - x0, y1 - y0
            norm = float(np.hypot(dx, dy)) or 1.0
            ux, uy = dx / norm, dy / norm
            gap = min(SCREEN_OFFSET, norm / 2)
            cx, cy = x0 + gap * ux, y0 + gap * uy
            sx += [cx - SCREEN_HALF * uy, cx + SCREEN_HALF * uy, None]
            sy += [cy + SCREEN_HALF * ux, cy - SCREEN_HALF * ux, None]
        names = [e_name[k] for k in active if not e_quiet[k]]
        label = f"Q{cols['period'][a]} {clock(float(cols['gameClock'][a]))}"
        shot_clock = cols["shotClock"][a]
        shot_text = (
            f"{shot_clock:.0f}"
            if shot_clock is not None and not np.isnan(shot_clock)
            else "–"
        )
        phase = next(
            (
                phases[k]["phase"]
                for k in np.flatnonzero((p_start <= frame_idx) & (frame_idx < p_end))
            ),
            "",
        )
        caption = " · ".join(
            [
                _phase_label(phase, x, y, attack, race),
                *(n.upper() for n in dict.fromkeys(names)),
            ]
        ).strip(" ·")
        # The ball as `kairoskit.models.ball` places it: on the handler while
        # someone holds it, SkillCorner's extrapolated ball only in the air or
        # loose. The ball is never detected; its extrapolation can run 8+ ft
        # from the player holding it (4% of held frames).
        bx, by = float(cols["ballX"][a]), float(cols["ballY"][a])
        if held and int(handler) in at:
            # At the disc's edge on the extrapolation's side, not over the number.
            h = at[int(handler)]
            dx, dy = bx - float(x[h]), by - float(y[h])
            scale = _BALL_REACH / max(float(np.hypot(dx, dy)), _BALL_REACH)
            bx = round(float(x[h]) + dx * scale, 2)
            by = round(float(y[h]) + dy * scale, 2)
        if ball_path:
            _, px, py = ball_path[-1]
            step = float(np.hypot(bx - px, by - py))
            if step > (cap := _BALL_MAX_SPEED / _PLAYBACK_HZ):
                bx = round(px + (bx - px) * cap / step, 2)
                by = round(py + (by - py) * cap / step, 2)
        bz = float(np.clip(cols["ballZ"][a], 0.0, None))
        ball_path.append((frame_idx, bx, by))
        in_flight = np.flatnonzero((f_start <= frame_idx) & (frame_idx <= f_end))
        flying = bool(len(in_flight))
        tx, ty, trail_color = [None], [None], palette.PASS_TRAIL
        if flying:
            k = in_flight[-1]  # the latest release
            path = [(px, py) for f, px, py in ball_path if f >= f_start[k]]
            tx, ty = [p[0] for p in path], [p[1] for p in path]
            trail_color = palette.SHOT_TRAIL if f_shot[k] else palette.PASS_TRAIL
        ball_tip = f"ball · {bz:.1f} ft up"
        out.append(
            {
                "name": str(len(out)),
                "label": label,
                "traces": list(range(_N_ANIMATED)),
                "data": [
                    _area(*own[True], palette.CONTROL_ATTACK, palette.CONTROL_EDGE),
                    _area(*own[False], palette.CONTROL_DEFENCE, palette.CONTROL_EDGE),
                    _area(fx, fy, palette.LANE_FILL, palette.ATTACK_DIM),
                    _trail(*trails[True], palette.ATTACK_DIM),
                    _trail(*trails[False], palette.DEFENCE_DIM),
                    _matchups(mx, my),
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "x": np.round(x + SHADOW_OFFSET, 2).tolist(),
                        "y": np.round(y - SHADOW_OFFSET, 2).tolist(),
                        "marker": {
                            "size": [MARKER + 4 if on else MARKER for on in lit],
                            "color": palette.SHADOW,
                            "line": {"width": 0},
                        },
                        "hoverinfo": "skip",
                        "showlegend": False,
                    },
                    # Attackers filled, defenders white with a team-colour rim; the
                    # handler ringed in the ball's colour, action players in ink.
                    {
                        "type": "scatter",
                        "mode": "markers+text",
                        "x": x.tolist(),
                        "y": y.tolist(),
                        "text": [f"<b>{j}</b>" for j in jersey[a:b]],
                        "textfont": {
                            "color": [
                                "#ffffff" if t else palette.DEFENCE for t in attack
                            ],
                            "size": 11,
                            "family": palette.FONT_DISPLAY,
                        },
                        "marker": {
                            "size": [MARKER + 4 if on else MARKER for on in lit],
                            "color": [
                                palette.ATTACK if t else "#ffffff" for t in attack
                            ],
                            "line": {
                                "width": [
                                    3.5 if on or r else 2
                                    for on, r in zip(lit, ringed, strict=True)
                                ],
                                "color": [
                                    palette.PAGE
                                    if on
                                    else palette.BALL
                                    if r
                                    else "#ffffff"
                                    if t
                                    else palette.DEFENCE
                                    for on, r, t in zip(
                                        lit, ringed, attack, strict=True
                                    )
                                ],
                            },
                        },
                        "customdata": [
                            f"#{j} {n}"
                            for j, n in zip(jersey[a:b], name[a:b], strict=True)
                        ],
                        "hovertemplate": "<b>%{customdata}</b><extra></extra>",
                        "meta": "inert",  # hover only: no pointer (`style.py`)
                        "showlegend": False,
                    },
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "x": sx or [None],
                        "y": sy or [None],
                        "line": {"width": 3, "color": palette.PAGE},
                        "hoverinfo": "skip",
                        "showlegend": False,
                    },
                    # The ball's path in flight, coloured by pass or shot.
                    {
                        "type": "scatter",
                        "mode": "lines",
                        "x": tx,
                        "y": ty,
                        "line": {"width": 3, "color": trail_color},
                        "hoverinfo": "skip",
                        "showlegend": False,
                    },
                    # The ball: its own trace, so it draws over the players and
                    # their numbers. In flight one size, else sized by its height
                    # (the dribble's bounce).
                    {
                        "type": "scatter",
                        "mode": "markers",
                        "x": [bx],
                        "y": [by],
                        "marker": {
                            "size": BALL + 2
                            if flying
                            else BALL + BALL_GROW * min(bz, DRIBBLE_TOP),
                            "color": palette.BALL,
                            "line": {"width": 1.5, "color": palette.PAGE},
                        },
                        "customdata": [ball_tip],
                        "hovertemplate": "<b>%{customdata}</b><extra></extra>",
                        "meta": "inert",  # hover only: no pointer (`style.py`)
                        "showlegend": False,
                    },
                    _board_text(
                        label,
                        shot_text,
                        points(chance["offTeamId"], frame_idx),
                        points(chance["defTeamId"], frame_idx),
                    ),
                    _phase_text(caption),
                    _cursor((int(cols["frameIdx"][a]) - start_frame) / _TRACKING_HZ),
                ],
            }
        )
    return out


# ---------------------------------------------------------------- scoreboard


def _board_y() -> tuple[float, float]:
    """The scoreboard's bottom and top, above the court."""
    y0 = FIBA.y_limit + BOARD_GAP
    return y0, y0 + BOARD_HEIGHT


def _phase_y() -> tuple[float, float]:
    """The phase box's bottom and top, below the court."""
    y1 = -FIBA.y_limit - BOARD_GAP
    return y1 - BOARD_HEIGHT * 0.8, y1


def _scoreboard(fig: go.Figure, chance: dict) -> None:
    """The static parts of the scoreboard and phase box: blocks, score cells,
    team names."""
    y0, y1 = _board_y()
    c, t = BOARD_CLOCK, BOARD_CLOCK + 2 * BOARD_TEAM
    court.scoreboard(fig, y0, y1, half=t, clock=c, score=_BOARD_SCORE)
    for side, team_id, role in (
        (-1, chance["offTeamId"], "ATTACK"),
        (1, chance["defTeamId"], "DEFENCE"),
    ):
        name = data.team_name(team_id).upper()
        fig.add_annotation(
            x=side * (c + BOARD_TEAM + _BOARD_SCORE / 2),
            y=(y0 + y1) / 2,
            text=(
                f"<span style='font-size:9px;color:{palette.MUTED}'>{role}</span><br>"
                f"<b>{escape(name)}</b>"
            ),
            showarrow=False,
            # whole names; the longest (22 letters) shrink to fit the block
            font={
                "family": palette.FONT_DISPLAY,
                "size": min(13, round(13 * 19 / len(name))),
                "color": palette.INK,
            },
        )
    p0, p1 = _phase_y()
    fig.add_shape(
        type="rect",
        x0=-PHASE_HALF,
        x1=PHASE_HALF,
        y0=p0,
        y1=p1,
        fillcolor=palette.INK,
        line={"width": 1, "color": palette.INK_SECONDARY},
        layer="below",
    )


def _board_text(label: str, shot_clock: str, attack: int, defence: int) -> dict:
    """The scoreboard's changing text: each team's score beside the clock, the
    quarter and game clock, and the shot clock under it."""
    y0, y1 = _board_y()
    mid = (y0 + y1) / 2
    score_x = BOARD_CLOCK + _BOARD_SCORE / 2
    return {
        "type": "scatter",
        "mode": "text",
        "x": [-score_x, 0.0, 0.0, score_x],
        "y": [mid, mid + 1.2, mid - 1.4, mid],
        "text": [
            f"<b>{attack}</b>",
            f"<b>{label}</b>",
            f"<b>{shot_clock}</b>",
            f"<b>{defence}</b>",
        ],
        "textfont": {
            "size": [22, 16, 14, 22],
            "color": [palette.INK, palette.INK, palette.BALL, palette.INK],
            "family": palette.FONT_DISPLAY,
        },
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _phase_text(caption: str) -> dict:
    """What is happening: the phase and the actions under way."""
    p0, p1 = _phase_y()
    return {
        "type": "scatter",
        "mode": "text",
        "x": [0.0],
        "y": [(p0 + p1) / 2],
        "text": [caption],
        "textfont": {
            "size": 13,
            "color": palette.PAGE,
            "family": palette.FONT_DISPLAY,
        },
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _race_label(chance: dict) -> str:
    """The phase box's name for transition: the possession's race as
    `Playbook.transitions` read it — who was ahead of the ball as it crossed half
    court, and how long it took. Plain `TRANSITION` where the chance runs none."""
    if not chance.get("raceWon"):
        return "TRANSITION"
    return (
        f"TRANSITION {chance['attackersAhead']}-ON-{chance['defendersAhead']}"
        f" · HALF COURT IN {chance['toFrontcourt']:.1f} S"
    )


def _phase_label(
    phase: str, x: np.ndarray, y: np.ndarray, attack: np.ndarray, race: str
) -> str:
    """The phase box's name for a frame: in transition, the possession's `race`;
    in the rebound phase, attackers v defenders inside the arc, who could grab it."""
    attack = attack.astype(bool)

    def count(where: np.ndarray) -> str:
        return f"{int((where & attack).sum())}v{int((where & ~attack).sum())}"

    if phase == "transition":
        return race
    if phase == "finish":
        return f"{_PHASE_NAME[phase].upper()} {count(~np.asarray(is_three(x, y)))}"
    return phase.upper()


def _set_window(frames: pl.DataFrame, screener: int, frame: int) -> tuple[int, int]:
    """The tracking frames the screener stands set around a screen's `frame`."""
    track = frames.filter(pl.col("playerId") == screener).sort("frameIdx")
    t = track["frameIdx"].to_numpy()
    if len(t) < 3:
        return frame - _SET_FALLBACK, frame + _SET_FALLBACK
    step = np.hypot(np.diff(track["x"].to_numpy()), np.diff(track["y"].to_numpy()))
    speed = np.r_[0.0, step / np.maximum(np.diff(t), 1) * _TRACKING_HZ]
    speed = np.convolve(speed, np.ones(3) / 3, mode="same")
    near = np.flatnonzero((t >= frame - _SET_BEFORE) & (t <= frame + _SET_AFTER))
    if not len(near) or speed[near].min() >= SET_SPEED:
        return frame - _SET_FALLBACK, frame + _SET_FALLBACK
    a = b = int(near[np.argmin(speed[near])])
    while a > 0 and speed[a - 1] < SET_SPEED and t[a - 1] >= frame - _SET_BEFORE:
        a -= 1
    while (
        b < len(t) - 1 and speed[b + 1] < SET_SPEED and t[b + 1] <= frame + _SET_AFTER
    ):
        b += 1
    return int(t[a]), int(t[b])


def _trail(xs: list, ys: list, color: str) -> dict:
    """A team's trails. An empty line is one blank point, not no points: Plotly's
    animation leaves a trace's last drawing up when a frame gives it none."""
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs or [None],
        "y": ys or [None],
        "line": {"width": 2, "color": color},
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _area(xs: list, ys: list, fill: str, edge: str) -> dict:
    """Filled shapes, each a closed ring, None between them: court-control
    cells or lane funnels. One blank point when there are none, as `_trail`."""
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs or [None],
        "y": ys or [None],
        "fill": "toself",
        "fillcolor": fill,
        "line": {"width": 1, "color": edge},
        "hoverinfo": "skip",
        "showlegend": False,
    }


@st.cache_data(max_entries=8, show_spinner=False)
def _control_cells(game_id: int, chance_id: str) -> pl.DataFrame:
    """Who owns which part of the floor on each playback frame of the chance:
    every player's Voronoi cell in the attacking half
    (`Control.attacking_half_voronoi`, the court nearer them than anyone; the
    backcourt is empty in a half-court play), `frameIdx`, `teamId`, `cellX`, `cellY`. Computed on demand, about
    1.4 ms a frame, so only when a coach switches the layer on."""
    frames = (
        data.frames(game_id)
        .filter(pl.col("chanceId") == chance_id, pl.col("inPlay"))
        .with_columns(gameId=pl.lit(game_id), sign=pl.lit(1))
    )
    return (
        Control(frames.lazy())
        .attacking_half_voronoi()
        .select(
            "frameIdx",
            "teamId",
            pl.col("cellX", "cellY").list.eval(pl.element().round(2)),
        )
        .collect()
    )


def _pressure_lane(fig: go.Figure, frames: pl.DataFrame, chance: dict) -> None:
    """The strongest `Matchups.pressure` on the ball handler through the play,
    `_PRESSURE_FLOOR` to 1, in its own lane of the strip; gaps while the ball is in the air.
    Clicking it seeks the replay, as the other lanes do."""
    lane = (
        frames.select("frameIdx", "ballPressure")
        .unique("frameIdx", maintain_order=True)
        .sort("frameIdx")
    )
    if lane["ballPressure"].is_null().all():
        return
    foot = _LANE_PRESSURE
    fig.add_shape(
        type="rect",
        xref="x2",
        yref="y2",
        x0=0.0,
        x1=(chance["endFrame"] - chance["startFrame"]) / _TRACKING_HZ,
        y0=foot,
        y1=foot + _PRESSURE_SPAN,
        line={"width": 0},
        fillcolor=palette.RAISED,
        layer="below",
    )
    p = lane["ballPressure"].to_list()
    fig.add_trace(
        go.Scatter(
            x=((lane["frameIdx"] - chance["startFrame"]) / _TRACKING_HZ).to_list(),
            y=[
                foot
                + min(max((v - _PRESSURE_FLOOR) / (1 - _PRESSURE_FLOOR), 0.0), 1.0)
                * _PRESSURE_SPAN
                if v is not None
                else None
                for v in p
            ],
            mode="lines",
            line={"width": 2, "color": palette.DEFENCE},
            connectgaps=False,
            customdata=[
                ["pressure", f"{v:.2f}" if v is not None else "–", "", "", int(f)]
                for v, f in zip(p, lane["frameIdx"], strict=True)
            ],
            hovertemplate="<b>Pressure on the ball</b> %{customdata[1]}<extra></extra>",
            xaxis="x2",
            yaxis="y2",
            showlegend=False,
        )
    )


def _matchups(xs: list, ys: list) -> dict:
    """Thin lines from each defender to the attacker they guard."""
    return {
        "type": "scatter",
        "mode": "lines",
        "x": xs or [None],
        "y": ys or [None],
        "line": {"width": 1.2, "color": "rgba(20, 22, 26, 0.35)"},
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
        "y": [0.0, _LANE_TOP] if xs else [],
        "xaxis": "x2",
        "yaxis": "y2",
        "line": {"width": 2, "color": palette.INK},
        "hoverinfo": "skip",
        "showlegend": False,
    }


def _strip(
    fig: go.Figure,
    chance: dict,
    events: pl.DataFrame,
    step_frames: np.ndarray,
) -> None:
    """Clickable timeline lanes, sharing one time axis."""

    def band(y: float, spans, fill, label, kind: str) -> None:
        for span in spans or []:
            start = span["startFrame"]
            end = span["endFrame"]
            x0 = (start - chance["startFrame"]) / _TRACKING_HZ
            x1 = (end - chance["startFrame"] + 1) / _TRACKING_HZ
            text = label(span)
            color = fill(span)
            targets = step_frames[(step_frames >= start) & (step_frames <= end)]
            if not len(targets) and len(step_frames):
                nearest = int(np.searchsorted(step_frames, start))
                targets = np.array([step_frames[min(nearest, len(step_frames) - 1)]])
            if not len(targets):
                targets = np.array([start])
            xs = (targets - chance["startFrame"]) / _TRACKING_HZ
            labels = [""] * len(targets)
            labels[len(labels) // 2] = text
            fig.add_shape(
                type="rect",
                xref="x2",
                yref="y2",
                x0=x0,
                x1=x1,
                y0=y - 0.38,
                y1=y + 0.38,
                line={"width": 0},
                fillcolor=color,
                layer="below",
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=[y] * len(targets),
                    mode="lines+markers+text",
                    text=labels,
                    textposition="middle center",
                    textfont={"size": 10, "color": palette.INK},
                    line={"width": 12, "color": color},
                    marker={"size": 9, "color": color},
                    customdata=[[kind, text, "", "", int(frame)] for frame in targets],
                    xaxis="x2",
                    yaxis="y2",
                    # hovertemplate=f"<b>{kind.title()}</b> {text}<extra>Click to seek</extra>",
                    showlegend=False,
                )
            )

    band(
        _LANE_PHASE,
        chance.get("phases"),
        lambda p: (
            _PHASE_FILL[_PHASES.index(p["phase"])]
            if p["phase"] in _PHASES
            else _PHASE_FILL[0]
        ),
        lambda p: _PHASE_NAME.get(p["phase"], p["phase"]),
        "phase",
    )
    band(
        _LANE_ALIGN,
        chance.get("alignments"),
        lambda a: _ALIGNED if a["alignment"] else _UNSTRUCTURED,
        lambda a: a["alignment"] or "unstructured",
        "alignment",
    )

    key = pl.col("key").is_not_null()
    kinds = (
        (events.filter(pl.col("type").is_in(_ACTIONS)), "circle", palette.INK, True),
        (events.filter(pl.col("type").is_in(_OUTCOMES)), "diamond", palette.THEM, True),
        (events.filter(key), "circle", palette.BALL, True),
        (
            events.filter(~pl.col("type").is_in(_ACTIONS + _OUTCOMES), ~key),
            "circle",
            palette.MUTED,
            False,
        ),
    )
    # Labels alternate above and below the lane in time order across every
    # labelled kind, so neighbours of different kinds never share a side.
    labelled_ids = pl.concat([k[0] for k in kinds if k[3]]).sort("startFrame")["id"]
    side = {
        i: "top center" if n % 2 == 0 else "bottom center"
        for n, i in enumerate(labelled_ids)
    }
    for part, symbol, color, labelled in kinds:
        if part.is_empty():
            continue
        text = [
            (t if k else f"{t}" + (f" {lab}" if lab else "")) if labelled else ""
            for t, lab, k in zip(
                part["pretty"],
                part["label"].fill_null(""),
                part["key"].is_not_null(),
                strict=True,
            )
        ]
        shot_ids = [
            i if t == "shot" else ""
            for i, t in zip(part["id"], part["type"], strict=True)
        ]
        customdata = [
            [
                pretty,
                label,
                player,
                shot_id,
                frame,
            ]
            for pretty, label, player, shot_id, frame in zip(
                part["pretty"],
                part["label"].fill_null(""),
                part["playerName"].fill_null(""),
                shot_ids,
                part["startFrame"],
                strict=True,
            )
        ]
        fig.add_trace(
            go.Scatter(
                x=part["seconds"],
                y=[_LANE_EVENTS] * part.height,
                mode="markers+text",
                text=text,
                xaxis="x2",
                yaxis="y2",
                textposition=[side.get(i, "top center") for i in part["id"]],
                textfont={"size": 10, "color": palette.INK_SECONDARY},
                marker={
                    "size": 11 if labelled else 7,
                    "symbol": symbol,
                    "color": color,
                    "line": {"width": 1.5, "color": palette.SURFACE},
                },
                customdata=customdata,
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
        if isinstance(custom, (list, tuple)) and len(custom) >= 4 and custom[3]:
            return str(custom[3])
    return None


def _seek_replay(
    *,
    key: str,
    chance: dict,
    step_frames: np.ndarray,
    position_key: str,
    version_key: str,
) -> None:
    event = st.session_state[key]
    if shot_id := _selected_shot(event):
        st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
        nav.set_quietly(
            view="shot",
            shot=shot_id,
            game=chance["gameId"],
            team=chance["offTeamId"],
            chance=None,
        )
        return

    for point in event.selection.points:
        custom = point.get("customdata")
        if not isinstance(custom, (list, tuple)) or len(custom) < 5:
            continue
        frame = custom[4]
        if frame is None or not len(step_frames):
            continue
        index = int(np.searchsorted(step_frames, int(frame), side="left"))
        st.session_state[position_key] = min(index, len(step_frames) - 1)
        st.session_state[version_key] = st.session_state.get(version_key, 0) + 1
        return


# ---------------------------------------------------------------------- panel


def _panel(
    frames: pl.DataFrame, events: pl.DataFrame, chance: dict, chances: pl.DataFrame
) -> None:
    st.markdown(_roster(frames, chance), unsafe_allow_html=True)
    actions = events.filter(
        pl.col("type").is_in(_ACTIONS) | pl.col("key").is_not_null()
    ).with_columns(
        label=pl.when(pl.col("key").is_not_null()).then(None).otherwise("label")
    )
    shots = data.table("shots").select(id="shotId", quality=pl.col("shotQuality"))
    outcomes = (
        events.filter(pl.col("type").is_in(("shot", "turnover", "foul", "free_throw")))
        .join(shots, on="id", how="left")
        .with_columns(
            label=pl.when(pl.col("quality").is_not_null())
            .then(
                pl.col("label")
                + pl.lit(" · ")
                + (pl.col("quality") * 100).round(0).cast(pl.Int32).cast(pl.String)
                + pl.lit("%")
            )
            .otherwise("label")
        )
    )
    hidden = data.table("story").filter(
        pl.col("shotId").is_in(outcomes["id"].implode()), "hiddenAssist"
    )
    st.markdown(
        _transition(chance, chances)
        + _log("Actions, in order", actions, "None marked")
        + _log("Result", outcomes, "No shot, turnover or foul marked")
        + ('<span class="pass-tag">Hidden assist</span>' if hidden.height else ""),
        unsafe_allow_html=True,
    )
    _similar(chance, chances)


def _roster(frames: pl.DataFrame, chance: dict) -> str:
    """The players on court in this play, by number: attack beside defence, in
    their teams' colours, so a number on the court reads as a name."""
    on_court = (
        frames.select("jersey", "name", "attack")
        .unique()
        .with_columns(number=pl.col("jersey").cast(pl.Int32, strict=False))
    )
    columns = []
    for attack, team_id, side in (
        (True, chance["offTeamId"], "attack"),
        (False, chance["defTeamId"], "defence"),
    ):
        rows = on_court.filter(pl.col("attack") == attack).sort("number", "jersey")
        items = "".join(
            f'<li><span class="roster-number">{escape(r["jersey"] or "")}</span>'
            f'<span class="roster-name">{escape(r["name"] or "")}</span></li>'
            for r in rows.iter_rows(named=True)
        )
        columns.append(
            f'<div class="roster-team roster-{side}">'
            f'<div class="roster-title">{escape(data.team_name(team_id))}</div>'
            f"<ol>{items}</ol></div>"
        )
    return f'<div class="roster">{"".join(columns)}</div>'


def _transition(chance: dict, chances: pl.DataFrame) -> str:
    """A panel section for a chance played in transition: how fast the ball got
    over half court against the ten-game typical for won races, and the numbers
    ahead of it. Empty otherwise."""
    in_transition = any(p["phase"] == "transition" for p in chance.get("phases") or [])
    if not (chance.get("raceWon") and in_transition):
        return ""
    typical = chances.filter("raceWon").unique("possessionId")["toFrontcourt"].median()
    ahead, back = chance["attackersAhead"], chance["defendersAhead"]
    rush = (
        "Odd-man rush" if chance["advantage"] >= 1 else "Even numbers"
    ) + f", {ahead} on {back}"
    detail = f"Over half court · typical {typical:.1f} s"
    if chance["defenceSet"] is not None:
        detail += f" · defence back in {chance['defenceSet']:.1f} s"
    return (
        '<div class="play-log"><div class="play-log-title">Transition</div>'
        '<ol class="play-log-list"><li class="play-log-row">'
        f'<span class="play-log-time">{chance["toFrontcourt"]:.1f} s</span>'
        f"<div><strong>{escape(rush)}</strong>"
        f"<small>{escape(detail)}</small></div></li></ol></div>"
    )


#: How an event's second participant reads after the first.
_PARTNER_ROLE = {
    "pass": "to",
    "pick": "screen by",
    "off_ball_screen": "screen by",
    "handoff": "to",
    "shot": "closest defender",
    "turnover": "stolen by",
    "foul": "on",
}


def _log(title: str, rows: pl.DataFrame, empty: str) -> str:
    """A panel section: each event's time into the play, its name, its detail,
    and who was involved."""
    items = []
    for row in rows.iter_rows(named=True):
        who = row["playerName"] or ""
        if row["partnerName"] and row["type"] in _PARTNER_ROLE:
            who += f" · {_PARTNER_ROLE[row['type']]} {row['partnerName']}"
        detail = (row["label"] or "").capitalize()
        items.append(
            '<li class="play-log-row">'
            f'<span class="play-log-time">{row["seconds"]:.1f} s</span>'
            f"<div><strong>{escape(row['pretty'].capitalize())}</strong>"
            + (
                f'<span class="play-log-detail">{escape(detail)}</span>'
                if detail
                else ""
            )
            + (f"<small>{escape(who)}</small>" if who else "")
            + "</div></li>"
        )
    body = "".join(items) or f'<li class="play-log-empty">{escape(empty)}</li>'
    return (
        f'<div class="play-log"><div class="play-log-title">{escape(title)}</div>'
        f'<ol class="play-log-list">{body}</ol></div>'
    )


# -------------------------------------------------------------------- similar


def _similar(chance: dict, chances: pl.DataFrame) -> None:
    """Open one of the five nearest plays when selected."""
    similar = data.table("similar").filter(pl.col("chanceId") == chance["chanceId"])
    st.markdown("**Similar plays**")
    if similar.is_empty():
        st.caption("No matching plays.")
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
        similar.sort("rank", "distance")
        .join(others, on="otherChanceId", how="left")
        .filter(pl.col("otherChanceId") != chance["chanceId"])
        .unique("otherChanceId", maintain_order=True)
        .head(5)
    )
    if rows.is_empty():
        st.caption("No other matching plays are available.")
        return
    labels = {}
    for row in rows.iter_rows(named=True):
        named = [a["alignment"] for a in (row["alignments"] or []) if a["alignment"]]
        labels[row["otherChanceId"]] = (
            f"{row['rank']} · {data.team_name(row['offTeamId'])} · Q{row['period']} "
            f"{clock(row['startGameClock'])} · "
            f"{named[0] if named else 'unstructured'} · {row['distance']:.1f} ft apart"
        )
    # Empty until picked, so every play (the first too) counts as a pick.
    picked = st.selectbox(
        "Select a similar play",
        options=list(labels),
        index=None,
        placeholder="Open a similar play",
        format_func=lambda chance_id: labels[chance_id],
        label_visibility="collapsed",
        key=f"similar-select-{chance['chanceId']}",
    )
    if picked is not None:
        shots = data.table("shots").filter(pl.col("chanceId") == picked)
        nav.go(
            view="play",
            chance=picked,
            game=rows.filter(pl.col("otherChanceId") == picked)["gameId"][0],
            team=None,
            side=None,
            shot=shots.sort("startFrame")["shotId"][-1] if shots.height else None,
        )

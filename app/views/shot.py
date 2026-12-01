"""Shot view: was this a good shot, and was there a better one?

Four tiles upfront: quality, expected points, the shooter's archetype, result.
Under them the release frame on the half court, drawn as the Play view draws
its court (scoreboard above the baseline, the ten players, the closest defender
joined to the shooter, the last two seconds of both paths, and on each teammate
the expected points from their spot), and beside it two answers: how the
quality compares with similar shots, and whether a teammate had a better look
(a heuristic from zone typicals and space, not a model of shots not taken).
"""

from __future__ import annotations

from html import escape

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from kairoskit.court import FIBA
from kairoskit.models.control import PASS_SPEED
from kairoskit.models.kinematics import COD_MIN_SPEED, time_to_reach
from kairoskit.models.space import LANE_OPEN_DISTANCE, court_zone
from app import court, data, nav, palette
from app.palette import clock, pct
from app.views.game import logo_uri

#: Seconds of path drawn before the release.
#: Each player's arrow ends where they would be this long after the release at
#: their velocity then, so its length in feet reads as ft/s; slower than
#: `COD_MIN_SPEED` (1 m/s) gets no arrow.
ARROW_SECONDS = 1.0
#: A lane's funnel is this wide either side at the receiver: the reach within
#: which `Space.passing_lanes` calls a defender in the lane.
FUNNEL_HALF = LANE_OPEN_DISTANCE
#: Playback frames in `frames/` per second of play (`app.build.PLAYBACK_HZ`).
_PLAYBACK_HZ = 12.5
#: Player discs and their shadow, as the Play view.
MARKER = 22
SHADOW_OFFSET = 0.35
#: The scoreboard above the baseline: height and gap in ft, the clock's and each
#: score's half-width; the team blocks take the rest of the court's width.
BOARD_HEIGHT, BOARD_GAP = 5.5, 0.8
BOARD_CLOCK, BOARD_SCORE = 5.0, 4.5


def render(s: nav.State) -> None:
    shots, typicals = data.table("shots"), data.table("typicals")
    hit = shots.filter(pl.col("shotId") == s.shot) if s.shot else shots.head(0)
    if hit.is_empty():
        st.warning("No such shot. Pick one on the Game view.")
        if st.button("← Game"):
            nav.go(view="game", shot=None)
        return
    shot = hit.row(0, named=True)
    similar, kind = _similar(shot, shots)

    c_title, c_switch = st.columns([6, 1.4], vertical_alignment="center")
    c_title.subheader(shot["shooterName"] or "Unknown shooter")
    with c_switch:
        nav.switcher(
            "shot",
            game=shot["gameId"],
            team=s.team or shot["offTeamId"],
            shot=shot["shotId"],
            chance=shot["chanceId"],
        )

    st.markdown(_tiles(shot, _archetype(shot)), unsafe_allow_html=True)

    release = data.table("release").filter(pl.col("shotId") == shot["shotId"])
    options = _options(shot, release, shots, typicals)
    c_court, c_numbers = st.columns([3, 1.4])
    with c_court:
        if release.is_empty():
            st.info("No tracking at the release of this shot.")
        else:
            fig = release_frame(
                shot,
                release,
                _players(shot),
                options,
                _score(shot),
            )
            st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
    with c_numbers:
        st.markdown(
            _why(shot, similar, kind) + _alternatives(shot, options),
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------- numbers


#: Shots from a zone pooled into `typicals`' "all" row are not offered as looks:
#: the backcourt and heaves.
_NO_LOOK = ("backcourt", "far")
#: A teammate is open when, after the pass, their defender would need longer to
#: arrive than the closest defender had on this share of shots taken from that
#: zone; a look is better when also worth this many expected points more. Off-ball
#: players look open before the ball moves: measured on positions alone (nearest
#: defender beyond the zone's median distance), 54% of shots had a "better look".
#: With the pass flight taken off: 27% at the median, 17% at 0.75, 15% at 0.75
#: and 0.1 pts (1,322 shots).
OPEN_QUANTILE = 0.75
BETTER_MARGIN = 0.1
#: Teammates listed under "Better shot?", best first.
MAX_LOOKS = 4


#: Zone names as a coach says them, where the data's differ.
_ZONE_NAME = {"ra": "the restricted area", "key": "the key"}
#: Fewest rated shots of the same type from the zone to compare against; below
#: it, every shot from the zone.
MIN_SIMILAR = 20
#: SkillCorner's `complexShotType` as a coach says it.
_TYPE_NAME = {
    "dribblePullUp": "pull-up",
    "catchAndShoot": "catch-and-shoot",
    "offMove": "jumper off a move",
    "tip": "tip-in",
    "stepback": "step-back",
    "postFadeaway": "post fadeaway",
    "shakeAndRaise": "shake-and-raise",
}
#: SkillCorner's `contestLevel`, in words, and whether it helped the shooter.
_CONTEST = {
    "open": ("Open", True),
    "light": ("Light contest", True),
    "average": ("Contested", False),
    "plus": ("Heavy contest", False),
    "blocked": ("Blocked", False),
}


def _zone(zone: str) -> str:
    return _ZONE_NAME.get(zone, zone)


def _shot_type(shot: dict) -> str:
    kind = shot["complexShotType"] or shot["shotType"]
    return _TYPE_NAME.get(kind, kind) if kind else "shot"


def _similar(shot: dict, shots: pl.DataFrame) -> tuple[pl.DataFrame, str]:
    """The rated shots this one is judged against, and what they are: same zone
    and `complexShotType` when there are `MIN_SIMILAR`, else the same zone."""
    rated = shots.filter(
        pl.col("zone") == shot["zone"], pl.col("shotQuality").is_not_null()
    )
    zone = _zone(shot["zone"])
    same = rated.filter(pl.col("complexShotType") == shot["complexShotType"])
    if shot["complexShotType"] and same.height >= MIN_SIMILAR:
        return same, f"{_shot_type(shot)} from {zone}"
    return rated, f"shot from {zone}"


def _points(shot: dict) -> float:
    """The shot's expected points: its quality times its value."""
    return shot["shotQuality"] * (3 if shot["three"] else 2)


def _tile(label: str, value: str, sub: str, accent: str = "") -> str:
    style = f' style="border-left-color:{accent}"' if accent else ""
    return (
        f'<div class="shot-tile"{style}><small>{label}</small>'
        f"<strong>{value}</strong><span>{sub}</span></div>"
    )


#: What each archetype's season looks like, in a few words.
_ARCHETYPE = {
    "rim big": "rim and paint, sets the screens",
    "lead guard": "runs the picks, drives",
    "scoring wing": "high volume, off the dribble",
    "spot-up forward": "catch and shoot, corner threes",
    "low volume": "too few season shots to type",
}


def _archetype(shot: dict) -> str:
    hit = data.table("archetypes").filter(pl.col("playerId") == shot["shooterId"])
    return hit["archetype"][0] if hit.height else "low volume"


def _tiles(shot: dict, archetype: str) -> str:
    """The four numbers that matter, upfront: quality, expected points, who took
    it, result."""
    q = shot["shotQuality"]
    value = 3 if shot["three"] else 2
    where = f"{_shot_type(shot)} from {_zone(shot['zone'])}"
    quality = _tile(
        "Shot quality",
        pct(q),
        escape(where),
        palette.quality_colors([q], 0, 1)[0] if q is not None else "",
    )
    points = _tile(
        "Expected points",
        f"{_points(shot):.2f}" if q is not None else "–",
        f"quality × {value}",
    )
    made = shot["outcome"]
    result = _tile(
        "Result",
        "Made" if made else "Missed",
        f"{shot['points']} pts" if made else "no points",
        palette.US if made else palette.MUTED,
    )
    shooter = _tile(
        "Shooter archetype",
        escape(archetype.capitalize()),
        escape(_ARCHETYPE.get(archetype, "")),
    )
    return f'<div class="shot-tiles">{quality}{points}{shooter}{result}</div>'


def _why(shot: dict, similar: pl.DataFrame, kind: str) -> str:
    """The quality against the typical similar shot, then what the tracking saw
    at the release. Within a zone, quality follows the contest (rank correlation
    with the closest defender's distance 0.36 to 0.73 over the zones with 100+
    shots), but not only: the defender's distance and the gap agree in sign on
    69% of shots, so the facts are shown as evidence, not as the cause."""
    q, base = shot["shotQuality"], similar["shotQuality"].median()
    if q is None or base is None:
        return ""
    delta = q - base
    sign = "up" if delta >= 0 else "down"
    dist = similar["closestDist"].median()
    facts = []
    if shot["closestDist"] is not None and dist is not None:
        roomier = shot["closestDist"] >= dist
        facts.append(
            f'<span class="why-fact {"up" if roomier else "down"}">'
            f"Defender {shot['closestDist']:.1f} ft · usually {dist:.1f}</span>"
        )
    # NBA's Defensive Pressure Score of the strongest defender (0 to 1): adds to
    # the distance, rank correlation with quality -0.19 within zone and shot type
    # once the distance is allowed for (1,101 shots).
    pressure = similar["pressureMax"].median()
    if shot["pressureMax"] is not None and pressure is not None:
        lighter = shot["pressureMax"] <= pressure
        facts.append(
            f'<span class="why-fact {"up" if lighter else "down"}">'
            f"Pressure {shot['pressureMax']:.2f} · usually {pressure:.2f}</span>"
        )
    if shot["contestLevel"] in _CONTEST:
        label, helps = _CONTEST[shot["contestLevel"]]
        facts.append(
            f'<span class="why-fact {"up" if helps else "down"}">{label}</span>'
        )
    # How it was taken: neutral, they describe rather than grade.
    dribbles = shot["dribblesBefore"]
    if dribbles is not None:
        facts.append(
            '<span class="why-fact">'
            + (
                "No dribble"
                if dribbles == 0
                else f"{dribbles} dribble{'s' * (dribbles != 1)}"
            )
            + "</span>"
        )
    if shot["releaseTime"] is not None:
        facts.append(
            f'<span class="why-fact">{shot["releaseTime"]:.1f} s on the ball</span>'
        )
    if shot["passerName"]:
        assist = " · assist" if shot["assisted"] else ""
        facts.append(
            f'<span class="why-fact">Pass from {escape(shot["passerName"])}'
            f"{assist}</span>"
        )
    top = (similar["shotQuality"] >= q).mean()
    rank = (
        f"Top {max(top, 0.01):.0%}"
        if top <= 0.5
        else f"Bottom {(similar['shotQuality'] <= q).mean():.0%}"
    )
    return (
        '<div class="shot-card"><div class="shot-card-title">'
        "Against similar shots</div>"
        f'<div class="why-kind">{escape(kind.capitalize())} · '
        f"{similar.height} shots</div>"
        + _strip(similar["shotQuality"].to_numpy(), q, base)
        + f'<div class="why-verdict"><strong class="{sign}">{rank}</strong>'
        f" · {100 * delta:+.0f} vs typical</div>"
        '<div class="shot-card-title">At the release</div>'
        f'<div class="why-facts">{"".join(facts)}</div></div>'
    )


#: The dot strip's drawing box, in SVG units: width, height, the dots' band.
_STRIP_W, _STRIP_H, _STRIP_TOP, _STRIP_BOTTOM = 300, 58, 16, 42


def _strip(qualities: np.ndarray, q: float, typical: float) -> str:
    """Every similar shot as a grey dot along 0–100% (jittered up and down so
    they don't stack), the typical as a tick labelled above, this shot as a
    large dot in its quality colour."""
    x = lambda v: 4 + v * (_STRIP_W - 8)
    jitter = np.random.default_rng(0).uniform(
        _STRIP_TOP + 3, _STRIP_BOTTOM - 3, len(qualities)
    )
    mid = (_STRIP_TOP + _STRIP_BOTTOM) / 2
    dots = "".join(
        f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="2.3" fill="{palette.MUTED}" '
        'fill-opacity=".55"/>'
        for v, y in zip(qualities, jitter, strict=True)
    )
    color = palette.quality_colors([q], 0, 1)[0]
    small = f'font-size="9" fill="{palette.MUTED}" font-family="{palette.FONT}"'
    return (
        f'<svg class="why-strip" viewBox="0 0 {_STRIP_W} {_STRIP_H}">'
        f'<line x1="4" x2="{_STRIP_W - 4}" y1="{mid}" y2="{mid}" '
        f'stroke="{palette.AXIS}" stroke-width="1"/>'
        f"{dots}"
        f'<line x1="{x(typical):.1f}" x2="{x(typical):.1f}" y1="{_STRIP_TOP - 2}" '
        f'y2="{_STRIP_BOTTOM + 2}" stroke="{palette.INK}" stroke-width="1.5"/>'
        f'<text x="{x(typical):.1f}" y="10" text-anchor="middle" {small}>'
        f"typical {pct(typical)}</text>"
        f'<circle cx="{x(q):.1f}" cy="{mid}" r="7" fill="{color}" '
        f'stroke="{palette.PAGE}" stroke-width="2"/>'
        f'<text x="4" y="{_STRIP_H - 2}" {small}>0%</text>'
        f'<text x="{_STRIP_W - 4}" y="{_STRIP_H - 2}" text-anchor="end" {small}>'
        "100%</text>"
        f'<text x="{x(q):.1f}" y="{_STRIP_H - 2}" text-anchor="middle" '
        f'font-size="10" font-weight="600" fill="{palette.INK}" '
        f'font-family="{palette.FONT}">this shot {pct(q)}</text>'
        "</svg>"
    )


def _options(
    shot: dict, release: pl.DataFrame, shots: pl.DataFrame, typicals: pl.DataFrame
) -> pl.DataFrame:
    """Each teammate at the release as a look: their zone, `typicalPoints` (the
    zone's typical quality × 2 or 3), `slack` (seconds their nearest defender
    would still need to reach them once a pass at `PASS_SPEED` arrives, by the
    same `time_to_reach` as the shots' `closestDefTime`), `open` (more slack
    than the closest defender had on `OPEN_QUANTILE` of shots taken from that
    zone), `laneCut` (a defender beats the pass to some point of the lane,
    `laneOpen` from the build; unknown counts as not cut) and `better` (open, lane
    not cut, and worth `BETTER_MARGIN` points more than the shot taken). A heuristic from shots that were taken, not a model of shots that
    were not."""
    attackers = release.filter(pl.col("attack"), ~pl.col("shooter"))
    if attackers.is_empty():
        return attackers
    sx, sy = release.filter("shooter").select("x", "y").row(0)
    defenders = release.filter(~pl.col("attack")).select(
        dx="x", dy="y", dvx="vx", dvy="vy"
    )
    reach = (
        attackers.select("playerId", "x", "y")
        .join(defenders, how="cross")
        .group_by("playerId")
        .agg(
            reach=time_to_reach(
                pl.col("dx"),
                pl.col("dy"),
                pl.col("dvx"),
                pl.col("dvy"),
                pl.col("x"),
                pl.col("y"),
            ).min()
        )
    )
    open_reach = shots.group_by("zone").agg(
        openReach=pl.col("closestDefTime").quantile(OPEN_QUANTILE)
    )
    return (
        attackers.join(reach, on="playerId")
        .with_columns(
            zone=court_zone(pl.col("x"), pl.col("y")).cast(pl.String),
            slack=pl.col("reach")
            - ((pl.col("x") - sx) ** 2 + (pl.col("y") - sy) ** 2).sqrt() / PASS_SPEED,
        )
        .join(
            typicals.select("zone", typicalQuality="shotQuality"), on="zone", how="left"
        )
        .join(open_reach, on="zone", how="left")
        .with_columns(
            look=~pl.col("zone").is_in(_NO_LOOK)
            & pl.col("typicalQuality").is_not_null(),
            open=pl.col("slack") > pl.col("openReach"),
            laneCut=pl.col("laneOpen").not_().fill_null(False),
            typicalPoints=pl.col("typicalQuality")
            * pl.when(pl.col("zone").str.ends_with("three")).then(3).otherwise(2),
        )
        .with_columns(
            better=pl.col("look")
            & pl.col("open")
            & ~pl.col("laneCut")
            & (pl.col("typicalPoints") > _points(shot) + BETTER_MARGIN)
        )
        .join(_players(shot), on="playerId", how="left")
        .sort(["better", "look", "typicalPoints"], descending=True, nulls_last=True)
    )


def _alternatives(shot: dict, options: pl.DataFrame) -> str:
    """Whether a teammate had a better look, then the best few, against the shot
    taken."""
    if shot["shotQuality"] is None:
        return ""
    looks = options.filter("look").head(MAX_LOOKS) if options.height else options
    best = looks.filter("better") if looks.height else looks
    if best.height:
        b = best.row(0, named=True)
        verdict = f'<strong class="up">Yes</strong><span>#{escape(b["jersey"] or "")} {escape(b["name"] or "")}</span>'
    else:
        verdict = "<strong>No</strong><span>nobody clearly better</span>"
    rows = []
    for o in looks.iter_rows(named=True):
        # The pass first: a cut lane means the ball never gets there, whatever
        # the receiver's own defender does.
        tag = "lane cut" if o["laneCut"] else "open" if o["open"] else "covered"
        rows.append(
            f'<li class="{"better" if o["better"] else ""}">'
            f"<span>#{escape(o['jersey'] or '')} {escape(o['name'] or '')}</span>"
            f"<strong>{o['typicalPoints']:.2f}</strong>"
            f'<em class="{"open" if tag == "open" else ""}">{tag}</em></li>'
        )
    return (
        '<div class="shot-card"><div class="shot-card-title">Was there a better shot?</div>'
        f'<div class="look-verdict">{verdict}</div>'
        f'<ol class="looks">{"".join(rows)}</ol></div>'
    )


# ----------------------------------------------------------------------- data


def _score(shot: dict) -> tuple[int, int]:
    """Each team's points before the shot: attack, defence."""
    score = data.table("score").filter(
        pl.col("gameId") == shot["gameId"], pl.col("endFrame") <= shot["startFrame"]
    )
    return tuple(
        int(score.filter(pl.col("offTeamId") == t)["points"].sum())
        for t in (shot["offTeamId"], shot["defTeamId"])
    )


def _players(shot: dict) -> pl.DataFrame:
    """`playerId`, `jersey`, `name` for the shot's game."""
    return (
        data.table("players")
        .filter(pl.col("gameId") == shot["gameId"])
        .select("playerId", "jersey", "name")
    )


# --------------------------------------------------------------------- figure


def release_frame(
    shot: dict,
    release: pl.DataFrame,
    players: pl.DataFrame,
    options: pl.DataFrame,
    score: tuple[int, int],
) -> go.Figure:
    """The half court at the release, drawn as the Play view: the scoreboard,
    the open passing lanes as funnels from the shooter, the closest defender's
    line, the ten players (the shooter ringed in the ball's colour) each with
    an arrow for how they are moving, and on each teammate their look
    (`_options`), the better ones ringed."""
    fig = court.half_court()
    base = -FIBA.x_limit
    fig.update_yaxes(range=[court.PAD, base - BOARD_GAP - BOARD_HEIGHT - 0.4])
    fig.update_layout(height=780, showlegend=False, margin={"b": 0})
    _scoreboard(fig, shot, score)

    p = release.join(players, on="playerId", how="left").with_columns(
        pl.col("jersey").fill_null(""), pl.col("name").fill_null("")
    )
    shooter = p.filter("shooter").row(0, named=True)
    closest = next(
        iter(p.filter(pl.col("playerId") == shot["closestDefId"]).rows(named=True)),
        None,
    )

    # Open passing lanes only, as funnels from the shooter's eyes widening to
    # `FUNNEL_HALF` either side of the receiver: a cut lane draws nothing.
    for mate in p.filter(pl.col("laneOpen").fill_null(False)).iter_rows(named=True):
        dx, dy = mate["x"] - shooter["x"], mate["y"] - shooter["y"]
        norm = max(float(np.hypot(dx, dy)), 1e-6)
        ox, oy = -dy / norm * FUNNEL_HALF, dx / norm * FUNNEL_HALF
        u, v = court.to_half(
            np.array([shooter["x"], mate["x"] + ox, mate["x"] - ox, shooter["x"]]),
            np.array([shooter["y"], mate["y"] + oy, mate["y"] - oy, shooter["y"]]),
        )
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="lines",
                fill="toself",
                fillcolor=palette.LANE_FILL,
                line={"width": 1, "color": palette.ATTACK_DIM},
                hoverinfo="skip",
            )
        )
    if closest is not None:
        u, v = court.to_half(
            np.array([shooter["x"], closest["x"]]),
            np.array([shooter["y"], closest["y"]]),
        )
        fig.add_trace(_line(u, v, 2, palette.DEFENCE))

    looks = options.filter("look") if options.height else options
    if looks.height:
        better = looks.filter("better")
        u, v = court.to_half(better["x"].to_numpy(), better["y"].to_numpy())
        fig.add_trace(  # rings round the better looks
            go.Scatter(
                x=u,
                y=v,
                mode="markers",
                marker={
                    "size": MARKER + 12,
                    "color": "rgba(0, 0, 0, 0)",
                    "line": {"width": 2.5, "color": palette.PAGE},
                },
                hoverinfo="skip",
            )
        )

    # Shadows, then the discs: attackers filled, defenders white with a
    # team-colour rim, the shooter ringed in the ball's colour.
    u, v = court.to_half(p["x"].to_numpy(), p["y"].to_numpy())
    attack = p["attack"].to_numpy()
    is_shooter = p["shooter"].to_numpy()
    fig.add_trace(
        go.Scatter(
            x=u + SHADOW_OFFSET,
            y=v + SHADOW_OFFSET,
            mode="markers",
            marker={"size": MARKER, "color": palette.SHADOW, "line": {"width": 0}},
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=u,
            y=v,
            mode="markers+text",
            text=[f"<b>{j}</b>" for j in p["jersey"]],
            textfont={
                "color": ["#ffffff" if a else palette.DEFENCE for a in attack],
                "size": 11,
                "family": palette.FONT_DISPLAY,
            },
            marker={
                "size": MARKER,
                "color": [palette.ATTACK if a else "#ffffff" for a in attack],
                "line": {
                    "width": [3.5 if sh else 2 for sh in is_shooter],
                    "color": [
                        palette.BALL if sh else "#ffffff" if a else palette.DEFENCE
                        for sh, a in zip(is_shooter, attack, strict=True)
                    ],
                },
            },
            customdata=np.column_stack(
                [
                    p["name"].to_numpy(),
                    [
                        "shooter"
                        if sh
                        else f"{t:.1f} s to the shooter"
                        if t is not None
                        else "attacker"
                        for t, sh in zip(
                            p["timeToReach"].to_list(), is_shooter, strict=True
                        )
                    ],
                    [
                        f"{np.hypot(vx or 0.0, vy or 0.0):.1f} ft/s"
                        for vx, vy in zip(p["vx"], p["vy"], strict=True)
                    ],
                ]
            ),
            hovertemplate="<b>#%{text} %{customdata[0]}</b><br>"
            "%{customdata[1]} · %{customdata[2]}<extra></extra>",
        )
    )

    _arrows(fig, p)

    if looks.height:
        u, v = court.to_half(looks["x"].to_numpy(), looks["y"].to_numpy())
        better = looks["better"].to_numpy()
        fig.add_trace(  # each look's expected points under the player
            go.Scatter(
                x=u,
                y=v + 3.0,  # display y runs down the court: below the disc
                mode="text",
                text=[f"<b>{x:.2f}</b>" for x in looks["typicalPoints"]],
                textfont={
                    "size": 13,
                    "family": palette.FONT_DISPLAY,
                    "color": [
                        palette.PAGE if b else palette.COURT_LINE for b in better
                    ],
                },
                hoverinfo="skip",
            )
        )
    return fig


def _arrows(fig: go.Figure, p: pl.DataFrame) -> None:
    """Each moving player's velocity at the release as an arrow from the disc's
    edge to where they would be `ARROW_SECONDS` later."""
    for r in p.iter_rows(named=True):
        vx, vy = r["vx"] or 0.0, r["vy"] or 0.0
        if np.hypot(vx, vy) < COD_MIN_SPEED:
            continue
        (u0, u1), (v0, v1) = court.to_half(
            np.array([r["x"], r["x"] + vx * ARROW_SECONDS]),
            np.array([r["y"], r["y"] + vy * ARROW_SECONDS]),
        )
        color = (
            palette.BALL
            if r["shooter"]
            else palette.ATTACK
            if r["attack"]
            else palette.DEFENCE
        )
        fig.add_annotation(
            x=u1,
            y=v1,
            ax=u0,
            ay=v0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor=color,
            startstandoff=MARKER / 2 + 1,
        )


def _line(u, v, width: float, color: str) -> go.Scatter:
    return go.Scatter(
        x=u, y=v, mode="lines", hoverinfo="skip", line={"width": width, "color": color}
    )


def _scoreboard(fig: go.Figure, shot: dict, score: tuple[int, int]) -> None:
    """The Play view's scoreboard above the baseline: the attack's block, its
    score, the quarter and game clock over the shot clock, the defence's score
    and block, each team's logo and colour chip at the ends."""
    y0 = -FIBA.x_limit - BOARD_GAP  # display y runs up the court: above is lower
    y1 = y0 - BOARD_HEIGHT
    mid = (y0 + y1) / 2
    c, t = BOARD_CLOCK, FIBA.y_limit
    chip = 0.9
    for x0, x1, fill in (
        (-t, -c, palette.SURFACE),
        (-c, c, palette.PAGE),
        (c, t, palette.SURFACE),
        (-c - BOARD_SCORE, -c, palette.RAISED),
        (c, c + BOARD_SCORE, palette.RAISED),
        (-t, -t + chip, palette.ATTACK),
        (t - chip, t, palette.DEFENCE),
    ):
        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            fillcolor=fill,
            line={"width": 0},
            layer="below",
        )
    fig.add_shape(
        type="rect",
        x0=-t,
        x1=t,
        y0=y0,
        y1=y1,
        line={"width": 1, "color": palette.AXIS},
        layer="below",
    )
    logo = BOARD_HEIGHT * 0.7
    logo_x = t - chip - 0.6 - logo / 2  # inside the colour chip
    team_x = (c + BOARD_SCORE + logo_x - logo / 2) / 2  # between score and logo
    for side, team_id, role in (
        (-1, shot["offTeamId"], "ATTACK"),
        (1, shot["defTeamId"], "DEFENCE"),
    ):
        if (uri := logo_uri(team_id)) is not None:
            fig.add_layout_image(
                source=uri,
                xref="x",
                yref="y",
                x=side * logo_x,
                y=mid,
                sizex=logo,
                sizey=logo,
                xanchor="center",
                yanchor="middle",
                layer="above",
            )
        fig.add_annotation(
            x=side * team_x,
            y=mid,
            text=(
                f"<span style='font-size:9px;color:{palette.MUTED}'>{role}</span><br>"
                f"<b>{escape(data.team_name(team_id).upper())}</b>"
            ),
            showarrow=False,
            font={"family": palette.FONT_DISPLAY, "size": 12, "color": palette.INK},
        )
    shot_clock = f"{shot['shotClock']:.0f}" if shot["shotClock"] is not None else "–"
    score_x = c + BOARD_SCORE / 2
    fig.add_trace(
        go.Scatter(
            x=[-score_x, 0.0, 0.0, score_x],
            y=[mid, mid - 1.2, mid + 1.4, mid],
            mode="text",
            text=[
                f"<b>{score[0]}</b>",
                f"<b>Q{shot['period']} {clock(shot['gameClock'])}</b>",
                f"<b>{shot_clock}</b>",
                f"<b>{score[1]}</b>",
            ],
            textfont={
                "size": [20, 15, 13, 20],
                "color": [palette.INK, palette.INK, palette.BALL, palette.INK],
                "family": palette.FONT_DISPLAY,
            },
            hoverinfo="skip",
        )
    )

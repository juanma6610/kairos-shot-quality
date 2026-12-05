"""Shot view: how was this shot made?

Three tiles upfront: quality with the result, expected points, the shooter's archetype. Under
them the release frame on the half court, drawn as the Play view draws its court
(scoreboard above the baseline, the ten players, the closest defender joined to
the shooter, an arrow for how each player is moving, the assisting pass and the
pass before it), and beside it the README's chain as
numbers: expected points from the spot and from the play, the shot against
similar shots, the passes, and the shooter (their rank on the floor and their
season shot-making with its interval). Numbers and pictures, no hover text.
"""

from __future__ import annotations

from html import escape
from itertools import pairwise

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock, pct
from app.views.game import logo_uri
from kairoskit.court import FIBA
from kairoskit.models.kinematics import COD_MIN_SPEED

#: Each player's arrow ends where they would be this long after the release at
#: their velocity then: a sprint at 20 ft/s draws 8 ft, on a 46 ft half court;
#: slower than `COD_MIN_SPEED` (1 m/s) gets no arrow. Convention.
ARROW_SECONDS = 0.4
#: Playback frames in `frames/` per second of play (`app.build.PLAYBACK_HZ`).
_PLAYBACK_HZ = 12.5
#: Fewest season attempts for a verdict on the shooter (`shooting_grades.MIN_ATTEMPTS`).
MIN_SEASON_ATTEMPTS = 100
#: Tracking frames per second, to turn a pass's frame into seconds before the shot.
FPS = 25
#: Player discs and their shadow, as the Play view.
MARKER = 22
SHADOW_OFFSET = 0.35
#: The scoreboard above the baseline: height and gap in ft, the clock's and each
#: score's half-width; the team blocks take the rest of the court's width.
BOARD_HEIGHT, BOARD_GAP = 5.5, 0.8
BOARD_CLOCK, BOARD_SCORE = 5.0, 4.5


def render(s: nav.State) -> None:
    shots = data.table("shots")
    hit = shots.filter(pl.col("shotId") == s.shot) if s.shot else shots.head(0)
    if hit.is_empty():
        st.warning("No such shot. Pick one on the Game view.")
        if st.button("← Game"):
            nav.go(view="game", shot=None)
        return
    shot = hit.row(0, named=True)
    story = data.table("story").filter(pl.col("shotId") == shot["shotId"])
    told = story.row(0, named=True) if story.height else {}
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
    c_court, c_numbers = st.columns([3, 1.4])
    with c_court:
        if release.is_empty():
            st.info("No tracking at the release of this shot.")
        else:
            fig = release_frame(shot, release, _players(shot), _score(shot), told)
            st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
    with c_numbers:
        st.markdown(
            _expected(shot, told, shots)
            + _why(shot, similar, kind, told)
            + _passes(shot, told)
            + _shooter(shot, told),
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------- numbers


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


def describe(shot: dict) -> str:
    """The shot in a coach's words: "catch-and-shoot from left corner three"."""
    return f"{_shot_type(shot)} from {_zone(shot['zone'])}"


def result_badge(shot: dict) -> str:
    """MADE · points, or MISSED, as a badge (style: `.shot-result`)."""
    made = shot["outcome"]
    return (
        f'<em class="shot-result {"made" if made else "missed"}">'
        f"{f'MADE · {shot["points"]}' if made else 'MISSED'}</em>"
    )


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
    """The three numbers upfront: quality (with the result beside it),
    expected points, who took it."""
    q = shot["shotQuality"]
    value = 3 if shot["three"] else 2
    where = describe(shot)
    result = result_badge(shot)
    quality = _tile(
        "Shot quality",
        f"{pct(q)}{result}",
        escape(where),
        palette.quality_colors([q], 0, 1)[0] if q is not None else "",
    )
    points = _tile(
        "Expected points",
        f"{_points(shot):.2f}" if q is not None else "–",
        f"quality × {value}",
    )
    shooter = _tile(
        "Shooter archetype",
        escape(archetype.capitalize()),
        escape(_ARCHETYPE.get(archetype, "")),
    )
    return f'<div class="shot-tiles">{quality}{points}{shooter}</div>'


def _why(shot: dict, similar: pl.DataFrame, kind: str, told: dict) -> str:
    """The quality among similar shots, against an average shot from this exact
    spot (`baseline`, held out by game; the similar shots' median where there is
    none), then what the tracking saw at the release. Within a zone, quality follows the contest (rank correlation
    with the closest defender's distance 0.36 to 0.73 over the zones with 100+
    shots), but not only: the defender's distance and the gap agree in sign on
    69% of shots, so the facts are shown as evidence, not as the cause."""
    q = shot["shotQuality"]
    spot = told.get("baseline")
    base = spot if spot is not None else similar["shotQuality"].median()
    if q is None or base is None:
        return ""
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
    if shot["passerName"] and not told.get("assisterName"):
        assist = " · assist" if shot["assisted"] else ""
        facts.append(
            f'<span class="why-fact">Pass from {escape(shot["passerName"])}'
            f"{assist}</span>"
        )
    return (
        '<div class="shot-card"><div class="shot-card-title">'
        f"{escape(kind.capitalize())} · {similar.height}</div>"
        + _strip(
            similar["shotQuality"].to_numpy(),
            q,
            base,
            "spot" if spot is not None else "typical",
        )
        + f'<div class="why-facts">{"".join(facts)}</div></div>'
    )


#: The dot strip's drawing box, in SVG units: width, height, the dots' band.
_STRIP_W, _STRIP_H, _STRIP_TOP, _STRIP_BOTTOM = 300, 58, 16, 42


def _strip(qualities: np.ndarray, q: float, typical: float, label: str) -> str:
    """Every similar shot as a grey dot along 0–100% (jittered up and down so
    they don't stack), the typical as a tick labelled above, the gap to this
    shot as a bar (green above, red below), this shot as a large dot in its
    quality colour."""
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
        f'<line x1="{x(typical):.1f}" x2="{x(q):.1f}" y1="{mid}" y2="{mid}" '
        f'stroke="{palette.US if q >= typical else palette.QUALITY_RAMP[0]}" stroke-width="3"/>'
        f'<line x1="{x(typical):.1f}" x2="{x(typical):.1f}" y1="{_STRIP_TOP - 2}" '
        f'y2="{_STRIP_BOTTOM + 2}" stroke="{palette.INK}" stroke-width="1.5"/>'
        f'<text x="{x(typical):.1f}" y="10" text-anchor="middle" {small}>'
        f"{label} {pct(typical)}</text>"
        f'<circle cx="{x(q):.1f}" cy="{mid}" r="7" fill="{color}" '
        f'stroke="{palette.PAGE}" stroke-width="2"/>'
        f'<text x="4" y="{_STRIP_H - 2}" {small}>0%</text>'
        f'<text x="{_STRIP_W - 4}" y="{_STRIP_H - 2}" text-anchor="end" {small}>'
        "100%</text>"
        f'<text x="{x(q):.1f}" y="{_STRIP_H - 2}" text-anchor="middle" '
        f'font-size="10" font-weight="600" fill="{palette.INK}" '
        f'font-family="{palette.FONT}">{pct(q)}</text>'
        "</svg>"
    )


def _row(label: str, bar: str, value: str, color: str = "") -> str:
    style = f' style="color:{color}"' if color else ""
    return (
        f'<div class="ep-row"><span>{label}</span><div class="ep-track">{bar}</div>'
        f"<strong{style}>{value}</strong></div>"
    )


def _bar(start: float, end: float, scale: float, color: str) -> str:
    lo, hi = sorted((start, end))
    return (
        f'<i style="left:{100 * lo / scale:.1f}%;width:{max(100 * (hi - lo) / scale, 0.6):.1f}%;'
        f'background:{color}"></i>'
    )


def _expected(shot: dict, told: dict, shots: pl.DataFrame) -> str:
    """Expected points as bars: an average tracked shot, what the spot adds
    (`baseline` x points), what the play adds (`created` x points), this shot."""
    q, spot = shot["shotQuality"], told.get("baseline")
    if q is None or spot is None:
        return ""
    value = 3 if shot["three"] else 2
    average = float(
        shots.select(
            (pl.col("shotQuality") * (2 + pl.col("three").cast(pl.Int8))).mean()
        ).item()
    )
    here, this = spot * value, q * value
    scale = max(average, here, this) / 0.9
    up, down = palette.US, palette.QUALITY_RAMP[0]
    return (
        '<div class="shot-card">'
        '<div class="shot-card-title">Expected points</div>'
        + _row("Average", _bar(0, average, scale, palette.AXIS), f"{average:.2f}")
        + _row(
            "Spot",
            _bar(average, here, scale, up if here >= average else down),
            f"{here - average:+.2f}",
            palette.INK_SECONDARY,
        )
        + _row(
            "Play",
            _bar(here, this, scale, up if this >= here else down),
            f"{this - here:+.2f}",
            up if this >= here else down,
        )
        + '<div class="ep-total">'
        + _row(
            "This shot",
            _bar(0, this, scale, palette.quality_colors([q], 0, 1)[0]),
            f"{this:.2f}",
        )
        + "</div></div>"
    )


def _pass_list(told: dict) -> list[tuple[int, str, str, int | None]]:
    """The passes in order, numbered as on the court: `(number, passer, receiver,
    frame thrown)`. The pass before, when there is one, is 1."""
    passes = []
    if told.get("secondName") and told.get("beforeFrom") is not None:
        passes.append(
            (told["secondName"], told["assisterName"], told.get("beforeStart"))
        )
    if told.get("assisterName"):
        passes.append((told["assisterName"], None, told.get("assistStart")))
    return [(i, *row) for i, row in enumerate(passes, start=1)]


def _passes(shot: dict, told: dict) -> str:
    """One row per pass, numbered as on the court: passer → receiver, and how
    long before the shot it was thrown."""
    rows = []
    for _, passer, receiver, frame in _pass_list(told):
        to = receiver or shot["shooterName"] or ""
        when = (
            f"{(shot['startFrame'] - frame) / FPS:.1f} s" if frame is not None else "–"
        )
        rows.append(
            '<div class="pass-row">'
            f"<span>{escape(_surname(passer))} → {escape(_surname(to))}</span>"
            f"<strong>{when}</strong></div>"
        )
    if not rows:
        return ""
    if told.get("hiddenAssist"):
        rows.append('<span class="pass-tag">Hidden assist</span>')
    return (
        '<div class="shot-card"><div class="pass-head"><span class="shot-card-title">'
        'Passes</span><span class="pass-when">before the shot</span></div>'
        + "".join(rows)
        + "</div>"
    )


def _surname(name: str) -> str:
    return name.split(" ", 1)[-1] if " " in name else name


def _shooter(shot: dict, told: dict) -> str:
    """Two plain answers about the shooter. The five on the floor, best first by
    season shot-making for this kind of shot (rim, two or three; names only).
    The season: FG% against the mean quality of their attempts, and a verdict
    from the 90% interval of the gap, Above or Below average only when the
    interval clears zero."""
    parts = []
    if told.get("floor"):
        names = dict(
            zip(_players(shot)["playerId"], _players(shot)["name"], strict=True)
        )
        rows = "".join(
            f'<li class="{"me" if pid == shot["shooterId"] else ""}">'
            f"<b>{i}</b><span>{escape(_surname(names.get(pid) or ''))}</span></li>"
            for i, pid in enumerate(told["floor"], start=1)
        )
        parts.append(
            '<div class="shot-card"><div class="shot-card-title">'
            "Best at this shot on the floor</div>"
            f'<ol class="floor">{rows}</ol></div>'
        )
    if told.get("seasonFg") is not None:
        if (told.get("seasonAttempts") or 0) < MIN_SEASON_ATTEMPTS:
            verdict, tone = "Too few shots", ""
        elif told["makingLo"] > 0:
            verdict, tone = "Above-average shooter", "up"
        elif told["makingHi"] < 0:
            verdict, tone = "Below-average shooter", "down"
        else:
            verdict, tone = "Average shooter", ""
        parts.append(
            '<div class="shot-card"><div class="shot-card-title">Season</div>'
            '<div class="season-line">'
            f"<span>FG% <strong>{pct(told['seasonFg'])}</strong></span>"
            f"<span>Average quality <strong>{pct(told['seasonQuality'])}</strong></span>"
            f'<em class="{tone}">{verdict}</em></div></div>'
        )
    return "".join(parts)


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
    score: tuple[int, int],
    told: dict,
) -> go.Figure:
    """The half court at the release, drawn as the Play view: the scoreboard,
    the closest defender's
    line, the pass before (faint) and the assisting pass where they were thrown
    and caught (`told`), the ten players (the shooter ringed in the ball's
    colour) each with an arrow for how they are moving."""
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

    if closest is not None:
        u, v = court.to_half(
            np.array([shooter["x"], closest["x"]]),
            np.array([shooter["y"], closest["y"]]),
        )
        fig.add_trace(_line(u, v, 2, palette.DEFENCE))

    _passes_drawn(fig, told, players, shooter)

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
    return fig


def _passes_drawn(
    fig: go.Figure, told: dict, players: pl.DataFrame, shooter: dict
) -> None:
    """Each pass from where it was thrown to where it was caught (attack-normalised
    event locations): a faded disc with the passer's number and surname where it
    was thrown, the ball's path (dashed for the pass before), and a dotted line
    wherever the ball was carried: by the assister between catching and passing,
    by the shooter between the catch and the release."""
    jersey = dict(zip(players["playerId"], players["jersey"], strict=True))
    legs = [
        (
            told.get("secondId"),
            told.get("secondName"),
            told.get("beforeFrom"),
            told.get("beforeTo"),
            "dash",
        ),
        (
            told.get("assisterId"),
            told.get("assisterName"),
            told.get("assistFrom"),
            told.get("assistTo"),
            "solid",
        ),
    ]
    legs = [leg for leg in legs if leg[2] is not None and leg[3] is not None]
    carries = [(a[3], b[2]) for a, b in pairwise(legs)]
    if legs:
        carries.append((legs[-1][3], (shooter["x"], shooter["y"])))
    for caught, thrown in carries:
        u, v = court.to_half(
            np.array([caught[0], thrown[0]]), np.array([caught[1], thrown[1]])
        )
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="lines",
                line={"width": 2, "color": palette.BALL, "dash": "dot"},
                opacity=0.6,
                hoverinfo="skip",
            )
        )
    for passer, name, start, end, dash in legs:
        (u0, u1), (v0, v1) = court.to_half(
            np.array([start[0], end[0]]), np.array([start[1], end[1]])
        )
        fig.add_trace(
            go.Scatter(
                x=[u0, u1],
                y=[v0, v1],
                mode="lines",
                line={"width": 3, "color": palette.BALL, "dash": dash},
                hoverinfo="skip",
            )
        )
        fig.add_annotation(  # the arrowhead only, at the catch
            x=u1,
            y=v1,
            ax=u0 + 0.9 * (u1 - u0),
            ay=v0 + 0.9 * (v1 - v0),
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=1.2,
            arrowwidth=3,
            arrowcolor=palette.BALL,
            standoff=MARKER / 2,
        )
        fig.add_trace(  # the passer, faded, where they threw it
            go.Scatter(
                x=[u0],
                y=[v0],
                mode="markers+text",
                text=[f"<b>{jersey.get(passer, '')}</b>"],
                textfont={
                    "color": palette.ATTACK,
                    "size": 11,
                    "family": palette.FONT_DISPLAY,
                },
                marker={
                    "size": MARKER,
                    "color": "rgba(255, 255, 255, 0.55)",
                    "line": {"width": 2, "color": palette.ATTACK_DIM},
                },
                hoverinfo="skip",
            )
        )
        fig.add_annotation(
            x=u0,
            y=v0,
            yshift=-20,
            text=f"<b>{escape(_surname(name or ''))}</b>",
            showarrow=False,
            font={
                "family": palette.FONT_DISPLAY,
                "size": 12,
                "color": palette.COURT_LINE,
            },
        )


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
    court.scoreboard(fig, y0, y1, half=t, clock=c, score=BOARD_SCORE)
    logo = BOARD_HEIGHT * 0.7
    logo_x = t - court.SCOREBOARD_CHIP - 0.6 - logo / 2  # inside the colour chip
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

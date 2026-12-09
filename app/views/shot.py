"""Shot view: how was this shot made?

Three tiles upfront: quality with the result, expected points, the shooter's archetype. Under
them the release frame on the half court, drawn as the Play view draws its court
(scoreboard above the baseline, the ten players, the closest defender joined to
the shooter, an arrow for how each player is moving, the shooter's trail from
the catch to the release), and beside it the README's chain as
numbers: expected points from the spot and from the play, the shot against
similar shots, the passes, and the shooter (their rank on the floor and their
season shot-making with its interval). Numbers and pictures, no hover text.

What if: click a defender or the shooter, then a spot they could have reached
(`app.what_if`), and the quality is asked again with them there.
"""

from __future__ import annotations

import re
from functools import partial
from html import escape

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette, what_if
from app.palette import clock, pct
from app.views.game import logo_uri
from kairoskit.court import FIBA, is_three
from kairoskit.models.kinematics import COD_MIN_SPEED

#: Each player's arrow ends where they would be this long after the release at
#: their velocity then: a sprint at 20 ft/s draws 8 ft, on a 46 ft half court;
#: slower than `COD_MIN_SPEED` (1 m/s) gets no arrow. Convention.
ARROW_SECONDS = 0.4
#: Playback frames in `frames/` per second of play (`app.build.PLAYBACK_HZ`).
_PLAYBACK_HZ = 12.5
#: Fewest season attempts of a kind for its rate to count; below, the row is
#: greyed. Convention: under ten, one make moves the rate 10 points or more.
MIN_SPLIT_ATTEMPTS = 10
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
    release = data.table("release").filter(pl.col("shotId") == shot["shotId"])
    keys = _keys(shot["shotId"])
    moves = st.session_state.setdefault(keys["moves"], {}) if release.height else {}
    seen = _imagined(shot, release, moves)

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

    st.markdown(_tiles(seen, _archetype(shot), shot), unsafe_allow_html=True)

    c_court, c_numbers = st.columns([3, 1.4])
    with c_court:
        if release.is_empty():
            st.info("No tracking at the release of this shot.")
        else:
            _what_if(shot, seen, release, told, keys)
    with c_numbers:
        st.markdown(
            _expected(seen, told, shots, shot)
            + _why(seen, similar, kind, told, shot)
            + _passes(shot, told)
            + _shooter(shot, told),
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------- what if
def forget(keep: str | None = None) -> None:
    """Drop every what-if but the one of shot `keep`: a what-if lasts while its
    shot is open, and leaving it (another view, another shot) resets it."""
    kept = set(_keys(keep).values()) if keep else set()
    state = ("whatif-moves-", "whatif-pick-", "whatif-version-")
    for k in [k for k in st.session_state if str(k).startswith(state)]:
        if k not in kept:
            del st.session_state[k]


def _keys(sid: str) -> dict[str, str]:
    """Session-state keys of a shot's what-if: the moves, the picked player, and
    a version that renews the chart's key after each click."""
    return {k: f"whatif-{k}-{sid}" for k in ("moves", "pick", "version")}


def _moved(
    release: pl.DataFrame, moves: dict[int, tuple[float, float]]
) -> pl.DataFrame:
    """The release with moved players at their new spots, standing still."""
    if not moves:
        return release
    to = pl.DataFrame(
        {
            "playerId": list(moves),
            "mx": [xy[0] for xy in moves.values()],
            "my": [xy[1] for xy in moves.values()],
        },
        schema_overrides={"playerId": release["playerId"].dtype},
    )
    moved = pl.col("mx").is_not_null()
    return (
        release.join(to, on="playerId", how="left")
        .with_columns(
            x=pl.coalesce("mx", "x").cast(release["x"].dtype),
            y=pl.coalesce("my", "y").cast(release["y"].dtype),
            vx=pl.when(moved).then(None).otherwise("vx"),
            vy=pl.when(moved).then(None).otherwise("vy"),
        )
        .drop("mx", "my")
    )


def _imagined(
    shot: dict, release: pl.DataFrame, moves: dict[int, tuple[float, float]]
) -> dict:
    """The shot as the what-if has it, for every number on the page: the moved
    quality, the shooter's spot and its value (2 or 3), the closest defender and
    their distance. Pressure and contest level describe the real release and are
    blanked, as nothing here can recompute them. The real shot when nothing
    moved."""
    after = what_if.quality(shot, release, moves) if moves else None
    if after is None:
        return shot
    now = _moved(release, moves)
    shooter = now.filter("shooter").row(0, named=True)
    nearest = (
        now.filter(~pl.col("attack"))
        .with_columns(
            d=(
                (pl.col("x") - shooter["x"]) ** 2 + (pl.col("y") - shooter["y"]) ** 2
            ).sqrt()
        )
        .sort("d")
        .row(0, named=True)
    )
    return shot | {
        "shotQuality": after,
        "x": shooter["x"],
        "y": shooter["y"],
        "three": bool(is_three(shooter["x"], shooter["y"]))
        if shooter["playerId"] in moves
        else shot["three"],
        "closestDist": nearest["d"],
        "closestDefId": nearest["playerId"],
        "pressureMax": None,
        "contestLevel": None,
        "whatIf": True,
    }


def _what_if(
    shot: dict, seen: dict, release: pl.DataFrame, told: dict, keys: dict[str, str]
) -> None:
    """One box: the court on the left, the what-if panel in the space beside it.
    A click on a defender or the shooter picks them and shades where they could
    have got; a click there moves them. The moves live in the session, per shot."""
    moves: dict[int, tuple[float, float]] = st.session_state[keys["moves"]]
    picked = st.session_state.get(keys["pick"])
    players = _players(shot)
    with st.container(key=f"whatif-box-{shot['shotId']}"):
        c_fig, c_panel = st.columns([2.5, 1], gap="small")
        with c_fig:
            fig = release_frame(
                seen,
                _moved(release, moves),
                players,
                _score(shot),
                told,
                ghosts=release.filter(pl.col("playerId").is_in(list(moves))),
                picked=picked,
            )
            key = f"whatif-chart-{shot['shotId']}-{st.session_state.get(keys['version'], 0)}"
            st.plotly_chart(
                fig,
                config={"displayModeBar": False},
                width="stretch",
                key=key,
                on_select=partial(_on_click, key=key, keys=keys),
                selection_mode="points",
            )
        with c_panel:
            if shot["chanceId"] and st.button(
                "▶ Watch the play",
                key=f"watch-{shot['shotId']}",
                type="primary",
                width="stretch",
            ):
                nav.go(
                    view="play",
                    game=shot["gameId"],
                    chance=shot["chanceId"],
                    shot=shot["shotId"],
                )
            st.markdown(
                _panel(shot, seen, release, players, moves, picked),
                unsafe_allow_html=True,
            )
            if moves and st.button(
                "Reset", key=f"whatif-reset-{shot['shotId']}", width="stretch"
            ):
                st.session_state[keys["moves"]] = {}
                st.session_state[keys["pick"]] = None
                st.session_state[keys["version"]] = (
                    st.session_state.get(keys["version"], 0) + 1
                )
                st.rerun()


def _panel(
    shot: dict,
    seen: dict,
    release: pl.DataFrame,
    players: pl.DataFrame,
    moves: dict[int, tuple[float, float]],
    picked: int | None,
) -> str:
    """The what-if panel: quality and expected points, real against moved, the
    change, and each moved player with how far they went; before any move, the
    two steps."""
    names = dict(zip(players["playerId"], players["name"], strict=True))
    jerseys = dict(zip(players["playerId"], players["jersey"], strict=True))
    who = lambda pid: (
        f"#{jerseys.get(pid) or ''} {escape(_surname(names.get(pid) or ''))}"
    )
    q, after = shot["shotQuality"], seen["shotQuality"]
    head = '<div class="whatif-panel"><div class="whatif-title">What if</div>'
    if picked is not None:
        status = (
            f'<div class="whatif-picked">{who(picked)}<span>pick a spot</span></div>'
        )
    else:
        status = ""
    if not moves or q is None:
        return (
            head
            + status
            + '<ol class="whatif-steps"><li>Click a defender or the shooter</li>'
            "<li>Click a spot in the shaded area: where they could have "
            "got to in time</li></ol>"
            '<p class="whatif-note">All stats are recomputed for this alternate scenario.</p></div>'
        )
    # Each number in its own colour, from the attack's side: a step back
    # beyond the arc can lower the quality yet raise the expected points.
    before_pts, after_pts = _points(shot), _points(seen)
    tone = _tone(after - q)
    pts_tone = _tone(after_pts - before_pts)
    real = release.select("playerId", "x", "y").rows()
    went = {
        pid: np.hypot(x - moves[pid][0], y - moves[pid][1])
        for pid, x, y in real
        if pid in moves
    }
    rows = "".join(
        f"<li><span>{who(pid)}</span><em>{d:.1f} ft</em></li>"
        for pid, d in went.items()
    )
    return (
        head + '<div class="whatif-metric"><small>Shot quality</small>'
        f'<div><span class="was">{pct(q)}</span><span class="arrow">→</span>'
        f'<strong class="{tone}">{pct(after)}</strong></div>'
        "</div>"
        '<div class="whatif-metric"><small>Expected points</small>'
        f'<div><span class="was">{before_pts:.2f}</span><span class="arrow">→</span>'
        f'<strong class="{pts_tone}">{after_pts:.2f}</strong></div>'
        f'<em class="{pts_tone}">{after_pts - before_pts:+.2f}</em></div>'
        f'<div class="whatif-sub">Moved</div><ul class="whatif-moved">{rows}</ul>'
        + status
        + "</div>"
    )


def _tone(change: float) -> str:
    """`up` or `down` for a change in the attack's favour or against it, blank
    within half a point of quality (or 0.005 expected points) of none."""
    return "up" if change > 0.005 else "down" if change < -0.005 else ""


def _on_click(*, key: str, keys: dict[str, str]) -> None:
    """A click on a player picks them (again: unpicks); a click on a reachable
    spot moves the picked player there. Either way the chart gets a new key, so
    its selection does not fire twice."""
    try:
        points = st.session_state[key].selection.points
    except (AttributeError, KeyError):
        return
    for point in points:
        custom = point.get("customdata")
        if not isinstance(custom, (list, tuple)) or not custom:
            continue
        if len(custom) >= 5 and custom[3] == "pick":
            pid = int(custom[4])
            picked = st.session_state.get(keys["pick"])
            st.session_state[keys["pick"]] = None if picked == pid else pid
        elif custom[0] == "move" and st.session_state.get(keys["pick"]) is not None:
            moves = dict(st.session_state.get(keys["moves"], {}))
            moves[int(st.session_state[keys["pick"]])] = (
                float(custom[1]),
                float(custom[2]),
            )
            st.session_state[keys["moves"]] = moves
            st.session_state[keys["pick"]] = None
        else:
            continue
        st.session_state[keys["version"]] = st.session_state.get(keys["version"], 0) + 1
        return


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


def _tiles(shot: dict, archetype: str, real: dict) -> str:
    """The three numbers upfront: quality (with the result beside it),
    expected points, who took it. In a what-if (`shot` moved, `real` as it
    was): the moved numbers, a WHAT IF badge for the result, the real ones
    under them."""
    q = shot["shotQuality"]
    value = 3 if shot["three"] else 2
    where = escape(describe(real))
    result = result_badge(shot)
    was_q = was_pts = ""
    if shot.get("whatIf"):
        result = '<em class="shot-result whatif">What if</em>'
        was_q = f"was {pct(real['shotQuality'])} · "
        was_pts = f"was {_points(real):.2f} · "
    quality = _tile(
        "Shot quality",
        f"{pct(q)}{result}",
        was_q + where,
        palette.quality_colors([q], 0, 1)[0] if q is not None else "",
    )
    points = _tile(
        "Expected points",
        f"{_points(shot):.2f}" if q is not None else "–",
        f"{was_pts}quality × {value}",
    )
    shooter = _tile(
        "Shooter archetype",
        escape(archetype.capitalize()),
        escape(_ARCHETYPE.get(archetype, "")),
    )
    return f'<div class="shot-tiles">{quality}{points}{shooter}</div>'


def _why(shot: dict, similar: pl.DataFrame, kind: str, told: dict, real: dict) -> str:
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
        f"{escape(kind.capitalize())} · {similar.height} shots</div>"
        + _strip(
            similar["shotQuality"].to_numpy(),
            q,
            base,
            "this spot" if spot is not None else "typical",
            was=real["shotQuality"] if shot.get("whatIf") else None,
        )
        + f'<div class="why-facts">{"".join(facts)}</div></div>'
    )


#: The dot strip's drawing box, in SVG units: width, height, the dots' band.
_STRIP_W, _STRIP_H, _STRIP_TOP, _STRIP_BOTTOM = 300, 58, 16, 42


def _strip(
    qualities: np.ndarray,
    q: float,
    typical: float,
    label: str,
    was: float | None = None,
) -> str:
    """Every similar shot as a grey dot along 0–100% (jittered up and down so
    they don't stack), the typical as a tick labelled above, the gap to this
    shot as a bar (green above, red below), this shot as a large dot in its
    quality colour; in a what-if, the real shot (`was`) as a hollow ring."""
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
        + (
            f'<circle cx="{x(was):.1f}" cy="{mid}" r="6" fill="none" '
            f'stroke="{palette.INK_SECONDARY}" stroke-width="1.5" stroke-dasharray="2 2"/>'
            if was is not None
            else ""
        )
        + f'<circle cx="{x(q):.1f}" cy="{mid}" r="7" fill="{color}" '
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


def _expected(shot: dict, told: dict, shots: pl.DataFrame, real: dict) -> str:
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
        '<div class="pass-head"><span class="shot-card-title">Expected points'
        '</span><span class="pass-when">How the look was built</span></div>'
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
            "What if" if shot.get("whatIf") else "This shot",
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
    Then their season on this kind of shot (`_season`)."""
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
            '<div class="shot-card"><div class="pass-head">'
            '<span class="shot-card-title">Best at this shot on the floor</span>'
            '<span class="pass-when">Season shot-making</span></div>'
            f'<ol class="floor">{rows}</ol></div>'
        )
    parts.append(_season(shot))
    return "".join(parts)


def _season_zone(zone: str) -> tuple[str, str] | None:
    """The aggregates' zone for a tracked one, and its name: "Corner threes"."""
    if zone == "ra":
        return "zone_restricted_area", "Restricted-area shots"
    if zone == "key":
        return "zone_paint_non_ra", "Paint shots"
    if "corner three" in zone:
        return "zone_corner_3", "Corner threes"
    if zone.endswith("three"):
        return "zone_above_break_3", "Above-the-break threes"
    if zone.endswith("two"):
        return "zone_mid_range", "Midrange twos"
    return None


def _season(shot: dict) -> str:
    """The shooter's season on this kind of shot, from the 293-game aggregates:
    from this zone, of this type, contested or not, each made / attempted
    against the league's rate. A row under `MIN_SPLIT_ATTEMPTS` is greyed."""
    splits = data.table("splits")
    me = splits.filter(pl.col("playerId") == shot["shooterId"])
    if me.is_empty():
        return ""
    me = me.row(0, named=True)
    value = "three" if shot["three"] else "two"
    kinds = [_season_zone(shot["zone"])]
    if shot["complexShotType"]:
        snake = re.sub(r"([A-Z])", r"_\1", shot["complexShotType"]).lower()
        kinds.append((f"cst_{snake}", f"{_shot_type(shot).capitalize()} shots"))
    if shot["contestLevel"] in _CONTEST:
        contested = not _CONTEST[shot["contestLevel"]][1]
        kinds.append(
            (
                f"{'' if contested else 'un'}contested_{value}",
                f"{'Contested' if contested else 'Uncontested'} {value}s",
            )
        )
    rows = []
    for kind in kinds:
        if kind is None or f"{kind[0]}_attempts" not in me:
            continue
        column, name = kind
        tried, made = me[f"{column}_attempts"], me[f"{column}_mades"]
        league = splits[f"{column}_mades"].sum() / max(
            splits[f"{column}_attempts"].sum(), 1
        )
        rate = made / tried if tried else None
        tone = (
            "few" if tried < MIN_SPLIT_ATTEMPTS else "up" if rate >= league else "down"
        )
        rows.append(
            f'<div class="split-row {tone}"><span>{escape(name)}</span>'
            f"<em>{made}/{tried}</em><strong>{pct(rate) if rate is not None else '–'}"
            f"</strong><small>{pct(league)}</small></div>"
        )
    if not rows:
        return ""
    return (
        '<div class="shot-card"><div class="pass-head">'
        '<span class="shot-card-title">This shot, all season</span>'
        '<span class="pass-when">League</span></div>' + "".join(rows) + "</div>"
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
    score: tuple[int, int],
    told: dict,
    ghosts: pl.DataFrame | None = None,
    picked: int | None = None,
) -> go.Figure:
    """The half court at the release, drawn as the Play view: the scoreboard,
    the closest defender's line, the shooter's trail from the catch (`told`),
    the ten players (the shooter
    ringed in the ball's colour) each with an arrow for how they are moving.

    For the what-if: `ghosts`, the real spots of players moved elsewhere, faded
    and joined to where they now stand; `picked`, a player whose reachable
    spots are drawn as a faint clickable field. The shooter's and defenders'
    discs carry ("pick", playerId) for the click that picks them."""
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

    _shooter_trail(fig, told, shooter)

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
                    # the what-if: a click on the shooter or a defender picks them
                    [
                        "pick" if sh or not a else ""
                        for sh, a in zip(is_shooter, attack, strict=True)
                    ],
                    p["playerId"].to_numpy(),
                ]
            ),
            hovertemplate="<b>#%{text} %{customdata[0]}</b><br>"
            "%{customdata[1]} · %{customdata[2]}<extra></extra>",
            # teammates can't be moved: no pointer on them (`style.py`)
            # and the what-if's step 1 lights over the ones that can (`style.py`)
            meta=[
                "pick" if sh or not a else "inert"
                for sh, a in zip(is_shooter, attack, strict=True)
            ],
        )
    )

    _arrows(fig, p)
    _what_if_layer(fig, shot, p, ghosts, picked)
    return fig


#: Spacing, in ft, of the clickable field of spots a picked player could reach.
FIELD_STEP = 1.0


def _what_if_layer(
    fig: go.Figure,
    shot: dict,
    p: pl.DataFrame,
    ghosts: pl.DataFrame | None,
    picked: int | None,
) -> None:
    """Ghosts of moved players and the picked player's reachable field (the
    player discs themselves carry the click that picks them)."""
    if ghosts is not None and ghosts.height:
        now = p.select("playerId", nx="x", ny="y")
        g = ghosts.join(now, on="playerId")
        for r in g.iter_rows(named=True):
            u, v = court.to_half(
                np.array([r["x"], r["nx"]]), np.array([r["y"], r["ny"]])
            )
            fig.add_trace(
                go.Scatter(
                    x=u,
                    y=v,
                    mode="lines",
                    line={"width": 1.5, "color": palette.MUTED, "dash": "dot"},
                    hoverinfo="skip",
                )
            )
        u, v = court.to_half(g["x"].to_numpy(), g["y"].to_numpy())
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="markers",
                marker={
                    "size": MARKER,
                    "color": "rgba(255, 255, 255, 0.35)",
                    "line": {"width": 1.5, "color": palette.MUTED},
                },
                hoverinfo="skip",
            )
        )
    movable = p.filter(pl.col("shooter") | ~pl.col("attack"))
    if picked is not None and picked in movable["playerId"].to_list():
        who = movable.filter(pl.col("playerId") == picked).row(0, named=True)
        xs, ys = np.meshgrid(
            np.arange(-FIBA.x_limit, 0.01, FIELD_STEP),
            np.arange(-FIBA.y_limit, FIBA.y_limit + 0.01, FIELD_STEP),
        )
        xs, ys = xs.ravel(), ys.ravel()
        # reach is measured from the real spot at the release, not the moved one,
        # so moves don't stack (a 3 ft step stays 3 ft from where they stood)
        real = (
            ghosts.filter(pl.col("playerId") == picked) if ghosts is not None else None
        )
        origin = real.row(0, named=True) if real is not None and real.height else who
        ok = what_if.reachable(shot, origin, bool(who["shooter"]), xs, ys)
        xs, ys = xs[ok], ys[ok]
        u, v = court.to_half(xs, ys)
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="markers",
                marker={"size": 9, "color": palette.BALL, "opacity": 0.22},
                customdata=np.column_stack([np.full(len(xs), "move"), xs, ys]),
                hoverinfo="none",
                meta="move",  # lights the what-if's step 2 (`style.py`)
            )
        )
        u, v = court.to_half(np.array([who["x"]]), np.array([who["y"]]))
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="markers",
                marker={
                    "size": MARKER + 12,
                    "color": "rgba(0, 0, 0, 0)",
                    "line": {"width": 3, "color": palette.BALL},
                },
                hoverinfo="skip",
            )
        )


def _shooter_trail(fig: go.Figure, told: dict, shooter: dict) -> None:
    """The shooter's trail: a dotted line from where they caught the assisting
    pass (attack-normalised event location) to where they released the shot."""
    caught = told.get("assistTo")
    if caught is None:
        return
    u, v = court.to_half(
        np.array([caught[0], shooter["x"]]), np.array([caught[1], shooter["y"]])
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

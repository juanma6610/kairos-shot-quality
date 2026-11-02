"""Shot view: was this a good shot, and why?

The four numbers for now; the release frame with the closest defender's line and
the control disc come next (`app/DESIGN.md`).
"""

from __future__ import annotations

import polars as pl
import streamlit as st

from app import data, nav
from app.palette import clock, pct


def render(s: nav.State) -> None:
    shots, typicals = data.table("shots"), data.table("typicals")
    hit = shots.filter(pl.col("shotId") == s.shot) if s.shot else shots.head(0)
    if hit.is_empty():
        st.warning("No such shot. Pick one on the Game view.")
        if st.button("← Game"):
            nav.go(view="game", shot=None)
        return
    shot = hit.row(0, named=True)
    typical = _typical(typicals, shot["zone"])

    if st.button("← Game"):
        nav.go(
            view="game",
            game=shot["gameId"],
            team=s.team or shot["offTeamId"],
            shot=None,
        )
    st.subheader(
        f"{shot['shooterName'] or 'Unknown shooter'} · Q{shot['period']} "
        f"{clock(shot['gameClock'])} · {data.team_name(shot['offTeamId'])} "
        f"v {data.team_name(shot['defTeamId'])}"
    )

    result = f"made, {shot['points']} pts" if shot["outcome"] else "missed"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Shot quality, ours",
        pct(shot["xfg"]),
        f"SkillCorner {pct(shot['shotQuality'])} · {result}",
        delta_color="off",
        help="P(make) rebuilt from tracking and the shipped shot columns, predicted "
        "by a model that never saw this game, beside SkillCorner's own.",
    )
    if shot["inPlay"] and shot["closestDefTime"] is not None:
        c2.metric(
            "Closest defender",
            f"{shot['closestDefTime']:.1f} s away",
            _vs(shot["closestDefTime"], typical["closestDefTime"], "s"),
            help="Seconds the quickest defender needed to reach the shooter at the "
            "release, with their velocity, against shots from this zone.",
        )
        c3.metric(
            "Pressure on the shooter",
            f"{shot['pressureMax']:.2f}",
            _vs(shot["pressureMax"], typical["pressureMax"], "", ".2f"),
            delta_color="inverse",
            help="NBA's Defensive Pressure Score of the strongest defender, 0 to 1, "
            "against shots from this zone.",
        )
    else:
        c2.metric(
            "Closest defender", "not in play", help="The release frame is not in play."
        )
        c3.metric("Pressure on the shooter", "not in play")
    if shot["shotClock"] is not None:
        c4.metric(
            "Shot clock",
            f"{shot['shotClock']:.0f} s left",
            _vs(shot["shotClock"], typical["shotClock"], "s", ".0f"),
            help="Shot clock at the release, read the frame before a reset, against "
            "shots from this zone.",
        )
    else:
        c4.metric("Shot clock", "–")
    st.caption(
        f"Typicals are medians over shots from the {shot['zone']} zone in the ten games"
        + (", pooled over every zone for lack of shots." if typical["pooled"] else ".")
    )
    st.info(
        "The release frame, the closest defender's line and the control disc come next."
    )


def _typical(typicals: pl.DataFrame, zone: str) -> dict:
    hit = typicals.filter(pl.col("zone") == zone)
    if hit.is_empty():
        hit = typicals.filter(pl.col("zone") == "all")
    return hit.row(0, named=True)


def _vs(value: float, typical: float | None, unit: str, fmt: str = ".1f") -> str | None:
    """`+0.4 s vs typical 0.7 s`: the difference, then the reference."""
    if typical is None:
        return None
    sep = " " if unit else ""
    return f"{value - typical:+{fmt}}{sep}{unit} vs typical {typical:{fmt}}{sep}{unit}"

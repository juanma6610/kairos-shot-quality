"""Shot view: was this a good shot, and why?

The release frame on the half court: the ten players with the shooter
spotlighted, the defender quickest to the shooter joined to them by a line that
says how far away in seconds, the shaded disc of who would reach the floor
around the shooter first, and the last two seconds of the shooter's and that
defender's paths. Beside it the four numbers, each against the zone's typical.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from app import court, data, nav, palette
from app.palette import clock, pct

#: Seconds of path drawn before the release.
TRAIL_SECONDS = 2.0
#: Playback frames in `frames/` per second of play (`app.build.PLAYBACK_HZ`).
_PLAYBACK_HZ = 12.5
_TRACKING_HZ = 25
MARKER, SPOTLIGHT = 15, 20
#: Feet between the resampled points of the control disc.
DISC_STEP = 0.25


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

    c_back, c_title, c_play = st.columns([1, 6, 2])
    if c_back.button("← Game"):
        nav.go(
            view="game",
            game=shot["gameId"],
            team=s.team or shot["offTeamId"],
            shot=None,
        )
    c_title.subheader(
        f"{shot['shooterName'] or 'Unknown shooter'} · Q{shot['period']} "
        f"{clock(shot['gameClock'])} · {data.team_name(shot['offTeamId'])} "
        f"v {data.team_name(shot['defTeamId'])}"
    )
    if shot["possessionId"] and c_play.button("See the possession →"):
        nav.go(view="play", possession=shot["possessionId"], game=shot["gameId"])

    release = data.table("release").filter(pl.col("shotId") == shot["shotId"])
    c_court, c_numbers = st.columns([3, 1])
    with c_court:
        if release.is_empty():
            st.info("No tracking at the release of this shot.")
        else:
            fig = release_frame(
                shot, release, _disc(shot), _trails(shot, release), _players(shot)
            )
            st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")
            st.caption(
                "At the release. Shading: who would reach each spot around the shooter "
                "first, from everyone's position and velocity. The line: the defender "
                "quickest to the shooter and the seconds they needed. Faint paths: the last "
                f"{TRAIL_SECONDS:.0f} s of the shooter and that defender."
            )
    with c_numbers:
        _numbers(shot, typical)


# --------------------------------------------------------------------- numbers


def _numbers(shot: dict, typical: dict) -> None:
    result = f"made, {shot['points']} pts" if shot["outcome"] else "missed"
    st.metric(
        "Shot quality, ours",
        pct(shot["xfg"]),
        f"SkillCorner {pct(shot['shotQuality'])} · {result}",
        delta_color="off",
        help="P(make) rebuilt from tracking and the shipped shot columns, predicted "
        "by a model that never saw this game, beside SkillCorner's own.",
    )
    if shot["closestDefTime"] is not None:
        st.metric(
            "Closest defender",
            f"{shot['closestDefTime']:.1f} s away",
            _vs(shot["closestDefTime"], typical["closestDefTime"], "s"),
            help="Seconds the quickest defender needed to reach the shooter at the "
            "release, with their velocity, against shots from this zone.",
        )
    else:
        st.metric("Closest defender", "–", help="No tracking at the release.")
    if shot["pressureMax"] is not None:
        st.metric(
            "Pressure on the shooter",
            f"{shot['pressureMax']:.2f}",
            _vs(shot["pressureMax"], typical["pressureMax"], "", ".2f"),
            delta_color="inverse",
            help="NBA's Defensive Pressure Score of the strongest defender, 0 to 1, "
            "against shots from this zone.",
        )
    else:
        st.metric(
            "Pressure on the shooter",
            "not in play",
            help="The release frame is not in play.",
        )
    if shot["shotClock"] is not None:
        st.metric(
            "Shot clock",
            f"{shot['shotClock']:.0f} s left",
            _vs(shot["shotClock"], typical["shotClock"], "s", ".0f"),
            help="Shot clock at the release, read the frame before a reset, against "
            "shots from this zone.",
        )
    else:
        st.metric("Shot clock", "–")
    st.caption(
        f"Typicals are medians over shots from the {shot['zone']} zone in the ten games"
        + (", pooled over every zone for lack of shots." if typical["pooled"] else ".")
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


# ----------------------------------------------------------------------- data


def _disc(shot: dict) -> dict | None:
    hit = data.table("control").filter(pl.col("shotId") == shot["shotId"])
    return hit.row(0, named=True) if hit.height else None


def _players(shot: dict) -> pl.DataFrame:
    """`playerId`, `jersey`, `name` for the shot's game."""
    return (
        data.table("players")
        .filter(pl.col("gameId") == shot["gameId"])
        .select("playerId", "jersey", "name")
    )


def _trails(shot: dict, release: pl.DataFrame) -> pl.DataFrame:
    """The shooter's and the closest defender's playback frames over the last
    `TRAIL_SECONDS` before the release, oriented as the release is."""
    who = [shot["shooterId"]] + (
        [shot["closestDefId"]] if shot["closestDefId"] is not None else []
    )
    back = round(TRAIL_SECONDS * _TRACKING_HZ)
    return (
        data.frames(shot["gameId"])
        .filter(
            pl.col("period") == shot["period"],
            pl.col("frameIdx").is_between(
                shot["startFrame"] - back, shot["startFrame"]
            ),
            pl.col("playerId").is_in(who),
        )
        .select("playerId", "frameIdx", "x", "y")
        .sort("playerId", "frameIdx")
    )


# --------------------------------------------------------------------- figure


def release_frame(
    shot: dict,
    release: pl.DataFrame,
    disc: dict | None,
    trails: pl.DataFrame,
    players: pl.DataFrame,
) -> go.Figure:
    """The half court at the release: disc, trails, the ten players, the line."""
    fig = court.half_court()
    fig.update_layout(height=560)
    if disc is not None:
        _add_disc(fig, disc)

    p = release.join(players, on="playerId", how="left").with_columns(
        pl.col("jersey").fill_null(""), pl.col("name").fill_null("")
    )
    shooter = p.filter("shooter").row(0, named=True)
    closest = (
        p.filter(pl.col("playerId") == shot["closestDefId"]).row(0, named=True)
        if shot["closestDefId"] is not None
        and (p["playerId"] == shot["closestDefId"]).any()
        else None
    )

    for who, pid in (
        ("attack", shooter["playerId"]),
        ("defence", closest and closest["playerId"]),
    ):
        path = (
            trails.filter(pl.col("playerId") == pid)
            if pid is not None
            else trails.head(0)
        )
        if path.height:
            end = shooter if who == "attack" else closest
            u, v = court.to_half(
                np.append(path["x"].to_numpy(), end["x"]),
                np.append(path["y"].to_numpy(), end["y"]),
            )
            fig.add_trace(
                go.Scatter(
                    x=u,
                    y=v,
                    mode="lines",
                    hoverinfo="skip",
                    showlegend=False,
                    line={
                        "width": 2,
                        "color": palette.ATTACK_DIM
                        if who == "attack"
                        else palette.DEFENCE_DIM,
                    },
                )
            )

    if closest is not None:
        u, v = court.to_half(
            np.array([shooter["x"], closest["x"]]),
            np.array([shooter["y"], closest["y"]]),
        )
        fig.add_trace(
            go.Scatter(
                x=u,
                y=v,
                mode="lines",
                hoverinfo="skip",
                showlegend=False,
                line={"width": 2, "color": palette.DEFENCE},
            )
        )
        fig.add_annotation(
            x=float(u.mean()),
            y=float(v.mean()),
            text=f"{closest['timeToReach']:.1f} s",
            showarrow=False,
            bgcolor=palette.SURFACE,
            bordercolor=palette.DEFENCE,
            borderwidth=1,
            borderpad=3,
            font={"color": palette.INK, "size": 12},
        )

    spotlight = [shooter["playerId"]] + ([closest["playerId"]] if closest else [])
    for attack, color, dim in (
        (True, palette.ATTACK, palette.ATTACK_DIM),
        (False, palette.DEFENCE, palette.DEFENCE_DIM),
    ):
        for lit in (False, True):
            part = p.filter(
                pl.col("attack") == attack, pl.col("playerId").is_in(spotlight) == lit
            )
            if part.is_empty():
                continue
            u, v = court.to_half(part["x"].to_numpy(), part["y"].to_numpy())
            is_shooter = part["shooter"].to_numpy()
            fig.add_trace(
                go.Scatter(
                    x=u,
                    y=v,
                    mode="markers+text",
                    showlegend=False,
                    text=part["jersey"].to_list(),
                    textfont={
                        "color": "#ffffff" if lit else palette.INK_SECONDARY,
                        "size": 9,
                        "family": palette.FONT,
                    },
                    marker={
                        "size": np.where(is_shooter, SPOTLIGHT, MARKER),
                        "color": color if lit else dim,
                        "line": {"width": 2 if lit else 0, "color": palette.SURFACE},
                    },
                    customdata=np.column_stack(
                        [
                            part["name"].to_numpy(),
                            [
                                f"{t:.1f} s to the shooter"
                                if t is not None
                                else "shooter"
                                if sh
                                else "attacker"
                                for t, sh in zip(
                                    part["timeToReach"].to_list(),
                                    is_shooter,
                                    strict=True,
                                )
                            ],
                        ]
                    ),
                    hovertemplate="<b>#%{text} %{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
                )
            )

    for name, color in (("attack", palette.ATTACK), ("defence", palette.DEFENCE)):
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name=name,
                hoverinfo="skip",
                marker={"size": MARKER, "color": color},
            )
        )
    return fig


def _add_disc(fig: go.Figure, disc: dict) -> None:
    """The control disc as a heatmap: the 1 ft points resampled onto a finer grid
    inside the disc, transparent outside it, so its edge is round."""
    from scipy.interpolate import griddata

    xs, ys, p = (
        np.asarray(disc[c], dtype=float) for c in ("discX", "discY", "pAttack")
    )
    u, v = court.to_half(xs, ys)
    cu, cv = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    radius = (u.max() - u.min()) / 2
    gu = np.arange(u.min(), u.max() + DISC_STEP / 2, DISC_STEP)
    gv = np.arange(v.min(), v.max() + DISC_STEP / 2, DISC_STEP)
    mu, mv = np.meshgrid(gu, gv)
    z = griddata((u, v), p, (mu, mv), method="linear")
    z[(mu - cu) ** 2 + (mv - cv) ** 2 > radius**2] = np.nan
    fig.add_trace(
        go.Heatmap(
            x=gu,
            y=gv,
            z=z,
            zmin=0.0,
            zmax=1.0,
            colorscale=palette.CONTROL_SCALE,
            zsmooth="best",
            opacity=0.6,
            hoverinfo="skip",
            showlegend=False,
            colorbar={
                "title": {"text": "first to the spot", "side": "right"},
                "tickvals": [0.05, 0.5, 0.95],
                "ticktext": ["defence", "even", "attack"],
                "thickness": 10,
                "len": 0.45,
                "y": 0.72,
                "x": 1.0,
                "outlinewidth": 0,
                "tickfont": {"color": palette.INK_SECONDARY},
            },
        )
    )

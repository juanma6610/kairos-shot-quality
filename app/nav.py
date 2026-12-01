"""Where the app is: the view and its keys, kept in the URL.

A view is addressed by query string — `?view=play&chance=chance-114086-1-12` — so a
screen can be bookmarked, sent to a colleague, and reproduced by the video
script. `go` replaces the state and reruns; `state` reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

VIEWS = ("game", "shot", "play")


@dataclass(frozen=True)
class State:
    view: str = "game"
    game: int | None = None
    team: int | None = None
    side: str = "taken"
    shot: str | None = None
    chance: str | None = None


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def state() -> State:
    q = st.query_params
    view = q.get("view", "game")
    return State(
        view=view if view in VIEWS else "game",
        game=_int(q.get("game")),
        team=_int(q.get("team")),
        side=q.get("side", "taken")
        if q.get("side") in ("taken", "allowed")
        else "taken",
        shot=q.get("shot"),
        chance=q.get("chance"),
    )


def go(**changes) -> None:
    """Move to a new state and rerun. Keys given as None are dropped."""
    current = {k: v for k, v in vars(state()).items() if v is not None}
    current.update(changes)
    st.query_params.clear()
    for key, value in current.items():
        if value is not None:
            st.query_params[key] = str(value)
    st.rerun()


def set_quietly(**changes) -> None:
    """Record state in the URL without a rerun, for widget-driven changes."""
    for key, value in changes.items():
        if value is None:
            st.query_params.pop(key, None)
        else:
            st.query_params[key] = str(value)


#: The switch's labels, by view.
_LABELS = {"game": "Game", "shot": "Shot", "play": "Play"}


def switcher(
    current: str,
    *,
    game: int,
    team: int | None,
    shot: str | None,
    chance: str | None,
) -> None:
    """The Shot and Play views' one way around: a Game | Shot | Play switch in
    place of back and forward buttons. Shot and Play are the same moment seen
    two ways, so either opens the other; Game goes back to the game. A view the
    moment lacks (a play with no shot, a shot with no chance) is left out."""
    views = [
        v
        for v in ("game", "shot", "play")
        if v == "game" or (shot, chance)[v == "play"]
    ]
    picked = st.segmented_control(
        "View",
        views,
        default=current,
        format_func=_LABELS.get,
        key=f"switch-{current}-{shot}-{chance}",
        label_visibility="collapsed",
    )
    if picked is None or picked == current:
        return
    if picked == "game":
        go(view="game", game=game, team=team, shot=None, chance=None)
    elif picked == "shot":
        go(view="shot", game=game, shot=shot, chance=None)
    else:
        go(view="play", game=game, chance=chance, shot=shot)

"""Where the app is: the view and its keys, kept in the URL.

A view is addressed by query string — `?view=shot&shot=shot-114086-1-12` — so a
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
    possession: str | None = None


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
        possession=q.get("possession"),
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

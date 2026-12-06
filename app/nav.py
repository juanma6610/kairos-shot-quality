"""Where the app is: the view and its keys, kept in the URL.

A view is addressed by query string — `?view=play&chance=114086-1-12` — so a
screen can be bookmarked, sent to a colleague, and reproduced by the video
script. `go` replaces the state and reruns; `state` reads it.

The URL is kept short, and `state` restores what it leaves out: shot and chance
ids drop their `shot-` / `chance-` prefix, `game` is dropped when a shot or
chance names it (their ids start with it), and defaults (`view=game`,
`side=taken`) are not written.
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


#: The prefix each id carries in the tables and leaves out of the URL.
_PREFIX = {"shot": "shot-", "chance": "chance-"}
#: Values not written to the URL, as `state` assumes them.
_DEFAULTS = {"view": "game", "side": "taken"}


def _id(key: str, value: str | None) -> str | None:
    """A shot or chance id from the URL, prefixed as in the tables."""
    if value is None or value.startswith(_PREFIX[key]):
        return value
    return _PREFIX[key] + value


def _game_of(event_id: str | None) -> int | None:
    """The game a shot or chance id names: `shot-114086-1-0` -> 114086."""
    if event_id is None:
        return None
    return _int(event_id.split("-")[1]) if event_id.count("-") >= 3 else None


def state() -> State:
    q = st.query_params
    view = q.get("view", "game")
    shot, chance = _id("shot", q.get("shot")), _id("chance", q.get("chance"))
    return State(
        view=view if view in VIEWS else "game",
        game=_int(q.get("game")) or _game_of(shot) or _game_of(chance),
        team=_int(q.get("team")),
        side=q.get("side", "taken")
        if q.get("side") in ("taken", "allowed")
        else "taken",
        shot=shot,
        chance=chance,
    )


def _write(**changes) -> None:
    """Merge `changes` into the state and write it to the URL, short."""
    params = {k: v for k, v in vars(state()).items() if v is not None}
    params.update(changes)
    params = {k: v for k, v in params.items() if v is not None}
    for key, prefix in _PREFIX.items():
        if key in params:
            params[key] = str(params[key]).removeprefix(prefix)
    named = {_game_of(_id(k, params.get(k))) for k in _PREFIX} - {None}
    if params.get("game") is not None and named == {_int(str(params["game"]))}:
        del params["game"]
    st.query_params.from_dict(
        {k: str(v) for k, v in params.items() if _DEFAULTS.get(k) != str(v)}
    )


def go(**changes) -> None:
    """Move to a new state and rerun. Keys given as None are dropped."""
    _write(**changes)
    st.rerun()


def set_quietly(**changes) -> None:
    """Record state in the URL without a rerun, for widget-driven changes."""
    _write(**changes)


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

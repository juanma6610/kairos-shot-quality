"""The coaching interface. `uv run --group app python -m app`, or directly:

uv run --group app streamlit run app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)  # `app` is project code, not installed

from app import data, nav, style, what_if
from app.views import game, play, shot

st.set_page_config(
    page_title="KairosLabs", layout="wide", initial_sidebar_state="collapsed"
)
style.inject()

if data.missing() and data.remote():
    with st.spinner("Loading games…"):
        data.download()
if missing := data.missing():
    st.error(
        f"Tables missing from {data.app_dir()}: {missing}. "
        f"Run `uv run python -m app.build` first."
    )
    st.stop()
if stale := data.stale():
    names = " ".join(stale)
    st.error(
        "Tables built by an older `app/build.py`, missing columns: "
        + "; ".join(f"{t}: {cols}" for t, cols in stale.items())
        + f". Run `uv run python -m app.build --only {names} --force`."
    )
    st.stop()

VIEWS = {"game": game.render, "shot": shot.render, "play": play.render}
style.masthead(nav.state().view)
shot.forget(nav.state().shot if nav.state().view == "shot" else None)
VIEWS[nav.state().view](nav.state())
what_if.warm()  # after the page is drawn: the what-if model, in the background

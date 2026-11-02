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

from app import data, nav
from app.views import game, play, shot

st.set_page_config(
    page_title="ACB coaching", layout="wide", initial_sidebar_state="collapsed"
)

if missing := data.missing():
    st.error(
        f"Tables missing from {data.app_dir()}: {missing}. "
        f"Run `uv run python -m app.build` first."
    )
    st.stop()

VIEWS = {"game": game.render, "shot": shot.render, "play": play.render}
VIEWS[nav.state().view](nav.state())

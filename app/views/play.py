"""Play view: what did the offence run, and what did the defence do? Next."""

from __future__ import annotations

import streamlit as st

from app import nav


def render(s: nav.State) -> None:
    if st.button("← Game"):
        nav.go(view="game", possession=None)
    st.info(
        "The Play view comes after the Shot view: the possession replayed, its "
        "timeline, and plays like it."
    )

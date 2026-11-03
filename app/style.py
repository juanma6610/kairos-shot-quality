"""The app's look beyond the theme file: type, the stat tiles, buttons, the
wordmark. One stylesheet, injected once per run by `inject`."""

from __future__ import annotations

import streamlit as st

from app import palette

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, .stApp, [class*="st-"] {{ font-family: {palette.FONT}; }}
.stApp {{ background: {palette.PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1480px; }}

h1, h2, h3, [data-testid="stHeadingWithActionElements"] h3 {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 600; letter-spacing: .01em;
  color: {palette.INK};
}}

/* Stat tiles: a label in small caps, the number in the condensed cut, the comparison under it. */
[data-testid="stMetric"] {{
  background: {palette.SURFACE}; border: 1px solid {palette.GRID};
  border-left: 3px solid {palette.US}; border-radius: 4px;
  padding: .65rem .9rem .55rem; margin-bottom: .55rem;
}}
[data-testid="stMetricLabel"] p {{
  text-transform: uppercase; letter-spacing: .09em; font-size: .7rem; font-weight: 600;
  color: {palette.INK_SECONDARY};
}}
[data-testid="stMetricValue"] {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 600; font-size: 2.3rem; line-height: 1.05;
  color: {palette.INK};
}}
[data-testid="stMetricDelta"] {{ font-size: .82rem; }}

.stButton > button {{
  border-radius: 3px; border: 1px solid {palette.AXIS}; background: {palette.SURFACE};
  color: {palette.INK}; font-weight: 500;
}}
.stButton > button:hover {{ border-color: {palette.US}; color: {palette.US}; }}
[data-testid="stCaptionContainer"] p {{ color: {palette.MUTED}; }}
hr {{ border-color: {palette.GRID}; }}

.wordmark {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 700; font-size: 1.05rem;
  letter-spacing: .16em; text-transform: uppercase; color: {palette.INK};
  padding-bottom: .4rem; margin-bottom: .6rem; border-bottom: 1px solid {palette.GRID};
}}
.wordmark span {{ color: {palette.US}; }}
.wordmark small {{
  font-family: {palette.FONT}; font-weight: 400; letter-spacing: .04em; text-transform: none;
  color: {palette.MUTED}; margin-left: .8rem; font-size: .8rem;
}}
</style>
"""


def inject() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="wordmark">ACB <span>film room</span>'
        "<small>Liga ACB 2025/26 · ten tracked games</small></div>",
        unsafe_allow_html=True,
    )

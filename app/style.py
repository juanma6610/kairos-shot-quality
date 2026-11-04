"""The app's look beyond the theme file: type, the stat tiles, buttons, the
wordmark. One stylesheet, injected once per run by `inject`."""

from __future__ import annotations

import streamlit as st

from app import palette

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, .stApp {{ font-family: {palette.FONT}; }}
.stApp {{ background: {palette.PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1800px; }}

h1, h2, h3, [data-testid="stHeadingWithActionElements"] h3 {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 600; letter-spacing: .01em;
  color: {palette.INK};
}}
[data-testid="stHeadingWithActionElements"] a {{ display: none !important; }}

.matchup-scoreboard {{
  display: flex; align-items: center; justify-content: center; gap: .45rem;
  min-height: 3.2rem; padding: .35rem .65rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.matchup-scoreboard-team {{
  display: flex; align-items: center; justify-content: space-between; gap: .45rem;
  flex: 1; min-width: 0;
}}
.matchup-team-identity {{
  display: flex; align-items: center; gap: .4rem; min-width: 0;
}}
.matchup-team-identity img, .team-logo-fallback {{
  width: 32px; height: 32px; object-fit: contain; flex: 0 0 32px;
}}
.team-logo-fallback {{
  display: grid; place-items: center; border-radius: 50%;
  background: {palette.RAISED}; color: {palette.INK_SECONDARY};
  font: 600 .7rem {palette.FONT};
}}
.matchup-team-identity span {{
  display: flex; flex-direction: column; min-width: 0;
}}
.matchup-team-identity small {{
  color: {palette.MUTED}; font-size: .58rem; font-weight: 600; letter-spacing: .1em;
}}
.matchup-team-identity strong {{
  overflow: hidden; color: {palette.INK}; font: 600 .83rem {palette.FONT_DISPLAY};
  text-overflow: ellipsis; white-space: nowrap;
}}
.matchup-score {{
  color: {palette.INK_SECONDARY}; font: 600 1.65rem/.95 {palette.FONT_DISPLAY};
}}
.matchup-score.winning {{ color: {palette.US}; }}
.matchup-score-separator {{ color: {palette.MUTED}; font-size: 1rem; }}

.game-context-heading {{
  display: flex; align-items: center; gap: .35rem; margin-bottom: .45rem;
  color: {palette.INK}; font: 600 1rem {palette.FONT_DISPLAY};
}}
.game-context-heading img, .game-context-heading .team-logo-fallback {{
  width: 28px; height: 28px; flex-basis: 28px;
}}
.game-context-grid {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .35rem;
}}
.game-context-stat {{
  display: flex; flex-direction: column; gap: .12rem; min-width: 0;
  padding: .35rem; background: {palette.RAISED}; border-radius: 3px;
}}
.game-context-stat small {{
  color: {palette.INK_SECONDARY}; font-size: .6rem; line-height: 1.15;
}}
.game-context-stat strong {{
  color: {palette.INK}; font: 600 .98rem {palette.FONT_DISPLAY};
}}
.game-context-stat > small:last-child {{
  color: {palette.MUTED}; font-size: .58rem;
}}

.player-leaderboard {{
  display: flex; flex-direction: column; gap: .15rem; padding: 0; margin: .2rem 0 0;
  list-style: none;
}}
.player-grade-heading {{
  display: flex; align-items: center; gap: .35rem; min-width: 0;
  color: {palette.INK}; font: 600 .85rem {palette.FONT_DISPLAY};
}}
.player-grade-heading img, .player-grade-heading .team-logo-fallback {{
  width: 24px; height: 24px; flex: 0 0 24px;
}}
.player-grade-heading strong {{
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}
.player-grade-label {{
  margin: .15rem 0 .35rem; color: #fff;
  font-size: .7rem; font-weight: 600; line-height: 1.2;
}}
.player-grade-row {{
  display: grid; grid-template-columns: minmax(0, 1fr) 1.5rem;
  align-items: center; gap: .3rem; min-height: 2rem; padding: .2rem .3rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.player-grade-identity {{
  display: flex; align-items: center; gap: .35rem; min-width: 0;
}}
.player-grade-jersey {{
  color: {palette.INK_SECONDARY}; font: 600 .68rem {palette.FONT_DISPLAY};
}}
.player-grade-identity strong {{
  overflow: hidden; color: {palette.INK}; font: 500 .78rem {palette.FONT};
  text-overflow: ellipsis; white-space: nowrap;
}}
.player-grade-value {{
  color: {palette.INK}; font: 600 .9rem {palette.FONT_DISPLAY}; text-align: right;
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
        '<div class="wordmark">ShotLab <span>film room</span></div>',
        unsafe_allow_html=True,
    )

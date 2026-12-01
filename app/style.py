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

/* The game banner: scoreboard over the game-flow line, as one card. The gap
   keeps the line clear of the team names (Streamlit pulls markdown up 1rem). */
.st-key-game-banner {{
  gap: .6rem; padding: .2rem .3rem .3rem; background: {palette.SURFACE};
  border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.st-key-game-banner .matchup-scoreboard {{ border: 0; margin-bottom: .6rem; }}
.st-key-game-banner .matchup-team-identity {{ gap: .7rem; }}
.st-key-game-banner .matchup-team-identity img,
.st-key-game-banner .team-logo-fallback {{
  width: 72px; height: 72px; flex: 0 0 72px;
}}
.st-key-game-banner .matchup-team-identity small {{ font-size: .74rem; }}
.st-key-game-banner .matchup-team-identity strong {{ font-size: 1.7rem; }}
.st-key-game-banner .matchup-score {{ font-size: 2.4rem; }}
/* Home and away in their own colours, as their halves of the game-flow line
   and their tiles below. */
.st-key-game-banner {{
  border-left: 4px solid {palette.HOME}; border-right: 4px solid {palette.AWAY};
}}
.st-key-game-banner .matchup-scoreboard-team small {{ color: {palette.HOME}; }}
.st-key-game-banner .matchup-away small {{ color: {palette.AWAY}; }}
.st-key-game-banner .matchup-score.winning {{ color: {palette.HOME}; }}
.st-key-game-banner .matchup-away .matchup-score.winning {{ color: {palette.AWAY}; }}
[class*="st-key-team-numbers-home"] [data-testid="stMetric"] {{
  border-left-color: {palette.HOME};
}}
[class*="st-key-team-numbers-away"] [data-testid="stMetric"] {{
  border-left-color: {palette.AWAY};
}}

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

.play-matchup-title {{
  display: grid; grid-template-columns: minmax(0, 1fr) minmax(14rem, 1.5fr) minmax(0, 1fr);
  align-items: center; gap: 1rem; min-height: 4.2rem;
  padding: .45rem .8rem; background: {palette.SURFACE};
  border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.play-matchup-team {{
  display: flex; align-items: center; gap: .6rem; min-width: 0;
  color: {palette.INK}; font: 600 1rem {palette.FONT_DISPLAY};
}}
.play-matchup-team:last-child {{ justify-content: flex-end; text-align: right; }}
.play-matchup-team img, .play-matchup-team .team-logo-fallback {{
  width: 40px; height: 40px; object-fit: contain; flex: 0 0 40px;
}}
.play-matchup-team .team-logo-fallback {{ font: 600 .7rem {palette.FONT}; }}
.play-matchup-team span {{ overflow: hidden; text-overflow: ellipsis; }}
.play-matchup-team small {{
  display: block; color: {palette.MUTED}; font: 600 .58rem {palette.FONT};
  letter-spacing: .1em; text-transform: uppercase;
}}
.play-matchup-action {{ min-width: 0; text-align: center; }}
.play-matchup-action strong {{
  display: block; color: {palette.INK}; font: 600 1.15rem {palette.FONT_DISPLAY};
}}
.play-matchup-action small {{ color: {palette.INK_SECONDARY}; font-size: .75rem; }}

/* Shot view: four tiles upfront, then the "why" and "better shot" cards. */
.shot-tiles {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .6rem;
  margin-bottom: .6rem;
}}
.shot-tile {{
  display: flex; flex-direction: column; padding: .55rem .85rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID};
  border-left: 3px solid {palette.AXIS}; border-radius: 4px;
}}
.shot-tile small, .shot-card-title {{
  color: {palette.MUTED}; font: 600 .62rem {palette.FONT}; letter-spacing: .1em;
  text-transform: uppercase;
}}
.shot-tile strong {{ color: {palette.INK}; font: 600 2.1rem/1.05 {palette.FONT_DISPLAY}; }}
.shot-tile span {{ color: {palette.INK_SECONDARY}; font-size: .75rem; }}
.shot-card {{
  padding: .65rem .8rem; margin-bottom: .6rem; background: {palette.SURFACE};
  border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.shot-card-title {{ margin-bottom: .45rem; font-size: .7rem; color: {palette.INK_SECONDARY}; }}
.shot-card .up {{ color: {palette.US}; }}
.shot-card .down {{ color: {palette.QUALITY_RAMP[0]}; }}
.why-kind {{ color: {palette.INK}; font: 600 .95rem {palette.FONT_DISPLAY}; }}
.why-strip {{ display: block; width: 100%; height: auto; margin: .3rem 0 .2rem; }}
.why-verdict {{ margin-bottom: .6rem; color: {palette.INK_SECONDARY}; font-size: .82rem; }}
.why-verdict strong {{ font: 600 1.15rem {palette.FONT_DISPLAY}; }}
.why-facts {{ display: flex; flex-wrap: wrap; gap: .35rem; }}
.why-fact {{
  padding: .1rem .45rem; border-radius: 3px; background: {palette.RAISED};
  font-size: .72rem; color: {palette.INK_SECONDARY};
}}
.look-verdict {{ display: flex; align-items: baseline; gap: .5rem; margin-bottom: .45rem; }}
.look-verdict strong {{ color: {palette.INK}; font: 600 1.6rem/1 {palette.FONT_DISPLAY}; }}
.look-verdict span {{ color: {palette.INK_SECONDARY}; font-size: .82rem; }}
.looks {{ display: flex; flex-direction: column; gap: .25rem; padding: 0; margin: 0; list-style: none; }}
.looks li {{
  display: grid; grid-template-columns: minmax(0, 1fr) auto 4rem; gap: .5rem;
  align-items: baseline; margin: 0; padding: .25rem .5rem;
  border: 1px solid {palette.GRID}; border-radius: 3px;
}}
.looks li.better {{ border-color: {palette.US}; }}
.looks li span {{
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: {palette.INK}; font: 600 .82rem {palette.FONT_DISPLAY};
}}
.looks li strong {{ color: {palette.INK}; font: 600 1rem {palette.FONT_DISPLAY}; }}
.looks li em {{ color: {palette.MUTED}; font-size: .7rem; font-style: normal; text-align: right; }}
.looks li em.open {{ color: {palette.US}; }}

/* The game strip: an HTML card under an invisible full-size button. */
.game-card {{
  display: flex; flex-direction: column; gap: .15rem; padding: .35rem .45rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
  transition: border-color .12s, background .12s;
}}
.game-card.lit {{ background: {palette.RAISED}; border-color: {palette.US}; }}
.game-card small {{
  color: {palette.MUTED}; font: 600 .62rem {palette.FONT}; letter-spacing: .06em;
  text-transform: uppercase;
}}
.game-card-team {{ display: flex; align-items: center; justify-content: space-between; }}
.game-card-team img, .game-card-team .team-logo-fallback {{
  width: 20px; height: 20px; object-fit: contain;
}}
.game-card-team strong {{
  color: {palette.INK_SECONDARY}; font: 600 .95rem {palette.FONT_DISPLAY};
  font-variant-numeric: tabular-nums;
}}
.game-card-team strong.won {{ color: {palette.INK}; }}
.game-card.lit .game-card-team strong.won {{ color: {palette.US}; }}
[class*="st-key-gamecard-"] {{ position: relative; gap: 0; }}
[class*="st-key-gamecard-"]:hover .game-card:not(.lit) {{ border-color: {palette.AXIS}; background: {palette.RAISED}; }}
/* Play view: the layer chips sit inside the replay's box, on its surface. */
.st-key-replay-box {{
  background: {palette.SURFACE}; border-radius: .5rem; padding: .6rem .6rem 0;
}}
.st-key-replay-box [data-testid="stButtonGroup"] {{ padding: 2px 0 .3rem; }}
[class*="st-key-gamecard-"] .stElementContainer:has(.stButton) {{
  position: absolute; inset: 0; z-index: 2; margin: 0;
}}
[class*="st-key-gamecard-"] .stButton,
[class*="st-key-gamecard-"] .stButton button {{
  width: 100%; height: 100%; min-height: 0; opacity: 0; cursor: pointer;
}}

.quality-legend {{
  display: flex; flex-direction: column; align-items: center; gap: .3rem;
}}
.quality-legend-title {{
  color: {palette.MUTED}; font: 600 .58rem {palette.FONT}; letter-spacing: .1em;
  text-align: center; text-transform: uppercase;
}}
.quality-legend-scale {{ display: flex; gap: .3rem; height: 260px; }}
.quality-legend-bar {{ width: 10px; height: 100%; border-radius: 5px; }}
.quality-legend-ticks {{
  display: flex; flex-direction: column; justify-content: space-between;
  margin: -.4rem 0; color: {palette.INK_SECONDARY};
  font: 600 .66rem {palette.FONT_DISPLAY}; font-variant-numeric: tabular-nums;
}}

/* Team stats over the lower half of the shot chart (`CHART_HEIGHT`, 600 px, in
   app/views/game.py), away from the hoop where most shots are: pulled up by its
   own height plus Streamlit's gap between elements, so the chart keeps its size
   underneath. */
.stats-overlay {{
  position: relative; z-index: 5; box-sizing: border-box;
  height: 300px; margin-top: calc(-300px - 1rem); overflow-y: auto;
  padding: .6rem .7rem; background: {palette.SURFACE}; opacity: .97;
  border: 1px solid {palette.AXIS}; border-radius: 4px;
}}
.stats-overlay .game-context-grid {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
.game-context-rating {{ border-top: 2px solid {palette.US}; }}

.roster {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .4rem;
  margin-bottom: 1rem;
}}
.roster-team {{
  min-width: 0; padding: .4rem .5rem; background: {palette.SURFACE};
  border: 1px solid {palette.GRID}; border-top: 3px solid; border-radius: 4px;
}}
.roster-attack {{ border-top-color: {palette.ATTACK}; }}
.roster-defence {{ border-top-color: {palette.DEFENCE}; }}
.roster-title {{
  margin-bottom: .3rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: {palette.INK}; font: 600 .8rem {palette.FONT_DISPLAY}; text-transform: uppercase;
}}
.roster ol {{ padding: 0; margin: 0; list-style: none; }}
.roster li {{
  display: flex; gap: .4rem; align-items: baseline; min-width: 0; margin: 0;
  line-height: 1.5;
}}
.roster-number {{
  flex: 0 0 1.4rem; text-align: right; font: 700 .82rem {palette.FONT_DISPLAY};
  font-variant-numeric: tabular-nums;
}}
.roster-attack .roster-number {{ color: {palette.ATTACK}; }}
.roster-defence .roster-number {{ color: {palette.DEFENCE}; }}
.roster-name {{
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  color: {palette.INK_SECONDARY}; font-size: .78rem;
}}

.play-log {{ margin-bottom: 1rem; }}
.play-log-title {{
  margin-bottom: .4rem; color: {palette.MUTED}; font: 600 .62rem {palette.FONT};
  letter-spacing: .1em; text-transform: uppercase;
}}
.play-log-list {{
  display: flex; flex-direction: column; gap: .25rem; padding: 0; margin: 0;
  list-style: none;
}}
.play-log-row {{
  display: grid; grid-template-columns: 2.6rem minmax(0, 1fr); gap: .5rem;
  align-items: baseline; padding: .4rem .55rem; margin: 0;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.play-log-time {{
  color: {palette.MUTED}; font: 600 .72rem {palette.FONT_DISPLAY};
  font-variant-numeric: tabular-nums;
}}
.play-log-row strong {{
  color: {palette.INK}; font: 600 .95rem {palette.FONT_DISPLAY};
}}
.play-log-detail {{
  margin-left: .4rem; color: {palette.INK_SECONDARY}; font-size: .8rem;
}}
.play-log-row small {{
  display: block; color: {palette.MUTED}; font-size: .72rem; line-height: 1.3;
}}
.play-log-empty {{ color: {palette.MUTED}; font-size: .8rem; list-style: none; }}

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
/* The Game view's two tiles per team, smaller. */
[class*="st-key-team-numbers"] [data-testid="stMetric"] {{
  padding: .4rem .65rem .35rem; margin-bottom: .3rem;
}}
[class*="st-key-team-numbers"] [data-testid="stMetricLabel"] p {{ font-size: .6rem; }}
[class*="st-key-team-numbers"] [data-testid="stMetricValue"] {{ font-size: 1.6rem; }}
[class*="st-key-team-numbers"] [data-testid="stMetricDelta"] {{ font-size: .7rem; }}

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

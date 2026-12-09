"""The app's look beyond the theme file: type, the stat tiles, buttons, the
wordmark. One stylesheet, injected once per run by `inject`."""

from __future__ import annotations

import streamlit as st

from app import guide, palette

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');

html, body, .stApp {{ font-family: {palette.FONT}; }}
.stApp {{ background: {palette.PAGE}; }}
[data-testid="stHeader"] {{ background: transparent; }}
/* Laid out for laptop and desktop screens: below `min-width` the page keeps
   its layout and scrolls sideways (a phone pinch-zooms) rather than stacking
   its columns, which would separate the overlays pinned to the charts. */
.block-container {{
  padding: .6rem 1.5rem 2rem; max-width: 1800px; min-width: 1200px;
}}
/* The stylesheet and the cursor script draw nothing, but each would take a
   row and its gap above the masthead. Hidden, they still apply and run. */
.stElementContainer:has([data-testid="stMarkdownContainer"] style),
.stElementContainer:has([data-testid="stHtml"] script) {{ display: none; }}
/* Streamlit stacks columns on narrow windows (a media query on the window,
   not the page): keep them side by side, as at 1200 px. */
@media (max-width: 1200px) {{
  [data-testid="stColumn"] {{ min-width: 0 !important; }}
  /* Centred, a wider page would overflow both sides and its left part could
     not be scrolled to: pin it to the left so it overflows to the right. */
  .block-container {{ margin-left: 0 !important; }}
  [data-testid="stMain"] {{ overflow-x: auto !important; align-items: flex-start !important; }}
}}

h1, h2, h3, [data-testid="stHeadingWithActionElements"] h3 {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 600; letter-spacing: .01em;
  color: {palette.INK};
}}
[data-testid="stHeadingWithActionElements"] a {{ display: none !important; }}

/* The game banner: scoreboard over the game-flow line, as one card. The gap
   keeps the line clear of the team names (Streamlit pulls markdown up 1rem). */
.st-key-game-banner {{
  gap: 0; padding: .2rem .3rem .3rem; background: {palette.SURFACE};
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
  color: {palette.MUTED}; font-size: .72rem; font-weight: 600; letter-spacing: .1em;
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

/* Shot view: three tiles upfront, then the expected points, similar shots,
   pass and shooter cards. */
.shot-tiles {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .6rem;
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
.shot-result {{
  margin-left: .6rem; padding: .1rem .45rem; border-radius: 3px; vertical-align: middle;
  font: 600 .9rem {palette.FONT_DISPLAY}; font-style: normal; letter-spacing: .04em;
  color: {palette.PAGE};
}}
.shot-result.made {{ background: {palette.US}; }}
.shot-result.missed {{ background: {palette.MUTED}; }}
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
.why-facts {{ display: flex; flex-wrap: wrap; gap: .35rem; }}
.why-fact {{
  padding: .1rem .45rem; border-radius: 3px; background: {palette.RAISED};
  font-size: .72rem; color: {palette.INK_SECONDARY};
}}
.ep-row {{
  display: grid; grid-template-columns: 4.2rem minmax(0, 1fr) 3rem; gap: .6rem;
  align-items: center; height: 1.7rem;
}}
.ep-row span {{ color: {palette.INK_SECONDARY}; font-size: .8rem; }}
.ep-row strong {{
  text-align: right; color: {palette.INK}; font: 600 1.1rem {palette.FONT_DISPLAY};
}}
.ep-track {{ position: relative; height: 12px; }}
.ep-track i {{ position: absolute; top: 0; height: 12px; border-radius: 3px; }}
.ep-total {{ margin-top: .2rem; padding-top: .2rem; border-top: 1px solid {palette.GRID}; }}
[class*="st-key-whatif-box"] {{
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 6px;
  padding: .8rem 1rem .8rem .4rem;
}}
.whatif-panel {{ padding-top: 3.4rem; }}
.whatif-title {{
  color: {palette.MUTED}; font: 600 .66rem {palette.FONT}; letter-spacing: .12em;
  text-transform: uppercase; padding-bottom: .5rem; margin-bottom: .9rem;
  border-bottom: 1px solid {palette.GRID};
}}
.whatif-metric {{ margin-bottom: 1.1rem; }}
.whatif-metric small {{
  display: block; color: {palette.INK_SECONDARY}; font-size: .74rem; margin-bottom: .1rem;
}}
.whatif-metric div {{ display: flex; align-items: baseline; gap: .45rem; }}
.whatif-metric .was {{ color: {palette.MUTED}; font: 600 1.15rem {palette.FONT_DISPLAY}; }}
.whatif-metric .arrow {{ color: {palette.MUTED}; font-size: .9rem; }}
.whatif-metric strong {{ color: {palette.INK}; font: 600 2.1rem/1 {palette.FONT_DISPLAY}; }}
.whatif-metric em {{
  font: 600 .8rem {palette.FONT}; font-style: normal; color: {palette.INK_SECONDARY};
}}
.whatif-panel .up {{ color: {palette.US}; }}
.whatif-panel .down {{ color: {palette.QUALITY_RAMP[0]}; }}
.whatif-sub {{
  color: {palette.MUTED}; font: 600 .62rem {palette.FONT}; letter-spacing: .1em;
  text-transform: uppercase; margin: .3rem 0 .35rem;
}}
.whatif-moved {{ list-style: none; padding: 0; margin: 0 0 .9rem; }}
.whatif-moved li {{
  display: flex; justify-content: space-between; padding: .3rem 0;
  border-bottom: 1px solid {palette.GRID}; color: {palette.INK}; font-size: .85rem;
}}
.whatif-moved em {{ color: {palette.INK_SECONDARY}; font-style: normal; }}
.whatif-picked {{
  display: flex; flex-direction: column; gap: .1rem; margin: .2rem 0 .9rem;
  padding: .5rem .7rem; border-left: 3px solid {palette.BALL}; background: {palette.RAISED};
  color: {palette.INK}; font-weight: 600; font-size: .9rem;
}}
.whatif-picked span {{ color: {palette.INK_SECONDARY}; font-weight: 400; font-size: .76rem; }}
.whatif-steps {{
  margin: 0; padding-left: 1.1rem; color: {palette.INK_SECONDARY}; font-size: .84rem;
  line-height: 1.9;
}}
.whatif-steps li {{ transition: color .15s; }}
/* The step a hover would take lights up (`_CURSOR_JS` sets `data-hot`). */
.stApp:has(.js-plotly-plot[data-hot="pick"]) .whatif-steps li:nth-child(1),
.stApp:has(.js-plotly-plot[data-hot="move"]) .whatif-steps li:nth-child(2) {{
  color: {palette.US}; font-weight: 600;
}}
.split-row {{
  display: grid; grid-template-columns: minmax(0, 1fr) 3.2rem 2.6rem 2.6rem;
  gap: .4rem; align-items: baseline; height: 1.7rem;
}}
.split-row span {{ color: {palette.INK}; font: 600 .9rem {palette.FONT_DISPLAY}; }}
.split-row em {{ color: {palette.INK_SECONDARY}; font-style: normal; font-size: .78rem; text-align: right; }}
.split-row strong {{ font: 700 .95rem {palette.FONT_DISPLAY}; text-align: right; }}
.split-row small {{ color: {palette.MUTED}; font-size: .78rem; text-align: right; }}
.split-row.up strong {{ color: {palette.US}; }}
.split-row.down strong {{ color: {palette.QUALITY_RAMP[0]}; }}
.split-row.few span, .split-row.few strong, .split-row.few em {{ color: {palette.MUTED}; }}
.split-foot {{ margin-top: .3rem; color: {palette.MUTED}; font-size: .7rem; text-align: right; }}
.whatif-note {{ margin: .6rem 0 0; color: {palette.MUTED}; font-size: .76rem; }}
.shot-result.whatif {{ background: {palette.BALL}; color: {palette.PAGE}; }}
.pass-head {{ display: flex; justify-content: space-between; align-items: baseline; }}
.pass-when {{ color: {palette.MUTED}; font-size: .68rem; }}
.pass-row {{
  display: grid; grid-template-columns: minmax(0, 1fr) 3rem; gap: .5rem;
  align-items: center; height: 1.7rem;
}}
.pass-row span {{ color: {palette.INK}; font: 600 .9rem {palette.FONT_DISPLAY}; }}
.pass-tag {{
  display: inline-block; margin-top: .35rem; padding: .1rem .5rem; border-radius: 3px;
  border: 1px solid {palette.US}; color: {palette.US}; font: 600 .75rem {palette.FONT_DISPLAY};
  letter-spacing: .04em; text-transform: uppercase;
}}
.pass-row strong {{ text-align: right; color: {palette.INK}; font: 600 1.1rem {palette.FONT_DISPLAY}; }}
.floor {{ display: flex; flex-direction: column; gap: .15rem; margin: 0; padding: 0; list-style: none; }}
.floor li {{
  display: flex; align-items: center; gap: .6rem; margin: 0; padding: .15rem .4rem;
  border-radius: 3px; color: {palette.INK_SECONDARY}; font: 600 .9rem {palette.FONT_DISPLAY};
}}
.floor li b {{ width: 1rem; color: {palette.MUTED}; font-weight: 600; }}
.floor li.me {{ background: {palette.RAISED}; color: {palette.INK}; box-shadow: inset 3px 0 0 {palette.BALL}; }}

/* The game strip: an HTML card under an invisible full-size button. */
.game-card {{
  display: flex; flex-direction: column; gap: 0; padding: .2rem .4rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
  transition: border-color .12s, background .12s;
}}
.game-card.lit {{ background: {palette.RAISED}; border-color: {palette.US}; }}
.game-card small {{
  color: {palette.MUTED}; font: 600 .56rem/1.2 {palette.FONT}; letter-spacing: .06em;
  text-transform: uppercase;
}}
.game-card-team {{ display: flex; align-items: center; justify-content: space-between; }}
.game-card-team img, .game-card-team .team-logo-fallback {{
  width: 16px; height: 16px; object-fit: contain;
}}
.game-card-team strong {{
  color: {palette.INK_SECONDARY}; font: 600 .85rem/1.25 {palette.FONT_DISPLAY};
  font-variant-numeric: tabular-nums;
}}
.game-card-team strong.won {{ color: {palette.INK}; }}
.game-card.lit .game-card-team strong.won {{ color: {palette.US}; }}
[class*="st-key-gamecard-"] {{ position: relative; gap: 0; }}
[class*="st-key-gamecard-"]:hover .game-card:not(.lit) {{ border-color: {palette.AXIS}; background: {palette.RAISED}; }}
/* Game view: each shot chart's panel, its controls a header row right on top
   of the court. The filter as small-caps tabs, team stats as a text link. */
[class*="st-key-shot-panel-"] {{
  gap: 0; background: {palette.SURFACE}; border-radius: 4px; padding: .35rem .8rem 0;
}}
[class*="st-key-shot-results"] button[data-variant="segmented_control"] {{
  min-height: 0; height: 26px; padding: 0 .7rem; background: transparent;
  border: 0; border-radius: 0; border-bottom: 2px solid {palette.GRID};
  color: {palette.MUTED};
}}
[class*="st-key-shot-results"] button[data-variant="segmented_control"][aria-checked="true"] {{
  background: transparent; border-bottom-color: {palette.US}; color: {palette.INK};
}}
[class*="st-key-shot-results"] button[data-variant="segmented_control"]:hover {{ color: {palette.INK}; }}
[class*="st-key-shot-results"] button p,
[class*="st-key-stats-link-"] button p {{
  display: block; margin: 0; font: 600 .62rem/1 {palette.FONT}; letter-spacing: .1em;
  text-transform: uppercase;
}}
[class*="st-key-stats-link-"] .stButton > button {{
  display: flex; align-items: center;
  min-height: 0; height: 26px; padding: 0 .2rem; background: transparent; border: 0;
  color: {palette.INK_SECONDARY};
}}
[class*="st-key-stats-link-"] .stButton > button:hover {{ color: {palette.US}; }}
[class*="st-key-stats-link-"] button p {{ display: flex; align-items: center; }}
[class*="st-key-stats-link-"] button p::after {{
  margin-left: .35rem; font-size: 1.15rem; font-weight: 400; letter-spacing: 0;
}}
[class*="st-key-stats-link-show"] button p::after {{ content: "›"; }}
[class*="st-key-stats-link-hide"] button p::after {{ content: "✕"; font-size: .8rem; }}
/* The quarter names under the momentum chart, as buttons: plain labels, the
   one shown lit. */
[class*="st-key-quarter-"] .stButton button {{
  min-height: 0; height: 18px; padding: 0; background: transparent; border: 0;
  color: {palette.MUTED};
}}
[class*="st-key-quarter-"] .stButton button:hover,
[class*="st-key-quarter-on-"] .stButton button {{ color: {palette.US}; }}
[class*="st-key-quarter-"] button p {{
  margin: 0; font: 600 .62rem/1 {palette.FONT}; letter-spacing: .1em;
}}
/* The time window's and the picked shooter's chips after the tabs: click to clear. */
[class*="st-key-chip-"] .stButton button {{
  display: flex; align-items: center; min-height: 0; height: 22px; padding: 0 .55rem;
  background: {palette.RAISED}; border: 1px solid {palette.AXIS}; border-radius: 11px;
  color: {palette.INK};
}}
[class*="st-key-chip-"] .stButton button:hover {{
  border-color: {palette.US}; color: {palette.US};
}}
[class*="st-key-chip-"] button p {{
  display: flex; align-items: center; margin: 0;
  font: 600 .62rem/1 {palette.FONT}; letter-spacing: .08em; text-transform: uppercase;
}}
[class*="st-key-chip-"] button p::after {{
  content: "✕"; margin-left: .4rem; font-size: .7rem;
}}
/* Play view: the replay's box, and the layer switches in the empty band left of
   the court, just above the ▶ / ❚❚ buttons, so the controls sit together. */
.st-key-replay-box {{
  position: relative;
  background: {palette.SURFACE}; border-radius: .5rem; padding: .6rem .6rem 0;
}}
.st-key-replay-layers {{
  position: absolute; left: 5.4rem; top: 262px; z-index: 3; width: 6.5rem;
}}
/* Label over its switch, so the rail fits the band at narrower widths too. */
.st-key-replay-layers label {{
  flex-direction: column-reverse; align-items: flex-start; gap: .3rem;
}}
.st-key-replay-layers [data-testid="stWidgetLabel"] p,
.st-key-replay-layers label p {{
  color: {palette.INK_SECONDARY}; font: 600 .62rem {palette.FONT};
  letter-spacing: .1em; text-transform: uppercase;
}}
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
/* Hover help, one card everywhere: Streamlit's `help=` tooltips and the
   chips' `data-tip`. A heading in bold (`**Title**` first in the help text)
   sits above the body in small caps. */
[data-testid="stTooltipContent"],
.why-fact[data-tip]:hover::after {{
  max-width: 290px; padding: .65rem .8rem;
  background: {palette.RAISED}; border: 1px solid {palette.AXIS};
  border-left: 3px solid {palette.US}; border-radius: 6px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, .45);
  color: {palette.INK_SECONDARY}; font: 400 .78rem/1.45 {palette.FONT};
  letter-spacing: normal; text-transform: none; text-align: left;
}}
/* Streamlit pulls markdown up 1rem, which would clip the last line here. */
[data-testid="stTooltipContent"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
[data-testid="stTooltipContent"] p {{ margin: 0 0 .3rem; font-size: .78rem; line-height: 1.45; }}
[data-testid="stTooltipContent"] p:last-child {{ margin-bottom: 0; }}
[data-testid="stTooltipContent"] strong {{
  color: {palette.INK}; font-weight: 600; font-size: .68rem;
  letter-spacing: .1em; text-transform: uppercase;
}}
.why-fact[data-tip] {{ position: relative; cursor: help; }}
.why-fact[data-tip]:hover::after {{
  content: attr(data-tip); position: absolute; left: 0; bottom: calc(100% + 8px);
  z-index: 20; width: 240px; white-space: normal; pointer-events: none;
}}

/* Plotly puts a pointer on the whole plot; keep it for what can be clicked:
   `_CURSOR_JS` marks a chart `kk-hot` while a point is hovered. */
.js-plotly-plot .nsewdrag.cursor-pointer {{ cursor: default !important; }}
.js-plotly-plot.kk-hot .nsewdrag.cursor-pointer {{ cursor: pointer !important; }}
/* The margin chart is dragged across, not clicked: a resize cursor says so. */
[class*="st-key-flow-"] .js-plotly-plot .nsewdrag.cursor-pointer {{ cursor: ew-resize !important; }}
.quality-legend-key {{
  display: flex; flex-direction: column; align-items: center; gap: .15rem;
  margin-top: .6rem; color: {palette.INK_SECONDARY}; font: 600 .66rem {palette.FONT};
  text-align: center;
}}
.quality-legend-key em {{ color: {palette.MUTED}; font-style: normal; font-weight: 400;
  transition: color .15s;
}}
/* Lit while a shot is hovered: `_CURSOR_JS` marks that chart `kk-hot`. */
.stApp:has(.js-plotly-plot.kk-hot) .quality-legend-key em {{ color: {palette.US}; font-weight: 600; }}

/* Team stats over the lower 340 px of the shot chart (`CHART_HEIGHT` in
   app/views/game.py), away from the hoop where most shots are: pinned to the
   bottom of the chart's panel (`st-key-shot-panel-`), inside its padding, so
   the chart keeps its size underneath. */
[class*="st-key-shot-panel-"] {{ position: relative; }}
.stats-overlay {{
  position: absolute; left: .8rem; right: .8rem; bottom: 0; z-index: 5;
  box-sizing: border-box; height: 340px; overflow-y: auto;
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
  display: flex; align-items: center; gap: .4rem; margin-bottom: .5rem;
  color: {palette.INK}; font: 600 1.15rem {palette.FONT_DISPLAY};
}}
.game-context-heading img, .game-context-heading .team-logo-fallback {{
  width: 28px; height: 28px; flex-basis: 28px;
}}
.game-context-grid {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .4rem;
}}
.game-context-stat {{
  display: flex; flex-direction: column; gap: .15rem; min-width: 0;
  padding: .45rem .55rem; background: {palette.RAISED}; border-radius: 3px;
}}
.game-context-stat small {{
  color: {palette.INK_SECONDARY}; font-size: .78rem; line-height: 1.15;
}}
.game-context-stat strong {{
  color: {palette.INK}; font: 600 1.35rem/1.1 {palette.FONT_DISPLAY};
}}
.game-context-stat > small:last-child {{
  color: {palette.MUTED}; font-size: .72rem;
}}

/* The game's shooters, this game only: a header naming the columns (FG,
   Quality, +/-), then a row each, the columns lined up with the header. */
.player-grade-head {{
  display: grid; grid-template-columns: minmax(0, 1fr) 2.4rem 3rem 2.6rem; gap: .3rem;
  margin: .15rem 0 .25rem; padding: 0 .45rem; color: {palette.MUTED};
  font: 600 .56rem {palette.FONT}; letter-spacing: .08em; text-transform: uppercase;
}}
.player-grade-head span:not(:first-child) {{ text-align: right; }}
.player-grade-head span:first-child {{ white-space: nowrap; }}
/* Two lines a row: the name across the top, the numbers under their headers. */
.player-grade-row {{
  display: grid; grid-template-columns: minmax(0, 1fr) 2.4rem 3rem 2.6rem;
  align-items: center; column-gap: .3rem; row-gap: 0; padding: .25rem .45rem;
  background: {palette.SURFACE}; border: 1px solid {palette.GRID}; border-radius: 4px;
}}
.player-grade-identity {{
  grid-column: 1 / -1; display: flex; align-items: center; gap: .35rem; min-width: 0;
}}
.player-grade-row > strong:first-of-type {{ grid-column-start: 2; }}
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
.player-grade-value.up {{ color: {palette.US}; }}
.player-grade-value.down {{ color: {palette.QUALITY_RAMP[0]}; }}
/* Each shooter's row under an invisible button, as the game cards: click to
   show only their shots. The picked one lit. */
[class*="st-key-srow-"] {{ position: relative; margin-bottom: .15rem; }}
[class*="st-key-srow-"] .stElementContainer:has(.stButton) {{
  position: absolute; inset: 0; z-index: 2; margin: 0;
}}
[class*="st-key-srow-"] .stButton,
[class*="st-key-srow-"] .stButton button {{
  width: 100%; height: 100%; min-height: 0; opacity: 0; cursor: pointer;
}}
[class*="st-key-srow-off-"]:hover .player-grade-row {{
  border-color: {palette.AXIS}; background: {palette.RAISED};
}}
.player-grade-row.lit {{ border-color: {palette.US}; background: {palette.RAISED}; }}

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
  padding: .22rem .65rem .2rem; margin-bottom: .2rem;
}}
[class*="st-key-team-numbers"] [data-testid="stMetricLabel"] {{ min-height: 0; }}
[class*="st-key-team-numbers"] [data-testid="stMetricLabel"] p {{ font-size: .6rem; }}
[class*="st-key-team-numbers"] [data-testid="stMetricValue"] {{
  font-size: 1.4rem; line-height: 1.15;
}}
[class*="st-key-team-numbers"] [data-testid="stMetricDelta"] {{
  font-size: .68rem; margin-top: 0;
}}

.stButton > button {{
  border-radius: 3px; border: 1px solid {palette.AXIS}; background: {palette.SURFACE};
  color: {palette.INK}; font-weight: 500;
}}
.stButton > button:hover {{ border-color: {palette.US}; color: {palette.US}; }}
/* The one primary button, the Shot view's "Watch the play": filled, so it reads
   as the way into the playback. */
.stButton > button[kind="primary"] {{
  background: {palette.US}; border-color: {palette.US}; color: {palette.PAGE}; font-weight: 600;
}}
.stButton > button[kind="primary"]:hover {{ filter: brightness(1.12); color: {palette.PAGE}; }}
[data-testid="stCaptionContainer"] p {{ color: {palette.MUTED}; }}
hr {{ border-color: {palette.GRID}; }}

.wordmark {{
  font-family: {palette.FONT_DISPLAY}; font-weight: 700; font-size: 1.05rem;
  letter-spacing: .16em; text-transform: uppercase; color: {palette.INK};
}}
/* The Help button, lit in the app's green while its guide is open. */
.st-key-masthead [data-testid="stPopoverButton"] {{ transition: color .15s, border-color .15s, background .15s; }}
.st-key-masthead [data-testid="stPopoverButton"][aria-expanded="true"] {{
  color: {palette.US}; border-color: {palette.US}; background: rgba(0, 200, 0, .08);
}}
.st-key-masthead {{
  padding-bottom: .4rem; margin-bottom: .6rem; border-bottom: 1px solid {palette.GRID};
}}
.wordmark span {{ color: {palette.US}; }}
.wordmark small {{
  font-family: {palette.FONT}; font-weight: 400; letter-spacing: .04em; text-transform: none;
  color: {palette.MUTED}; margin-left: .8rem; font-size: .8rem;
}}
</style>
"""


#: Marks each Plotly chart `kk-hot` while a clickable point is hovered, and
#: copies that point's `meta` to the chart's `data-hot` (the what-if's steps
#: light by it). A trace opts out with `meta="inert"`, or point by point with a
#: list; traces with `hoverinfo="skip"` fire no hover at all. Hooked once per
#: chart div.
_CURSOR_JS = """<script>
if (!window.kkCursor) {
  window.kkCursor = true;
  const hook = (gd) => {
    if (gd.kkHooked || !gd.on) return;
    gd.kkHooked = true;
    const tag = (p) => {
      const m = p.data.meta;
      return (Array.isArray(m) ? m[p.pointNumber] : m) || "";
    };
    gd.on("plotly_hover", (e) => {
      const hot = e.points.find((p) => tag(p) !== "inert");
      gd.classList.toggle("kk-hot", !!hot);
      gd.dataset.hot = hot ? tag(hot) : "";
    });
    gd.on("plotly_unhover", () => {
      gd.classList.remove("kk-hot");
      gd.dataset.hot = "";
    });
  };
  const scan = () => document.querySelectorAll(".js-plotly-plot").forEach(hook);
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  scan();
}
</script>"""


def inject() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.html(_CURSOR_JS, unsafe_allow_javascript=True)


def masthead(view: str) -> None:
    """The wordmark, what the app is in one line, and the view's guide."""
    with st.container(
        key="masthead",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.markdown(
            '<div class="wordmark">KAIROS <span>film room</span></div>',
            unsafe_allow_html=True,
        )
        guide.button(view)

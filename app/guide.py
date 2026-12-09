"""How to read each view: one "How to read this" popover in the masthead,
holding the view's legend and what can be clicked. The views stay clean; the
context is one click away."""

from __future__ import annotations

import streamlit as st

_GAME = """
**All field-goal attempts of the game.**

- **Dot = made, ✕ = missed.** Colour is **shot quality**: the chance
  an average shooter makes that look, from red (hard) to green (easy).
- **Mean shot quality**: how good this team's looks were on average, against
  the average of all games (*pp* = percentage points).
- **Points over expectation**: field-goal points scored minus what those looks
  are worth on average (quality × 2 or 3). Positive means the team made more
  than its shots deserved. Free throws are left out.
- **Player list**: made / attempted, the average quality of their looks, and
  points over expectation (*POE*).

**What you can do**

- **Click any shot** to analyse it.
- **Click a player** to filter their shots; click again for everyone's.
- **Drag across the margin chart**, or click **Q1–Q4**, to filter a stretch of the game.
- **All / Makes / Misses** filters a court; **Team stats** opens the box-score rates.
- The strip at the top and **← →** switch games.
"""

_SHOT = """
**One shot, frozen at the release.**

- **Court**: green is the attack, blue the defence. The
  shooter is ringed in orange, a line joins them to the closest defender,
  arrows show players on the move. 
- **Shot quality**: chance an average shooter makes this look.
  **Expected points** = quality × 2 or 3.
- **Shooter archetype**: the kind of shots this player takes over the season.
- **Expected points bars**: an average tracked shot, what this spot adds, what
  the play added on top (spacing, passing, the defence's reaction), this shot.
- **Dot strip**: similar shots (same zone and shot type) by quality. The tick is
  an average shot from this exact spot; the big dot is this one, so the bar
  between them is what the play created.
- **Chips**: what the tracking saw at the release, against the usual for
  similar shots. Green helps the shooter, red hurts. **Pressure** runs 0 to 1:
  how hard the nearest defenders pressed (NBA's Defensive Pressure Score).
- **Best at this shot on the floor**: the five attackers ranked by season
  shot-making for this kind of shot (rim, two or three).
- **Season**: FG% against the average quality of their looks, every game of
  the season. Above or below average only when the gap is clear of chance.

**What you can do**

- **What if**: click a defender or the shooter, then a spot in the shaded area
  they could have reached in time. Every number updates; **Reset** undoes it.
- **Watch the play**, or **Play** at the top right, replays the possession.
"""

_PLAY = """
**The whole play, replayed from tracking.**

- **Court**: green is the attack, blue the defence, orange the ball. The ball
  handler is ringed in orange; dotted lines join each defender to the player
  they guard. Players in the event happening now are ringed in white.
- **Pressure**: how hard the defence pressed the ball handler, higher is
  tighter. Gaps are the ball in the air.
- **Events**: screens, handoffs, passes, shots, rebounds. The assist is in orange.
- **Phase**: where the possession is (advance up the floor, set half-court
  offence, late clock, rebound).
- **Alignment**: the formation the attack lined up in (horns, 5-out, …);
  *unstructured* when it matched none.
- **Actions, in order**: what the offence ran, in seconds into the play.

**What you can do**

- **▶ / ❚❚**, drag the slider, or **click an event or segment** to jump to it.
  Clicking the shot opens its Shot view.
- **Passing lanes**: the open lanes from the ball handler.
  **Court control**: the floor each team would reach first.
- **Similar plays**: the five plays whose players moved most
  alike. Pick one to open it.
"""

GUIDES = {"game": _GAME, "shot": _SHOT, "play": _PLAY}


def button(view: str) -> None:
    """The view's "How to read this" popover."""
    with st.popover("Help", icon=":material/help:"):
        st.markdown(GUIDES[view])

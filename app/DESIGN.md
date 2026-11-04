# Coaching interface — design

An app for the coaching staff to inspect a game, a play and a shot. Project code
under `app/`, built on `acbkit`. The rules from TODO.md apply throughout: one
question per view, at most four numbers on screen, every number with a comparison
and a plain label, the court at the centre, nothing claimed per player.

## Decisions

**Tool: Streamlit with Plotly for the court, behind an optional `app` dependency
group.** Static HTML was the alternative. It wins on portability and on the
exported video, and loses on everything else: a second language, a second court
implementation, and every interaction (click a shot, scrub a play) rebuilt by hand.
Streamlit alone, with matplotlib, loses the Play view: a scrub is a server round
trip and a figure re-render, so playback stutters. Plotly fixes that one thing. Its
animation frames play and scrub in the browser with no round trip, and its
selection events give "click a shot" natively in Streamlit 1.35 and later.
matplotlib stays for the exported video, through `acbkit.viz`, where quality
matters and interaction does not.

One command from a clean clone, with the cache built:

    uv run --group app python -m app

which runs `app/build.py` when its output is missing, then launches Streamlit.

**The four numbers come from exp2, not from the spec.** The rebuilt shot quality
leans on `distance` (R² drop 0.41 when shuffled), `contestLevel` (0.15),
`pressureMax` (0.09), the shot type (0.04) and the shooter's acceleration along the
shot line (0.03). Space control around the shooter, the closest defender's path,
off-ball spacing and closeouts added nothing held out. So:

- Distance and shot type are **shown by the court**, not by a number: the shooter's
  dot is where the shot was taken.
- **Space is a picture, not a number.** The shaded control disc around the shooter
  stays on the Shot view because a coach reads it instantly, but it is not one of
  the four numbers, since it did not predict anything.
- The numbers are the predictors with a plain label: how far away and how fast the
  closest defender was, and how hard the defence pressed.

## Layout

Metrica Nexus is the reference: video on the left, a 2D pitch on the right, a
timeline of events along the bottom to scrub and click, filters above. This data
has no video, so the court takes the whole centre. What is kept: the scrubbable
timeline with event markers, click-to-jump, one panel of facts beside the play.
What is dropped: metric walls, per-player filters, anything a coach would not ask
for on the bench.

    ┌──────────────────────────────────────────────┬──────────────┐
    │  game · quarter · clock · score              │              │
    │                                              │   number     │
    │                    court                     │   number     │
    │                                              │   number     │
    │                                              │   number     │
    ├──────────────────────────────────────────────┴──────────────┤
    │  timeline / per-quarter line                                │
    └─────────────────────────────────────────────────────────────┘

Navigation is a stack: Game → Shot → Play, with the breadcrumb at the top. The
selected game, shot and possession live in the URL query string, so a view can be
bookmarked, sent to a colleague and reproduced by the video script.

Colours: attack and defence, as `acbkit.viz`, never home and away. The team under
inspection is the attack on its own shots and the defence on the opponent's.

Look: charcoal surfaces with SkillCorner's green, blue and orange as accents.
Shot quality moves from neutral grey to the ultra-green highlight. Barlow for
type with its condensed cut for headings and the big numbers; stat tiles use a
small-caps label and the comparison under the number. `app/palette.py` holds
every colour;
`.streamlit/config.toml` repeats the surfaces and ink for Streamlit's own
widgets; `app/style.py` is the stylesheet.

## Views

### Game — "how did each team shoot?"

- **Match picker**: previous / next through the games by date, wrapping from first
  to last and last to first, with a jump-to-game picker for larger jumps. A compact
  scoreboard shows the home and away labels, team logos, and scores; the winning
  score gets a subtle SkillCorner-green highlight.
- **Courts**: two mirrored half courts, one per team, so both offences are visible
  together regardless of which end they attacked. A dot is a make; an X is a miss.
  More vivid green means higher SkillCorner shot quality. Hover: shooter, quarter and clock,
  quality, result. Each court has an All / Makes / Misses filter above it, with the
  selected option highlighted in SkillCorner green. Each team name is paired with its
  locally bundled logo by team ID;
  logo sources are recorded in `app/assets/team-logos/SOURCES.csv`, with initials as
  a fallback. The court floor is light hardwood; the app does not fetch logos at
  runtime.
- **Numbers**: each team has its mean shot quality against the ten-game typical,
  and points over expectation (points scored minus points expected from the same
  quality), against zero.
- **Game context**: each court has an independent Stats control. While closed, its
  chart uses the full width; opening it places the compact stats panel beside the
  chart, with that team's logo in the panel. The cards compare the team's overall
  FG%, 3P%, at-rim FG%, midrange FG%, and four factors (eFG%, turnover rate, offensive
  rebound rate, free-throw rate). Rim means the restricted area; midrange means
  two-point zones outside the paint.
- **Player grades**: compact top-five leaderboards flank the two courts, with
  placeholder scores ready for the metric still to be implemented.
- **Click a shot** → Shot view.

Which quality to colour by: SkillCorner's `shotQuality` ships on every located
shot; ours rebuilds two thirds of it. Colour by `shotQuality` so the chart is
complete, and show ours beside it on the Shot view, where the disagreement is the
interesting part.

### Shot — "was this a good shot, and why?"

- **Court**: half court at the release frame. All ten players, the shooter
  spotlighted (others dimmed), the closest defender joined to the shooter by a line
  labelled with their time to reach, the shaded control disc around the shooter
  (`control.p_attack` on a local grid, as `features._control_around` does), and the
  last two seconds of the shooter's and closest defender's paths as faint trails.
- **Numbers**, each with its reference:
  1. **Shot quality**: ours against SkillCorner's, with the result and points
     ("41% ours · 44% SkillCorner · made, 3 pts").
  2. **Closest defender**: seconds to reach the shooter, from
     `Matchups.reach_times` at the release, against the typical for shots from this
     zone ("0.4 s away · typical 0.7 s").
  3. **Pressure on the shooter**: `pressureMax` from `Matchups.pressure`, against the
     zone's typical ("0.62 · typical 0.48").
  4. **Shot clock at the release**, read the frame before as `ShotFeatures.tempo`
     does, against the typical ("3 s left · typical 11 s").
- **Degrade, never crash**: 102 shots have no decoded matchups at the release,
  mostly transition. Numbers 2 and 3 then read "not in play" and the line and disc
  are left off.
- **Link** → Play view on the shot's possession.

Typicals are medians over all ten games per `COURT_ZONES` zone, pooled over all
shots for a zone under 20 shots. Shot type is not a split: ten games are too few.

### Play — "what did the offence run, and what did the defence do?"

The unit is SkillCorner's chance, the play a coach means: a possession survives an
offensive rebound and can hold two plays; a chance ends at the shot or turnover.

- **Court**: full court, the chance as a Plotly animation at 12.5 Hz (every
  second frame): ten players, the ball, one-second trails, the ball handler ringed
  in the ball's colour, dotted lines from each defender to the attacker they guard
  (`guardingId`). While an event happens, its participants (the timeline's
  `playerId` and `partnerId`: screener, receiver, closest defender) are ringed in
  white and its name joins the clock line. One button plays and pauses; the
  slider scrubs; all client side.
- **Strip** under the court, in the same figure, in seconds of the play: markers
  for each event from `Tracked.timeline` (pick, handoff, drive, pass, shot, foul,
  rebound), a band for the phase (`Playbook.phases`: transition, advance, set, late,
  finish) and a band for the alignment segments (`Playbook.alignments`). A cursor on
  the strip moves with the replay and the play, pause and slider controls sit on the
  strip's own axis, so at any moment the phase, the event and the alignment are
  read together. Hovering a marker names the event; the shot marker opens its Shot
  view.
- **Panel**: labels, not numbers. The alignment the set settled into, the actions in
  order (`action_sequences`), and for each pick the handler's coverage
  (`bhrDefType`). Nothing on the panel depends on where the scrub is, so a scrub
  never leaves the browser.
- **Plays like this one**: the five nearest sets by `playbook.nearest`, each a
  link to its own Play view. The one feature here that Nexus does not have and
  coaches ask for first.

## Data

The app never touches the tracking parquet. `app/build.py` writes everything it
reads to `cache/app/`, once, from `acbkit`:

| file | one row per | columns |
|---|---|---|
| `games.parquet`, `teams.parquet` | game, team | `games.parquet` from the cache; `teamId`, `name` |
| `players.parquet` | player per game | the rosters: `gameId`, `teamId`, `playerId`, `jersey`, `name` |
| `shots.parquet` | field-goal attempt with a location | `shotId`, `gameId`, `period`, `startFrame`, `gameClock`, `possessionId`, `chanceId`, `offTeamId`, `defTeamId`, `shooterId`, `shooterName`, `x`, `y`, `zone`, `three`, `outcome`, `points`, `shotType`, `contestLevel`, `shotQuality`, `xfg`, `shotClock`, `inPlay`, `closestDist`, `closestDefId`, `closestDefTime`, `pressureMax` |
| `typicals.parquet` | zone, plus `all` | `zone`, `shots`, `closestDefTime`, `pressureMax`, `shotClock`, `shotQuality`, `xfg`, `pooled` |
| `quarters.parquet` | team per game per period | `taken`, `takenShots`, `allowed`, `allowedShots`, `typical` |
| `timeline.parquet` | event | `Tracked.timeline` plus `playerName` and `label` (pick: location and coverage; drive: end type; pass: complete; shot: result) |
| `chances.parquet` | chance, the play a coach means: a possession survives an offensive rebound, a chance does not | keys, `offTeamId`, `defTeamId`, `startFrame`, `endFrame`, `startGameClock`, `endGameClock`, `points`, `phases` (list of `(startFrame, endFrame, phase)`), `alignments` (list of `(setId, startFrame, endFrame, alignment)`), `actions` (list of `(setId, frameIdx, action)`) |
| `frames/{gameId}.parquet` | player per frame at 12.5 Hz | `possessionId`, `chanceId`, `period`, `frameIdx`, `gameClock`, `shotClock`, `inPlay`, `offTeamId`, `teamId`, `playerId`, `jersey`, `x`, `y`, `ballX`, `ballY`, `ballZ`, `ballHandlerId`, oriented |
| `release.parquet` | player per shot | the ten players at the release: `attack`, `shooter`, `x`, `y`, `vx`, `vy`, and for defenders `distToShooter`, `timeToReach` |
| `control.parquet` | shot | `discX`, `discY`, `pAttack`: `p_attack` on the 1 ft points within 6 ft of the shooter |
| `similar.parquet` | set per neighbour | `setId`, `chanceId`, `rank`, `otherId`, `otherChanceId`, `distance`, the five nearest by `set_distances` |

**xFG is out of fold.** `xfg` is the exp2 gradient-boosting mimic of `shotQuality`
on every `ShotFeatures` block, predicted leave-one-game-out, so a game's numbers
never come from a model that saw that game. The fit lives in `app/build.py`, which
imports scikit-learn; the library does not.

**Build cost** is dominated by `ShotFeatures` over ten games and the Playbook
decode, the same work exp2 already does. Minutes, once.

## What the library gains

Only what the app would otherwise write twice.

- `court.outline(court) -> dict[str, np.ndarray]`: the court's lines and arcs as
  point arrays, backend-free. Plotly draws them as shapes here; `acbkit.viz` could
  draw them with matplotlib instead of depending on mplbasketball's geometry; the
  video script draws them too. That is three users.
- `viz.trajectories` must group by `eventId` as well as `playerId`: on a window of
  several events it joins one player's paths across events into one line today.
- A `caption(game, period, clock, score)` helper if the video script and the app
  header both format it. Wait for the second use.

Nothing else. The shaded disc, the defender line, the spotlight and the timeline
strip are Plotly code that lives in `app/court.py`.

## The video

A one-minute cut is a sequence of Shot and Play views rendered with `acbkit.viz`
and `FuncAnimation` to MP4, driven by the same URLs the app uses, so what is shown
on film is exactly what the app shows. `app/video.py`, after the three views work.

## Order of work

1. `app/build.py`: `shots`, `typicals`, `timeline`, `possessions`, `games`. Assert
   the counts against DATA.md: 1,322 located attempts, 102 without matchups.
2. Game view: shot chart, four numbers, the quarter line, click → Shot.
3. Shot view: release frame, line, disc, four numbers, degrade rule.
4. `frames/` and `release/` in the build; Play view: animation and timeline strip.
5. `similar.parquet` and "plays like this one".
6. `app/video.py`.

## Open questions

- Streamlit's selection events need a recent version; pin it in the `app` group.
- A quarter line needs enough shots per quarter per team to mean anything: about
  20 a quarter a team. Show the band wide and say how many shots are in each point.
- Whether to show the opponent's shots on the Game court at all, or only on the
  toggle: the toggle keeps the court to one question.

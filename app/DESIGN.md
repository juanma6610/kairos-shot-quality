# Coaching interface — design

An app for the coaching staff to inspect a game, a play and a shot. Project code
under `app/`, built on `kairoskit`. The rules from TODO.md apply throughout: one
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
matplotlib stays for the exported video, through `kairoskit.viz`, where quality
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

Colours: attack and defence, as `kairoskit.viz`, never home and away. The team under
inspection is the attack on its own shots and the defence on the opponent's.

Look: charcoal surfaces with SkillCorner's green, blue and orange as accents.
Shot quality moves from neutral grey to the ultra-green highlight. Barlow for
type with its condensed cut for headings and the big numbers; stat tiles use a
small-caps label and the comparison under the number. `app/palette.py` holds
every colour;
`.streamlit/config.toml` repeats the surfaces and ink for Streamlit's own
widgets; `app/style.py` is the stylesheet.

## Views

Shot and Play are the same moment seen two ways. Both carry one
**Game | Shot | Play** switch at the top right (`nav.switcher`) instead of back
and forward buttons; no breadcrumb text, since the scoreboard already says the
game and the moment.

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

### Shot — "how was this shot made?"

The Play view shows what the offence ran; this view tells the README's chain on
one shot: the spot, the play, the pass, the shooter. Numbers and pictures only,
no hover text.

- **Header**: the shooter's name, nothing else.
- **Three tiles**: SkillCorner's shot quality (with what the shot was, and the
  result beside it: MADE · points, or MISSED),
  expected points, the shooter's archetype.
- **Court**: half court at the release, drawn as the Play view's court: its
  scoreboard above the baseline with logos (score before the shot, quarter and
  clock, shot clock), the shooter ringed in the ball's colour, the closest
  defender joined to the shooter, an arrow on every player moving faster than
  1 m/s. No passing lanes: with "Better shot?" gone they only suggested a pass
  the data cannot back (the Play view keeps them as a layer). No drawn passes:
  the pass lines, passer discs and names crowded the court; the Passes card
  lists them. Only the shooter's trail stays, dotted, from the catch to the
  release.
- **Expected points**: bars for an average tracked shot, what the spot adds
  (the location baseline, held out by game), what the play adds beyond the
  spot (`created`), and this shot.
- **Similar shots**: same zone and `complexShotType` when there are 20 rated,
  else the same zone, as a dot strip; the tick is an average shot from this exact
  spot, the bar from it to the big dot is what the play created. Under it the
  release chips: defender distance and pressure against usual, contest level,
  dribbles, seconds on the ball, the last passer when no assisting pass is found.
- **The passes**: one row per pass, passer → receiver, and how many seconds
  before the shot it was thrown. No xA: it is the shot quality again. A
  *Hidden assist* tag when the shot missed but was at least 50% likely to go in.
  Hidden when no assisting pass was found.
- **Best at this shot on the floor**: the five attackers' surnames, best first by
  season shot-making for this kind of shot (rim, two or three), the shooter
  highlighted. Names only, no per-player numbers.
- **Season**: "FG% 48% · Average quality 49%" (season FG% against the
  mean quality of all their attempts) and a verdict: Above- or Below-average
  shooter only when the 90% interval of the gap clears zero, else Average
  shooter; under 100 attempts, Too few shots.
- **What if** (`app/what_if.py`): the court and a side panel share one box.
  Click a defender or the shooter, then a spot in the shaded field of where
  they could have got (a defender: `arrival_time` within the shooter's time on
  the ball, 0.5–2 s, plus a 3 ft step any way from their real spot; the
  shooter: within 9 ft of their real spot, shot type unchanged). The panel
  shows quality and expected points as real → moved, and each moved player with
  how far they went; Reset clears it. The whole view follows: the tiles (a
  WHAT IF badge in place of the result, "was 36%" under them), the expected
  points bars, the similar-shots dot (the real one as a dashed ring) and the
  defender-distance chip. Pressure and contest chips describe the real release
  and hide in a what-if. A positions-only model (held-out R² 0.62, monotone in
  defender distance, jitter-averaged) gives the *change*, added on the logit to
  SkillCorner's quality, so it starts at the tile. Teammates can't move: their
  positions add 0.000 R² once the defenders are known.
- **Dropped**: "Better shot?". A teammate's look at the release predicts their
  own shot at r = 0.34, too weak to call one look better than another.
- **Link** → Play view on the shot's possession.

### Play — "what did the offence run, and what did the defence do?"

The unit is SkillCorner's chance, the play a coach means: a possession survives an
offensive rebound and can hold two plays; a chance ends at the shot or turnover.

- **Title**: attacking and defending teams' logos and names flank the shot in
  the Shot view's words ("Catch-and-shoot from left corner three") and its
  MADE · points / MISSED badge; quarter and clock stay in the replay itself.
- **Court**: full court, the chance as a Plotly animation at 12.5 Hz (every
  second frame): ten players, the ball, one-second trails, the ball handler ringed
  in the ball's colour, dotted lines from each defender to the attacker they guard
  (`guardingId`). While an event happens, its participants (the timeline's
  `playerId` and `partnerId`: screener, receiver, closest defender) are ringed in
  white and its name joins the clock line.
- **Layers**: two chips above the court, both off at first so the replay opens
  uncluttered. *Passing lanes*: each open lane from the ball handler as a funnel,
  as on the Shot view (`Control.lane_interception`, from the build). *Court
  control*: each team's Voronoi cells in the attacking half
  (`Control.attacking_half_voronoi`), computed only when switched on, ~1.4 ms
  a frame. Off, their traces stay in every frame but empty, so the animation's
  trace count never changes.
- **Timeline**: aligned lanes under the court—pressure, events, phase, and
  alignment—with the pressure lane the strongest `Matchups.pressure` on the ball
  handler (0.4 at its foot, 1 at its top; gaps with the ball in the air) and each phase and alignment shown across its duration. Click an
  event or segment to seek to it; drag the full-width time slider just below the
  lanes to scrub. One Play/Pause toggle sits above the lanes. Clicking a
  shot event opens its Shot view.
- **Passes**: the assist and the pass before it (from `story`, as on the Shot
  view) are labelled in the ball's colour on the events lane and listed as
  *Pass* and *Assist* among the actions; other passes stay quiet dots. Event
  labels alternate above and below the lane in time order.
- **Panel**: actions in order (`action_sequences`), result (with the shot's
  quality, and the *Hidden assist* tag when it applies), and a ranked dropdown
  of the five nearest plays. Selecting one opens it in the Play view. Nothing on
  the panel depends on where the scrub is, so a scrub never leaves the browser.

The Game view ends with one SkillCornerViz radar per team: mean shot quality by
shot type, with each axis percentile-ranked against the tracked team-game
profiles. Sample counts accompany the plot; the tracked sample is small.

## Data

The app never touches the tracking parquet. `app/build.py` writes its query tables
to `cache/app/`, from `kairoskit`:

| file | one row per | columns |
|---|---|---|
| `games.parquet`, `teams.parquet` | game, team | `games.parquet` from the cache; `teamId`, `name` |
| `players.parquet` | player per game | the rosters: `gameId`, `teamId`, `playerId`, `jersey`, `name` |
| `shots.parquet` | field-goal attempt with a location | `shotId`, `gameId`, `period`, `startFrame`, `gameClock`, `possessionId`, `chanceId`, `offTeamId`, `defTeamId`, `shooterId`, `shooterName`, `x`, `y`, `zone`, `three`, `outcome`, `points`, `shotType`, `contestLevel`, `shotQuality`, `shotClock`, `inPlay`, `closestDist`, `closestDefId`, `closestDefTime`, `pressureMax` |
| `typicals.parquet` | zone, plus `all` | `zone`, `shots`, `closestDefTime`, `pressureMax`, `shotClock`, `shotQuality`, `pooled` |
| `quarters.parquet` | team per game per period | `taken`, `takenShots`, `allowed`, `allowedShots`, `typical` |
| `timeline.parquet` | event | `Tracked.timeline` plus `playerName` and `label` (pick: location and coverage; drive: end type; pass: complete; shot: result) |
| `chances.parquet` | chance, the play a coach means: a possession survives an offensive rebound, a chance does not | keys, `offTeamId`, `defTeamId`, `startFrame`, `endFrame`, `startGameClock`, `endGameClock`, `points`, `phases` (list of `(startFrame, endFrame, phase)`), `alignments` (list of `(setId, startFrame, endFrame, alignment)`), `actions` (list of `(setId, frameIdx, action)`) |
| `frames/{gameId}.parquet` | player per frame at 12.5 Hz | `possessionId`, `chanceId`, `period`, `frameIdx`, `gameClock`, `shotClock`, `inPlay`, `offTeamId`, `teamId`, `playerId`, `jersey`, `x`, `y`, `ballX`, `ballY`, `ballZ`, `ballHandlerId`, oriented; `ballPressure`, `laneOpen` (computed at 25 Hz, then thinned) |
| `release.parquet` | player per shot | the ten players at the release: `attack`, `shooter`, `x`, `y`, `vx`, `vy`, and for defenders `distToShooter`, `timeToReach`; for teammates `laneOpen` |
| `archetypes.parquet` | player | `playerId`, `archetype`, `confidence`: exp3's shooter archetypes, refitted |
| `story.parquet` | box-score attempt with a quality | `baseline`, `created`, `play` (`scripts/shot_creation`); `assisterName`, `assistFrom`, `assistTo`, `secondName`, `beforeFrom`, `beforeTo` (`scripts/quality_looks.secondary`); `rank` on the floor (`scripts/points_lost`); the shooter's `makingPct`, `makingPctLo`, `makingPctHi`, `makingLo`, `makingHi` (`grades`) |
| `similar.parquet` | set per neighbour | `setId`, `chanceId`, `rank`, `otherId`, `otherChanceId`, `distance`, the five nearest by `set_distances` |

**Build cost** is dominated by `ShotFeatures` over ten games and the Playbook
decode, the same work exp2 already does. Minutes, once.

## What the library gains

Only what the app would otherwise write twice.

- `court.outline(court) -> dict[str, np.ndarray]`: the court's lines and arcs as
  point arrays, backend-free. Plotly draws them as shapes here; `kairoskit.viz` could
  draw them with matplotlib instead of depending on mplbasketball's geometry; the
  video script draws them too. That is three users.
- `viz.trajectories` must group by `eventId` as well as `playerId`: on a window of
  several events it joins one player's paths across events into one line today.
- A `caption(game, period, clock, score)` helper if the video script and the app
  header both format it. Wait for the second use.

Nothing else. The shaded disc, the defender line, the spotlight and the timeline
strip are Plotly code that lives in `app/court.py`.

## The video

A one-minute cut is a sequence of Shot and Play views rendered with `kairoskit.viz`
and `FuncAnimation` to MP4, driven by the same URLs the app uses, so what is shown
on film is exactly what the app shows. `app/video.py`, after the three views work.

## Order of work

1. `app/build.py`: `shots`, `typicals`, `timeline`, `possessions`, `games`. Assert
   the counts against DATA.md: 1,322 located attempts, 102 without matchups.
2. Game view: shot chart, four numbers, the quarter line, click → Shot.
3. Shot view: release frame, passes, result badge, three tiles, the README's chain as cards.
4. `frames/` and `release/` in the build; Play view: animation and timeline strip.
5. `similar.parquet` and "plays like this one".
6. `app/video.py`.

## Open questions

- Streamlit's selection events need a recent version; pin it in the `app` group.
- A quarter line needs enough shots per quarter per team to mean anything: about
  20 a quarter a team. Show the band wide and say how many shots are in each point.
- Whether to show the opponent's shots on the Game court at all, or only on the
  toggle: the toggle keeps the court to one question.

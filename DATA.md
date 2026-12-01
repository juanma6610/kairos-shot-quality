# DATA.md — findings about this dataset

Numbers measured on the SkillCorner Liga ACB 2025/26 open data (10 tracked games,
293-game aggregates). They describe *this* data, not the library: library docstrings
state behaviour, and the counts behind them live here. Re-measure before relying on
one after a source or `convert` change. Tunable constants keep their evidence next
to the constant, not here.

## Data quirks

- `isDetected` is an int on players, a float on the ball. Normalise to bool.
- `shots` includes attempts where the shooter was fouled and missed; FIBA box
  scores don't (41,684 events vs 38,029 attempts). `field_goal_attempts`
  excludes them.
- Aggregates have per-team rows **plus** a `team_name == "total"` row for the
  five traded players. Summing a column naively double-counts them.
- 9 players carry two `player_id`s across games — merge `player_id_aliases.csv`.
- Picks aggregates count only `direct == true` (22,080 of 42,156).
- `passes.toReceiverId` holds the *intercepting defender*, not the receiver.
- An action's `possessionId` / `chanceId` can be wrong: 36 markings (27 off-ball screens, 5
  closeouts, 2 drives, 2 isolations) point minutes away, often to a period's last possession,
  while their `startFrame` and clock agree with tracking. Trust the frame: join actions by frame
  (as `action_sequences` does), or check the frame lies in the chance (as `ShotFeatures.context`
  does). Separately, 112 passes and 350 touches start 1–4 s before their possession's window, with
  the clock stopped: inbounds, correctly labelled, so the frame stamp gives those dead-ball frames
  the previous team.
- `fouls.shotId` links only 73 of the 151 shooting fouls to their attempt; `shots.foulId` links
  143. Link fouls to shots from the shot side.
- Don't re-derive `three` — the flag ships with the data.
- The shot clock reads 24.0 at the release on 12 shots: reset as the shot went up (0.56–19.56 s on the
  frame before, all misses). For the time a shooter had, read the frame before the release, as
  `ShotFeatures.tempo` does.
- Team points: use `shots` + `free_throws`, not `chances.ptsScored`.
- Ball is never detected, isDetected is 0.0 on every ball frame in every game checked. The ball's position is always extrapolated, never a direct observation.
- predError goes negative — 1.5% of ball frames, 1.9% of player frames, down to −5.09 ft. An error radius can't be negative. Filter or clip before using it as an uncertainty weight.

## Tracking frames

- **No possession:** 102,660 of 8,297,040 player-frames (1.2%) fall before a
  period's first possession or after its last. `orient` drops them.
- **Last second of play** (`inPlay`, `gameClock` ≤ 1 s), share with no possession:
  Q1 49%, Q2 71%, Q3 59%, Q4 30%, OT 100%. First second of each quarter: 0%.
- **Fill before filter:** the fourth quarter's last second of play holds 2,230
  player rows. `orient` alone keeps 1,570; `fill_attacking_team` after slicing
  keeps 1,710; filling first keeps all 2,230.

## Chances

- 3 chances run backwards (`startFrame > endFrame`), 5 are zero-length.
- 5 chances begin before their period's first tracked frame, so no play is
  counted before them (`ShotFeatures._seconds_of_play`).

## Shots (`ShotFeatures`, 1,322 field-goal attempts with a location)

- 102 have no decoded matchups at the release, mostly transition or a release
  out of play: `rim`'s help columns are null there.
- 3 start their chance just after the release (tip-ins on the rebound's frame,
  one backwards chance): `chanceSeconds` is clipped to 0.
- Counting every frame instead of seconds of play put 49 shots more than a
  second high on `chanceSeconds`, and 37 over 24 s, up to 140 s.

## Event markings

- Of the 36 actions with a wrong `chanceId` (see Data quirks), 16 reached a shot's
  context: 14 off-ball screens on 8 shots, a drive and an isolation.
- 328 passes start up to 5 s before their chance opens: inbounds that belong to
  it, so `ShotFeatures._actions` keeps passes by id alone.
- 25 of the throws behind `passLaneMargin` have no ball handler, so the margin is
  null there.

## Ball state and matchups (`convert`)

- **Ball state**, of in-play frames: held 80.1%, pass 6.6%, shot 5.0%, loose
  8.4%. 1.8% of in-play frames sit inside a pass or shot span and count as held
  (release and catch). 4 shots overlap another shot (tip-ins).
- **Matchups:** 525 of 14,416 overlap the previous one at a switch, by a median
  of one frame, at most 80, always onto a different attacker. 67.0% of in-play
  defender-frames have a matchup. 4,011 rows (0.14% of attacker-frames) would give
  an attacker a `guardingId` because a matchup outlasts its possession; they are
  blanked.
- **Zero-length possessions:** 28 of them are a period's last; their chances run
  on for 7,103 frames and 17 shots.
- **Ids** top out at 191,313, well inside Int32.

## Models

- **`kinematics`:** `dSpeed` and `aPerp` reproduce `accel` to a median
  0.05 m/s². `arrival_time`'s bisection finds a later crossing in 0.07% of real
  contests, changing the winner in 0.3%. 180 of 205 players appear in a single
  tracked game.
- **`space.court_zone`** reproduces SkillCorner's `region` on 98.6% of the 1,433
  located shots.
- **`Matchups.assignments`** agrees with `guardingId` on 93.1% of held-out
  defender-frames, with 2.3 switches a minute and a double on 14% of frames
  (SkillCorner: 2.6 and 16%). `pressure`'s max-pressure pairing agrees on 86.5%
  of in-play defender-frames.
- **`Playbook.signatures`:** the anchor sits a median 4.6 s into a set, 2.0 s
  before its end; 18% of sets have no labelled frame, so no roles.
- **`action_sequences`:** 66% of sets hold a pick, 39% an off-ball screen, 37% a
  drive, 24% a handoff; 555 distinct sequences, the commonest `pick middle` (117)
  and `pick middle > drive` (54). Added to `set_distances` at full weight, a
  set's nearest is its own team's 12% of the time instead of 17%.
- **`set_distances`:** a set's nearest from another game is its own team's 5% of
  the time with per-pair matching, 2% slot by slot (chance 2%).
- **Validation:** the dataset is 344 MB; an LFS pointer stub is 133 bytes.
- **`viz`:** mplbasketball's `fiba` hoop sits 0.015 ft from the hoop fitted from
  the shot locations.

## Kinematics constants (`models/kinematics.py`)

The evidence behind each constant; the code keeps only what it is and how it was chosen.

- **`K_VELOCITY` = 3** (±3 frames, 0.24 s): agreement with SkillCorner's `speed`,
  RMSE 0.040 ft/s, against 0.089 at k = 1.
- **`K_ACCELERATION` = 2** (acceleration spans ±5 frames of position, 0.40 s):
  0.89 frames in 10,000 above 32.8 ft/s² (~10 m/s², the human ceiling), max
  137 ft/s². The share falls smoothly with k (0.58 at k = 3, 0.35 at k = 4, max 74)
  with no knee, so the value follows from the 1-in-10,000 tolerance.
- **`MAX_PRED_ERROR` = 4 ft:** against no threshold it costs 0.25% of frames and
  cuts implausible accelerations from 1.51 to 0.89 in 10,000, the largest from
  240 to 137 ft/s². Masking on predError alone, keeping undetected frames, never
  meets the ceiling above 1.5 ft.
- **`EFFORT_THRESHOLD` = 3 m/s²:** about the 1st/99th percentile of `dSpeed`
  (−3.6 / +3.8 m/s²).
- **`EFFORT_MIN_FRAMES` = 5:** accelerations 23,841 → 12,816, decelerations
  19,850 → 9,512. 35 accelerations still peak above 10 m/s².
- **`COD_MIN_SPEED` = 1 m/s:** turn rate p99 is 1,379 °/s under 0.5 m/s, 198 at
  1–2 m/s. `aPerp` crosses 3 m/s² on as many frames as `dSpeed` (3.19 m/s² is the
  matching percentile). Efforts: 21,596 with no floor, 15,104 at 1 m/s, 8,826 at 2 m/s.
- **`SPEED_ZONES`:** below M − 3SD is 94.4% of time for players with a profile,
  then 3.2 / 1.6 / 0.61 / 0.24%. The median player's bounds: 4.45 / 4.96 / 5.47 /
  5.99 m/s.
- **`PEAK_FRAMES` = 13:** single-frame per-game maxima reach 13.1 m/s; the 0.52 s
  peak tops out at 8.36 m/s and moves the median by 0.05 m/s (6.52 → 6.47).
- **`PROFILE_MIN_FRAMES` = 1 min:** 180 of 205 players appear in one tracked game,
  none in more than two. The median player then has 4 maxima, M 5.99 m/s,
  within-player SD 0.52 m/s (p10 0.20, p90 0.84).
- **`PROFILE_MIN_QUARTERS` = 3:** 24 of 202 players fall below it.
- **`REACTION_TIME` = 0.07 s:** the spread is flat, 0.22 m/s, from 0.07 to 0.15 s
  over horizons 0.4–2 s; the rule takes the shortest. Football's 0.7 s calls
  every real 0.5 s move impossible.
- **`TOP_SPEED` = 5.26 m/s:** 5.09–5.32 m/s needed across horizons; the fastest
  1% of moves are called impossible.
- **`ACCELERATION_TIME` = 1.4 s:** starting acceleration 3.8 m/s². Best held-out
  log-loss on 95,109 random-point contests (who passed within 3 ft first). On 629
  rebounds the model beats Spearman's at every value tried, but log-loss is still
  falling at 2 s. The fit is flat in `TOP_SPEED`.
- **`ARRIVAL_STEPS` = 12:** against 16 steps on 1,050 shot frames (150 shots),
  `Control` is 1.43× faster; court control moves at most 0.12 ft² a team,
  dominant regions at most 28 ft² a player (p99 7 ft²).

## Control constants (`models/control.py`)

- **`GRID_STEP` = 1 ft:** 92 × 49 cells tiling the court's 4,520.84 ft². Against
  exact Voronoi, a median 1.8 ft² off per player.
- **`CONTROL_KAPPA` = 0.26:** each team's first arrival by Clark's (1961) minimum,
  P(attack) = Φ((first_def − first_att) / sd of the difference). Fitted on ~95k
  random-point contests: which team's player came within 3 ft of the point first
  in the next 3 s. Held-out log-loss 0.496, against 0.519 for a constant logistic
  scale (0.38 s), 0.529 for a constant normal sd and 0.688 for the base rate. It
  wins at every watch and holds where the constant scale did not: κ 0.22 / 0.26 /
  0.30 over 2 / 3 / 5 s, the scale 0.26 / 0.38 / 0.62 s. On 629 rebounds too
  (0.504 against 0.511). A constant sd on top fits to 0, and so does `predError`
  (the first arrival is extrapolated in 19% of contests). Random points partly
  score where players were already heading.
- **`PASS_SPEED` = 51.6 ft/s:** median of 3,743 completed live-ball passes (p25
  41.8, p75 62.4). `distance` is exactly passer at release to receiver at the
  catch.

## Matchups constants (`models/matchups.py`)

- **`GUARD_SIGMA` = 3.6 · √5 ft:** 3.6 ft is the measured spread of defenders
  about the guarding spot over `guardingId` pairs. With `STAY_RATE` and
  `OFF_PRIMARY_COST` it is calibrated to `guardingId`'s 2.3 switches a minute and
  16% doubles.
- **`STAY_RATE` = 0.9984:** one change of `guardingId` per ~25 s of half-court
  play.
- **`expected_pressure.csv`:** 186 cells over 1,880,505 attacker-frames; cells
  under 5 s of play dropped (9 cells, 257 frames).

## Playbook constants (`models/playbook.py`)

- **The alignment HMM** (`LOOSE_FIT`, `FIT_SIGMA`, `STAY_RATE`, `PRIMARY_WINDOW`,
  `OFF_PRIMARY_COST` together): 35% of set time unstructured, 54% of sets change
  alignment, and a pick inside a horns segment is in the middle 88% of the time
  against 56% elsewhere (Cramér's V with `picks.locationType` 0.278).
- **`Playbook.transitions`:** 1,555 possessions; 425 (27.3%) open by winning
  the race from the backcourt, over half court in a median 3.4 s, 78 of them
  odd-man rushes (`advantage` ≥ 1); 40 never take the ball over, 69 start with it
  already over (no race: before the backcourt rule, 16 of these counted as won,
  as `0-on-0 in 0.0 s`). `raceWon` is the possession's first phase being
  `transition` except on 5, which open on the previous chance's rebound, where
  `phases` says `finish`.
- **`FIT_SIGMA` = 8 ft:** at 16 ft a third of sets change alignment, V 0.244.
- **`STAY_RATE` = 0.999:** results barely move over 0.998–0.9995.
- **`OFF_PRIMARY_COST` = 8 nats/s:** A → B → A swaps 240 → 190 against one pass,
  V 0.272 → 0.278.
- **`SIGNATURE_HZ` = 5:** an attacker's offset from their spot has
  autocorrelation 0.92 at 5 frames.
- **`MIN_SIGNATURE_SECONDS` = 1 s:** drops 41 sets, 19 of them a single sample.
  Longer cut-offs leave the same-team rate of nearest neighbours at 16–17%.
- **`DTW_BAND` = 20%:** 10% or a 2× length limit change nothing either.

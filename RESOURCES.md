# acbkit — resources, references and decisions

Working notes gathered while designing acbkit: a Python library for parsing and
modelling basketball tracking data, built first on SkillCorner's Liga ACB open
data. Everything here was checked against the source; where something is
uncertain it says so.

Last updated: 2026-10-13
https://opensource.pysport.org/
---

## 1. Data sources

### 1.1 Tracking (tier 1 — what acbkit is about)

**For the Analytics Cup entry, only the SkillCorner data may be used** — any other
source is disqualification. Every other row in this section is post-Cup roadmap.

| Provider | Data | Public | Licence | Notes |
|---|---|---|---|---|
| **SkillCorner** | Liga ACB 2025-26, 10 games, 25 Hz | yes | MIT | In use. Ball reconstructed, events + matchups included |
| **SportVU** (Stats Perform) | NBA 2015-16, 600+ games, 25 Hz | unofficial | none stated | Last public NBA tracking season |
| **Hawk-Eye** (Sony) | NBA since 2023-24 | no | — | Skeletal/pose. kloppy has a 2D football parser |
| **Second Spectrum** | NBA 2017-23, now Genius Sports | no | — | |
| **Kinexon** | UWB; FIBA + many clubs | club-private | — | floodlight has a Kinexon parser (handball) |
| **WIMU PRO** (RealTrack) | UWB, Spanish | club-private | — | System behind the MHSalud speed-zone paper |
| **ShotTracker** | real-time, NCAA | no | — | |
| **Noah Basketball** | shot arc only | no | — | Not positional |

**SportVU access routes**
- `https://huggingface.co/datasets/dcayton/nba_tracking_data_15_16` — PREFERRED.
  Merged with play-by-play, consistent records, configs: tiny (5 games) /
  small (25) / medium (100) / large (600+). Needs `py7zr`.
- `https://github.com/sealneaward/nba-movement-data` — raw `.7z` dumps.
- `https://github.com/linouk23/NBA-Player-Movements` — tracking mirror used by baller2vec.

### 1.2 Events / play-by-play (tier 2)

| Source | Scope | Licence | Note |
|---|---|---|---|
| `nba_api` | NBA.com endpoints | MIT, unofficial | Rate-limited |
| `nba_data` (shufinskiy) | PBP since 1996-97, pre-downloaded | — | Bypasses NBA.com rate limits |
| `hoopR` / `sportsdataverse-py` | NBA + NCAA | open | R / Python |
| `pbpstats` | possessions, lineups, shot zones | open | See 2.3 |
| `euroleague_api` | EuroLeague / EuroCup | open | European, ACB-adjacent |
| **FIBA LiveStats** | feed behind most European leagues incl. ACB | — | Path to full-season ACB events |
| BALLDONTLIE | NBA | freemium | |
| Sportradar / SportsDataIO | NBA | commercial | |

### 1.3 Wearables / LPS (tier 3)

Kinexon, WIMU PRO (RealTrack), Catapult. Exports are club-private so no public
table row — but a club user has their own exports and acbkit's kinematics models
work on exactly that shape. Supporting the format is worth doing even without
shippable data.

### 1.4 Criteria before adding a provider

A provider earns a table row only if 1, 2 and 4 are yes:

1. Does it produce positional tracking, not just events?
2. Is there a public release, and under what licence (redistributable vs look-only)?
3. Is the format documented, or must it be reverse-engineered?
4. Can you get >= 1 game to commit as a test fixture? (kloppy's real gate)
5. Is there an existing Python reader to wrap or learn from?

**Licence stance:** parser-only, never redistribute. acbkit's code downloads from
the source; acbkit ships no data. State this in the README beside the table.

### 1.5 What the SkillCorner/SportVU pair forces

Supporting both is the refactor that makes a third provider cheap:

| | SkillCorner ACB | SportVU NBA |
|---|---|---|
| Court | FIBA 91.86 x 49.21 ft | NBA 94 x 50 ft |
| Origin | centre | bottom-left |
| Frame rate | 25 Hz | 25 Hz |
| Handedness | left-handed (mirrored) | standard |
| Ball | reconstructed, `isDetected`=0 always | tracked, with z |
| Events | SkillCorner labels | NBA play-by-play |

---

## 2. Libraries

### 2.1 Architecture templates — study these

**socceraction** (ML-KULeuven, MIT) — the closest thing to a finished acbkit.
`https://github.com/ML-KULeuven/socceraction` · docs: socceraction.readthedocs.io

```
data/{statsbomb,opta,wyscout}/   per-provider clients -> unified model
spadl/   base.py config.py schema.py <provider>.py kloppy.py
vaep/    features.py labels.py formula.py base.py
atomic/{spadl,vaep}/
```

Take:
- `spadl/schema.py` uses **pandera** to declare the standard format with field
  constraints (`period_id` ge 1 le 5, coordinates bounded by pitch size),
  `strict=True`, `coerce=True`. This is what `validate.py` should become.
- The **features / labels / formula** split: state featurisers, outcome labels
  (`scores`/`concedes` within next N actions), and the combination formula, kept
  separate.
- `gamestates(actions, nb_prev_actions=3)` — a state is the current action plus
  the previous N. Sliding windows without an LSTM.
- `play_left_to_right(gamestates, home_team_id)` — attack normalisation as a
  named transform.
- `spadl/kloppy.py` — adapt *to* the ecosystem standard rather than replace it.

**kloppy** — the provider-table design acbkit is replicating. Standard
`TrackingDataset` / `EventDataset` with explicit `Orientation` and
`CoordinateSystem`. The table is the payoff of the data model, not the goal.

**floodlight** (MIT) — `https://github.com/floodlight-sports/floodlight`.
Football/handball. DO NOT depend on it; read `models/geometry.py` (centroid,
convex hull, nearest mate, nearest opponent — sport-neutral) and `models/space.py`
(Voronoi, space control). Its sklearn-style `fit()` + trailing-underscore state is
the pattern to avoid in a Polars library.
Compared in full (2026-10): acbkit covers or exceeds its geometry, kinematics and
space models. Taken: `Space.centroid_distance`, `viz.trajectories`. Interpolation
is on `TODO.md`; entropy, if ever, is project code.

**unravelsports** (MPL-2.0) — `https://github.com/UnravelSports/unravelsports`.
Polars-native, so the closest existing design to acbkit. Read but don't depend
(hard-coupled to kloppy; `PressingIntensity` requires `KloppyPolarsDataset`).
- `soccer/models/formations/efpi.py` — Hungarian assignment via
  `scipy.optimize.linear_sum_assignment`, with flicker-suppression in
  `__is_update`. Not used for matchups: `Matchups.assignments` is Franks' HMM;
  one-to-one Hungarian pairing (`best_pairing`) appears only in `pressure`'s
  `matched` column and in `Playbook`.
- `soccer/models/pressing_intensity.py` + `models/utils.py` — time-to-intercept
  and probability-to-intercept matrices stored as `pl.List(pl.List(pl.Float64))`.
  Football-calibrated constants (reaction 0.7 s, threshold 1.5 s) need refitting.
  **Done** as `Matchups.reach_times`: tidy rows (25 a frame), no probability
  sigmoid (an unmeasured constant), and acbkit's measured `REACTION_TIME` 0.07 s.
  0.7 s was retested and fails: at a 1 s horizon it needs 7.65 m/s against
  5.26 m/s at 3 s, and calls 31% of real 0.6 s moves impossible.
- `soccer/graphs/` and `american_football/graphs/` — frame-to-graph converters.
  Note: ML deps (torch, tensorflow, spektral) are in optional extras, not core.
- **MPL-2.0 is file-level copyleft**: copying a file means that file stays MPL.
  Reimplement from the maths, or copy deliberately with the notice.

### 2.2 Direct dependencies / candidates

**mplbasketball** (MLSE, MIT, v1.0.1) — `https://github.com/mlsedigital/mplbasketball`
Court drawing only. Public surface is `Court.draw()`, `Court3D.draw()`,
`draw_court_3d()`, `utils.transform()`. No player plotting at all.
- With `origin="center"`, `units="ft"`, `orientation="h"` its axes match acbkit's
  `Court` exactly (x +/-45.93, y +/-24.61 ft, long axis on x). No transform needed.
- FIBA preset `court_dims: [91.8635, 49.2126]` matches. Its 3-pt radius implies
  22.109 vs our 22.146 (~1 cm) — fine for drawing, use ours for zone logic.
- **Gotchas:** default `origin` is `"top-left"`, not centre. `draw()` returns
  `(fig, ax)` when it creates the figure but a bare `ax` when passed one.
  Matplotlib autoscale undoes the half-court crop — call
  `ax.set_autoscale_on(False)` right after `draw()`. `utils.transform()` mutates
  its input arrays in place; avoid it. `assert dpi >= 200` in `draw()`.
- `Court3D` exists — useful for shot arcs if ball z were trustworthy (it isn't).

**skillcornerviz** (SkillCorner, MIT) — `https://github.com/SkillCorner/skillcornerviz`
NOT spatial. Metric-comparison charts: scatter with quadrant annotations, radar,
bar, swarm/violin, z-score dotplot, summary table, narrative ranking. Sport-agnostic
(`plot_scatter(df, x_metric, y_metric, ...)`). Fits the season aggregates directly.
pandas-based; bundles SkillCorner brand fonts and colours. `skillcorner_utils.add_percentile_values()`.

### 2.3 Gap-fillers

| Gap | Library | Note |
|---|---|---|
| Lineup / stint detection | `nba-on-court` (MIT) | Adds on-court players to PBP. Also fronts `nba_data` |
| Possession segmentation | `pbpstats` | Possessions, lineups, shot-zone context |
| Event<->tracking sync | `sync.soccer` | Haskell; the sequence-alignment algorithm is the transferable part |
| Tracking plots | `ptplot` | Python, American football / Big Data Bowl |
| Models on a standard format | `codeball` | Tactical analysis layered on kloppy |
| Open biomechanics data | `SPL-Open-Data` (MLSE) | Markerless mocap; covers the pose dimension our data lacks |

### 2.4 Modelling references

**baller2vec** (Alcorn & Nguyen 2021) — `https://github.com/airalcorn2/baller2vec`
Multi-entity transformer for multi-agent spatiotemporal modelling, trained on the
same SportVU 2015-16 data.
- Input is an **unordered set** of player feature vectors per timestep —
  permutation-invariant, unlike DeepHoops' flattened 24-vector. This is what
  acbkit's `graphs/` module should aim at.
- Player embeddings emerge from **trajectory prediction alone** (self-supervised),
  which is far more viable at 10 games than supervised EPV.
- Attention heads turn out interpretable (some anticipate passes).
- `generate_game_numpy_arrays.py` is a worked SportVU -> tensor pipeline.

Also: `soccer_xg`, `penaltyblog`, `mezzala` for shot-value modelling patterns.

### 2.5 Peer project — read the docs, not just the code

**where-the-shot-was-born / courtlab** (Santiago Silva Jacquier, MIT)
`https://github.com/sfsilvajacquier/where-the-shot-was-born`
Same dataset, same Analytics Cup. ~2,800 lines, `numpy` as its only dependency.
Two docs are worth more than the code: `docs/data_notes.md` and
`docs/what_did_not_hold.md` (see sections 4 and 5 below).
- `equilibrium.py` (34 lines) — the Franks normal spot with weights **refitted on
  these ten games** using SkillCorner's own matchups:
  **man 0.623 [0.615-0.632] / ball 0.147 [0.141-0.153] / hoop 0.230 [0.225-0.235]**
  (NBA paper: 0.62 / 0.11 / 0.27). Letting weights vary by situation across 29
  contexts does not predict an unseen game better (5.00 -> 4.90 ft).
  acbkit keeps the NBA weights: its own ACB fit (0.62 / 0.15 / 0.23) agrees with
  `guardingId` no better (`scripts/sweep_matchups.py`).
- Its `court.py` constants agree with ours to the decimal.
- Different product (application + viewer vs library), so the niche stands.

### 2.6 The empty niche

PySport's catalogue (`https://opensource.pysport.org/`, ~240 entries) lists ~25
basketball projects: `py_ball`, `py-goldsberry`, `nba_scraper`, `nba_parser`,
`nba-on-court`, `hoopR`, `ncaahoopR`, `bigballR`, `ballr`, `wehoop`, `airball`,
`gamezoneR`, `L2M`, `nblR`, `euroleague-shot-charts`, `mplbasketball`,
`SPL-Open-Data`, `baller2vec`…

**Almost all are play-by-play scrapers or plotting helpers. None does basketball
tracking-data standardisation.** "kloppy for basketball" is unclaimed in the
field's own catalogue. Worth saying in the README. The site has a developer
submission form — PySport runs the Analytics Cup, so getting listed matters.

---

## 3. Papers and citations

Cited in code:
- **[1] Rojas-Valverde, D., Gómez-Carmona, C., Rico-González, M., & Pino-Ortega, J.
  (2022).** Propuesta para la clasificación de las zonas de velocidad en
  baloncesto: Un nuevo criterio basado en los máximos valores registrados.
  *MHSalud* 19(2), 11-24. https://doi.org/10.15359/mhs.19-2.2 — `Kinematics.speed_zones`.
- **[2] Boyd, L. J., Ball, K., & Aughey, R. J. (2011).** The reliability of MinimaxX
  accelerometers for measuring physical activity in Australian football. *IJSPP*
  6(3), 311-321. https://doi.org/10.1123/ijspp.6.3.311 — `playerLoad2D`.
- **Franks, A., Miller, A., Bornn, L., & Goldsberry, K. (2015).** Characterizing
  the spatial structure of defensive skill in professional basketball. *Annals of
  Applied Statistics* 9(1), 94-121. — the defender "normal spot" as a convex
  combination of man, ball and hoop; `Matchups.assignments`, `displacement`.
- **Fujimura, A., & Sugihara, K. (2005).** Geometric analysis and quantitative
  evaluation of sport teamwork. — dominant regions; `kinematics.arrival_time`.
- **Bekkers, J. (2024).** Pressing Intensity: An Intuitive Measure for Pressing in
  Soccer. arXiv:2501.04712. — `Matchups.reach_times`.

Verify [1]'s author line and page range against the Dialnet PDF — SciELO and
Redalyc disagree (SciELO gives the four authors above, pages 11-24; Redalyc
paginates from 1 with a partly different list).

Also cited in design but not yet in code:
- **Sicilia, A., Pelechrinis, K., & Goldsberry, K. (2019).** DeepHoops: Evaluating
  Micro-Actions in Basketball Using Deep Feature Representations of
  Spatio-Temporal Data. arXiv:1902.08081.
- **Cervone, D., D'Amour, A., Bornn, L., & Goldsberry, K. (2016).** A
  multiresolution stochastic process model for predicting basketball possession
  outcomes (EPV). *JASA* 111(514), 585-599.
- **Alcorn, M. A., & Nguyen, A. (2021).** baller2vec: A Multi-Entity Transformer
  For Multi-Agent Spatiotemporal Modeling. arXiv:2102.03291.

### 3.1 Thresholds from the literature, converted

Rojas-Valverde zones are a **formula**, not a table — anchor to each player's own
mean maximum speed M and the SD of those maxima:

| Zone | Bounds |
|---|---|
| Standing-walking-jogging | 0 -> M - 3SD |
| Low | M - 3SD -> M - 2SD |
| Moderate | M - 2SD -> M - SD |
| High | M - SD -> M |
| Sprint | >= M |

Their published values (94 elite U18, 13 matches, WIMU PRO UWB at 18 Hz):

| Threshold | km/h | ft/s |
|---|---|---|
| M - 3SD | 10.0 | 9.11 |
| M - 2SD | 13.8 | 12.58 |
| M - SD | 17.6 | 16.04 |
| M (sprint) | 21.5 | 19.59 |
| Tuttle: high-speed running | ~18 | 16.40 |
| Tuttle: sprint | 21-24.1 | 19.14-21.96 |

Accel/decel thresholds (Tuttle): positional systems >2.0 m/s2 (6.56 ft/s2);
microsensors >3.3 m/s2 (10.83) and <-3.5 m/s2 (-11.48). Pick a sign convention
for deceleration and document it — the review flags inconsistent signs as a
known source of confusion.

**Do not copy the km/h numbers.** They come from an 18 Hz UWB wearable; ours is
25 Hz optical, and peak speed swings +/-30% from the differencing window alone.
Use them as a sanity check: if elite ACB M lands near 19-20 ft/s the window is
sound; if it lands at 28, k is too small. **Checked:** the median player's M is
5.99 m/s (19.65 ft/s), in range.

### 3.2 Differencing window (Wu & Swartz + own sweep)

**Superseded.** The real-data sweep (`scripts/sweep_kinematics.py`) chose
`K_VELOCITY` = ±3 frames at 25 Hz (a 0.24 s window), best agreement with
SkillCorner's own `speed` (RMSE 0.040 ft/s). The synthetic 10 Hz table below is
kept for the reasoning only; its k values do not carry over.

Wu & Swartz recommend widening the finite-difference window: Delta=4 for 10 Hz
optical soccer, 1-2 for 10 Hz NFL GPS. Reason is quantisation — a 10 cm rounding
error at Delta=1 becomes a 1 m/s speed error.

Own sweep on a synthetic basketball trajectory (true peak 13.3 ft/s, 10 Hz),
half-width k of a centred difference:

| noise (ft) | k=1 (0.2s) | k=2 (0.4s) | k=3 (0.6s) | k=4 (0.8s) | k=5 (1.0s) |
|---|---|---|---|---|---|
| 0.15 speed RMSE | 1.34 | **1.00** | 1.25 | 1.81 | 2.53 |
| 0.15 peak speed | 16.5 | **13.8** | 12.6 | 10.8 | 9.4 |
| 0.35 speed RMSE | 2.40 | 1.49 | **1.41** | 1.85 | 2.54 |
| 0.35 peak speed | 18.4 | 15.3 | **13.4** | 12.1 | 10.1 |

At 10 Hz, k=2 (0.4 s) was the synthetic pick. k=1 inflates peak speed 24-38%;
beyond k=3 the peak collapses and basketball's bursts are erased. Synthetic, so
re-run against SkillCorner's own `speed` column to calibrate.

---

## 4. SkillCorner ACB dataset notes

Mostly from courtlab's `docs/data_notes.md` (verified there against the broadcast
and their `scripts/probe_data.py`), plus our own findings. Read the dataset's own
`KNOWN_ISSUES.md` first.

- **The raw tracking frame is left-handed** — a mirror of the real court; y grows
  *toward* the camera, contrary to the docs. Distances, angles and areas are
  unaffected; anything naming "left" or "right" is backwards. Rule: compute in the
  data's frame, flip the sign when naming a side.
- **Events <-> tracking is a central symmetry**: event `location` is exactly the
  shooter's tracking (x, y) times ±1 — residual 0.000 ft over 1,329 matches.
  Our `build_orientation` applies one sign to both x and y — correct.
- **Never assume the attacking direction.** The home team attacks -x in seven
  games and +x in three. Teams swap after period 2; overtime keeps the fourth's.
  acbkit derives the sign per team per half from event `location` against
  tracking, which is exact; `possessions.leftHoop` is the alternative source.
- **Clocks run ~0.6 s behind the arena display** and are derived, not measured.
- **The ball is reconstructed**: `isDetected` = 0 in every frame of every game. A
  gravity fit over made threes gives 28.1 ft/s2 against a true 32.2. Horizontal
  position is usable; **height and speed are not**. Measure pass speed
  passer-to-receiver instead.
- **`matchups` table exists** — who defends whom at every instant. 16% of rows
  last under 0.2 s; those are relays between assignments, not decisions
  (`MIN_MATCHUP = 5` frames, courtlab's). `convert` stamps it as `guardingId`;
  `Matchups.assignments` (Franks HMM) agrees with it on 93.1% held out.
- **Coverage:** 76-83% of positions seen on camera. `predError` is a 90% radius:
  **0.9 ft when seen, 4.9 ft when extrapolated** — but it goes negative on
  1.5% of ball and 1.9% of player frames (to −5.09 ft); clip before using it as
  a weight. courtlab smooths with a
  nine-frame Gaussian weighting each sample by 1/sigma^2 with
  **sigma = predError / 2.146** (the Rayleigh 90% radius factor, sqrt(2 ln 10)) —
  a principled alternative to Savitzky-Golay. 26-55% of frames per game are dead
  time.
- **Possession != chance.** An offensive rebound keeps the possession and opens a
  new chance. Basketball's "per possession" is really per chance, as is
  SkillCorner's `ptsScored`.
- **`shots` includes missed shots with a foul**; FIBA box scores exclude them
  (handled by our `field_goal_attempts`).
- **`passes.toReceiverId` is the intercepting defender, not the receiver.**
- **`chance_players.shotLoc` / `rimLoc`** give every player's spot at the shot and
  when the ball reaches the rim.
- **`shotQuality` is well calibrated** — quintile means 22/34/39/47/75 vs actual
  21/29/35/52/72; filled for 98% of shots. By contest: open 55% (closest defender
  6.0 ft), plus 37% (2.8 ft), blocked 0%. The project still fits its own
  leave-one-game-out xFG (`ShotFeatures`); `shotQuality` is the benchmark to
  beat or explain, never a feature.
- **Aggregates:** cover 293 of 327 games, offence only. Picks are `direct = true`
  only (~52%). Traded players have one row per team **plus** a `total` row — sum
  the team rows, skip `total`. Nine players have two ids
  (`player_id_aliases.csv`); shooter season accuracy needs 40 attempts to quote.

---

## 5. Negative results — don't test these twice

From courtlab's `docs/what_did_not_hold.md` (intervals resample whole games, 600
draws, fixed seed; kept only if the interval excludes zero and survives moving
their own thresholds).

- **Deceleration and change of direction do not separate beaten from contained
  drives.** Not top speed (-0.42 ft/s [-1.29, +0.43]), not braking, not COD, not
  reaction delay. What does: the beaten defender stood **1.3 ft closer**
  [-1.96, -0.84] when the drive started. Holds inside every drive type.
  *Implication: keep COD as a descriptive measure, don't build an analysis on it.*
- **Screens are not collisions.** The on-ball defender loses no speed at the
  labelled screen. A ball screen is geometry, not contact.
- **Fatigue** — close-out top speed and reaction delay are flat by quarter and by
  minutes played.
- **Offensive-rebound crash rate -> second-chance points** is too noisy to quote
  (0.67 / 1.24 / 0.67 / 0.64, n from 9 to 58).
- **Changes of assignment per possession** has no relation to points conceded once
  sub-0.2 s relays are removed.
- **Three or more still defenders -> more offensive rebounds conceded** vanishes
  once split by distance to the hoop.
- **Ball height, pass speed from the ball, shot arc** — all dropped; the ball is
  reconstructed.
- Not attempted by design in courtlab, for the same reasons that apply here: a
  shot-anticipation model, player-role clustering, a Synergy-style play-type
  classifier, EPV, a pose layer, a generative "what if" simulator.

---

## 6. Design decisions taken

- **Models from scratch, not floodlight.** `XY` is a fixed-slot NumPy array
  assuming constant framerate and continuous sampling; basketball has constant
  substitutions, and our windows and filtered frames are non-contiguous (dead-ball
  frames stay in the cache with `inPlay` false, and models filter them out). Long-format Polars is the better shape. Read floodlight's geometry and
  space modules for the maths.
- **Composition, not inheritance.** Models are frozen dataclasses whose fields are
  *choices* (k, thresholds, hysteresis margin, motion model), taking frames and
  returning LazyFrames. No `fit()`, no mutation, no stored results.
- **Two layers.** Same rows with more columns lives in `convert` (stamps
  `possessionId`, `chanceId`, `ballState`, `guardingId`, `inPlay`) and `window.py`
  (orientation); `models/` returns a different table (distance totals, zone
  summaries, matchup pairs, controlled area). `features.py` is a third thing:
  `ShotFeatures`, one row per shot for modelling. There is no `features/` package.
- **`requires` checked eagerly at construction**, not at collect — a typo'd column
  otherwise surfaces as `ColumnNotFound` deep inside a later `collect()`.
- **Declare `grain`** (what one output row identifies) — buys a generic
  fan-out test. Not implemented yet.
- **Segments are the prerequisite.** Every derivative is computed within a run of
  consecutive frames; a gap is reported as null, never bridged.
- **Two acceleration columns.** `accel` = magnitude of the acceleration vector
  (includes centripetal; use for load). `dSpeed` = signed rate of change of speed
  (zero for a player turning at constant speed; use for accel/decel efforts).
  Verified on circular motion: v=10 ft/s, R=10 ft gives dSpeed ~ 0 and
  accel ~ 9.87 against a true v^2/R = 10 (central-difference attenuation at k=2,
  ~1.3% low).
- **`graphs/` is its own module, downstream of `models/`**, framework-free (plain
  numpy: node features (N,F), edge index (2,E), edge features (E,F')), with thin
  lazily-imported `to_pyg()` / `to_dgl()` adapters. `nn/` behind an optional
  extra. With 10 players a complete graph is 90 directed edges — skip the
  adjacency-strategy layer football libraries need.
- **Units: feet everywhere at the model layer.** Convert published thresholds on
  the way in and keep the source value in the docstring. Done: effort thresholds
  are converted with `FT_PER_M` (`EFFORT_THRESHOLD = 3.0 * FT_PER_M`).
- **`PlayerLoad2D` naming.** Catapult defines no 2D variant; their formula is
  triaxial (fwd, side, up) over a ~100 Hz accelerometer, divided by 100. Ours is
  25 Hz optical positions in the horizontal plane — a different quantity, not a
  degraded PlayerLoad. Drop the /100 divisor, say so in the docstring, consider
  renaming to `movement_load`. **Still open:** the code still divides by 100 and
  calls it `playerLoad2D`. PlayerLoad's validity is under active dispute
  (a 2025 critical evaluation drew a formal open letter).
- **Matchups: assignment is not one-to-one.** `assignments` runs Franks' HMM with
  each defender as its own chain, so doubles show up (14% of frames, SkillCorner
  16%) and `double_teams` reads them. One-to-one pairing (`best_pairing`) lives
  only in `pressure`'s `matched` column.

### 6.1 Matchup cost terms

Implemented in `Matchups.assignments`: the Franks expected position (with the
ball), persistence as a cost (`STAY_RATE`), and a running primary-matchup prior
(`OFF_PRIMARY_COST` over `SWITCH_WINDOW`). The rest are open ideas.

Baseline Euclidean distance fails three ways: help defenders get stolen by
whoever's nearest, big-on-big inverts when a big steps out, and assignment
flickers when attackers cross.

- **Expected defender position** (Franks): cost = distance from the defender to
  `w_man * p_man + w_rim * p_hoop` (+ ball term if usable). Refitted weights in 2.5.
- **Goal-side angle** / **rim-line perpendicular distance** — cheaper separable variants.
- **Motion similarity** — 1 - mean cosine similarity of velocities over a +/-0.5 s
  window. Resolves what geometry can't: two equidistant attackers, one mirrored.
- **Screen-aware switch penalty** — low during a `picks` window, high outside it.
- **Transition** — lower switch penalty and lower confidence on fast breaks.
- **Threat-weighted distance** — normalise by shooting threat from the aggregates.
- **Persistence as a cost**, not a post-filter: `lambda * 1[a != previous]`.
- **Running empirical prior**: `-log P(d guards a)`.
- **Size matching** via a proxy (mean distance from rim, rebound share).

Normalise each term to ~[0,1] before weighting. Validate against the `matchups`
table, and against `closeouts` (names defender + shooter) and `picks` (names
screener + handler) as partial labels.

### 6.2 Ideas from DeepHoops worth taking without the model

10 games vs their 750 — don't train it. But:
- **The blind spot.** Windows end at tau - r, not tau, so the model can't learn
  "ball at 10 ft and rising => shot". Their T=128, r=16 at 25 Hz carries over
  as is — our data is also 25 Hz (5.1 s window, 0.64 s blind spot). `window()` should carry a blind-spot
  parameter even with no ML involved.
- **Polar coordinates relative to the attacked basket** — a cheap `court.py` helper.
- **Delta-around-the-action** as a general operator: value a micro-action as the
  change in *any* value function across it. Use SkillCorner's `shotQuality`.
  (courtlab's "price of a rotation" is exactly this.)
- **Brier score + Brier Skill Score vs a climatology baseline + reliability
  curves** — the standard evaluation for any probabilistic output acbkit ships.
- **Equal-representation downsampling** — K windows per possession, redrawn each
  epoch, so long possessions don't dominate. Not deep-learning specific.
- **Player embeddings from aggregates** (their future work) — feasible at our
  scale using the 293-game season aggregates.

---

## 7. Next steps

1. **pandera schemas** for the tracking and event tables (socceraction's
   `spadl/schema.py` as the model). Done without pandera: `check_cache` checks
   each table's columns and types against `{column: dtype}` schemas from the
   parquet footer, plus five a side per frame.
2. ~~Check whether `matchups` is in the cache~~ — done: stamped as `guardingId`,
   and `Matchups.assignments` is validated against it (93.1%).
3. ~~Naming inconsistency~~ — done: tracking is camelCase throughout (`frameIdx`,
   `playerId`, `teamId`), matching events.
4. ~~`teamId` not in tracking~~ — done: `convert` writes `teamId` on every row.
5. **Possession / chance segmentation** — done (`possessionId`, `chanceId`).
   Open: a lineup / stint table (every frame has five a side, so it is derivable).
6. **`CoordinateSystem` abstraction / multi-provider (kloppy-style) `convert`** —
   after the Cup: CLAUDE.md says no second provider until there's a real one, and
   other data would disqualify the entry. Start by writing the second reader.
7. **GNN graph converter** — after the Cup, behind an optional extra (see 6).
8. **Submit to the PySport directory** once there's a release.

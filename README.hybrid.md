# Kairos: the shot is made before it is taken

> **kai·ros** (/ˈkaɪrɔːs/, *noun*): the critical moment for action

*SkillCorner × PySport Analytics Cup 2.0, basketball*

**▶ [Watch the video](TODO)** · **[Open the app](TODO)**: every tracked game, play and shot, replayed with its
shot quality.

## Introduction

A season is made of games, games of possessions, and every possession comes down to one decision: *take this
look, or move the ball to find a better one?* SkillCorner's `shotQuality` says how good the look was. This work
asks where good looks come from, and what teams do with them:

1. **What makes a shot good?**
2. **Which plays create good looks?**
3. **Was it the right shot?** When to shoot, and who should.
4. **Who makes them?**

The answer runs through all four: the best shots are made before they are taken, by the pass.

> **On sample size.** Ten tracked games (1,459 shots) is small: every model is tested on games it never saw,
> every interval resamples whole possessions, and claims are about shots and plays, not players.

## 1. What makes a shot good?

`shotQuality` is calibrated on these games (slope 0.99), so it is our yardstick. With **kairoskit** I built 95
features from tracking and Dynamic Events; held out by game, the closest defender and shot type recover 60% of
it, and a blend of boosting and extra-trees **78%** (R² 0.776). What matters depends on the shot: a pull-up is
graded on the shooter's movement, a rim attempt on pressure and help defence. The rim holds 80% of the
remaining error: what decides it, the players' size, is not in the data.

For the season, an additive model of each player's attempts by zone, contest, shot type and distance carries
`shotQuality` to all 38,029 attempts (held-out R² 0.62).

## 2. Which plays create good looks?

Where a shot is taken explains only a third of its `shotQuality`. Each shot's quality minus that of an average
shot from the same spot is what the play **created** (Figure 1).

![Figure 1](figures/creation.png)
*Figure 1. Shot quality created beyond the spot, points per 100 shots: by play (A), and by passes before the
shot or the shooter's own dribbles (B).*

- **Basketball is a team sport, and the numbers back it.** Shots set up by a pass beat their spot by 6 points
  per 100; self-created shots fall 7 short: a 12-point gap (90%: 9 to 16). The second pass counts: two or more
  add 7, one adds 3.
- **Drives pay through the pass.** A driver's own finish is worth an average possession (0.97 points); a drive
  ending in a teammate's shot is worth 14 points per 100 more (90%: 8 to 21).

## 3. Was it the right shot?

**When.** A shot is right when it beats what the possession would get by playing on. After Goldman & Rao (SSAC
2011), V(s) is the average points still scored by possessions alive with s seconds on the shot clock:

$$\text{Selection} = V_{\text{shot}} - V(s-1)$$

$V_{\text{shot}}$ is `shotQuality` × points, plus fouls drawn and putbacks; V(s−1) is the same possession one
second later. The average shot beats playing on by 34 points per 100 shots. By zone (Figure 2A), the rim pays
most (+51), the mid-range barely (+7, interval touching zero). A late shot is a bad shot against a set defence
(1.39 to 1.18 points), yet still the right one: with the clock expiring, playing on is worth even less (1.10 to
0.78). The fix is to create earlier.

**Who.** After Chuckers (Sandholtz et al., SSAC 2019), giving each tracked look to the teammate in that zone
who makes that kind of shot best gains only 2.2 points per 100 shots (90%: 1.6 to 2.8); over the season,
reallocating each team's attempts gains 1.28 per 100 possessions (1.04 to 1.57), within Chuckers' NBA range.
Choosing the shooter matters far less than creating the shot: plays differ by 24 points per 100 shots, ten
times what allocation costs.

![Figure 2](figures/shooting.png)
*Figure 2. (A) Points per 100 shots each zone gains over playing on. (B) Quality of looks against shot-making,
175 players with 100+ attempts; named: the six whose shot-making differs clearly from average.*

## 4. Who makes them?

A player's shot-making is their season FG% above the quality of their attempts, shrunk by the real spread
between players (3.0 points beyond noise).

**Is it a skill?** The numbers lean that way: measured on the other 283 games, shot-making predicts the tracked games' makes beyond `shotQuality` with a slope
of 0.8, though ten games cannot confirm it (90%: −0.5 to 2.2). A season barely shows it: only 6 of 175 players
differ clearly from average. **Kevin Punter** is one: 50% on attempts worth 36.5%.

## Conclusion

1. **Build the shot with the pass.** Passes create quality; self-created shots and finished drives spend it.
2. **Most shots are worth taking.** Late ones too; the fix is to create earlier.
3. **Who shoots is second order**, a tenth of what creating the shot is worth.
4. **Shot-making looks like a skill, but few players show it in a season.** Grade shooters with their
   uncertainty.

A full tracked season would open what ten games cannot: individual passers, defenders and lineups.

## The library: `kairoskit`

Like [kloppy](https://github.com/PySport/kloppy) for football, **kairoskit** turns SkillCorner's basketball data into tidy tables and
models court control, matchups, defensive pressure, kinematics, passing lanes, plays and shot features.

```python
from kairoskit.load import season
from kairoskit.features import ShotFeatures, xy
X, y, games, names = xy(ShotFeatures(season().tracked).table("geometry", "contest", "tempo"))
```

## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/), from a clean clone:

```bash
uv sync
uv run python scripts/run_all.py     # downloads the data (~350 MB), builds ./cache, writes figures/
uv run --group app python -m app     # the app
```

**Licence** MIT. **Data** SkillCorner's Liga ACB 2025/26 open data only. **References** Goldman & Rao (2011),
MIT SSAC; Sandholtz, Mortensen & Bornn (2019), *Chuckers*, MIT SSAC.

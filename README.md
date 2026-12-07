# KAIROS: How to build a good shot

> **kai·ros** (/ˈkaɪrɔːs/, *noun*) - the critical moment for action

*SkillCorner × PySport Analytics Cup 2.0, basketball*

**▶ [Watch video](TODO)** ·
**Open app [KairosLabs](https://kairoslabs.streamlit.app/)**

## Introduction

A season is made of games, games of possessions and every possession comes down to one decision: *take this look, or move the ball to find a better one?* SkillCorner's `shotQuality` measures how good the look was. This work
asks where good looks come from, and what teams do with them:

1. **What makes a shot good?**
2. **Which plays create good looks?** 
3. **Was it the right shot?** When to shoot, and who should.
4. **Takers vs makers** 

> **On sample size.** Ten tracked games is small, models are cross validated,
> every interval resamples whole possessions, and claims are about shots and plays, not players.

## 1. Deconstructing shotQuality. What makes a good shot?

Before asking where good shots come from, we need to understand what `shotQuality` rewards. I reconstructed SkillCorner's `shotQuality` utilizing *Kairos* engineering 95 features from tracking and Dynamic Events training a blended model that rebuilt over 75% of `shotQuality` (R² 0.776). 
What makes a shot good depends on the shot. Pull-ups emphasize shooter movement. Rim attempts depend on pressure and help defence. 

## 2. Which plays create good looks?

Where a shot is taken explains only a third of its `shotQuality`; the rest comes from how it was created. To
isolate that part, each shot's quality is compared with an average shot from the same spot. The difference is what the play **created** (Figure 1).

![Figure 1](app/assets/figures/creation.png)
*Figure 1. Shot quality created by play (A), and by
passes before the shot or the shooter's dribbles (B).*

- **Basketball is a team sport, the numbers back it.** Shots set up by a pass beat their spot by 6 points per
  100, while shots players create for themselves fall 7 short: a 12-point gap (90%: 9 to 15). The second pass is the one that counts: two or more passes add 7, one pass 3. Self-created shots are still worth taking, but the
  best looks come from passing and moving.
- **Drives pay through the pass.** A driver's own finish is worth an average possession (0.97 points); a drive that ends in a teammate's shot is worth 14 points per 100 more (90%: 7 to 21).
- **Phantom assists.** Valuing each pass by the quality of the shot it sets up (expected assists), 695 passes led
  to a shot and 280 became assists, yet 33 good looks (50%+) were missed and never counted.

## 3. Was it the right shot?

A shot decision splits in two: **when** to shoot, and **who** shoots.

**When.** A shot is right when it beats what the possession would get by playing on. After Goldman & Rao (SSAC 2011), V(s) is the average points still scored by possessions alive with s seconds on the shot clock:
$$\text{Selection}(s) = V_{\text{shot}} - V(s-1)$$


$$V_{\text{shot}} = (1-p_{\text{foul}})\, q\, k + p_{\text{foul}} \left[ p_{\text{and1}} (k + p_{\text{FT}}) + (1-p_{\text{and1}})\, k\, p_{\text{FT}} \right] + R$$

where $V_{\text{shot}}$ is shotQuality × points, value of drawing a foul and putback. The average shot beats playing on by 34 points per 100 shots, 87% are worth taking. By zone (Figure 2A), the rim pays most (+51 per 100 shots) while mid-range only just (+7). Late shots drop in value against a set defence (1.39 to 1.18 points), yet remain optimal: with the clock expiring, playing on is worth even less (1.10 to 0.78). The fix is to create earlier.


**Who.** After Chuckers (Sandholtz et al., SSAC 2019), giving the same look to the teammate who makes that shot best, in the same zone, gains 2.2 points per 100 shots. Across the season, reallocating each team's attempts by shot-making gains 1.28 per 100 possessions. Who shoots matters little because most players make shots at about the same rate (Section 4), how the shot was created matters far more: plays differ by 24 points per 100 shots, ten times what allocation costs. 

## 4. Takers vs. Makers

With only aggregates for the whole season, a linear model that adds up each player's attempts by zone, contest and shot type carries shotQuality to every attempt (R² 0.62). A player's shot-making is then their FG%
  above the quality of their attempts, shrunk by the real spread between players (3.0 points beyond noise).

**Is shot making a skill?** The numbers lean that way: measured on the whole season **Kevin Punter** is a prime example 50 FG% on attempts worth 36.5% generating 21 more makes above expectation.

![Figure 2](app/assets/figures/shooting.png)
*Figure 2. (A) What a shot from each zone is worth against playing on.
(B) `ShotQuality` against shot-making for players with 100+ attempts in the season.*

## Conclusion

  1. **Build the shot with the pass.** Passes increase quality; self-created shots fall short, and a drive pays most when collapsing the defence and passing out.
  2. **Most shots are worth taking.** Late shots are worse against a set defence, the fix is to create earlier.
  3. **Who shoots is second order.** Choosing the shooter is worth a tenth of creating the shot.
  4. **Shot making is a skill.** 

   For staff: coaches see which plays create or concede quality looks and flip `shotQuality` to pinpoint vulnerable matchups and shot types allowed.
    Scouts get season wide shot-making grades that separate takers from makers; analysts get a shot value node for possession models.

## Open-source potential

**Kairos** brings the open-source football analytics ecosystem, inspired by ([Kloppy](https://github.com/PySport/kloppy), [socceraction](https://github.com/ML-KULeuven/socceraction), [unravelsports](https://unravelsports.readthedocs.io/en/latest/), [DataBallPy](https://github.com/Alek050/DataBallPy), [floodlight](https://github.com/floodlight-sports/floodlight)) to basketball. `kairoskit` standardizes basketball tracking and event data equipping analysts with modeling tools including court control, matchups, defensive pressure, kinematics, passing lanes and play retrieval to drive on court decisions.

All the research and work done for the Analytics Cup is built on top of this open-source library.


## Reproduce

Python 3.12 and [uv](https://docs.astral.sh/uv/). From a clean clone:

```bash
uv sync
uv run python scripts/run_all.py 
```

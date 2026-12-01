# kairos

> **kai·ros** (/ˈkaɪrɔːs/, *noun*) - the critical moment for action

## Basketball data processing and analytics

**Kairos** is an open-source basketball analytics project inspired by the various open-source resources football analytics has ([Kloppy](https://github.com/PySport/kloppy), [floodlight](https://github.com/floodlight-sports/floodlight), [socceraction](https://github.com/ML-KULeuven/socceraction), [DataBallPy](https://github.com/Alek050/DataBallPy)). Its library, `kairoskit`, turns tracking and event data into valuable insights.


The goal of the library is to be a provider-agnostic tool to preprocess, clean, standardize tracking and event data for basketball and provide modelling tools and stats to analyze and extract actionable decisions.

Tools:
- Preprocess tracking data with Polars
- Models: spatial, control, kinematics, matchups, playbook
- Extract features from tracking data to power xFG, EPV etc.. tabular models and DL as well
- Visualization

On top of the following library (taking into account the low data sample) I have built 
Shot quality model: 67 features that mirror SkillCorners shot quality to 0.7 R^2. Which provides us with the following metrics:
  - Points Over Expectation: find tough shot makers and players that fumble high quality shots
  - Hot hand:
  - Value-weighted court control
EPV:






## Built on

- [mplbasketball](https://github.com/mlsedigital/mplbasketball) (MIT).
- Drew inspiration from [floodlight](https://floodlight.readthedocs.io) (MIT) — spatial
  models: nearest-opponent distance, discrete Voronoi space control, convex hull.
- Maybe use https://github.com/SkillCorner/skillcornerviz/tree/master for visuals in the presentation
- Drew inspiration from https://unravelsports.readthedocs.io/en/latest/ 
- polars, pyarrow, numpy, scipy, matplotlib.

Data: SkillCorner Liga ACB 2025/26 open data, (c) SkillCorner, used under the
terms of the SkillCorner x PySport Analytics Cup. Not redistributed in this
repository; 
acbkit turns SkillCorners bball open data into tidy quryable tables, to be able to analyze it efficiently

**Units:** all outputs are in feet (ft, ft/s, ft/s², ft²), as SkillCorner delivers
the data, with time in seconds.

## Issues 
The ball is never detected. isDetected is 0.0 on every ball frame in every game checked. The ball's position is always extrapolated, never a direct observation — which matters if you were planning to use release height, since that number is entirely model output. Ball z runs −5.4 to 19 ft; the docs mention slight negatives from calibration noise, but five feet below the floor is more than slight.

predError goes negative — 1.5% of ball frames, 1.9% of player frames, down to −5.09 ft. An error radius can't be negative. Filter or clip before using it as an uncertainty weight.

## Future possible work

- Multithreaded I/O & Parsing and parallelization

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
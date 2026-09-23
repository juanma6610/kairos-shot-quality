acbkit turns SkillCorners bball open data into tidy quryable tables, to be able to analyze it efficiently

## Built on

- [mplbasketball](https://github.com/mlsedigital/mplbasketball) (MIT) — FIBA court
  drawing. Its court geometry matches the SkillCorner ACB coordinate system to
  within 0.02 ft, verified in `tests/test_court_alignment.py`.
- [floodlight](https://floodlight.readthedocs.io) (MIT) — sport-agnostic spatial
  models: nearest-opponent distance, discrete Voronoi space control, convex hull.
- polars, pyarrow, numpy, scipy, matplotlib.

Data: SkillCorner Liga ACB 2025/26 open data, (c) SkillCorner, used under the
terms of the SkillCorner x PySport Analytics Cup. Not redistributed in this
repository; 
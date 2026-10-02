"""Fit CONTROL_SCALE for `acbkit.models.control.Control.court_control` on rebounds.

    uv run python scripts/sweep_control.py

A rebound is a contest for a point with a known winner. At each shot's release,
both teams' fastest arrival at the spot where the rebound was taken, by
`time_to_reach`; the outcome is whether the attack won it. The scale s of
P(attack) = 1 / (1 + exp(-(a + (T_def - T_att) / s))) is the maximum-likelihood
fit. The intercept a, the defence's box-out advantage, is rebound-specific and
is reported, not kept.
"""

import numpy as np
import polars as pl
from scipy.optimize import minimize

from acbkit.load import season
from acbkit.models.control import Control
from acbkit.models.kinematics import time_to_reach


def main() -> None:
    t = season().tracked
    reb = (t.events("rebounds")
           .filter(pl.col("rebounded"), pl.col("fgReb"), pl.col("location").is_not_null())
           .select("shotId", rx=pl.col("location").list.get(0), ry=pl.col("location").list.get(1),
                   offensive=~pl.col("defensive")))
    shots = t.shots.join(reb, left_on="id", right_on="shotId")
    at_release = (Control(t.event_windows(shots, before=0.2, after=0.2))._with_velocity()
                  .filter(pl.col("frameOffset") == 0).collect()
                  .join(shots.select(eventId="id", rx="rx", ry="ry", offensive="offensive"), on="eventId")
                  .with_columns(T=time_to_reach(pl.col("x"), pl.col("y"), pl.col("vx"), pl.col("vy"),
                                                pl.col("rx"), pl.col("ry")),
                                attack=pl.col("teamId") == pl.col("offTeamId")))
    e = (at_release.group_by("eventId")
         .agg(Ta=pl.col("T").filter("attack").min(), Td=pl.col("T").filter(~pl.col("attack")).min(),
              n=pl.len(), offensive=pl.col("offensive").first())
         .filter(pl.col("n") == 10))
    lead, won = (e["Td"] - e["Ta"]).to_numpy(), e["offensive"].to_numpy().astype(float)

    def nll(params: np.ndarray, intercept: bool) -> float:
        a, beta = params if intercept else (0.0, params[0])
        p = np.clip(1 / (1 + np.exp(-(a + beta * lead))), 1e-9, 1 - 1e-9)
        return -(won * np.log(p) + (1 - won) * np.log(1 - p)).sum()

    free, forced = minimize(nll, [0.0, 1.0], args=(True,)), minimize(nll, [1.0], args=(False,))
    base = -(won * np.log(won.mean()) + (1 - won) * np.log(1 - won.mean())).sum()
    a = free.x[0]
    print(f"{len(won)} rebounds, attack won {won.mean():.1%}")
    print(f"base rate only:           loglik {-base:.1f}")
    print(f"50/50 at equal times:     loglik {-forced.fun:.1f}  s = {1 / forced.x[0]:.3f}")
    print(f"with box-out advantage:   loglik {-free.fun:.1f}  s = {1 / free.x[1]:.3f}  "
          f"(attack wins {1 / (1 + np.exp(-a)):.0%} at equal times)")
    print(f"CONTROL_SCALE = {1 / free.x[1]:.2f}")


if __name__ == "__main__":
    main()

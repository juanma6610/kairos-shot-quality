"""Choose REACTION_TIME and TOP_SPEED for `kairoskit.models.kinematics.time_to_reach`.

    uv run python scripts/sweep_reach.py

The model must explain where players really went. For pairs of frames a horizon
apart, it is told the player's position and velocity at the start and asked
how fast it must run to reach where they actually ended. For each reaction
time, the 99th percentile of that speed is the top speed that explains 99% of
real moves. A good model needs the same top speed at every horizon, so:

* REACTION_TIME: the value with the smallest spread of that speed across
  horizons; ties go to the shorter.
* TOP_SPEED: that speed, at that reaction time.
"""

import numpy as np
import polars as pl

from kairoskit.court import FT_PER_M
from kairoskit.load import season
from kairoskit.models.kinematics import Kinematics

HORIZONS = (0.4, 0.6, 1.0, 1.5, 2.0)
REACTIONS = (0.0, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.15, 0.2, 0.25, 0.3)


def main() -> None:
    v = (
        Kinematics(season().tracked.tracking)
        .velocity()
        .select("segment", "x", "y", "vx", "vy")
        .collect()
    )
    moves = {}
    for h in HORIZONS:
        n = round(h * 25)
        p = (
            v.with_columns(
                fx=pl.col("x").shift(-n).over("segment"),
                fy=pl.col("y").shift(-n).over("segment"),
            )
            .drop_nulls(["vx", "fx"])
            .sample(400_000, seed=1)
        )
        moves[h] = [p[c].to_numpy() for c in ("x", "y", "vx", "vy", "fx", "fy")]
    rows = []
    for tr in REACTIONS:
        need = []
        for h, (x, y, vx, vy, fx, fy) in moves.items():
            run = np.hypot(fx - (x + vx * tr), fy - (y + vy * tr)) / (h - tr)
            need.append(np.quantile(run, 0.99) / FT_PER_M)
        rows.append(
            {
                "reaction": tr,
                **{f"{h}s": round(q, 2) for h, q in zip(HORIZONS, need)},
                "spread": round(max(need) - min(need), 2),
                "speed": round(float(np.median(need)), 2),
            }
        )
    table = pl.DataFrame(rows)
    pl.Config.set_tbl_cols(20)
    print(table)
    best = table.sort("spread", "reaction").row(0, named=True)
    print(f"REACTION_TIME = {best['reaction']}  TOP_SPEED = {best['speed']} m/s")


if __name__ == "__main__":
    main()

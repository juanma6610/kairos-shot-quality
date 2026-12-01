"""Choose the kinematics constants from the data: K_VELOCITY, K_ACCELERATION, MAX_PRED_ERROR.

    uv run python scripts/sweep_kinematics.py

There is no ground-truth velocity in the dataset, so each constant is chosen by a
rule fixed before looking at the results:

* K_VELOCITY: the k whose speed best agrees (RMSE) with SkillCorner's `speed`,
  the provider's own production estimate.
* K_ACCELERATION: with K_VELOCITY fixed, the smallest k whose share of frames
  above the human ceiling (HUMAN_MAX_ACCEL) is at most MAX_IMPOSSIBLE — as sharp
  as possible without producing accelerations no player can make.
* Frame mask: the policy and predError threshold that keep the most frames while
  still meeting MAX_IMPOSSIBLE. Policy A masks undetected frames and, optionally,
  detected ones above the threshold; policy B masks on the threshold alone, so
  undetected frames with a small error are kept.
"""

import polars as pl

from kairoskit.load import season
from kairoskit.models.kinematics import Kinematics

#: ~10 m/s^2, the top of measured human horizontal acceleration, in ft/s^2.
HUMAN_MAX_ACCEL = 32.8
#: Tolerated share of frames above HUMAN_MAX_ACCEL: 1 in 10,000.
MAX_IMPOSSIBLE = 1e-4

COLUMNS = [
    "gameId",
    "period",
    "frameIdx",
    "playerId",
    "teamId",
    "x",
    "y",
    "speed",
    "isDetected",
    "predError",
]


def measure(frames: pl.LazyFrame, **config) -> dict:
    variant = type("Variant", (Kinematics,), config)  # override the class constants
    a = (
        variant(frames)
        .acceleration()
        .select("trackedSpeed", "speed", "accel")
        .collect()
    )
    ok = a.drop_nulls()
    return dict(
        **{k: v for k, v in config.items()},
        coverage=round(ok.height / a.height, 4),
        speed_rmse=round(((ok["trackedSpeed"] - ok["speed"]) ** 2).mean() ** 0.5, 4),
        speed_p99=round(ok["trackedSpeed"].quantile(0.99), 2),
        accel_p99=round(ok["accel"].quantile(0.99), 2),
        accel_max=round(ok["accel"].max(), 1),
        impossible=(ok["accel"] > HUMAN_MAX_ACCEL).mean(),
    )


def main() -> None:
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(200)
    frames = season().tracked.tracking.select(COLUMNS).collect().lazy()

    # 1. velocity: agreement with the provider's speed
    vel = pl.DataFrame(
        [measure(frames, k_velocity=k, k_acceleration=1) for k in range(1, 7)]
    )
    k_vel = vel.sort("speed_rmse")["k_velocity"][0]
    print(
        vel.select("k_velocity", "coverage", "speed_rmse", "speed_p99"),
        f"\nK_VELOCITY = {k_vel}\n",
    )

    # 2. acceleration: sharpest without impossible values
    acc = pl.DataFrame(
        [measure(frames, k_velocity=k_vel, k_acceleration=k) for k in range(1, 9)]
    )
    passing = acc.filter(pl.col("impossible") <= MAX_IMPOSSIBLE)
    k_acc = passing["k_acceleration"].min()
    print(acc.drop("k_velocity", "speed_rmse"), f"\nK_ACCELERATION = {k_acc}\n")

    # 3. frame mask: most coverage that still meets the ceiling
    ks = {"k_velocity": k_vel, "k_acceleration": k_acc}
    thresholds = [None, 10.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0]
    policy_b = frames.with_columns(isDetected=pl.lit(True))  # threshold alone decides
    rows = [
        measure(frames, **ks, max_pred_error=t) | {"policy": "A"} for t in thresholds
    ] + [
        measure(policy_b, **ks, max_pred_error=t) | {"policy": "B"}
        for t in thresholds
        if t is not None
    ]
    mask = pl.DataFrame(rows).select(
        "policy",
        "max_pred_error",
        "coverage",
        "speed_rmse",
        "accel_p99",
        "accel_max",
        "impossible",
    )
    best = mask.filter(pl.col("impossible") <= MAX_IMPOSSIBLE).sort(
        "coverage", descending=True
    )
    print(
        mask,
        "\nbest:",
        best.row(0, named=True) if best.height else "none meets the ceiling",
    )


if __name__ == "__main__":
    main()

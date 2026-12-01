"""`Kinematics` on hand-built frames — no dataset needed.

A centred difference is exact on straight lines and parabolas, so constant
velocity and constant acceleration have answers to the last float.
"""

import polars as pl
import pytest

from kairoskit.court import FT_PER_M
from kairoskit.models.kinematics import (
    K_ACCELERATION,
    K_VELOCITY,
    MAX_PRED_ERROR,
    Kinematics,
)
from kairoskit.window import FPS


def in_play(frames: pl.DataFrame) -> pl.DataFrame:
    """Stamp `inPlay` from `gameClock` exactly as the cache does. One player's
    frames, so one row per frame, as the converter sees them."""
    from kairoskit.convert import _with_in_play

    return _with_in_play(frames.drop("inPlay", strict=False).lazy()).collect()


def track(xs, *, player=1, team=10, start=0, **extra) -> pl.DataFrame:
    """One player's frames along x, consecutive from `start`, all detected, the
    game clock running throughout."""
    n = len(xs)
    return in_play(
        pl.DataFrame(
            {
                "gameId": [1] * n,
                "period": [1] * n,
                "frameIdx": list(range(start, start + n)),
                "gameClock": [600 - f * 0.04 for f in range(start, start + n)],
                "playerId": [player] * n,
                "teamId": [team] * n,
                "x": [float(x) for x in xs],
                "y": [0.0] * n,
                "isDetected": [True] * n,
                "predError": [0.5] * n,
            }
            | extra
        )
    )


def line(n=40, step=0.5):
    """Constant velocity: `step` ft per frame."""
    return [step * f for f in range(n)]


def parabola(n=40, a=10.0):
    """Constant acceleration `a` ft/s^2 from rest."""
    return [0.5 * a * (f / FPS) ** 2 for f in range(n)]


# ---------------------------------------------------------------- velocity


def test_constant_velocity_is_exact():
    v = (
        Kinematics(track(line()).lazy())
        .velocity()
        .collect()["trackedSpeed"]
        .drop_nulls()
    )
    assert v.to_list() == pytest.approx([0.5 * FPS] * len(v))


def test_velocity_is_null_on_the_first_and_last_k_frames():
    v = Kinematics(track(line(40)).lazy()).velocity().collect()["trackedSpeed"]
    assert v[:K_VELOCITY].is_null().all() and v[-K_VELOCITY:].is_null().all()
    assert v.drop_nulls().len() == 40 - 2 * K_VELOCITY


def test_a_frame_gap_is_never_bridged():
    """Two runs 60 ft apart with a gap between: no velocity reaches across."""
    frames = pl.concat([track(line(20)), track([60 + x for x in line(20)], start=30)])
    v = Kinematics(frames.lazy()).velocity().collect()["trackedSpeed"].drop_nulls()
    assert v.max() == pytest.approx(0.5 * FPS)


def test_an_undetected_frame_masks_its_neighbours_but_not_its_position():
    frames = track(line(41)).with_columns(isDetected=pl.col("frameIdx") != 20)
    out = Kinematics(frames.lazy()).velocity().collect()
    masked = out.filter(pl.col("trackedSpeed").is_null())["frameIdx"].to_list()
    assert set(range(20 - K_VELOCITY, 20 + K_VELOCITY + 1)) <= set(masked)
    assert out["x"].null_count() == 0  # positions come back as given


def test_a_large_pred_error_masks_like_an_undetected_frame():
    frames = track(line(41)).with_columns(
        predError=pl.when(pl.col("frameIdx") == 20)
        .then(MAX_PRED_ERROR + 1)
        .otherwise(0.5)
    )
    out = Kinematics(frames.lazy()).velocity().collect()
    assert out.filter(pl.col("frameIdx") == 20)["trackedSpeed"].is_null().all()


def test_oriented_frames_are_unflipped_first():
    """`orient` multiplies by -1 on some possessions; kinematics undo it."""
    camera = track(line())
    oriented = camera.with_columns(x=-pl.col("x"), y=-pl.col("y"), sign=pl.lit(-1))
    a = Kinematics(camera.lazy()).velocity().collect()
    b = Kinematics(oriented.lazy()).velocity().collect()
    assert "sign" not in b.columns
    assert b["vx"].to_list() == a["vx"].to_list()  # camera frame, sign included


# ------------------------------------------------------------ acceleration


def test_constant_acceleration_is_exact():
    acc = Kinematics(track(parabola()).lazy()).acceleration().collect()
    assert acc["accel"].drop_nulls().to_list() == pytest.approx(
        [10.0] * acc["accel"].drop_nulls().len()
    )
    assert acc["dSpeed"].drop_nulls().to_list() == pytest.approx(
        [10.0] * acc["dSpeed"].drop_nulls().len()
    )


def test_constant_velocity_has_no_acceleration():
    acc = (
        Kinematics(track(line()).lazy()).acceleration().collect()["accel"].drop_nulls()
    )
    assert acc.len() == 40 - 2 * (K_VELOCITY + K_ACCELERATION)
    assert acc.to_list() == pytest.approx([0.0] * acc.len(), abs=1e-9)


# ---------------------------------------------------------------- distance


def test_distance_sums_steps_within_segments_only():
    frames = pl.concat([track(line(20)), track([60 + x for x in line(20)], start=30)])
    d = Kinematics(frames.lazy()).player_distance().collect()["distance"].item()
    assert d == pytest.approx(2 * 19 * 0.5)  # the 60 ft jump is not counted


def test_event_windows_do_not_run_into_each_other():
    """Same player, same frames, two events 100 ft apart: no 100 ft step."""
    a = track(line(10)).with_columns(eventId=pl.lit("shot-a"))
    b = track([100 + x for x in line(10)]).with_columns(eventId=pl.lit("shot-b"))
    d = (
        Kinematics(pl.concat([a, b]).lazy())
        .player_distance()
        .collect()["distance"]
        .item()
    )
    assert d == pytest.approx(2 * 9 * 0.5)


def test_team_distance_adds_its_players():
    frames = pl.concat([track(line(20), player=1), track(line(20), player=2)])
    t = Kinematics(frames.lazy()).team_distance().collect()
    assert t["distance"].item() == pytest.approx(2 * 19 * 0.5)


# ----------------------------------------------------------------- efforts


def runs_of(dspeed, segment=None):
    """`_runs` over a hand-made `dSpeed` column; speed integrates it at 25 fps."""
    from kairoskit.models.kinematics import _runs, _speed_summary

    n = len(dspeed)
    speed, s = [], 5.0
    for d in dspeed:
        s += (d or 0.0) / FPS
        speed.append(s)
    frames = pl.DataFrame(
        {
            "gameId": [1] * n,
            "period": [1] * n,
            "playerId": [1] * n,
            "teamId": [10] * n,
            "segment": segment or [0] * n,
            "frameIdx": list(range(n)),
            "dSpeed": dspeed,
            "trackedSpeed": speed,
        },
        schema_overrides={"dSpeed": pl.Float64},
    )
    return _runs(
        frames.lazy(), pl.col("dSpeed") > 10, min_frames=3, **_speed_summary()
    ).collect()


def test_a_run_reports_its_span_and_size():
    r = runs_of([0, 0, 12, 14, 20, 14, 0, 0])
    assert r.select("startFrame", "endFrame", "frames").row(0) == (2, 5, 4)
    assert r["peak"].item() == 20 and r["meanRate"].item() == 15
    assert r["duration"].item() == pytest.approx(4 / FPS)


def test_runs_shorter_than_the_minimum_are_dropped():
    assert runs_of([0, 12, 12, 0, 0, 0]).height == 0


def test_a_null_splits_a_run_instead_of_bridging_it():
    r = runs_of([12, 12, 12, None, 12, 12, 12])
    assert r["startFrame"].to_list() == [0, 4]


def test_a_run_never_crosses_a_segment():
    r = runs_of([12] * 6, segment=[0, 0, 0, 1, 1, 1])
    assert r["frames"].to_list() == [3, 3]


def burst(a_ms2: float, *, cruise=40, burst=25):
    """Cruise at 2 m/s, change speed at `a_ms2` for `burst` frames, then cruise."""
    v, xs, x = 2 * FT_PER_M, [], 0.0
    for f in range(2 * cruise + burst):
        xs.append(x)
        if cruise <= f < cruise + burst:
            v += a_ms2 * FT_PER_M / FPS
        x += v / FPS
    return xs


def test_one_second_at_4_m_s2_is_one_acceleration_and_no_deceleration():
    k = Kinematics(track(burst(4.0)).lazy())
    acc, dec = k.accelerations().collect(), k.decelerations().collect()
    assert acc.height == 1 and dec.height == 0
    assert acc["meanRate"].item() == pytest.approx(
        4 * FT_PER_M, rel=0.05
    )  # 4 m/s^2 in the core
    # Smoothing ramps the burst's edges below the threshold, so the effort is its
    # high-intensity core — 0.8 s of the 1 s — and gains 3.2 of the 4 m/s.
    assert acc["duration"].item() == pytest.approx(0.8, abs=0.1)
    assert acc["speedChange"].item() == pytest.approx(3.2 * FT_PER_M, rel=0.1)


def test_slowing_down_is_a_deceleration_with_negative_change():
    dec = Kinematics(track(burst(-1.5, burst=25)).lazy()).decelerations().collect()
    assert dec.height == 0  # below 3 m/s^2
    dec = Kinematics(track(burst(-4.0, burst=12)).lazy()).decelerations().collect()
    assert dec.height == 1 and dec["speedChange"].item() < 0 and dec["peak"].item() < 0


def test_constant_speed_has_no_efforts():
    k = Kinematics(track(line(60)).lazy())
    assert k.accelerations().collect().height == 0
    assert k.decelerations().collect().height == 0


# ------------------------------------------------------ changes of direction


def turn(degrees: float, *, v_ms=3.0, radius_m=2.0, straight=40):
    """Run straight along +x, turn `degrees` (positive left) on a circle of
    `radius_m` at a steady `v_ms`, then run straight on the new heading."""
    import math

    v, omega = v_ms * FT_PER_M, v_ms / radius_m  # ft/s, rad/s
    arc = round(abs(math.radians(degrees)) / omega * FPS)
    xs, ys, x, y, heading = [], [], 0.0, 0.0, 0.0
    for f in range(2 * straight + arc):
        xs.append(x)
        ys.append(y)
        if straight <= f < straight + arc:
            heading += math.copysign(omega, degrees) / FPS
        x += v * math.cos(heading) / FPS
        y += v * math.sin(heading) / FPS
    return track(xs, y=ys)


def test_a_hard_left_is_one_change_of_direction_turning_left():
    """3 m/s on a 2 m circle is 4.5 m/s^2 sideways: above the threshold."""
    cod = Kinematics(turn(90).lazy()).changes_of_direction().collect()
    assert cod.height == 1
    assert cod["meanRate"].item() == pytest.approx(4.5 * FT_PER_M, rel=0.05)
    # The effort is the core of the turn, above threshold: 79.5 of the 90 degrees.
    assert cod["headingChange"].item() == pytest.approx(79.5, abs=2)


def test_a_right_turn_is_negative():
    cod = Kinematics(turn(-90).lazy()).changes_of_direction().collect()
    assert (
        cod.height == 1 and cod["headingChange"].item() < 0 and cod["peak"].item() < 0
    )


def test_a_turn_is_not_an_acceleration():
    """Steady speed round a bend: all sideways, nothing along the path."""
    k = Kinematics(turn(90).lazy())
    assert k.accelerations().collect().height == 0
    assert k.decelerations().collect().height == 0


def test_a_straight_acceleration_is_not_a_change_of_direction():
    assert (
        Kinematics(track(burst(4.0)).lazy()).changes_of_direction().collect().height
        == 0
    )


def test_turning_below_the_speed_floor_does_not_count():
    """0.8 m/s on a 0.1 m circle is 6.4 m/s^2 sideways, but it is a pivot, not a cut."""
    slow = Kinematics(turn(180, v_ms=0.8, radius_m=0.1).lazy())
    assert slow.changes_of_direction().collect().height == 0


# ------------------------------------------------------------- speed zones


def quarter(
    period: int, burst_speed: float, *, frames=1600, burst=40, base=1.0
) -> pl.DataFrame:
    """One quarter at `base` ft/s with a `burst`-frame run at `burst_speed` in the middle."""
    xs, x = [], 0.0
    for f in range(frames):
        xs.append(x)
        mid = frames // 2
        x += (burst_speed if mid <= f < mid + burst else base) / FPS
    return track(xs).with_columns(period=pl.lit(period))


def test_the_profile_is_the_mean_and_sd_of_quarter_maxima():
    import statistics

    speeds = [20.0, 22.0, 24.0, 26.0]
    frames = pl.concat([quarter(p, v) for p, v in enumerate(speeds, 1)])
    prof = Kinematics(frames.lazy()).speed_profile()
    assert prof["quarters"].item() == 4
    assert prof["M"].item() == pytest.approx(statistics.mean(speeds))
    assert prof["SD"].item() == pytest.approx(statistics.stdev(speeds))


def test_too_few_quarters_leave_the_sd_unestimated():
    frames = pl.concat([quarter(1, 20.0), quarter(2, 24.0)])
    prof = Kinematics(frames.lazy()).speed_profile()
    assert prof["quarters"].item() == 2 and prof["SD"].is_null().all()


def test_a_quarter_without_a_minute_observed_is_skipped():
    frames = pl.concat(
        [
            quarter(1, 20.0),
            quarter(2, 22.0),
            quarter(3, 24.0),
            quarter(4, 99.0, frames=1000),
        ]
    )  # 40 s only
    prof = Kinematics(frames.lazy()).speed_profile()
    assert prof["quarters"].item() == 3 and prof["M"].item() == pytest.approx(22.0)


def test_a_single_frame_spike_does_not_set_the_maximum():
    frames = pl.concat([quarter(p, 60.0, burst=1) for p in (1, 2, 3)])
    assert Kinematics(frames.lazy()).speed_profile()["M"].item() < 60.0 / 3


PROFILE = pl.DataFrame(
    {"playerId": [1], "M": [20.0], "SD": [2.0]}
)  # bounds 14/16/18/20


@pytest.mark.parametrize(
    "speed, zone",
    [
        (10.0, "standing-walking-jogging"),
        (15.0, "low"),
        (17.0, "moderate"),
        (19.0, "high"),
        (21.0, "sprint"),
    ],
)
def test_speed_falls_in_the_players_own_zone(speed, zone):
    z = (
        Kinematics(track(line(40, step=speed / FPS)).lazy())
        .speed_zones(PROFILE)
        .collect()
    )
    assert z["speedZone"].to_list() == [zone]
    observed = 40 - 2 * K_VELOCITY
    assert z["seconds"].item() == pytest.approx(observed / FPS)
    assert z["distance"].item() == pytest.approx(observed / FPS * speed)


def test_a_player_without_a_profile_keeps_their_time_under_a_null_zone():
    z = Kinematics(track(line(40), player=2).lazy()).speed_zones(PROFILE).collect()
    assert z["speedZone"].is_null().all() and z["seconds"].item() > 0


# ----------------------------------------------------------------- summary


def test_player_load_is_the_total_change_in_acceleration_in_g_over_100():
    """One 4 m/s^2 burst: acceleration rises by 4 and falls by 4, 8 m/s^2 in all."""
    s = Kinematics(track(burst(4.0)).lazy()).workload_summary().collect()
    assert s["playerLoad2D"].item() == pytest.approx(8 / 9.80665 / 100, rel=1e-3)


def test_steady_running_has_no_load_and_no_efforts():
    s = Kinematics(track(line(80)).lazy()).workload_summary().collect()
    assert s["playerLoad2D"].item() == pytest.approx(0.0, abs=1e-9)
    assert s.select("accelerations", "decelerations", "changesOfDirection").row(0) == (
        0,
        0,
        0,
    )


def test_the_three_clocks():
    """80 court frames, the clock running into frames 1-40 and stopped after;
    acceleration is observed on frames 5-74."""
    frames = in_play(
        track(line(80)).with_columns(
            gameClock=pl.when(pl.col("frameIdx") < 40)
            .then(600 - pl.col("frameIdx") * 0.04)
            .otherwise(600 - 40 * 0.04)
        )
    )
    s = Kinematics(frames.lazy()).workload_summary().collect()
    assert s["courtMinutes"].item() == pytest.approx(80 / FPS / 60)
    assert s["playingMinutes"].item() == pytest.approx(40 / FPS / 60)
    assert K_VELOCITY + K_ACCELERATION == 5
    assert s["observedPlayingMinutes"].item() == pytest.approx(
        36 / FPS / 60
    )  # frames 5-40


def test_rates_count_play_only():
    """The same burst, once in play and once with the clock stopped: both are in
    the total, only the first in the rate."""
    live = (
        Kinematics(track(burst(4.0)).lazy())
        .workload_summary()
        .collect()
        .row(0, named=True)
    )
    assert live["accelerations"] == 1
    assert live["accelerationsPerMin"] == pytest.approx(
        1 / live["observedPlayingMinutes"]
    )
    assert live["distancePerMin"] == pytest.approx(
        live["distance"] / live["playingMinutes"]
    )

    stopped = in_play(
        track(burst(4.0)).with_columns(
            gameClock=pl.when(pl.col("frameIdx").is_between(30, 80))
            .then(pl.lit(500.0))
            .otherwise("gameClock")
        )
    )
    dead = Kinematics(stopped.lazy()).workload_summary().collect().row(0, named=True)
    assert dead["accelerations"] == 1 and dead["accelerationsPerMin"] == 0
    assert dead["distancePerMin"] < dead["distance"] / dead["playingMinutes"]


def test_steady_running_costs_3_6_j_per_kg_per_metre():
    """Flat, constant speed: equivalent slope 0, so power is 3.6 J/kg/m times m/s."""
    k = Kinematics(track(line(80)).lazy())
    power = k.acceleration().collect()["metabolicPower"].drop_nulls()
    assert power.len() > 0
    assert power.to_list() == pytest.approx([3.6 * 12.5 / FT_PER_M] * power.len())
    s = k.workload_summary().collect()
    assert s["metabolicPowerMean"].item() == pytest.approx(3.6 * 12.5 / FT_PER_M)
    assert s["metabolicEnergy"].item() == pytest.approx(power.sum() / FPS)


def _minetti(es: float) -> float:
    cost = 155.4 * es**5 - 30.4 * es**4 - 43.3 * es**3 + 46.3 * es**2 + 19.5 * es + 3.6
    return cost * (es**2 + 1) ** 0.5


def test_speeding_up_costs_the_equivalent_uphill_slope():
    """Constant 10 ft/s^2: equivalent slope 10 / g at every frame, speed a * t."""
    from kairoskit.models.kinematics import G

    out = (
        Kinematics(track(parabola(a=10.0)).lazy())
        .acceleration()
        .collect()
        .drop_nulls("metabolicPower")
    )
    expected = [_minetti(10.0 / G) * 10.0 * f / FPS / FT_PER_M for f in out["frameIdx"]]
    assert out["metabolicPower"].to_list() == pytest.approx(expected)


def test_the_equivalent_slope_is_clipped_to_minettis_range():
    from kairoskit.models.kinematics import MAX_EQUIVALENT_SLOPE

    out = (
        Kinematics(track(parabola(a=40.0)).lazy())
        .acceleration()
        .collect()
        .drop_nulls("metabolicPower")
    )
    expected = [
        _minetti(MAX_EQUIVALENT_SLOPE) * 40.0 * f / FPS / FT_PER_M
        for f in out["frameIdx"]
    ]
    assert out["metabolicPower"].to_list() == pytest.approx(expected)


def test_summary_needs_in_play():
    from kairoskit.models.model import ModelError

    with pytest.raises(ModelError, match="inPlay"):
        Kinematics(track(line(40)).drop("inPlay").lazy()).workload_summary()


# ------------------------------------------------------------ time to reach


def test_a_standing_player_reacts_then_runs_straight():
    from kairoskit.models.kinematics import REACTION_TIME, TOP_SPEED, time_to_reach

    t = time_to_reach(0.0, 0.0, 0.0, 0.0, 30.0, 40.0)  # 50 ft away
    assert t == pytest.approx(REACTION_TIME + 50.0 / TOP_SPEED)


def test_momentum_toward_the_target_saves_time_and_away_costs_it():
    from kairoskit.models.kinematics import REACTION_TIME, time_to_reach

    toward = time_to_reach(0.0, 0.0, 15.0, 0.0, 20.0, 0.0)
    away = time_to_reach(0.0, 0.0, -15.0, 0.0, 20.0, 0.0)
    still = time_to_reach(0.0, 0.0, 0.0, 0.0, 20.0, 0.0)
    assert toward < still < away
    assert time_to_reach(
        0.0, 0.0, 15.0, 0.0, 15.0 * REACTION_TIME, 0.0
    ) == pytest.approx(REACTION_TIME)


def test_time_to_reach_works_on_every_input_type():
    import numpy as np

    from kairoskit.models.kinematics import time_to_reach

    one = time_to_reach(0.0, 0.0, 0.0, 0.0, 10.0, 0.0)
    arr = time_to_reach(
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.zeros(2),
        np.array([10.0, 10.0]),
        np.zeros(2),
    )
    df = pl.DataFrame({"x": [0.0], "tx": [10.0]})
    col = df.select(t=time_to_reach(pl.col("x"), 0.0, 0.0, 0.0, pl.col("tx"), 0.0))[
        "t"
    ].item()
    assert arr.tolist() == pytest.approx([one, one]) and col == pytest.approx(one)


# ------------------------------------------------------------- arrival time


def test_arrival_from_rest_solves_the_fujimura_equation():
    import math

    from kairoskit.models.kinematics import ACCELERATION_TIME as tau
    from kairoskit.models.kinematics import ARRIVAL_STEPS, TOP_SPEED, arrival_time

    t = float(arrival_time(0.0, 0.0, 0.0, 0.0, 30.0, 40.0))  # 50 ft away
    precision = TOP_SPEED * 10.0 / 2**ARRIVAL_STEPS  # bisection: 0.04 ft at 12 steps
    assert TOP_SPEED * (t - tau * (1 - math.exp(-t / tau))) == pytest.approx(
        50.0, abs=precision
    )
    assert t > 50.0 / TOP_SPEED  # slower than at top speed throughout


def test_momentum_carries_a_player_past_the_point_behind_them():
    from kairoskit.models.kinematics import arrival_time

    toward = arrival_time(0.0, 0.0, 15.0, 0.0, 20.0, 0.0)
    away = arrival_time(0.0, 0.0, -15.0, 0.0, 20.0, 0.0)
    still = arrival_time(0.0, 0.0, 0.0, 0.0, 20.0, 0.0)
    assert toward < still < away


def test_arrival_time_broadcasts_players_against_points():
    import numpy as np

    from kairoskit.models.kinematics import arrival_time

    t = arrival_time(
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        np.array([[10.0], [20.0]]),
        np.zeros((2, 1)),
    )
    assert t.shape == (2, 3) and (t[1] > t[0]).all()
    assert arrival_time(0.0, 0.0, 0.0, 0.0, 1e4, 0.0, horizon=10.0) == pytest.approx(
        10.0
    )

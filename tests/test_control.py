"""`Control` on hand-built frames — no dataset needed."""

import numpy as np
import polars as pl
import pytest

from kairoskit.court import FIBA
from kairoskit.models.control import Control
from kairoskit.models.kinematics import oriented_velocity
from tests.test_space import COURT, HALF, MIRROR, SPREAD_OUT, frame, ten

# ------------------------------------------------------------------ voronoi


def test_the_ten_cells_tile_the_court():
    v = (
        Control(ten(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy())
        .voronoi()
        .collect()
    )
    assert v.height == 10
    assert v["voronoiArea"].sum() == pytest.approx(COURT)


def test_point_symmetric_teams_split_the_court_in_half():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    per_team = dict(v.group_by("teamId").agg(pl.col("voronoiArea").sum()).rows())
    assert per_team[10] == pytest.approx(HALF) and per_team[20] == pytest.approx(HALF)


def test_the_attacking_half_is_tiled_too():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).attacking_half_voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(HALF)
    assert max(max(xs) for xs in v["cellX"]) <= 1e-9  # nothing past halfway


def test_a_player_out_of_bounds_still_owns_a_cell():
    out = SPREAD_OUT[:4] + [(-50.0, 30.0)]  # beyond baseline and touchline
    v = Control(ten(out, MIRROR).lazy()).voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(COURT)
    assert v.filter(pl.col("playerId") == 104)["voronoiArea"].item() > 0


def test_cells_carry_players_teams_and_the_attacking_team():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    assert sorted(v["playerId"].to_list()) == [*range(100, 105), *range(200, 205)]
    assert v["offTeamId"].unique().to_list() == [10]


def test_frames_are_tiled_separately():
    both = pl.concat(
        [ten(SPREAD_OUT, MIRROR, frame_idx=0), ten(SPREAD_OUT, MIRROR, frame_idx=1)]
    )
    v = Control(both.lazy()).voronoi().collect()
    assert v.group_by("frameIdx").agg(pl.col("voronoiArea").sum())[
        "voronoiArea"
    ].to_list() == pytest.approx([COURT, COURT])


# ---------------------------------------------------------- dominant region


def moving(offence, defence, *, velocity=None, sign=1, n=9) -> pl.DataFrame:
    """`n` consecutive frames of both teams; `velocity` maps playerId to (vx, vy)
    in ft/s, in the frame the positions are given in."""
    velocity = velocity or {}
    frames = []
    for f in range(n):
        step = ten(offence, defence, frame_idx=f)
        dx = pl.col("playerId").replace_strict(
            {p: v[0] for p, v in velocity.items()}, default=0.0
        )
        dy = pl.col("playerId").replace_strict(
            {p: v[1] for p, v in velocity.items()}, default=0.0
        )
        frames.append(
            step.with_columns(
                x=pl.col("x") + dx * f / 25,
                y=pl.col("y") + dy * f / 25,
                sign=pl.lit(sign),
            )
        )
    return pl.concat(frames)


def test_velocity_is_oriented_by_the_sign_not_differenced_from_oriented_positions():
    """Camera frame: player 100 runs +x at 15 ft/s. Oriented with sign -1 the
    positions read negated, and the velocity must be -15 — not a court-length jump."""
    camera = moving(SPREAD_OUT, MIRROR, velocity={100: (15.0, 0.0)})
    oriented = camera.with_columns(x=-pl.col("x"), y=-pl.col("y"), sign=pl.lit(-1))
    v = (
        oriented_velocity(oriented.lazy(), ["gameId", "period", "frameIdx"])
        .filter(pl.col("frameIdx") == 4, pl.col("playerId") == 100)
        .collect()
    )
    assert v["vx"].item() == pytest.approx(-15.0) and v["vy"].item() == pytest.approx(
        0.0
    )


def test_standing_players_get_their_voronoi_cells_back():
    still = moving(SPREAD_OUT, MIRROR)
    sp = Control(still.lazy())
    dr = sp.dominant_region().filter(pl.col("frameIdx") == 4).collect().sort("playerId")
    vo = sp.voronoi().filter(pl.col("frameIdx") == 4).collect().sort("playerId")
    assert dr["regionArea"].sum() == pytest.approx(COURT)
    assert (
        dr["regionArea"] - vo["voronoiArea"]
    ).abs().max() < 25  # within the 1 ft grid


def test_running_at_a_rival_gains_ground_and_running_away_loses_it():
    """One attacker and one defender on the x axis, 40 ft apart. Standing, they
    split the court at halfway; the attacker's momentum moves the boundary.
    Positions are identical on the frame checked; only the velocity differs."""

    def pair(vx: float) -> pl.DataFrame:
        rows = []
        for f in range(9):
            shift = vx * (f - 4) / 25  # at frame 4, exactly at -20
            rows += [
                frame([(-20.0 + shift, 0.0)], team=10, frame_idx=f),
                frame([(20.0, 0.0)], team=20, frame_idx=f),
            ]
        return pl.concat(rows)

    def area(vx: float) -> float:
        dr = (
            Control(pair(vx).lazy())
            .dominant_region()
            .filter(pl.col("frameIdx") == 4)
            .collect()
        )
        return dr.filter(pl.col("teamId") == 10)["regionArea"].item()

    assert area(0.0) == pytest.approx(HALF)
    assert (
        area(-15.0) < HALF - FIBA.width < HALF + FIBA.width < area(15.0)
    )  # more than a grid column


# ------------------------------------------------------------- court control


def test_the_two_teams_share_the_court_and_the_half():
    sp = Control(moving(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy())
    full = sp.court_control().filter(pl.col("frameIdx") == 4).collect()
    half = sp.attacking_half_control().filter(pl.col("frameIdx") == 4).collect()
    assert full["controlArea"].sum() == pytest.approx(COURT)
    assert half["controlArea"].sum() == pytest.approx(HALF)


def test_point_symmetric_teams_control_half_each():
    c = (
        Control(moving(SPREAD_OUT, MIRROR).lazy())
        .court_control()
        .filter(pl.col("frameIdx") == 4)
        .collect()
    )
    assert c["controlArea"].to_list() == pytest.approx([HALF, HALF])


def test_a_sharp_kappa_is_the_dominant_region():
    class Sharp(Control):
        control_kappa = 1e-6

    frames = moving(
        SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT], velocity={104: (20.0, 0.0)}
    )
    f4 = pl.col("frameIdx") == 4
    hard = (
        Control(frames.lazy())
        .dominant_region()
        .filter(f4)
        .collect()
        .group_by("teamId")
        .agg(pl.col("regionArea").sum())
        .sort("teamId")["regionArea"]
    )
    sharp = Sharp(frames.lazy()).court_control().filter(f4).collect()["controlArea"]
    # Arrivals are bisected to 1.5e-4 s, so a cell on the boundary can split.
    assert sharp.to_list() == pytest.approx(hard.to_list(), abs=3.0)


def test_clark_matches_the_first_of_normal_arrivals_by_simulation():
    from kairoskit.models.control import _clark_min

    rng = np.random.default_rng(0)
    mu, sd = (
        np.array([[1.0, 1.2, 2.0, 0.9, 1.5]]),
        np.array([[0.26, 0.31, 0.52, 0.23, 0.39]]),
    )
    draws = rng.normal(mu, sd, (200_000, 5)).min(axis=1)
    m, s = _clark_min(mu, sd)
    assert m[0] == pytest.approx(draws.mean(), abs=0.01)
    assert s[0] == pytest.approx(draws.std(), abs=0.02)


def test_the_surface_is_a_probability_per_point_and_sums_to_court_control():
    from kairoskit.court import grid

    sp = Control(
        moving(
            SPREAD_OUT,
            [(x + 5, y + 3) for x, y in SPREAD_OUT],
            velocity={104: (20.0, 0.0)},
        ).lazy()
    )
    f4 = pl.col("frameIdx") == 4
    surface = sp.control_surface().filter(f4).collect()
    _, cell_area, (nx, ny) = grid(1.0)
    assert surface.height == nx * ny
    assert surface["pAttack"].is_between(0, 1).all()
    attack = (
        sp.court_control().filter(f4, pl.col("teamId") == pl.col("offTeamId")).collect()
    )
    assert surface["pAttack"].sum() * cell_area == pytest.approx(
        attack["controlArea"].item()
    )


# ------------------------------------------------------------ lane interception

from kairoskit.models.control import PASS_SPEED
from kairoskit.models.kinematics import REACTION_TIME, time_to_reach
from tests.test_space import FAR, PASSERS


def lanes_in_motion(defence, velocity=None) -> dict[int, dict]:
    """Handler 100 at the origin, nine frames; `defence` is where each defender
    stands on the middle frame, `velocity` maps playerId to (vx, vy)."""
    velocity = velocity or {}
    rows = []
    for f in range(9):
        moved = [
            (
                x + velocity.get(200 + i, (0, 0))[0] * (f - 4) / 25,
                y + velocity.get(200 + i, (0, 0))[1] * (f - 4) / 25,
            )
            for i, (x, y) in enumerate(defence)
        ]
        rows += [
            frame(PASSERS, team=10, frame_idx=f),
            frame(moved, team=20, frame_idx=f),
        ]
    frames = pl.concat(rows).with_columns(
        ballHandlerId=pl.lit(100, dtype=pl.Int64),
        ballDefenderId=pl.lit(200, dtype=pl.Int64),
    )
    out = (
        Control(frames.lazy())
        .lane_interception()
        .filter(pl.col("frameIdx") == 4)
        .collect()
    )
    return {r["receiverId"]: r for r in out.iter_rows(named=True)}


def test_a_defender_in_the_lane_beats_the_ball_to_it():
    got = lanes_in_motion([(10.0, 0.0)] + FAR[1:])[101]  # midway, standing
    assert got["laneInterceptorId"] == 200
    assert got["laneInterceptT"] == pytest.approx(0.5)
    assert got["laneMargin"] == pytest.approx(10.0 / PASS_SPEED - REACTION_TIME)


def test_the_on_ball_defender_cannot_catch_the_pass():
    """A foot from the passer, yet the ball is past them before they react."""
    got = lanes_in_motion([(1.0, 1.0)] + FAR[1:])
    assert all(r["laneMargin"] < 0 for r in got.values())


def test_running_at_the_lane_gains_on_the_ball_and_running_away_loses():
    margin = {
        vy: lanes_in_motion([(10.0, 8.0)] + FAR[1:], {200: (0.0, vy)})[101][
            "laneMargin"
        ]
        for vy in (-15.0, 0.0, 15.0)
    }
    assert margin[15.0] < margin[0.0] < margin[-15.0]


def test_the_closed_form_finds_the_best_point_on_the_lane():
    """Brute force over every inch of the lane agrees."""
    import numpy as np

    got = lanes_in_motion([(12.0, 6.0)] + FAR[1:], {200: (-5.0, -10.0)})[101]
    s = np.linspace(0.0, 20.0, 2001)
    brute = (s / PASS_SPEED - time_to_reach(12.0, 6.0, -5.0, -10.0, s, 0.0)).max()
    assert got["laneMargin"] == pytest.approx(brute, abs=1e-4)

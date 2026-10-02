"""`Control` on hand-built frames — no dataset needed."""

import polars as pl
import pytest

from acbkit.court import FIBA
from acbkit.models.control import Control
from tests.test_space import COURT, HALF, MIRROR, SPREAD_OUT, frame, ten

# ------------------------------------------------------------------ voronoi

def test_the_ten_cells_tile_the_court():
    v = Control(ten(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy()).voronoi().collect()
    assert v.height == 10
    assert v["voronoiArea"].sum() == pytest.approx(COURT)


def test_point_symmetric_teams_split_the_court_in_half():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    per_team = dict(v.group_by("teamId").agg(pl.col("voronoiArea").sum()).rows())
    assert per_team[10] == pytest.approx(HALF) and per_team[20] == pytest.approx(HALF)


def test_the_attacking_half_is_tiled_too():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).attacking_half_voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(HALF)
    assert max(max(xs) for xs in v["cellX"]) <= 1e-9            # nothing past halfway


def test_a_player_out_of_bounds_still_owns_a_cell():
    out = SPREAD_OUT[:4] + [(-50.0, 30.0)]                      # beyond baseline and touchline
    v = Control(ten(out, MIRROR).lazy()).voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(COURT)
    assert v.filter(pl.col("playerId") == 104)["voronoiArea"].item() > 0


def test_cells_carry_players_teams_and_the_attacking_team():
    v = Control(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    assert sorted(v["playerId"].to_list()) == [*range(100, 105), *range(200, 205)]
    assert v["offTeamId"].unique().to_list() == [10]


def test_frames_are_tiled_separately():
    both = pl.concat([ten(SPREAD_OUT, MIRROR, frame_idx=0), ten(SPREAD_OUT, MIRROR, frame_idx=1)])
    v = Control(both.lazy()).voronoi().collect()
    assert v.group_by("frameIdx").agg(pl.col("voronoiArea").sum())["voronoiArea"].to_list() \
        == pytest.approx([COURT, COURT])


# ---------------------------------------------------------- dominant region

def moving(offence, defence, *, velocity=None, sign=1, n=9) -> pl.DataFrame:
    """`n` consecutive frames of both teams; `velocity` maps playerId to (vx, vy)
    in ft/s, in the frame the positions are given in."""
    velocity = velocity or {}
    frames = []
    for f in range(n):
        step = ten(offence, defence, frame_idx=f)
        dx = pl.col("playerId").replace_strict({p: v[0] for p, v in velocity.items()}, default=0.0)
        dy = pl.col("playerId").replace_strict({p: v[1] for p, v in velocity.items()}, default=0.0)
        frames.append(step.with_columns(x=pl.col("x") + dx * f / 25, y=pl.col("y") + dy * f / 25,
                                        sign=pl.lit(sign)))
    return pl.concat(frames)


def test_velocity_is_oriented_by_the_sign_not_differenced_from_oriented_positions():
    """Camera frame: player 100 runs +x at 15 ft/s. Oriented with sign -1 the
    positions read negated, and the velocity must be -15 — not a court-length jump."""
    camera = moving(SPREAD_OUT, MIRROR, velocity={100: (15.0, 0.0)})
    oriented = camera.with_columns(x=-pl.col("x"), y=-pl.col("y"), sign=pl.lit(-1))
    v = Control(oriented.lazy())._with_velocity().filter(pl.col("frameIdx") == 4,
                                                        pl.col("playerId") == 100).collect()
    assert v["vx"].item() == pytest.approx(-15.0) and v["vy"].item() == pytest.approx(0.0)


def test_standing_players_get_their_voronoi_cells_back():
    still = moving(SPREAD_OUT, MIRROR)
    sp = Control(still.lazy())
    dr = sp.dominant_region().filter(pl.col("frameIdx") == 4).collect().sort("playerId")
    vo = sp.voronoi().filter(pl.col("frameIdx") == 4).collect().sort("playerId")
    assert dr["regionArea"].sum() == pytest.approx(COURT)
    assert (dr["regionArea"] - vo["voronoiArea"]).abs().max() < 25        # within the 1 ft grid


def test_running_toward_a_rival_moves_the_boundary_by_half_the_coast():
    """One attacker and one defender on the x axis, the attacker running at the
    defender. The boundary between their coasting points moves by
    v * REACTION_TIME / 2, so the attacker gains that strip across the court.
    Positions are identical on the frame checked; only the velocity differs."""
    from acbkit.models.kinematics import REACTION_TIME

    def pair(vx: float) -> pl.DataFrame:
        rows = []
        for f in range(9):
            shift = vx * (f - 4) / 25                      # at frame 4, exactly at -20
            rows += [frame([(-20.0 + shift, 0.0)], team=10, frame_idx=f),
                     frame([(20.0, 0.0)], team=20, frame_idx=f)]
        return pl.concat(rows)

    def area(vx: float) -> float:
        dr = Control(pair(vx).lazy()).dominant_region().filter(pl.col("frameIdx") == 4).collect()
        return dr.filter(pl.col("teamId") == 10)["regionArea"].item()

    v = 20.0
    gain = area(v) - area(0.0)
    assert gain == pytest.approx(v * REACTION_TIME / 2 * FIBA.width, abs=FIBA.width)   # one grid column

# ------------------------------------------------------------- court control

def test_the_two_teams_share_the_court_and_the_half():
    sp = Control(moving(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy())
    full = sp.court_control().filter(pl.col("frameIdx") == 4).collect()
    half = sp.attacking_half_control().filter(pl.col("frameIdx") == 4).collect()
    assert full["controlArea"].sum() == pytest.approx(COURT)
    assert half["controlArea"].sum() == pytest.approx(HALF)


def test_point_symmetric_teams_control_half_each():
    c = Control(moving(SPREAD_OUT, MIRROR).lazy()).court_control().filter(pl.col("frameIdx") == 4).collect()
    assert c["controlArea"].to_list() == pytest.approx([HALF, HALF])


def test_a_sharp_scale_is_the_dominant_region_and_a_flat_one_is_a_coin_toss():
    class Sharp(Control):
        control_scale = 1e-6

    class Flat(Control):
        control_scale = 1e6

    frames = moving(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT], velocity={104: (20.0, 0.0)})
    f4 = pl.col("frameIdx") == 4
    hard = (Control(frames.lazy()).dominant_region().filter(f4).collect()
            .group_by("teamId").agg(pl.col("regionArea").sum()).sort("teamId")["regionArea"])
    sharp = Sharp(frames.lazy()).court_control().filter(f4).collect()["controlArea"]
    flat = Flat(frames.lazy()).court_control().filter(f4).collect()["controlArea"]
    assert sharp.to_list() == pytest.approx(hard.to_list(), abs=1.0)
    assert flat.to_list() == pytest.approx([HALF, HALF], rel=1e-3)

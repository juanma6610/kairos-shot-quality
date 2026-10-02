"""`Space` on hand-built frames — no dataset needed."""

import math

import polars as pl
import pytest

from acbkit.models.model import ModelError
from acbkit.models.space import Space

#: Four players on the corners of a 10 x 10 square and one in the middle.
SQUARE = [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0), (5.0, 5.0)]


def frame(positions, *, team=10, off_team=10, frame_idx=0, game=1) -> pl.DataFrame:
    """One team's five players on one oriented frame."""
    n = len(positions)
    return pl.DataFrame({
        "gameId": [game] * n, "period": [1] * n, "frameIdx": [frame_idx] * n,
        "playerId": [team * 10 + i for i in range(n)], "teamId": [team] * n,
        "offTeamId": [off_team] * n, "sign": [1] * n,
        "x": [p[0] for p in positions], "y": [p[1] for p in positions],
    })


def test_centroid_is_the_mean_position():
    c = Space(frame(SQUARE).lazy()).centroid().collect()
    assert c.select("centroidX", "centroidY").row(0) == (5.0, 5.0)


def test_spread_is_the_mean_distance_to_the_centroid():
    s = Space(frame(SQUARE).lazy()).spread().collect()
    assert s["spread"].item() == pytest.approx(4 * math.sqrt(50) / 5)


def test_each_team_gets_its_own_row_and_the_attacking_team():
    both = pl.concat([frame(SQUARE, team=10, off_team=10),
                      frame([(x + 20, y) for x, y in SQUARE], team=20, off_team=10)])
    c = Space(both.lazy()).centroid().collect()
    assert c["teamId"].to_list() == [10, 20]
    assert c["centroidX"].to_list() == [5.0, 25.0]
    assert c["offTeamId"].to_list() == [10, 10]
    attack = c.filter(pl.col("teamId") == pl.col("offTeamId"))      # callers split
    assert attack["teamId"].to_list() == [10]


def test_the_same_frame_number_in_two_games_is_not_mixed():
    """`frameIdx` restarts every game; grouping on it alone would average both."""
    two_games = pl.concat([frame(SQUARE, game=1),
                           frame([(x + 40, y) for x, y in SQUARE], game=2)])
    c = Space(two_games.lazy()).centroid().collect()
    assert c["centroidX"].to_list() == [5.0, 45.0]


def test_unoriented_frames_are_refused():
    with pytest.raises(ModelError, match="not been oriented"):
        Space(frame(SQUARE).drop("sign").lazy())


# -------------------------------------------------------------- convex hull

def test_hull_is_the_square_the_middle_player_sits_inside():
    h = Space(frame(SQUARE).lazy()).convex_hull().collect().row(0, named=True)
    assert h["hullArea"] == pytest.approx(100.0)
    assert sorted(zip(h["hullX"], h["hullY"])) == sorted(SQUARE[:4])   # the middle is not a corner


def test_hull_area_is_not_the_perimeter():
    """SciPy's 2-D `.area` is the perimeter (40 here); the area is `.volume`."""
    assert Space(frame(SQUARE).lazy()).convex_hull().collect()["hullArea"].item() != 40.0


def test_a_triangle_encloses_half_its_bounding_box():
    tri = [(0.0, 0.0), (8.0, 0.0), (0.0, 6.0), (1.0, 1.0), (2.0, 1.0)]
    assert Space(frame(tri).lazy()).convex_hull().collect()["hullArea"].item() == pytest.approx(24.0)


def test_players_in_a_line_enclose_nothing_and_do_not_raise():
    line = [(float(i), 2.0 * i) for i in range(5)]
    h = Space(frame(line).lazy()).convex_hull().collect().row(0, named=True)
    assert h["hullArea"] == 0.0 and h["hullX"] == [p[0] for p in line]


def test_each_team_gets_its_own_hull():
    both = pl.concat([frame(SQUARE, team=10),
                      frame([(2 * x, 2 * y) for x, y in SQUARE], team=20)])
    h = Space(both.lazy()).convex_hull().collect()
    assert h["teamId"].to_list() == [10, 20]
    assert h["hullArea"].to_list() == pytest.approx([100.0, 400.0])


# ------------------------------------------------------------------ voronoi

from acbkit.court import FIBA

COURT = 4 * FIBA.x_limit * FIBA.y_limit
HALF = COURT / 2


def ten(offence, defence, *, frame_idx=0) -> pl.DataFrame:
    """Both teams on one frame; team 10 attacks."""
    return pl.concat([frame(offence, team=10, off_team=10, frame_idx=frame_idx),
                      frame(defence, team=20, off_team=10, frame_idx=frame_idx)])


SPREAD_OUT = [(-40.0, 0.0), (-30.0, 20.0), (-30.0, -20.0), (-20.0, 10.0), (-10.0, -10.0)]
MIRROR = [(-x, -y) for x, y in SPREAD_OUT]          # point-symmetric about centre court


def test_the_ten_cells_tile_the_court():
    v = Space(ten(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy()).voronoi().collect()
    assert v.height == 10
    assert v["voronoiArea"].sum() == pytest.approx(COURT)


def test_point_symmetric_teams_split_the_court_in_half():
    v = Space(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    per_team = dict(v.group_by("teamId").agg(pl.col("voronoiArea").sum()).rows())
    assert per_team[10] == pytest.approx(HALF) and per_team[20] == pytest.approx(HALF)


def test_the_attacking_half_is_tiled_too():
    v = Space(ten(SPREAD_OUT, MIRROR).lazy()).attacking_half_voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(HALF)
    assert max(max(xs) for xs in v["cellX"]) <= 1e-9            # nothing past halfway


def test_a_player_out_of_bounds_still_owns_a_cell():
    out = SPREAD_OUT[:4] + [(-50.0, 30.0)]                      # beyond baseline and touchline
    v = Space(ten(out, MIRROR).lazy()).voronoi().collect()
    assert v["voronoiArea"].sum() == pytest.approx(COURT)
    assert v.filter(pl.col("playerId") == 104)["voronoiArea"].item() > 0


def test_cells_carry_players_teams_and_the_attacking_team():
    v = Space(ten(SPREAD_OUT, MIRROR).lazy()).voronoi().collect()
    assert sorted(v["playerId"].to_list()) == [*range(100, 105), *range(200, 205)]
    assert v["offTeamId"].unique().to_list() == [10]


def test_frames_are_tiled_separately():
    both = pl.concat([ten(SPREAD_OUT, MIRROR, frame_idx=0), ten(SPREAD_OUT, MIRROR, frame_idx=1)])
    v = Space(both.lazy()).voronoi().collect()
    assert v.group_by("frameIdx").agg(pl.col("voronoiArea").sum())["voronoiArea"].to_list() \
        == pytest.approx([COURT, COURT])


# ------------------------------------------------------------ length, width

def test_length_runs_along_the_court_and_width_across():
    """A 20 x 4 rectangle: a swap of the two would read 4 x 20."""
    rect = [(0.0, 0.0), (20.0, 0.0), (0.0, 4.0), (20.0, 4.0), (10.0, 2.0)]
    lw = Space(frame(rect).lazy()).length_width().collect().row(0, named=True)
    assert (lw["length"], lw["width"]) == (20.0, 4.0)


def test_length_and_width_per_team_with_the_attacking_team():
    both = ten(SQUARE, [(2 * x, y) for x, y in SQUARE])
    lw = Space(both.lazy()).length_width().collect()
    assert lw.select("teamId", "length", "width", "offTeamId").rows() == [(10, 10.0, 10.0, 10),
                                                                         (20, 20.0, 10.0, 10)]


# ------------------------------------------------------------------ nearest

#: Attackers 100 (ball), 101, 102 (open corner), 103, 104; defenders 200 and
#: 201 double the ball, 202-204 each guard one attacker from a foot or so.
ATTACK = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (0.0, 30.0), (20.0, 30.0)]
DEFENCE = [(1.0, 0.0), (0.0, 1.0), (21.0, 0.0), (1.0, 31.0), (21.0, 31.0)]


def nearest_of(offence=ATTACK, defence=DEFENCE) -> dict[int, dict]:
    n = Space(ten(offence, defence).lazy()).nearest().collect()
    return {r["playerId"]: r for r in n.iter_rows(named=True)}


def test_nearest_opponent_and_teammate_are_exact():
    n = nearest_of()
    assert n[103]["nearestOpponentId"] == 203
    assert n[103]["nearestOpponentDist"] == pytest.approx(math.sqrt(2))
    assert n[202]["nearestTeammateId"] == 200 and n[202]["nearestTeammateDist"] == 20.0


def test_a_double_team_shows_two_defenders_on_one_attacker():
    n = nearest_of()
    assert n[200]["nearestOpponentId"] == n[201]["nearestOpponentId"] == 100


def test_the_open_corner_is_far_from_everyone():
    n = nearest_of()
    assert n[102]["nearestOpponentDist"] == pytest.approx(19.0)
    assert 102 not in {n[d]["nearestOpponentId"] for d in range(200, 205)}   # nobody's nearest


def test_nobody_is_their_own_nearest_teammate():
    n = nearest_of()
    assert all(r["nearestTeammateId"] != pid for pid, r in n.items())
    assert len(n) == 10


def test_a_tie_goes_to_the_lower_id():
    """Attacker 100 is exactly 1 ft from both 200 and 201."""
    assert nearest_of()[100]["nearestOpponentId"] == 200


def test_nearest_never_reaches_into_another_frame():
    """The same players one frame later, far away, must not be anyone's nearest."""
    near = ten(ATTACK, DEFENCE, frame_idx=0)
    far = ten([(x - 45, y) for x, y in ATTACK], [(x + 45, y) for x, y in DEFENCE], frame_idx=1)
    n = Space(pl.concat([near, far]).lazy()).nearest().collect()
    first = n.filter(pl.col("frameIdx") == 0)
    assert first["nearestOpponentDist"].max() == pytest.approx(19.0)


# -------------------------------------------------------------------- zones

from acbkit.court import COURT_ZONES
from acbkit.models.space import zone

#: One spot inside each of the fourteen zones, hoop at (-40.75, 0), left = +y.
SPOTS = {"ra": (-40.0, 1.0), "key": (-30.0, 0.0),
         "left corner two": (-44.0, 15.0), "left wing two": (-30.0, 10.0),
         "middle two": (-25.0, 0.0), "right wing two": (-30.0, -10.0),
         "right corner two": (-44.0, -15.0),
         "left corner three": (-44.0, 23.0), "left wing three": (-25.0, 20.0),
         "middle three": (-15.0, 0.0), "right wing three": (-25.0, -20.0),
         "right corner three": (-44.0, -23.0),
         "far": (-5.0, 0.0), "backcourt": (10.0, 0.0)}


def test_every_zone_is_labelled():
    assert set(SPOTS) == set(COURT_ZONES)
    spots = pl.DataFrame({"name": list(SPOTS), "x": [p[0] for p in SPOTS.values()],
                          "y": [p[1] for p in SPOTS.values()]})
    got = spots.select("name", z=zone(pl.col("x"), pl.col("y")).cast(pl.String))
    assert got["z"].to_list() == got["name"].to_list()


def test_zones_gives_one_row_per_player_per_frame():
    z = Space(ten(SPREAD_OUT, MIRROR).lazy()).zones().collect()
    assert z.height == 10 and z["zone"].null_count() == 0


def track_through(spots, *, start=0, stopped=()) -> pl.DataFrame:
    """One attacker walking through `spots`, one frame each from `start`, the
    game clock ticking except on the frames in `stopped`."""
    clock, ticks = [], 0
    for i in range(len(spots)):
        ticks += (start + i) not in stopped
        clock.append(600 - 0.04 * ticks)
    frames = pl.concat([frame([p], team=10, frame_idx=start + i) for i, p in enumerate(spots)])
    from acbkit.convert import _with_in_play

    return _with_in_play(frames.with_columns(gameClock=pl.Series(clock)).lazy()).collect()


def occupancy(frames: pl.DataFrame) -> dict[str, tuple[float, int]]:
    occ = Space(frames.lazy()).zone_occupancy().collect()
    return {r["zone"]: (r["seconds"], r["visits"]) for r in occ.iter_rows(named=True)}


def test_occupancy_counts_seconds_and_visits():
    """5 frames in the key, 5 at middle two, 5 back in the key: two visits. The
    first frame has no tick before it, so it is not in play."""
    path = [SPOTS["key"]] * 5 + [SPOTS["middle two"]] * 5 + [SPOTS["key"]] * 5
    assert occupancy(track_through(path)) == {"key": (9 / 25, 2), "middle two": (5 / 25, 1)}


def test_a_gap_in_the_frames_starts_a_new_visit():
    path = pl.concat([track_through([SPOTS["key"]] * 3),
                      track_through([SPOTS["key"]] * 3, start=10)])
    assert occupancy(path) == {"key": (4 / 25, 2)}


def test_clock_stopped_frames_are_not_playing_time():
    """15 frames in the key, the clock stopped on frames 5-9: play on 1-4 and 10-14,
    and the stoppage splits the stay into two visits."""
    frames = track_through([SPOTS["key"]] * 15, stopped=set(range(5, 10)))
    assert occupancy(frames) == {"key": (9 / 25, 2)}


def test_zones_say_whether_the_ball_was_live():
    z = Space(track_through([SPOTS["key"]] * 4, stopped={2}).lazy()).zones().collect()
    assert z["inPlay"].to_list() == [False, True, False, True]


def test_occupancy_needs_in_play():
    with pytest.raises(ModelError, match="inPlay"):
        Space(ten(SPREAD_OUT, MIRROR).lazy()).zone_occupancy()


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
    v = Space(oriented.lazy())._with_velocity().filter(pl.col("frameIdx") == 4,
                                                        pl.col("playerId") == 100).collect()
    assert v["vx"].item() == pytest.approx(-15.0) and v["vy"].item() == pytest.approx(0.0)


def test_standing_players_get_their_voronoi_cells_back():
    still = moving(SPREAD_OUT, MIRROR)
    sp = Space(still.lazy())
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
        dr = Space(pair(vx).lazy()).dominant_region().filter(pl.col("frameIdx") == 4).collect()
        return dr.filter(pl.col("teamId") == 10)["regionArea"].item()

    v = 20.0
    gain = area(v) - area(0.0)
    assert gain == pytest.approx(v * REACTION_TIME / 2 * FIBA.width, abs=FIBA.width)   # one grid column

# ------------------------------------------------------------- court control

def test_the_two_teams_share_the_court_and_the_half():
    sp = Space(moving(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT]).lazy())
    full = sp.court_control().filter(pl.col("frameIdx") == 4).collect()
    half = sp.attacking_half_control().filter(pl.col("frameIdx") == 4).collect()
    assert full["controlArea"].sum() == pytest.approx(COURT)
    assert half["controlArea"].sum() == pytest.approx(HALF)


def test_point_symmetric_teams_control_half_each():
    c = Space(moving(SPREAD_OUT, MIRROR).lazy()).court_control().filter(pl.col("frameIdx") == 4).collect()
    assert c["controlArea"].to_list() == pytest.approx([HALF, HALF])


def test_a_sharp_scale_is_the_dominant_region_and_a_flat_one_is_a_coin_toss():
    class Sharp(Space):
        control_scale = 1e-6

    class Flat(Space):
        control_scale = 1e6

    frames = moving(SPREAD_OUT, [(x + 5, y + 3) for x, y in SPREAD_OUT], velocity={104: (20.0, 0.0)})
    f4 = pl.col("frameIdx") == 4
    hard = (Space(frames.lazy()).dominant_region().filter(f4).collect()
            .group_by("teamId").agg(pl.col("regionArea").sum()).sort("teamId")["regionArea"])
    sharp = Sharp(frames.lazy()).court_control().filter(f4).collect()["controlArea"]
    flat = Flat(frames.lazy()).court_control().filter(f4).collect()["controlArea"]
    assert sharp.to_list() == pytest.approx(hard.to_list(), abs=1.0)
    assert flat.to_list() == pytest.approx([HALF, HALF], rel=1e-3)

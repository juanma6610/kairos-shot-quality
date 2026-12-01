"""`Matchups` on hand-built frames — no dataset needed."""

import numpy as np
import polars as pl
import pytest

from kairoskit.court import COURT_ZONES, FIBA
from kairoskit.models import matchups
from kairoskit.models.kinematics import REACTION_TIME, TOP_SPEED
from kairoskit.models.matchups import GUARD_WEIGHTS, Matchups
from kairoskit.models.model import ModelError
from kairoskit.window import FPS

#: Five attackers spread over the attacking half, and the ball at the top.
ATTACKERS = [(-25.0, 20.0), (-25.0, -20.0), (-15.0, 0.0), (-38.0, 12.0), (-38.0, -12.0)]
BALL = (-15.0, 0.0)


def spot(attacker: int) -> tuple[float, float]:
    """Where a defender guarding `attacker` stands, by the model's own weights."""
    g_o, g_b, g_h = GUARD_WEIGHTS
    (ox, oy), (bx, by) = ATTACKERS[attacker], BALL
    return (
        g_o * ox + g_b * bx + g_h * FIBA.hoop_x,
        g_o * oy + g_b * by + g_h * FIBA.hoop_y,
    )


def frames(guards: list[list[int]]) -> pl.LazyFrame:
    """One frame per entry; `guards[i][j]` is whose spot defender j stands on."""
    rows = []
    for i, on in enumerate(guards):
        players = [(100 + k, 10, *ATTACKERS[k]) for k in range(5)] + [
            (200 + j, 20, *spot(on[j])) for j in range(5)
        ]
        for pid, team, x, y in players:
            rows.append(
                {
                    "gameId": 1,
                    "period": 1,
                    "frameIdx": i,
                    "playerId": pid,
                    "teamId": team,
                    "offTeamId": 10,
                    "sign": 1,
                    "x": x,
                    "y": y,
                    "guardingId": None,
                    "ballHandlerId": None,
                    "inPlay": True,
                    "ballX": BALL[0],
                    "ballY": BALL[1],
                }
            )
    return pl.DataFrame(
        rows, schema_overrides={"guardingId": pl.Int64, "ballHandlerId": pl.Int64}
    ).lazy()


def guarding(
    out: pl.DataFrame, defender: int, column: str = "assignedId"
) -> np.ndarray:
    return (
        out.filter(pl.col("playerId") == 200 + defender)
        .sort("frameIdx")[column]
        .to_numpy()
    )


MAN_TO_MAN = [0, 1, 2, 3, 4]


def test_a_defender_on_the_guarding_spot_guards_that_attacker():
    out = Matchups(frames([MAN_TO_MAN] * 50)).assignments().collect()
    assert out.height == 250
    for j in range(5):
        assert (guarding(out, j) == 100 + j).all()
        assert (guarding(out, j, "primaryId") == 100 + j).all()


def test_brief_help_is_not_a_switch():
    """0.6 s on another man's spot is help: the defender keeps his man, and no
    double team appears. Without the primary prior this is long enough to flip."""
    help_ = [2, 1, 2, 3, 4]
    out = (
        Matchups(frames([MAN_TO_MAN] * 100 + [help_] * 15 + [MAN_TO_MAN] * 100))
        .assignments()
        .collect()
    )
    assert (guarding(out, 0) == 100).all()
    assert (guarding(out, 0, "primaryId") == 100).all()


def test_a_sustained_switch_is_followed():
    """Two defenders swap men and stay swapped: by the end each guards the other's."""
    swap = [1, 0, 2, 3, 4]
    out = Matchups(frames([MAN_TO_MAN] * 100 + [swap] * 150)).assignments().collect()
    assert guarding(out, 0)[0] == 100 and guarding(out, 0)[-1] == 101
    assert guarding(out, 1)[0] == 101 and guarding(out, 1)[-1] == 100


def test_frames_outside_the_half_court_are_left_out():
    """Nobody is guarding during the bring-up: a frame with anyone past halfway
    is not decoded."""
    f = frames([MAN_TO_MAN] * 20).with_columns(
        x=pl.when((pl.col("frameIdx") < 5) & (pl.col("playerId") == 102))
        .then(5.0)
        .otherwise(pl.col("x"))
    )
    out = Matchups(f).assignments().collect()
    assert out["frameIdx"].min() == 5
    assert out.height == 15 * 5


def test_no_half_court_frames_give_an_empty_table():
    f = frames([MAN_TO_MAN] * 3).with_columns(x=pl.col("x") + 50)
    out = Matchups(f).assignments().collect()
    assert out.is_empty()
    assert {"assignedId", "primaryId"} <= set(out.columns)


@pytest.mark.parametrize(
    ("build", "method", "column"),
    [
        (lambda: frames([MAN_TO_MAN]), "assignments", "ballX"),
        (lambda: frames([MAN_TO_MAN]), "assignments", "inPlay"),
        (lambda: shipped([MAN_TO_MAN]), "time_matrix", "inPlay"),
        (lambda: shipped([MAN_TO_MAN]), "switches", "inPlay"),
        (lambda: shipped([MAN_TO_MAN]), "double_teams", "inPlay"),
        (lambda: guarded(MAN_TO_MAN), "displacement", "ballX"),
        (lambda: frames([MAN_TO_MAN]), "pressure", "ballHandlerId"),
        (lambda: frames([MAN_TO_MAN]), "help_defense", "ballX"),
        (lambda: drawing([MAN_TO_MAN]), "gravity", "ballX"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_a_method_names_the_column_it_is_missing(build, method, column):
    with pytest.raises(ModelError, match=column):
        getattr(Matchups(build().drop(column)), method)()


def test_clock_stopped_frames_are_not_decoded():
    """A free throw puts all ten in the half court, but nobody is guarding."""
    f = frames([MAN_TO_MAN] * 20).with_columns(inPlay=pl.col("frameIdx") >= 8)
    out = Matchups(f).assignments().collect()
    assert out["frameIdx"].min() == 8
    assert out.height == 12 * 5


# ------------------------------------------------------ switches and doubles


def shipped(guards: list[list[int] | None]) -> pl.LazyFrame:
    """One frame per entry; `guards[i][j]` is the attacker defender 20j guards.

    `None` for a frame flips possession: team 20 attacks and nobody is guarded.
    """
    rows, possession = [], 0
    for i, on in enumerate(guards):
        off = 20 if on is None else 10
        if i and (guards[i - 1] is None) != (on is None):
            possession += 1
        for team in (10, 20):
            for j in range(5):
                guarding = on[j] + 100 if team == 20 and on is not None else None
                rows.append(
                    {
                        "gameId": 1,
                        "period": 1,
                        "frameIdx": i,
                        "playerId": team * 10 + j,
                        "teamId": team,
                        "offTeamId": off,
                        "sign": 1,
                        "x": -20.0,
                        "y": 0.0,
                        "guardingId": guarding,
                        "inPlay": True,
                        "possessionId": f"possession-{possession}",
                    }
                )
    return pl.DataFrame(rows, schema_overrides={"guardingId": pl.Int64}).lazy()


SWAP = [1, 0, 2, 3, 4]


def test_a_screen_and_switch_is_two_rows():
    out = Matchups(shipped([MAN_TO_MAN] * 10 + [SWAP] * 10)).switches().collect()
    assert out.select(
        "frameIdx", "defPlayerId", "fromPlayerId", "toPlayerId"
    ).rows() == [(10, 200, 100, 101), (10, 201, 101, 100)]


def test_a_new_possession_is_not_a_switch():
    """Same defenders, new attackers' assignment after the other team has had the
    ball: that is a new possession, not a switch."""
    out = (
        Matchups(shipped([MAN_TO_MAN] * 10 + [None] * 5 + [SWAP] * 10))
        .switches()
        .collect()
    )
    assert out.is_empty()


def test_a_new_possession_by_the_same_team_is_not_a_switch():
    """A foul with no free throws: home keeps the ball, but it is a new possession."""
    f = shipped([MAN_TO_MAN] * 10 + [SWAP] * 10).with_columns(
        possessionId=pl.when(pl.col("frameIdx") < 10)
        .then(pl.lit("a"))
        .otherwise(pl.lit("b"))
    )
    assert Matchups(f).switches().collect().is_empty()


def test_a_gap_in_guarding_is_bridged():
    """Frames without an assignment are skipped: x, nothing, y is one switch."""
    f = shipped([MAN_TO_MAN] * 10 + [SWAP] * 10).with_columns(
        guardingId=pl.when(pl.col("frameIdx").is_between(8, 12))
        .then(None)
        .otherwise(pl.col("guardingId"))
    )
    out = Matchups(f).switches().collect()
    assert out["frameIdx"].to_list() == [13, 13]


def test_a_swap_with_the_clock_stopped_is_not_a_switch():
    """SkillCorner's assignment flips during a stoppage and flips back."""
    f = shipped([MAN_TO_MAN] * 10 + [SWAP] * 5 + [MAN_TO_MAN] * 10).with_columns(
        inPlay=~pl.col("frameIdx").is_between(10, 14)
    )
    assert Matchups(f).switches().collect().is_empty()


def test_a_double_team_is_one_row_with_its_span():
    double = [0, 0, 2, 3, 4]  # defender 201 leaves 101 for 100
    out = (
        Matchups(shipped([MAN_TO_MAN] * 5 + [double] * 10 + [MAN_TO_MAN] * 5))
        .double_teams()
        .collect()
    )
    assert out.select("attackerId", "defenders", "startFrame", "endFrame").rows() == [
        (100, [200, 201], 5, 14)
    ]


def test_a_stoppage_ends_a_double_team():
    double = [0, 0, 2, 3, 4]
    f = shipped([double] * 15).with_columns(inPlay=~pl.col("frameIdx").is_between(5, 9))
    out = Matchups(f).double_teams().collect()
    assert out.select("startFrame", "endFrame").rows() == [(0, 4), (10, 14)]


def test_a_third_defender_starts_a_new_double_team():
    double, triple = [0, 0, 2, 3, 4], [0, 0, 0, 3, 4]
    out = Matchups(shipped([double] * 5 + [triple] * 5)).double_teams().collect()
    assert out.select("defenders", "startFrame", "endFrame").rows() == [
        ([200, 201], 0, 4),
        ([200, 201, 202], 5, 9),
    ]


# -------------------------------------------------------------- displacement


def guarded(on: list[int], *, handler=None) -> pl.LazyFrame:
    """One frame; defender j stands on `spot(on[j])` and is assigned attacker j."""
    return frames([on]).with_columns(
        guardingId=pl.when(pl.col("playerId") >= 200).then(pl.col("playerId") - 100),
        ballHandlerId=pl.lit(handler, dtype=pl.Int64),
    )


def test_a_defender_on_the_normal_spot_has_no_extra():
    d = Matchups(guarded(MAN_TO_MAN)).displacement().collect().sort("playerId")
    assert d.height == 5
    assert d["extra"].to_list() == pytest.approx([0.0] * 5, abs=1e-9)
    (sx, sy), (ox, oy) = spot(0), ATTACKERS[0]
    assert d["gap"][0] == pytest.approx(((sx - ox) ** 2 + (sy - oy) ** 2) ** 0.5)


def test_extra_is_the_distance_from_the_normal_spot():
    """Defender 0 is assigned attacker 0 but stands on attacker 2's spot."""
    d = Matchups(guarded([2, 1, 2, 3, 4])).displacement().collect().sort("playerId")
    (ax, ay), (bx, by) = spot(2), spot(0)
    assert d["extra"][0] == pytest.approx(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def test_the_ball_handler_stands_in_for_the_ball():
    d = (
        Matchups(guarded(MAN_TO_MAN, handler=101))
        .displacement()
        .collect()
        .sort("playerId")
    )
    g_o, g_b, g_h = GUARD_WEIGHTS
    expected_x = g_o * ATTACKERS[0][0] + g_b * ATTACKERS[1][0] + g_h * FIBA.hoop_x
    assert d["normalX"][0] == pytest.approx(expected_x)


def test_only_defenders_with_an_assignment_get_a_row():
    f = guarded(MAN_TO_MAN).with_columns(
        guardingId=pl.when(pl.col("playerId") == 204)
        .then(None)
        .otherwise(pl.col("guardingId"))
    )
    d = Matchups(f).displacement().collect()
    assert sorted(d["playerId"].to_list()) == [200, 201, 202, 203]


# ------------------------------------------------------------------ pressure

from kairoskit.models.matchups import PRESSURE_HALF

MAN_SPOTS = [spot(k) for k in range(5)]


def pressing(defence, *, handler=102, velocity=None, n=1) -> pl.DataFrame:
    """`n` frames, the middle one with defenders at `defence`; `velocity` maps
    playerId to (vx, vy) in ft/s. Returns pressure on the middle frame."""
    velocity = velocity or {}
    rows = []
    for f in range(n):
        players = [(100 + k, 10, *ATTACKERS[k]) for k in range(5)] + [
            (200 + j, 20, *defence[j]) for j in range(5)
        ]
        for pid, team, x, y in players:
            vx, vy = velocity.get(pid, (0.0, 0.0))
            rows.append(
                {
                    "gameId": 1,
                    "period": 1,
                    "frameIdx": f,
                    "playerId": pid,
                    "teamId": team,
                    "offTeamId": 10,
                    "sign": 1,
                    "x": x + vx * (f - n // 2) / 25,
                    "y": y + vy * (f - n // 2) / 25,
                    "guardingId": None,
                    "ballHandlerId": handler,
                    "inPlay": True,
                }
            )
    lf = pl.DataFrame(
        rows, schema_overrides={"guardingId": pl.Int64, "ballHandlerId": pl.Int64}
    ).lazy()
    return Matchups(lf).pressure().filter(pl.col("frameIdx") == n // 2).collect()


def pair(out: pl.DataFrame, defender: int, attacker: int) -> dict:
    return out.filter(
        pl.col("defenderId") == defender, pl.col("attackerId") == attacker
    ).row(0, named=True)


def test_every_defender_scores_every_attacker_and_man_to_man_is_matched():
    out = pressing(MAN_SPOTS)
    assert out.height == 25
    assert out["pressure"].is_between(0.0, 1.0).all()
    matched = out.filter("matched").sort("defenderId")
    assert matched["attackerId"].to_list() == [100, 101, 102, 103, 104]


def test_the_pairing_follows_the_defenders_not_their_ids():
    out = pressing([MAN_SPOTS[1], MAN_SPOTS[0], *MAN_SPOTS[2:]])
    matched = dict(out.filter("matched").select("defenderId", "attackerId").rows())
    assert matched[200] == 101 and matched[201] == 100


def test_the_ball_handler_has_no_passing_lane():
    out = pressing(MAN_SPOTS)
    assert pair(out, 202, 102)["passingLane"] is None
    assert pair(out, 200, 100)["passingLane"] is not None


def test_an_attacker_between_defender_and_man_is_a_screen():
    """Attacker 102 at (-15, 0) is midway between (-5, -20) and attacker 100."""
    out = pressing([(-5.0, -20.0), *MAN_SPOTS[1:]])
    assert pair(out, 200, 100)["playersBetween"] == 0.0
    assert pair(out, 201, 101)["playersBetween"] == 1.0


def test_a_defender_behind_their_man_is_penalised_on_the_basket_line():
    """Two feet past attacker 102, away from the hoop, on the line through it."""
    ax, ay = ATTACKERS[2]
    out = pressing([*MAN_SPOTS[:2], (ax + 2.0, ay), *MAN_SPOTS[3:]])
    assert pair(out, 202, 102)["basketLine"] == pytest.approx(
        0.5 * 0.5 ** (2.0 / PRESSURE_HALF["basketLine"])
    )


def test_moving_together_is_tight_and_opposite_ways_is_loose():
    run = (15.0, 0.0)
    together = pair(pressing(MAN_SPOTS, velocity={100: run, 200: run}, n=9), 200, 100)
    apart = pair(
        pressing(MAN_SPOTS, velocity={100: run, 200: (-15.0, 0.0)}, n=9), 200, 100
    )
    assert together["speedDifference"] == pytest.approx(1.0)
    assert together["movementDirection"] == pytest.approx(1.0)
    assert apart["movementDirection"] == pytest.approx(0.0, abs=1e-6)


def test_displacement_and_pressure_keep_in_play_frames_only():
    f = frames([MAN_TO_MAN] * 10).with_columns(
        guardingId=pl.when(pl.col("playerId") >= 200).then(pl.col("playerId") - 100),
        ballHandlerId=pl.lit(102, dtype=pl.Int64),
        inPlay=pl.col("frameIdx") < 6,
    )
    for out in (Matchups(f).displacement().collect(), Matchups(f).pressure().collect()):
        assert sorted(out["frameIdx"].unique()) == list(range(6))


def test_pressure_is_not_smoothed_across_a_gap():
    """Defender 200 is on attacker 101's spot before a gap and on their own man
    after it: the first frame back is scored on its own, not averaged with the
    frames before."""
    f = frames([[1, 1, 2, 3, 4]] * 3 + [MAN_TO_MAN] * 3).with_columns(
        ballHandlerId=pl.lit(102, dtype=pl.Int64), inPlay=pl.lit(True)
    )
    f = f.with_columns(
        frameIdx=pl.when(pl.col("frameIdx") >= 3)
        .then(pl.col("frameIdx") + 20)
        .otherwise(pl.col("frameIdx"))
    )
    p = (
        Matchups(f)
        .pressure()
        .filter(pl.col("defenderId") == 200, pl.col("attackerId") == 100)
        .collect()
    )
    before, after = (
        p.filter(pl.col("frameIdx") == 2),
        p.filter(pl.col("frameIdx") == 23),
    )
    assert after["pressure"].item() == pytest.approx(
        p.filter(pl.col("frameIdx") == 24)["pressure"].item()
    )
    assert after["pressure"].item() > before["pressure"].item()


# -------------------------------------------------------------- help defense


def helping(guards, *, handler=102, at=None) -> pl.DataFrame:
    """`help_defense` on `frames(guards)`; `at` maps playerId to a fixed (x, y)."""
    f = frames(guards).with_columns(ballHandlerId=pl.lit(handler, dtype=pl.Int64))
    for pid, (x, y) in (at or {}).items():
        f = f.with_columns(
            x=pl.when(pl.col("playerId") == pid).then(x).otherwise(pl.col("x")),
            y=pl.when(pl.col("playerId") == pid).then(y).otherwise(pl.col("y")),
        )
    return Matchups(f).help_defense().collect()


def test_guarding_spots_are_not_help_even_in_the_paint():
    """The corner attackers' defenders stand in the paint on their normal spot."""
    from kairoskit.court import in_paint

    assert in_paint(*spot(3)) and in_paint(*spot(4))
    h = helping([MAN_TO_MAN] * 50)
    assert not h["helping"].any()


def test_a_second_on_the_ball_handler_is_help_on_the_ball():
    h = helping([MAN_TO_MAN] * 100 + [[2, 1, 2, 3, 4]] * 25 + [MAN_TO_MAN] * 100)
    d = h.filter(pl.col("playerId") == 200)
    assert (d["primaryId"] == 100).all()
    assert d.filter("helping")["toward"].to_list() == ["ball"] * 25


def test_the_same_move_onto_another_attacker_is_help_on_the_man():
    h = helping([MAN_TO_MAN] * 100 + [[1, 1, 2, 3, 4]] * 25 + [MAN_TO_MAN] * 100)
    assert (
        h.filter(pl.col("playerId") == 200, "helping")["toward"].to_list()
        == ["man"] * 25
    )


def test_sagging_into_the_paint_off_a_wing_is_help_at_the_rim():
    """Defender 200 guards the wing at (-25, 20) from inside the paint."""
    h = helping([MAN_TO_MAN] * 50, at={200: (-28.5, 6.5)})
    d = h.filter(pl.col("playerId") == 200)
    assert (d["primaryId"] == 100).all() and (d["toward"] == "rim").all()


def test_sagging_off_the_ball_handler_is_not_help():
    h = helping([MAN_TO_MAN] * 50, at={202: (-30.0, 0.0)})
    d = h.filter(pl.col("playerId") == 202)
    assert (d["primaryId"] == 102).all() and not d["helping"].any()


# ------------------------------------------------------------------- gravity


def drawing(guards) -> pl.LazyFrame:
    return frames(guards).with_columns(ballHandlerId=pl.lit(102, dtype=pl.Int64))


def test_gravity_is_drawn_minus_the_shipped_baseline():
    g = Matchups(drawing([MAN_TO_MAN] * 9)).gravity().collect()
    assert g["expectedPressure"].is_not_null().any()
    measured = g.filter(pl.col("expectedPressure").is_not_null())
    assert (
        measured["gravity"] - (measured["drawn"] - measured["expectedPressure"])
    ).abs().max() < 1e-12
    assert g.filter("onBall")["attackerId"].unique().to_list() == [102]


def test_the_shipped_baseline_reads_as_court_zones():
    e = matchups.expected_pressure()
    assert e.schema["attackerZone"] == pl.Enum(COURT_ZONES) == e.schema["ballZone"]
    assert e.height == 186 and not e.is_duplicated().any()


def test_help_on_the_ball_is_gravity():
    """Same handler, same spot: a second defender coming to them is more gravity."""
    g = (
        Matchups(
            drawing([MAN_TO_MAN] * 100 + [[2, 1, 2, 3, 4]] * 30 + [MAN_TO_MAN] * 100)
        )
        .gravity()
        .collect()
    )
    on_102 = g.filter(pl.col("attackerId") == 102)
    alone, helped = (on_102.filter(pl.col("frameIdx") == f) for f in (50, 115))
    assert alone["expectedPressure"].item() == helped["expectedPressure"].item()
    assert alone["gravity"].item() < helped["gravity"].item()


def test_a_second_defender_off_the_ball_is_not_counted():
    """Defender 201 sits on attacker 100's spot: `drawn` on 100 is still one defender."""
    m = Matchups(
        drawing([MAN_TO_MAN] * 100 + [[0, 0, 2, 3, 4]] * 30 + [MAN_TO_MAN] * 100)
    )
    g = m.gravity().filter(pl.col("attackerId") == 100).collect()
    p = m.pressure().filter(pl.col("attackerId") == 100, "matched").collect()
    assert g.join(p, on=["gameId", "period", "frameIdx"]).select(
        (pl.col("drawn") - pl.col("pressure")).abs().max()
    ).item() == pytest.approx(0.0)


def test_gravity_is_measured_against_expected_pressure(monkeypatch):
    flat = matchups.expected_pressure().with_columns(expectedPressure=pl.lit(0.25))
    monkeypatch.setattr(matchups, "expected_pressure", lambda: flat)
    g = Matchups(drawing([MAN_TO_MAN] * 9)).gravity().collect()
    assert (g["gravity"] == g["drawn"] - 0.25).all()


# ------------------------------------------------------------- reach times


def reach(
    defender_vx: float = 0.0, *, frames_: int = 9, in_play: bool = True
) -> pl.LazyFrame:
    """One attacker at the origin, one defender 10 ft away along x moving at
    `defender_vx`; the other eight players far apart. Several frames so velocity
    exists in the middle one."""
    rows = []
    for i in range(frames_):
        players = (
            [(100, 10, 0.0, 0.0)]
            + [(101 + k, 10, -40.0, 10.0 * k) for k in range(4)]
            + [(200, 20, 10.0 + defender_vx * i / FPS, 0.0)]
            + [(201 + k, 20, -40.0, 10.0 * k + 1) for k in range(4)]
        )
        for pid, team, x, y in players:
            rows.append(
                {
                    "gameId": 1,
                    "period": 1,
                    "frameIdx": i,
                    "playerId": pid,
                    "teamId": team,
                    "offTeamId": 10,
                    "sign": 1,
                    "x": x,
                    "y": y,
                    "guardingId": None,
                    "inPlay": in_play,
                }
            )
    return pl.DataFrame(rows, schema_overrides={"guardingId": pl.Int64}).lazy()


def middle_reach(frames_: pl.LazyFrame) -> float:
    out = Matchups(frames_).reach_times().collect()
    return out.filter(
        (pl.col("frameIdx") == 4)
        & (pl.col("defenderId") == 200)
        & (pl.col("attackerId") == 100)
    )["timeToReach"].item()


def test_reach_time_from_rest_is_reaction_plus_the_run():
    assert middle_reach(reach()) == pytest.approx(REACTION_TIME + 10.0 / TOP_SPEED)


def test_running_toward_the_attacker_is_quicker_than_away():
    assert (
        middle_reach(reach(-10.0)) < middle_reach(reach()) < middle_reach(reach(10.0))
    )


def test_reach_times_are_25_a_frame():
    out = Matchups(reach()).reach_times().collect()
    assert out.group_by("frameIdx").len()["len"].to_list() == [25] * 9


def test_reach_times_skip_clock_stopped_frames():
    assert Matchups(reach(in_play=False)).reach_times().collect().height == 0

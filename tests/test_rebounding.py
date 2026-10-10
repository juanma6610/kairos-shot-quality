"""Rebounding on hand-built shot windows. Fixtures only, no dataset."""

import polars as pl
import pytest

from acbkit.court import FAR_DISTANCE, FIBA
from acbkit.models.model import ModelError
from acbkit.models.rebounding import CRASH_RADIUS, Rebounding

HOOP = (FIBA.hoop_x, FIBA.hoop_y)
RELEASE, ARRIVAL, REBOUND = 0, 25, 50


def window(at: dict[int, dict[int, tuple[float, float]]], shot: str = "s1") -> pl.LazyFrame:
    """One shot window: `at[frame][playerId] = (x, y)`. Players 100-104 attack
    (team 10, the shooting team), 200-204 defend."""
    rows = [{"gameId": 1, "period": 1, "frameIdx": f, "eventId": shot, "playerId": p,
             "teamId": 10 if p < 200 else 20, "offTeamId": 10, "x": x, "y": y, "sign": 1}
            for f, players in at.items() for p, (x, y) in players.items()]
    return pl.DataFrame(rows).lazy()


def spread(**moved: tuple[float, float]) -> dict[int, tuple[float, float]]:
    """Everyone in the mid-range — outside `CRASH_RADIUS`, inside `FAR_DISTANCE` —
    except the players named `p<id>`."""
    base = {p: (-25.0, -20.0 + 4 * (p % 100)) for p in (*range(100, 105), *range(200, 205))}
    return base | {int(k[1:]): v for k, v in moved.items()}


SHOTS = pl.DataFrame({"id": ["s1"], "gameId": [1], "period": [1], "startFrame": [RELEASE],
                      "endFrame": [ARRIVAL], "shooterId": [100], "offTeamId": [10]})


def test_attackers_inside_the_radius_when_the_ball_arrives_are_crashing():
    near = (HOOP[0] + CRASH_RADIUS - 1, 0.0)
    frames = window({RELEASE: spread(), ARRIVAL: spread(p100=near, p101=near, p201=near)})
    p = Rebounding(frames).positioning(SHOTS).collect()
    crashing = dict(p.select("playerId", "crashing").iter_rows())
    assert crashing[101] is True and crashing[102] is False
    assert crashing[100] is None                        # the shooter is not counted
    assert crashing[201] is None                        # nor defenders
    c = Rebounding(frames).crash(SHOTS).collect()
    assert c.select("crashers", "defendersInside").row(0) == (1, 1)


def test_a_defender_on_the_line_to_the_hoop_boxes_out():
    attacker = (HOOP[0] + 8.0, 0.0)
    frames = window({RELEASE: spread(), ARRIVAL: spread(p101=attacker, p201=(HOOP[0] + 5.0, 1.0),
                                                        p102=(HOOP[0] + 8.0, 6.0), p202=(HOOP[0] + 2.0, 9.0))})
    p = dict(Rebounding(frames).positioning(SHOTS).collect().select("playerId", "boxedOut").iter_rows())
    assert p[101] is True                               # 201 between 101 and the hoop, 1 ft off the line
    assert p[102] is False                              # 202 is nearer the hoop but well off the line
    assert p[103] is None                               # not crashing, so no box-out to speak of


def test_balance_counts_the_shooting_team_deep_at_the_rebound():
    deep = (HOOP[0] + FAR_DISTANCE + 2, 0.0)
    frames = window({RELEASE: spread(), ARRIVAL: spread(), REBOUND: spread(p103=deep, p104=deep, p203=deep)})
    rebounds = pl.DataFrame({"id": ["r1", "r2"], "shotId": ["s1", "s1"], "startFrame": [REBOUND, REBOUND],
                             "fgReb": [True, True], "rebounded": [True, True], "defensive": [True, False]})
    b = Rebounding(frames).balance(rebounds).collect()
    assert b.select("reboundId", "back").rows() == [("r1", 2)]      # offensive rebound r2 ignored; 203 defends
    assert b["deepest"].item() == pytest.approx(FAR_DISTANCE + 2)


def test_rebounding_needs_shot_windows():
    with pytest.raises(ModelError, match="eventId"):
        Rebounding(window({RELEASE: spread()}).drop("eventId"))

"""`to_sequences`: hand-made window rows for the arithmetic, the miniature cache for the plumbing."""

import numpy as np
import polars as pl
import pytest

from kairoskit.load import Game
from kairoskit.sequences import (
    _SPAN,
    BALL_SLOT,
    ENTITIES,
    FEATURES,
    _sequences,
    to_sequences,
)
from kairoskit.window import FPS
from tests.conftest import GAME_IDS

F = {name: i for i, name in enumerate(FEATURES)}
N_BEFORE = 4
ATTACK, DEFENCE = 1, 2
SHOOTER = 13  # not the lowest attacker id: slot 0 must come from the actor
ATTACKERS, DEFENDERS = [11, 12, 13, 14, 15], [21, 22, 23, 24, 25]


def _rows(event: str, first_offset: int, *, extra: dict | None = None) -> list[dict]:
    """Ten players moving at exactly 12.5 ft/s along x (0.5 ft a frame), the ball still."""
    rows = []
    for offset in range(first_offset, 1):
        for pid in ATTACKERS + DEFENDERS:
            rows.append(
                {
                    "eventId": event,
                    "frameOffset": offset,
                    "playerId": pid,
                    "teamId": ATTACK if pid in ATTACKERS else DEFENCE,
                    "offTeamId": ATTACK,
                    "x": pid + 0.5 * offset,
                    "y": -pid / 10,
                    "ballX": 1.0,
                    "ballY": 2.0,
                    "ballZ": 9.0,
                    "ballHandlerId": SHOOTER,
                }
                | (extra or {})
            )
    return rows


def _events(*ids: str) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": list(ids),
            "gameId": [7] * len(ids),
            "offTeamId": [ATTACK] * len(ids),
            "shooterId": [SHOOTER] * len(ids),
        }
    )


def _seq(rows: list[dict], events: pl.DataFrame):
    return _sequences(pl.DataFrame(rows), events, actor="shooterId", n_before=N_BEFORE)


FULL = -(N_BEFORE + _SPAN)


def test_one_row_per_event_in_the_order_given_with_the_event_last():
    seq = _seq(_rows("b", FULL) + _rows("a", FULL), _events("a", "b"))
    assert (
        seq.X.shape == (2, N_BEFORE + 1, ENTITIES, len(FEATURES))
        and seq.X.dtype == np.float32
    )
    assert seq.event_ids.tolist() == ["a", "b"] and seq.groups.tolist() == [7, 7]
    assert seq.names == FEATURES
    np.testing.assert_allclose(
        seq.X[0, -1, 0, :2], [SHOOTER, -SHOOTER / 10]
    )  # the event's own frame


def test_velocity_is_exact_and_reads_no_frame_after_the_event():
    seq = _seq(_rows("a", FULL), _events("a"))
    players = seq.X[0, :, :BALL_SLOT]
    np.testing.assert_allclose(players[..., F["vx"]], 12.5, rtol=1e-6)
    np.testing.assert_allclose(players[..., F["vy"]], 0.0, atol=1e-6)
    np.testing.assert_allclose(seq.X[0, :, BALL_SLOT, F["vx"]], 0.0, atol=1e-6)
    assert seq.mask.all()


def test_slots_put_the_actor_then_the_attackers_then_the_defenders_then_the_ball():
    X = _seq(_rows("a", FULL), _events("a")).X[0, -1]
    assert X[0, F["isActor"]] == 1 and X[1:, F["isActor"]].sum() == 0
    np.testing.assert_allclose(
        X[:, 0] - 0.0, [13, 11, 12, 14, 15, 21, 22, 23, 24, 25, 1.0]
    )  # x at offset 0
    assert (
        X[:5, F["isAttack"]].tolist() == [1] * 5
        and X[5:, F["isAttack"]].tolist() == [0] * 6
    )
    assert X[:, F["isBall"]].tolist() == [0] * 10 + [1]
    assert X[BALL_SLOT, F["z"]] == 9.0 and X[:BALL_SLOT, F["z"]].tolist() == [0] * 10
    assert X[:, F["isBallHandler"]].tolist() == [1] + [0] * 10


def test_a_short_window_is_padded_and_masked_not_stretched():
    """b starts 3 frames short: velocity needs `_SPAN` frames back, so only its last steps are known."""
    seq = _seq(_rows("a", FULL) + _rows("b", FULL + 3), _events("a", "b"))
    known = N_BEFORE + 1 - 3
    assert seq.mask[1].all(-1).tolist() == [False] * 3 + [True] * known
    assert np.isnan(seq.X[1, :3, :, F["vx"]]).all()
    np.testing.assert_allclose(
        seq.X[1, -1, 0, :2], seq.X[0, -1, 0, :2]
    )  # the event still lines up


def test_an_event_without_its_own_frame_keeps_an_empty_row():
    rows = [r for r in _rows("b", FULL) if r["frameOffset"] != 0]
    seq = _seq(_rows("a", FULL) + rows, _events("a", "b"))
    assert (
        seq.event_ids.tolist() == ["a", "b"]
        and not seq.mask[1].any()
        and seq.mask[0].all()
    )


def test_a_player_off_court_at_the_event_has_no_slot():
    """A substitute seen early in the window but not at the event is left out, not given slot 10."""
    sub = [
        r | {"playerId": 99}
        for r in _rows("a", FULL)
        if r["playerId"] == 15 and r["frameOffset"] < -5
    ]
    seq = _seq(_rows("a", FULL) + sub, _events("a"))
    assert seq.X.shape[2] == ENTITIES and seq.mask.all()


def test_events_without_orientation_or_actor_are_refused():
    with pytest.raises(ValueError, match="offTeamId"):
        _seq(_rows("a", FULL), _events("a").drop("offTeamId"))


def test_on_the_cache_it_follows_the_events_and_lines_up_with_the_windows(mini_cache):
    game = Game(game_id=GAME_IDS[0], cache=mini_cache)
    seq = to_sequences(game, game.shots, actor="shooterId", before=2 / FPS)
    assert seq.event_ids.tolist() == game.shots["id"].to_list()
    assert seq.X.shape == (game.shots.height, 3, ENTITIES, len(FEATURES))
    release = (
        game.event_windows(game.shots)
        .collect()
        .join(game.shots.select(eventId="id", shooterId="shooterId"), on="eventId")
        .filter(pl.col("playerId") == pl.col("shooterId"))
    )
    for i, shot in enumerate(seq.event_ids):
        row = release.filter(eventId=shot)
        np.testing.assert_allclose(
            seq.X[i, -1, 0, :2], [row["x"].item(), row["y"].item()], rtol=1e-6
        )

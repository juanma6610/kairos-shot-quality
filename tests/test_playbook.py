"""Playbook on hand-built frames. Fixtures only, no dataset."""

import numpy as np
import polars as pl
import pytest

from kairoskit.models.model import ModelError
from kairoskit.models.playbook import ALIGNMENTS, PHASES, Playbook

#: Attackers 100-104 (team 10, attacking negative x), defenders 200-204 (team 20).
SET_X = [-30.0, -25.0, -20.0, -35.0, -38.0]


def frames(*plays: dict) -> pl.LazyFrame:
    """One frame per entry. Each sets `ball` (the handler 100's x), `back` (how
    many defenders are in their half), and optionally `clock`, `state`, `chance`,
    `possession`."""
    rows = []
    for i, f in enumerate(plays):
        for k in range(5):
            x = f["ball"] if k == 0 else SET_X[k]
            rows.append({"playerId": 100 + k, "teamId": 10, "x": x, "y": 0.0})
            rows.append(
                {
                    "playerId": 200 + k,
                    "teamId": 20,
                    "y": 0.0,
                    "x": SET_X[k] + 2.0 if k < f["back"] else 10.0,
                }
            )
        for r in rows[-10:]:
            r.update(
                gameId=1,
                period=1,
                frameIdx=i,
                offTeamId=10,
                sign=1,
                inPlay=True,
                gameClock=300.0 - i / 25,
                shotClock=f.get("clock", 20.0),
                chanceId=f.get("chance", "c1"),
                possessionId=f.get("possession", "p1"),
                ballState=f.get("state", "held"),
                ballHandlerId=100,
                ballX=f["ball"],
                ballY=0.0,
            )
    return pl.DataFrame(rows).lazy()


def phases(*plays: dict) -> list[str]:
    return Playbook(frames(*plays)).phases().collect()["phase"].to_list()


def test_the_ball_winning_the_race_is_transition_from_the_backcourt():
    """Rebound in the backcourt, ball over half court before the fifth defender
    is back: transition from the first frame, then a set."""
    got = phases(
        {"ball": 30.0, "back": 0},
        {"ball": 10.0, "back": 2},
        {"ball": -20.0, "back": 4},
        {"ball": -20.0, "back": 5},
    )
    assert got == ["transition", "transition", "transition", "set"]


def test_the_defence_winning_the_race_is_advance():
    got = phases(
        {"ball": 30.0, "back": 0}, {"ball": 10.0, "back": 5}, {"ball": -20.0, "back": 5}
    )
    assert got == ["advance", "advance", "set"]


def test_the_backcourt_after_the_defence_is_set_is_advance():
    """A defender leaving his half later does not restart the race."""
    got = phases(
        {"ball": 10.0, "back": 5}, {"ball": 10.0, "back": 2}, {"ball": -20.0, "back": 4}
    )
    assert got == ["advance", "advance", "set"]


def test_each_possession_runs_its_own_race():
    got = phases(
        {"ball": 10.0, "back": 5},
        {"ball": 10.0, "back": 4, "possession": "p2"},
        {"ball": -20.0, "back": 4, "possession": "p2"},
    )
    assert got == ["advance", "transition", "transition"]


def test_five_back_is_a_set_and_late_under_the_late_clock():
    assert phases(
        {"ball": -20.0, "back": 5}, {"ball": -20.0, "back": 5, "clock": 5.0}
    ) == ["set", "late"]


def test_the_first_shot_finishes_the_chance():
    """After the shot the ball is held again (the rebound), but the set is over."""
    got = phases(
        {"ball": -20.0, "back": 5},
        {"ball": -20.0, "back": 5, "state": "shot"},
        {"ball": -20.0, "back": 5},
        {"ball": -20.0, "back": 5, "chance": "c2"},
    )
    assert got == ["set", "finish", "finish", "set"]


def test_a_frame_between_chances_is_never_finish():
    got = phases(
        {"ball": -20.0, "back": 5, "state": "shot", "chance": None},
        {"ball": -20.0, "back": 5, "chance": None},
    )
    assert got == ["set", "set"]


def transitions(*plays: dict) -> list[dict]:
    return Playbook(frames(*plays)).transitions().collect().to_dicts()


def test_a_won_race_times_both_sides_and_counts_the_rush():
    """Ball over on the third frame, defence set on the fourth. As the ball
    crosses at x = -20, all five attackers are within a foot of level or ahead
    (the handler and the one at -20 level); of the four defenders back, at -28,
    -23, -18 and -33, three are ahead of the ball: a 5-on-3."""
    (row,) = transitions(
        {"ball": 30.0, "back": 0},
        {"ball": 10.0, "back": 2},
        {"ball": -20.0, "back": 4},
        {"ball": -20.0, "back": 5},
    )
    assert row["toFrontcourt"] == pytest.approx(2 / 25)
    assert row["defenceSet"] == pytest.approx(3 / 25)
    assert row["raceWon"] is True
    assert (row["attackersAhead"], row["defendersAhead"]) == (5, 3)
    assert row["advantage"] == 2


def test_a_lost_race_is_not_won_and_a_ball_never_over_has_no_count():
    lost, never = transitions(
        {"ball": 30.0, "back": 0},
        {"ball": 10.0, "back": 5},
        {"ball": -20.0, "back": 5},
        {"ball": 10.0, "back": 3, "possession": "p2"},
    )
    assert lost["raceWon"] is False
    assert lost["defenceSet"] == pytest.approx(1 / 25)
    assert never["possessionId"] == "p2"
    assert never["toFrontcourt"] is None and never["advantage"] is None
    assert never["raceWon"] is False


def test_a_ball_already_over_runs_no_race():
    """A possession that starts with the ball in the frontcourt and the defence
    not yet back is not a transition: there was no race to win."""
    plays = ({"ball": -5.0, "back": 3}, {"ball": -10.0, "back": 5})
    (row,) = transitions(*plays)
    assert row["toFrontcourt"] == 0 and row["raceWon"] is False
    assert phases(*plays)[0] != "transition"


def test_transitions_count_seconds_of_play_not_frames():
    """A stopped clock does not count: the dead frame is skipped."""
    lazy = frames(
        {"ball": 30.0, "back": 0}, {"ball": 20.0, "back": 0}, {"ball": -5.0, "back": 0}
    ).with_columns(inPlay=pl.col("frameIdx") != 1)
    (row,) = Playbook(lazy).transitions().collect().to_dicts()
    assert row["toFrontcourt"] == pytest.approx(1 / 25)
    assert row["defenceSet"] is None and row["raceWon"] is True


def test_transitions_agree_with_phases():
    plays = (
        {"ball": 30.0, "back": 0},
        {"ball": -20.0, "back": 4},
        {"ball": 10.0, "back": 5, "possession": "p2"},
        {"ball": -20.0, "back": 5, "possession": "p2"},
    )
    got = phases(*plays)
    won = [r["raceWon"] for r in transitions(*plays)]
    assert won == [got[0] == "transition", got[2] == "transition"] == [True, False]


def test_phases_are_an_enum_with_one_row_per_frame():
    out = (
        Playbook(frames({"ball": 10.0, "back": 5}, {"ball": -20.0, "back": 5}))
        .phases()
        .collect()
    )
    assert out.schema["phase"] == pl.Enum(PHASES)
    assert out.columns == [
        "gameId",
        "period",
        "frameIdx",
        "offTeamId",
        "possessionId",
        "chanceId",
        "phase",
    ]


def test_phases_need_the_ball_state():
    with pytest.raises(ModelError, match="ballState"):
        Playbook(frames({"ball": 10.0, "back": 5}).drop("ballState"))


# ------------------------------------------------------------------- sets

SET = {"ball": -20.0, "back": 5}


def sets(*plays: dict) -> pl.DataFrame:
    return Playbook(frames(*plays)).sets().collect()


def test_a_set_runs_from_the_first_set_frame_to_the_shot():
    """Advance, set, late clock (still the same set), then the shot finishes it."""
    s = sets(
        {"ball": 10.0, "back": 5},
        SET,
        SET | {"clock": 5.0},
        SET | {"state": "shot"},
        SET,
    )
    assert s.select("setId", "startFrame", "endFrame", "chanceId").rows() == [
        ("set-1-1-1", 1, 2, "c1")
    ]


def test_a_new_chance_starts_a_new_set():
    s = sets(SET, SET, SET | {"chance": "c2"})
    assert s.select("chanceId", "startFrame", "endFrame").rows() == [
        ("c1", 0, 1),
        ("c2", 2, 2),
    ]


def test_the_ball_back_in_the_backcourt_ends_the_set():
    s = sets(SET, {"ball": 10.0, "back": 5}, SET)
    assert s.select("startFrame", "endFrame").rows() == [(0, 0), (2, 2)]


def test_a_stoppage_ends_the_set():
    f = frames(SET, SET, SET, SET).with_columns(inPlay=pl.col("frameIdx") != 2)
    s = Playbook(f).sets().collect()
    assert s.select("startFrame", "endFrame").rows() == [(0, 1), (3, 3)]


def test_frames_between_chances_are_in_no_set():
    """Each null-chance frame would otherwise start a one-frame set of its own."""
    assert sets(SET | {"chance": None}, SET | {"chance": None}).is_empty()


# -------------------------------------------------------------- alignments


def on_template(
    name: str, *, mirror: bool = False, shuffle: bool = True, n: int = 3
) -> pl.LazyFrame:
    """`n` set frames with the five attackers on `name`'s spots, in shuffled order,
    and all five defenders back."""
    from kairoskit.court import spots
    from kairoskit.models.playbook import TEMPLATES

    pts = np.array([spots()[spot] for spot in TEMPLATES[name]]) * (
        1,
        -1 if mirror else 1,
    )
    order = [3, 0, 4, 1, 2] if shuffle else range(5)
    f = frames(*[SET] * n).collect()
    xs = {100 + k: pts[j] for k, j in enumerate(order)}
    return f.with_columns(
        x=pl.when(pl.col("teamId") == 10)
        .then(
            pl.col("playerId").replace_strict(
                {p: float(v[0]) for p, v in xs.items()}, default=None
            )
        )
        .otherwise(pl.col("x")),
        y=pl.when(pl.col("teamId") == 10)
        .then(
            pl.col("playerId").replace_strict(
                {p: float(v[1]) for p, v in xs.items()}, default=None
            )
        )
        .otherwise(pl.col("y")),
        ballX=-15.6,
    ).lazy()


def placed(name: str, *, mirror: bool = False) -> np.ndarray:
    """Three frames of five attackers on `name`'s spots, in shuffled order."""
    from kairoskit.court import spots
    from kairoskit.models.playbook import TEMPLATES

    pts = np.array([spots()[spot] for spot in TEMPLATES[name]]) * (
        1,
        -1 if mirror else 1,
    )
    return np.repeat(pts[[3, 0, 4, 1, 2]][None], 3, 0)


@pytest.mark.parametrize("name", ["5-out", "horns", "1-4 low", "stack"])
def test_attackers_on_a_template_cost_nothing_for_it_and_more_for_the_rest(name):
    from kairoskit.models.playbook import _fit

    cost, _ = _fit(placed(name))
    i = ALIGNMENTS.index(name)
    assert cost.shape == (3, len(ALIGNMENTS))
    assert cost[:, i].max() == pytest.approx(0.0, abs=1e-9)
    assert np.delete(cost, i, axis=1).min() > 1.0


def test_a_mirrored_alignment_is_found_and_flagged():
    from kairoskit.models.playbook import _fit

    cost, mirrored = _fit(placed("4-out 1-in", mirror=True))
    i = ALIGNMENTS.index("4-out 1-in")
    assert cost[:, i].max() == pytest.approx(0.0, abs=1e-9) and mirrored[:, i].all()
    assert not mirrored[
        :, [j for j in range(len(ALIGNMENTS)) if j != i]
    ].any()  # symmetric: never


def test_only_set_frames_are_labelled():
    f = frames({"ball": 10.0, "back": 5}, SET, SET | {"state": "shot"})
    a = Playbook(f).alignments().collect()
    assert a.select("startFrame", "endFrame").rows() == [(1, 1)]


def test_a_held_alignment_is_one_segment_and_a_blip_is_absorbed():
    """30 frames of horns with 5 frames of 5-out in the middle: one horns segment."""
    f = pl.concat(
        [
            on_template("horns", n=30).collect().filter(pl.col("frameIdx") < 15),
            on_template("5-out", n=30)
            .collect()
            .filter(pl.col("frameIdx").is_between(15, 19)),
            on_template("horns", n=30).collect().filter(pl.col("frameIdx") >= 20),
        ]
    )
    a = Playbook(f.lazy()).alignments().collect()
    assert a.select("alignment", "startFrame", "endFrame").rows() == [("horns", 0, 29)]


def test_a_change_held_long_enough_is_two_segments():
    f = pl.concat(
        [
            on_template("5-out", n=60).collect().filter(pl.col("frameIdx") < 30),
            on_template("horns", n=60).collect().filter(pl.col("frameIdx") >= 30),
        ]
    )
    a = Playbook(f.lazy()).alignments().collect()
    assert a.select("alignment", "startFrame", "endFrame").rows() == [
        ("5-out", 0, 29),
        ("horns", 30, 59),
    ]


def test_five_bunched_under_the_hoop_fit_nothing():
    """No template comes within LOOSE_FIT of five attackers at the hoop."""
    f = (
        on_template("horns", n=30)
        .collect()
        .with_columns(
            x=pl.when(pl.col("teamId") == 10).then(-40.0).otherwise(pl.col("x")),
            y=pl.when(pl.col("teamId") == 10)
            .then(pl.col("playerId") - 102.0)
            .otherwise(pl.col("y")),
        )
    )
    a = Playbook(f.lazy()).alignments().collect()
    assert a["alignment"].to_list() == [None] and a["mirrored"].to_list() == [None]


def test_frames_with_no_set_give_empty_alignments():
    f = frames({"ball": 10.0, "back": 5}, {"ball": 10.0, "back": 5})  # advance only
    a = Playbook(f).alignments().collect()
    assert a.is_empty() and a.schema["alignment"] == pl.Enum(ALIGNMENTS)


def test_a_near_tie_off_the_primary_alignment_is_not_a_change():
    """Horns, then 30 frames with the bigs 72% of the way to the wings, then horns.
    5-out fits the drift ~0.76 nats a frame better: 23 nats over it, past the ~18
    a switch out and back costs, so one pass breaks in. Charged OFF_PRIMARY_COST
    (0.32 a frame) off the primary, the net 13 falls short and horns holds."""
    horns, out5 = (
        on_template("horns", n=150).collect(),
        on_template("5-out", n=150).collect(),
    )
    drift = horns.with_columns(
        x=0.28 * pl.col("x") + 0.72 * out5["x"], y=0.28 * pl.col("y") + 0.72 * out5["y"]
    )
    middle = pl.col("frameIdx").is_between(60, 89)
    f = pl.concat([horns.filter(~middle), drift.filter(middle)]).sort("frameIdx").lazy()

    class OnePass(Playbook):
        off_primary_cost = 0.0

    assert Playbook(f).alignments().collect()["alignment"].to_list() == ["horns"]
    assert OnePass(f).alignments().collect()["alignment"].to_list() == [
        "horns",
        "5-out",
        "horns",
    ]


# ------------------------------------------------------------------- roles

ORDER = [3, 0, 4, 1, 2]  # on_template puts player 100 + k on spot ORDER[k]


def test_each_attacker_takes_the_spot_they_stand_on():
    from kairoskit.models.playbook import TEMPLATES

    r = Playbook(on_template("horns", n=30)).roles().collect().sort("playerId")
    assert r["alignment"].unique().to_list() == ["horns"]
    assert r["spot"].to_list() == [TEMPLATES["horns"][j] for j in ORDER]
    assert r["slot"].to_list() == ORDER


def test_a_mirrored_alignment_keeps_its_slots_and_names_the_side_stood_on():
    from kairoskit.models.playbook import TEMPLATES

    r = (
        Playbook(on_template("4-out 1-in", mirror=True, n=30))
        .roles()
        .collect()
        .sort("playerId")
    )
    assert r["mirrored"].all() and r["slot"].to_list() == ORDER
    flipped = {
        "wing L": "wing R",
        "wing R": "wing L",
        "corner R": "corner L",
        "block L": "block R",
        "top": "top",
    }
    assert r["spot"].to_list() == [flipped[TEMPLATES["4-out 1-in"][j]] for j in ORDER]


def test_two_players_crossing_for_a_moment_keep_their_roles():
    """Players 100 and 101 swap spots for 3 of 30 frames: one pairing per segment."""
    f = on_template("horns", n=30).collect()
    swapped = pl.col("playerId").replace_strict(
        {100: 101, 101: 100}, default=pl.col("playerId")
    )
    crossing = pl.col("frameIdx").is_between(10, 12) & (
        pl.col("playerId").is_in([100, 101])
    )
    f = f.with_columns(
        playerId=pl.when(crossing).then(swapped).otherwise(pl.col("playerId"))
    )
    r = Playbook(f.lazy()).roles().collect().sort("playerId")
    assert r.height == 5 and r["slot"].to_list() == ORDER


def test_unstructured_segments_have_no_roles():
    f = (
        on_template("horns", n=30)
        .collect()
        .with_columns(
            x=pl.when(pl.col("teamId") == 10).then(-40.0).otherwise(pl.col("x")),
            y=pl.when(pl.col("teamId") == 10)
            .then(pl.col("playerId") - 102.0)
            .otherwise(pl.col("y")),
        )
    )
    assert Playbook(f.lazy()).roles().collect().is_empty()


def test_alignments_and_roles_share_one_decode():
    """The decode is cached on the Playbook: asking for both reads the sets once."""
    calls = []

    class Counting(Playbook):
        def sets(self):
            calls.append(1)
            return super().sets()

    p = Counting(on_template("horns", n=30))
    p.alignments().collect()
    p.roles().collect()
    p.alignments().collect()
    assert len(calls) == 1


# -------------------------------------------------------------- signatures


def test_a_signature_is_the_set_in_role_order_with_the_ball():
    """30 frames (1.2 s) of horns: 6 samples at 5 Hz, slot k on the template's
    spot k, and the ball (slot 5) with its handler, player 100."""
    from kairoskit.models.playbook import _TEMPLATE_POINTS

    sig = Playbook(on_template("horns", n=30)).signatures().collect()
    assert sig["sample"].unique().sort().to_list() == list(range(6))
    assert sig["slot"].unique().sort().to_list() == list(range(6))
    at = sig.filter(pl.col("sample") == 0).sort("slot")
    spots = _TEMPLATE_POINTS[ALIGNMENTS.index("horns"), 0]
    assert np.allclose(at.filter(pl.col("slot") < 5).select("x", "y").to_numpy(), spots)
    assert np.allclose(
        at.filter(pl.col("slot") == 5).select("x", "y").to_numpy(), spots[ORDER[0]]
    )
    assert at["alignment"].unique().to_list() == ["horns"]


def test_a_mirrored_set_is_flipped_to_the_templates_side():
    from kairoskit.models.playbook import _TEMPLATE_POINTS

    sig = Playbook(on_template("4-out 1-in", mirror=True, n=30)).signatures().collect()
    at = sig.filter(pl.col("sample") == 0, pl.col("slot") < 5).sort("slot")
    assert np.allclose(
        at.select("x", "y").to_numpy(),
        _TEMPLATE_POINTS[ALIGNMENTS.index("4-out 1-in"), 0],
    )


def test_a_set_with_no_labelled_frame_has_no_signature():
    f = (
        on_template("horns", n=30)
        .collect()
        .with_columns(
            x=pl.when(pl.col("teamId") == 10).then(-40.0).otherwise(pl.col("x")),
            y=pl.when(pl.col("teamId") == 10)
            .then(pl.col("playerId") - 102.0)
            .otherwise(pl.col("y")),
        )
    )
    assert Playbook(f.lazy()).signatures().collect().is_empty()


# ------------------------------------------------------------ set distances


def signature(set_id: str, xy: np.ndarray, alignment: str = "horns") -> pl.DataFrame:
    """A hand-made signature: `xy` is samples x 6 paths x (x, y)."""
    t = len(xy)
    return pl.DataFrame(
        {
            "setId": set_id,
            "gameId": 1,
            "period": 1,
            "offTeamId": 10,
            "frameIdx": np.repeat(np.arange(t) * 5, 6),
            "gameClock": 300.0,
            "sample": np.repeat(np.arange(t), 6),
            "slot": np.tile(np.arange(6), t),
            "x": xy[..., 0].ravel(),
            "y": xy[..., 1].ravel(),
            "alignment": alignment,
        }
    ).with_columns(pl.col("alignment").cast(pl.Enum(ALIGNMENTS)))


def a_play(t: int = 12, seed: int = 0) -> np.ndarray:
    """Six random-walk paths on the half court."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, (t, 6, 2)), 0) + np.array([-25.0, 0.0])


def test_dtw_matches_a_plain_reference():
    """With no band and paths in order, `_dtw` is textbook DTW; a band can only
    cost more, never less."""
    from kairoskit.models.playbook import _dtw

    def reference(a, b):
        n, m = len(a), len(b)
        d = np.full((n + 1, m + 1), np.inf)
        d[0, 0] = 0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                step = np.linalg.norm(a[i - 1] - b[j - 1], axis=1).sum()
                d[i, j] = step + min(d[i - 1, j], d[i, j - 1], d[i - 1, j - 1])
        return d[n, m] / (n + m) / 6

    a, b, order = a_play(9, 1), a_play(13, 2), np.arange(6)
    assert _dtw(a, b, order, 1.0, 0.0) == pytest.approx(reference(a, b))
    assert _dtw(a, b, order, 1.0, 0.2) >= _dtw(a, b, order, 1.0, 0.0)


def test_the_same_play_slower_shuffled_or_to_the_other_side_is_no_distance():
    """Paths are paired per comparison, so neither the slot order nor the side
    the play is run to matters; the ball stays the ball."""
    from kairoskit.models.playbook import set_distances

    play = a_play()
    slower = np.repeat(play, 2, 0)  # every step held twice
    shuffled = play[:, [3, 0, 4, 1, 2, 5]]  # other slot labels, same players
    other_side = play[:, [1, 0, 3, 2, 4, 5]] * (1, -1)  # flipped, any slot order
    different = a_play(seed=7)
    d = set_distances(
        pl.concat(
            [
                signature("a", play),
                signature("b", slower),
                signature("c", shuffled),
                signature("d", other_side, "4-out 1-in"),
                signature("e", different),
            ]
        )
    )
    got = {(r["setId"], r["otherId"]): r["distance"] for r in d.iter_rows(named=True)}
    assert d.height == 10  # each pair once
    for other in "bcd":
        assert got[("a", other)] == pytest.approx(0.0, abs=1e-9)
    assert got[("a", "e")] > 1.0


def test_the_ball_is_never_paired_with_an_attacker():
    from kairoskit.models.playbook import _pairing

    play = a_play()
    swapped = play[:, [5, 1, 2, 3, 4, 0]]  # ball and slot 0 traded
    assert _pairing(play, swapped, 1.0)[5] == 5


def test_nearest_ranks_the_others_closest_first():
    from kairoskit.models.playbook import nearest

    play = a_play()
    sig = pl.concat(
        [
            signature("query", play),
            signature("twin", np.repeat(play, 2, 0)),
            signature("near", play + 0.5),
            signature("far", a_play(seed=9) + 8.0),
        ]
    )
    got = nearest(sig, "query", k=2)
    assert got["setId"].to_list() == ["twin", "near"]
    assert (
        got["distance"][0] == pytest.approx(0.0, abs=1e-9)
        and got["distance"].is_sorted()
    )
    assert {"gameId", "period", "offTeamId", "startFrame", "gameClock"} <= set(
        got.columns
    )


def test_nearest_to_a_set_without_a_signature_says_so():
    from kairoskit.models.playbook import nearest

    with pytest.raises(KeyError, match="no signature"):
        nearest(signature("a", a_play()), "missing")


def test_clusters_recover_three_plays_and_their_copies():
    from kairoskit.models.playbook import clusters

    sig = pl.concat(
        [
            signature(f"{p}{c}", copy)
            for p, seed in (("a", 1), ("b", 2), ("c", 3))
            for c, copy in enumerate(
                (
                    a_play(seed=seed),
                    np.repeat(a_play(seed=seed), 2, 0),
                    a_play(seed=seed) + 1.0,
                )
            )
        ]
    )
    got = clusters(sig, 3)
    family = got.with_columns(
        play=pl.col("setId").str.slice(0, 1),
        medoid_play=pl.col("medoid").str.slice(0, 1),
    )
    assert (family["play"] == family["medoid_play"]).all()
    assert family.group_by("cluster").agg(pl.col("play").n_unique())[
        "play"
    ].to_list() == [1, 1, 1]
    assert got.height == 9 and got["cluster"].unique().sort().to_list() == [0, 1, 2]


# ---------------------------------------------------------------- actions


def test_action_sequences_name_order_and_keep_only_actions_inside_a_set():
    from kairoskit.models.playbook import action_sequences

    sets = pl.DataFrame(
        {
            "gameId": [1, 1],
            "period": [1, 1],
            "setId": ["s1", "s2"],
            "startFrame": [10, 100],
            "endFrame": [60, 140],
        },
        schema_overrides={
            "gameId": pl.Int32,
            "period": pl.Int8,
            "startFrame": pl.Int32,
            "endFrame": pl.Int32,
        },
    )
    keys = {
        "gameId": pl.Int32,
        "period": pl.Int8,
        "startFrame": pl.Int32,
    }  # as the cache stores them
    event = lambda frames, **extra: pl.DataFrame(
        {"gameId": 1, "period": 1, "startFrame": frames, **extra}, schema_overrides=keys
    )
    acts = action_sequences(
        sets,
        {
            "picks": event(
                [40, 5, 120], locationType=["wing", "middle", "stepUp"]
            ),  # frame 5 is before s1
            "drives": event([50]),
            "handoffs": event([20], locationType=["middle"]),
        },
    )
    assert acts.select("setId", "action").rows() == [
        ("s1", "handoff middle"),
        ("s1", "pick wing"),
        ("s1", "drive"),
        ("s2", "pick stepUp"),
    ]


def test_action_sequences_refuse_other_tables():
    from kairoskit.models.playbook import action_sequences

    with pytest.raises(ValueError, match="not action tables"):
        action_sequences(pl.DataFrame(), {"passes": pl.DataFrame()})


def test_a_set_under_a_second_has_no_signature():
    """20 frames at 25 a second is four samples at 5 Hz: under MIN_SIGNATURE_SECONDS."""
    assert Playbook(on_template("horns", n=20)).signatures().collect().is_empty()
    assert not Playbook(on_template("horns", n=25)).signatures().collect().is_empty()

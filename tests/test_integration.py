"""The library on the real dataset. Needs the real checkout.

Two kinds of test, kept apart:

* Unmarked tests check invariants that hold on any SkillCorner data: ids unique,
  orientation exact, points equal the final score, every shot gets its features.
* `@pytest.mark.dataset` tests pin this dataset's own numbers (`DATA.md`): counts,
  shares, agreement rates. They are deselected by default; run them with
  `pytest -m dataset`. When one changes, the dataset or the conversion changed —
  find out which before editing the expectation.
"""

import polars as pl
import pytest

from kairoskit.convert import convert
from kairoskit.court import FT_PER_M, distance_to_hoop
from kairoskit.paths import Cache

pytestmark = pytest.mark.integration

TRACKED_GAMES = 10


@pytest.fixture(scope="module")
def real_cache(source, tmp_path_factory) -> Cache:
    """Convert the whole dataset once for this module (~20 s)."""
    cache = Cache(tmp_path_factory.mktemp("real-cache"))
    convert(source, cache)
    return cache


@pytest.fixture(scope="module")
def shot_features(real_cache):
    """One `ShotFeatures` for the module: its blocks are cached, so each is built once."""
    from kairoskit.features import ShotFeatures
    from kairoskit.load import Tracked

    return ShotFeatures(Tracked(cache=real_cache))


def test_every_game_converts(source, real_cache):
    ids = source.game_ids()
    assert ids
    for game_id in ids:
        assert real_cache.tracking(game_id).exists()
        assert real_cache.ball(game_id).exists()


@pytest.mark.dataset
def test_shot_count_matches_the_delivered_events(real_cache):
    shots = pl.read_parquet(real_cache.events("shots"))
    assert shots.height == 1459
    assert shots["location"].is_not_null().sum() == 1433


def test_event_ids_are_globally_unique_across_all_tables(real_cache):
    """The property `Game.window` relies on: an id names its own table."""
    ids = pl.concat(
        [pl.read_parquet(real_cache.events(t))["id"] for t in real_cache.event_tables()]
    )
    assert ids.n_unique() == len(ids)


def test_event_id_prefix_identifies_its_table(real_cache):
    for table in real_cache.event_tables():
        heads = (
            pl.read_parquet(real_cache.events(table))["id"]
            .str.split("-")
            .list.get(0)
            .unique()
            .to_list()
        )
        assert len(heads) == 1, table
        assert table in (heads[0] + "s", heads[0] + "es", heads[0]), table


@pytest.mark.dataset
def test_the_nine_instant_tables_collapse_to_one_frame(real_cache):
    instants = [
        "dribbles",
        "fouls",
        "free_throws",
        "handoffs",
        "off_ball_screens",
        "picks",
        "rebounds",
        "timeouts",
        "turnovers",
    ]
    for table in instants:
        df = pl.read_parquet(real_cache.events(table))
        assert (df["startFrame"] == df["endFrame"]).all(), table


@pytest.mark.dataset
def test_spans_are_ordered_except_three_broken_chances(real_cache):
    """`chances` ships 3 rows of 2055 whose span runs backwards, one by 2312
    frames (92 s). Measured, not assumed: every other table is clean, so a
    caller can trust `startFrame <= endFrame` everywhere but `chances`.
    """
    broken = {
        "chance-178442-4-165",
        "chance-179612-3-126",
        "chance-191313-4-203",
    }
    for table in real_cache.event_tables():
        if table == "chance_players":
            continue
        df = pl.read_parquet(real_cache.events(table))
        bad = df.filter(pl.col("startFrame") > pl.col("endFrame"))
        assert set(bad["id"]) == (broken if table == "chances" else set()), table


@pytest.mark.dataset
def test_the_two_third_frames_are_kept_as_annotations(real_cache):
    chances = pl.read_parquet(real_cache.events("chances"))
    assert "frontcourtFrame" in chances.columns
    inside = chances.filter(pl.col("frontcourtFrame").is_not_null())
    assert (
        (inside["frontcourtFrame"] >= inside["startFrame"])
        & (inside["frontcourtFrame"] <= inside["endFrame"])
    ).all()

    closeouts = pl.read_parquet(real_cache.events("closeouts"))
    assert "touchFrame" in closeouts.columns
    assert (closeouts["startFrame"] <= closeouts["touchFrame"]).drop_nulls().all()


@pytest.mark.dataset
def test_closeout_end_is_a_fixed_window_after_the_touch(real_cache):
    """`endFrame` is derived, not observed: touch + 20 frames (0.8 s at 25 fps)."""
    closeouts = pl.read_parquet(real_cache.events("closeouts"))
    delta = (closeouts["endFrame"] - closeouts["touchFrame"]).drop_nulls()
    assert (delta == 20).sum() == 594
    assert len(delta) == 600


@pytest.mark.dataset
def test_players_covers_both_sources(real_cache):
    players = pl.read_parquet(real_cache.players())
    assert players.height == 320
    assert players["tracked"].sum() == 208


@pytest.mark.dataset
def test_aliases_resolve(real_cache):
    players = pl.read_parquet(real_cache.players())
    row = players.filter(pl.col("playerId") == 59237)
    assert row["canonicalId"].item() == 59129


@pytest.mark.dataset
def test_rosters_and_games(real_cache):
    assert pl.read_parquet(real_cache.games()).height == TRACKED_GAMES
    assert pl.read_parquet(real_cache.rosters()).height == 234


@pytest.mark.dataset
def test_tracking_row_count(real_cache):
    n = pl.scan_parquet(real_cache.tracking("*")).select(pl.len()).collect().item()
    assert n == 8_297_040


@pytest.mark.dataset
def test_orientation_covers_every_game_half(real_cache):
    o = pl.read_parquet(real_cache.orientation())
    assert o.height == 82  # 10 games x halves x 2 teams, plus OT
    assert o["sign"].is_in([-1, 1]).all()


def test_orientation_residual_is_far_below_tolerance(real_cache):
    """Events are tracking coordinates times +-1 — residual is float noise."""
    o = pl.read_parquet(real_cache.orientation())
    assert o["residual"].max() < 1e-4


@pytest.mark.dataset
def test_the_ball_is_never_detected(real_cache, source):
    """Documented quirk: every ball position is extrapolated."""
    game_id = source.game_ids()[0]
    ball = pl.read_parquet(real_cache.ball(game_id))
    assert not ball["isDetected"].any()


@pytest.mark.dataset
def test_tracking_extends_beyond_the_court(real_cache):
    """Bench and out-of-bounds detections. Clip before any spatial feature."""
    bounds = (
        pl.scan_parquet(real_cache.tracking("*"))
        .select(pl.col("x").abs().max().alias("x"), pl.col("y").abs().max().alias("y"))
        .collect()
    )
    assert bounds["x"].item() > 50.0
    assert bounds["y"].item() > 30.0


def test_distance_to_hoop_reproduces_the_shipped_shot_distance(real_cache):
    """`shots.location` is attack-normalised, so ours must match `shots.distance`.

    Measured: p99 residual 0.0000 ft over 1,433 located attempts. A regression here
    means the hoop constant moved or the shipped coordinates changed convention.
    """
    shots = (
        pl.read_parquet(real_cache.events("shots"))
        .filter(pl.col("location").is_not_null())
        .with_columns(
            ours=distance_to_hoop(
                pl.col("location").list.get(0), pl.col("location").list.get(1)
            )
        )
    )
    assert shots.height > 0
    residual = (shots["ours"] - shots["distance"]).abs()
    assert residual.quantile(0.99) < 1e-4
    assert residual.max() < 1e-3


def test_computed_speed_reproduces_skillcorners(real_cache):
    """Our speed and SkillCorner's `speed` agree: RMSE 0.040 ft/s over the ten
    games, median ratio 1.000 (measured with K_VELOCITY = 3). Both come from the
    same smoothed positions, so this checks units and differencing, not physics."""
    from kairoskit.load import Season
    from kairoskit.models.kinematics import Kinematics

    v = (
        Kinematics(Season(real_cache).tracked.tracking)
        .velocity()
        .select("speed", "trackedSpeed")
        .drop_nulls()
        .collect()
    )
    rmse = ((v["trackedSpeed"] - v["speed"]) ** 2).mean() ** 0.5
    assert rmse < 0.05
    moving = v.filter(pl.col("speed") > 3)
    assert (moving["trackedSpeed"] / moving["speed"]).median() == pytest.approx(
        1.0, abs=0.005
    )


@pytest.mark.dataset
def test_high_intensity_effort_counts(real_cache):
    """At 3 m/s^2 for >= 5 frames: 12,816 accelerations and 9,512 decelerations
    over the ten games. A change here means the masking, the ks or the effort
    constants changed — rerun `sweep_kinematics.py` (unpublished) and update the
    comments in `kairoskit.models.kinematics`."""
    from kairoskit.load import Season
    from kairoskit.models.kinematics import Kinematics

    k = Kinematics(Season(real_cache).tracked.tracking)
    assert k.accelerations().collect().height == 12_816
    assert k.decelerations().collect().height == 9_512


@pytest.mark.dataset
def test_change_of_direction_count_and_balance(real_cache):
    """3 m/s^2 sideways above 1 m/s for >= 5 frames: 15,104 over the ten games,
    50.9% of them turning left — a sign error would skew the split."""
    from kairoskit.load import Season
    from kairoskit.models.kinematics import Kinematics

    cod = (
        Kinematics(Season(real_cache).tracked.tracking).changes_of_direction().collect()
    )
    assert cod.height == 15_104
    assert (cod["headingChange"] > 0).mean() == pytest.approx(0.509, abs=0.01)


@pytest.mark.dataset
def test_speed_profile_and_zone_shares(real_cache):
    """Quarter maxima, 0.52 s peaks: 202 players, 24 without an SD; for the rest
    94.4% of time is standing-walking-jogging and 0.24% sprint."""
    from kairoskit.load import Season
    from kairoskit.models.kinematics import Kinematics

    k = Kinematics(Season(real_cache).tracked.tracking)
    prof = k.speed_profile()
    assert prof.height == 202 and prof["SD"].null_count() == 24
    z = k.speed_zones(prof).collect().drop_nulls("speedZone")
    share = z.group_by("speedZone").agg(pl.col("seconds").sum() / z["seconds"].sum())
    share = dict(share.rows())
    assert share["standing-walking-jogging"] == pytest.approx(0.9436, abs=0.001)
    assert share["sprint"] == pytest.approx(0.0024, abs=0.0005)


@pytest.mark.dataset
def test_summary_minutes_and_load(real_cache):
    """Over the ten games: 5,531 court, 3,941 playing (10 games x 40 min x 10
    players, plus one overtime) and 3,320 observed playing player-minutes.
    Player-games with >= 10 playing minutes: median 113 m and 0.307 PlayerLoad2D
    per playing minute, and 8.39 W/kg metabolic power in play (p10 7.6, p90 9.4)."""
    from kairoskit.load import Season
    from kairoskit.models.kinematics import Kinematics

    s = Kinematics(Season(real_cache).tracked.tracking).workload_summary().collect()
    assert s["courtMinutes"].sum() == pytest.approx(5531.4, abs=0.5)
    assert s["playingMinutes"].sum() == pytest.approx(3940.7, abs=0.5)
    assert s["observedPlayingMinutes"].sum() == pytest.approx(3320.2, abs=0.5)
    regulars = s.filter(pl.col("playingMinutes") >= 10)
    assert regulars["distancePerMin"].median() / FT_PER_M == pytest.approx(
        113.1, abs=0.2
    )
    assert regulars["playerLoad2DPerMin"].median() == pytest.approx(0.307, abs=0.002)
    assert regulars["metabolicPowerMean"].median() == pytest.approx(8.39, abs=0.01)


@pytest.mark.dataset
def test_zone_reproduces_skillcorners_shot_regions(real_cache):
    """Labelled from position alone, 98.6% of the 1,433 located shots get the
    `region` SkillCorner gave them; the rest sit within inches of a line."""
    from kairoskit.load import Season
    from kairoskit.models.space import court_zone

    shots = (
        Season(real_cache)
        .tracked.shots.filter(pl.col("location").is_not_null())
        .with_columns(
            x=pl.col("location").list.get(0), y=pl.col("location").list.get(1)
        )
    )
    got = shots.select("region", z=court_zone(pl.col("x"), pl.col("y")).cast(pl.String))
    assert got.height == 1433
    assert (got["z"] == got["region"]).mean() == pytest.approx(0.986, abs=0.001)


@pytest.mark.dataset
def test_the_clock_is_stopped_on_29_percent_of_court_frames(real_cache):
    """`inPlay` is stamped per frame at build time: 28.8% of the 829,704 court
    frames have the clock stopped — free throws, fouls, timeouts, set-ups."""
    stopped = (
        1
        - pl.scan_parquet(real_cache.ball_all())
        .select(pl.col("inPlay").mean())
        .collect()
        .item()
    )
    assert stopped == pytest.approx(0.288, abs=0.001)


@pytest.mark.dataset
def test_ball_handler_covers_80_percent_of_play_and_matches_the_ball(real_cache):
    """`ballHandlerId`, stamped from `touches`, names a holder on 80.1% of in-play
    frames — the rest is the ball in the air — and that holder is the player
    nearest the (extrapolated) ball on 92.3% of them."""
    from kairoskit.load import Season

    tr = Season(real_cache).tracked
    held = (
        tr.ball.filter("inPlay")
        .select(pl.col("ballHandlerId").is_not_null().mean())
        .collect()
        .item()
    )
    assert held == pytest.approx(0.801, abs=0.001)
    k = ["gameId", "period", "frameIdx"]
    f = (
        tr.tracking.filter("inPlay", pl.col("ballHandlerId").is_not_null())
        .with_columns(
            d=(pl.col("x") - pl.col("ballX")) ** 2
            + (pl.col("y") - pl.col("ballY")) ** 2
        )
        .sort("d")
        .group_by(k)
        .agg(
            nearest=pl.col("playerId").first(), handler=pl.col("ballHandlerId").first()
        )
        .collect()
    )
    assert (f["nearest"] == f["handler"]).mean() == pytest.approx(0.923, abs=0.001)


@pytest.mark.dataset
def test_guarding_covers_two_thirds_of_defence_and_never_an_attacker(real_cache):
    """`guardingId`, stamped from `matchups`, names an attacker on 66.6% of in-play
    defender-frames; no attacker carries one, and no defender guards a teammate."""
    from kairoskit.load import Season

    t = (
        Season(real_cache)
        .tracked.tracking.filter("inPlay", pl.col("offTeamId").is_not_null())
        .select("playerId", "teamId", "offTeamId", "guardingId")
        .collect()
    )
    defence = t.filter(pl.col("teamId") != pl.col("offTeamId"))
    assert defence["guardingId"].is_not_null().mean() == pytest.approx(0.666, abs=0.001)
    assert (
        t.filter(pl.col("teamId") == pl.col("offTeamId"))["guardingId"].null_count()
        == t.filter(pl.col("teamId") == pl.col("offTeamId")).height
    )
    teams = t.select("playerId", guardedTeam="teamId").unique()
    assert (
        defence.join(teams, left_on="guardingId", right_on="playerId")
        .filter(pl.col("teamId") == pl.col("guardedTeam"))
        .height
        == 0
    )


@pytest.mark.dataset
def test_matchup_assignments_agree_with_skillcorner_on_93_percent(real_cache):
    """`Matchups.assignments` reads the defence from positions alone and agrees with
    the shipped `guardingId` on 93.4% of half-court defender-frames over the ten
    games, off its primary matchup on 3.0%. Pins the constants chosen by
    `sweep_matchups.py` (unpublished)."""
    from kairoskit.load import Season
    from kairoskit.models.matchups import Matchups
    from kairoskit.window import orient

    t = Season(real_cache).tracked
    frames = orient(t.tracking.filter("inPlay"), t.signs)
    out = Matchups(frames).assignments().collect()
    k = ["gameId", "period", "frameIdx", "playerId"]
    j = out.join(frames.select(*k, "guardingId").collect(), on=k).filter(
        pl.col("guardingId").is_not_null()
    )
    assert (j["assignedId"] == j["guardingId"]).mean() == pytest.approx(
        0.934, abs=0.001
    )
    assert (out["assignedId"] != out["primaryId"]).mean() == pytest.approx(
        0.030, abs=0.001
    )


@pytest.mark.dataset
def test_switches_and_double_teams_from_guarding(real_cache):
    """From `guardingId` over in-play frames of the ten games, given every frame: 4,167 switches
    (3.2 per guarded defender-minute; 3 more across back-to-back possessions by one team) and 2,334 double teams, 172 of them
    triples; a double lasts a median 0.84 s and 38% are under 0.5 s."""
    from kairoskit.load import Season
    from kairoskit.models.matchups import Matchups
    from kairoskit.window import orient

    t = Season(real_cache).tracked
    m = Matchups(orient(t.tracking, t.signs))  # both keep in-play frames themselves
    assert m.switches().collect().height == 4167
    d = m.double_teams().collect()
    assert d.height == 2334
    assert (d["defenders"].list.len() > 2).sum() == 172


def test_team_points_equal_the_final_score(real_cache):
    """Points from `shots` + `free_throws` reproduce `games` for all 20 team-games;
    possessions stay close to the box-score estimate (median 1.2 per team-game)."""
    from kairoskit.load import Season
    from kairoskit.teamstats import box_score

    s = Season(real_cache)
    box = box_score(s.tracked).join(s.games, on="gameId")
    final = (
        pl.when(pl.col("teamId") == pl.col("homeTeamId"))
        .then("homeScore")
        .otherwise("awayScore")
    )
    assert box.height == 2 * s.games.height
    assert (box["pts"] == box.select(final).to_series()).all()
    estimate = pl.col("fga") + 0.44 * pl.col("fta") - pl.col("orb") + pl.col("tov")
    assert box.select((pl.col("poss") - estimate).abs().median()).item() < 2


def test_the_built_cache_passes_its_checks(source, real_cache):
    from kairoskit.validate import check_cache

    report = check_cache(real_cache)
    assert report.ok, str(report)
    assert report.games == source.game_ids()


@pytest.mark.dataset
def test_the_shipped_gravity_baseline_is_calibrated(real_cache):
    """Over all ten games, gravity averages zero in every cell the CSV holds, and
    the CSV covers every attacker-frame but 257. Fails when the pressure constants,
    the zones or `drawn` change: rerun `sweep_gravity.py` (unpublished)."""
    from kairoskit.load import Season
    from kairoskit.models.matchups import Matchups
    from kairoskit.window import orient

    s = Season(real_cache)
    g = pl.concat(
        [
            Matchups(orient(s.game(i).tracking, s.game(i).signs)).gravity().collect()
            for i in s.game_ids
        ]
    )
    assert g.height == 1_880_505 and g["gravity"].null_count() == 257
    per_cell = (
        g.drop_nulls("gravity")
        .group_by("attackerZone", "ballZone", "onBall")
        .agg(pl.col("gravity").mean())
    )
    assert per_cell.height == 186
    assert per_cell["gravity"].abs().max() < 1e-4  # the CSV's 4 decimals


@pytest.mark.dataset
def test_phases_against_the_shipped_transition(real_cache):
    """A chance with any `transition` frame agrees with SkillCorner's flag on
    85.6% of 2,016 chances; 8.1% of frames are transition."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import orient

    s = Season(real_cache)
    p = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).phases().collect()
            for g in s.game_ids
        ]
    )
    assert p.height == 590_041
    assert (p["phase"] == "transition").mean() == pytest.approx(0.081, abs=0.001)
    shipped = s.tracked.events("chances").select(chanceId="id", shipped="transition")
    r = (
        p.drop_nulls("chanceId")
        .group_by("chanceId")
        .agg(ours=(pl.col("phase") == "transition").any())
        .join(shipped, on="chanceId")
    )
    assert r.height == 2016
    assert (r["ours"] == r["shipped"]).mean() == pytest.approx(0.856, abs=0.001)


@pytest.mark.dataset
def test_transitions_over_the_ten_games(real_cache):
    """1,555 possessions, 425 (27.3%) open by winning the race from the backcourt,
    over half court in a median 3.4 s; 78 of those are odd-man rushes. `raceWon` is the possession's
    first phase being `transition`, except where it opens on the last chance's
    rebound (`finish` wins)."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import orient

    s = Season(real_cache)
    plays = [Playbook(orient(s.game(g).tracking, s.game(g).signs)) for g in s.game_ids]
    t = pl.concat([p.transitions().collect() for p in plays])
    assert t.height == 1555
    won = t.filter("raceWon")
    assert won.height == 425
    assert won["toFrontcourt"].median() == pytest.approx(3.36)
    assert (won["advantage"] >= 1).sum() == 78
    first = (
        pl.concat([p.phases().collect() for p in plays])
        .sort("gameId", "period", "frameIdx")
        .group_by("possessionId", maintain_order=True)
        .agg(pl.col("phase").first())
        .join(t, on="possessionId")
        .filter(pl.col("phase") != "finish")
    )
    assert (first["raceWon"] == (first["phase"] == "transition")).all()


@pytest.mark.dataset
def test_sets_over_the_ten_games(real_cache):
    """1,851 half-court sets, a median 6.7 s; 19 chances hold two."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import FPS, orient

    s = Season(real_cache)
    sets = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).sets().collect()
            for g in s.game_ids
        ]
    )
    assert sets.height == 1851 and sets["setId"].is_unique().all()
    seconds = (sets["endFrame"] - sets["startFrame"] + 1) / FPS
    assert seconds.median() == pytest.approx(6.7, abs=0.05)
    assert (sets.group_by("chanceId").len()["len"] == 2).sum() == 19


@pytest.mark.dataset
def test_alignments_say_where_the_pick_happens(real_cache):
    """At the chosen constants: 35% of set time unstructured, and a pick inside
    a horns segment is in the middle 88% of the time."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import orient

    s = Season(real_cache)
    a = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).alignments().collect()
            for g in s.game_ids
        ]
    )
    frames = a["endFrame"] - a["startFrame"] + 1
    assert frames.filter(
        a["alignment"].is_null()
    ).sum() / frames.sum() == pytest.approx(0.35, abs=0.005)
    picks = (
        s.tracked.events("picks")
        .select(
            pl.col("gameId").cast(pl.Int32),
            pl.col("period").cast(pl.Int8),
            frameIdx=pl.col("startFrame").cast(pl.Int32),
            locationType="locationType",
        )
        .sort("frameIdx")
        .join_asof(
            a.drop_nulls("alignment").sort("startFrame"),
            left_on="frameIdx",
            right_on="startFrame",
            by=["gameId", "period"],
        )
        .filter(pl.col("frameIdx") <= pl.col("endFrame"))
    )
    horns = picks.filter(pl.col("alignment") == "horns")
    assert (horns["locationType"] == "middle").mean() == pytest.approx(0.88, abs=0.01)


@pytest.mark.dataset
def test_screeners_hold_interior_spots_and_handlers_the_perimeter(real_cache):
    """Over 873 picks inside a named segment, the screener's role is an elbow or
    block 44% of the time, the ball handler's 9%, against 31% for all attackers."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import orient

    s = Season(real_cache)
    games = [orient(s.game(g).tracking, s.game(g).signs) for g in s.game_ids]
    roles = pl.concat([Playbook(f).roles().collect() for f in games])
    segments = roles.select("gameId", "period", "setId", "startFrame").unique()
    ends = pl.concat([Playbook(f).alignments().collect() for f in games]).select(
        "setId", "startFrame", "endFrame"
    )
    picks = (
        s.tracked.events("picks")
        .select(
            pl.col("gameId").cast(pl.Int32),
            pl.col("period").cast(pl.Int8),
            frameIdx=pl.col("startFrame").cast(pl.Int32),
            screener=pl.col("screenerId").cast(pl.Int32),
            handler=pl.col("ballhandlerId").cast(pl.Int32),
        )
        .sort("frameIdx")
        .join_asof(
            segments.join(ends, on=["setId", "startFrame"]).sort("startFrame"),
            left_on="frameIdx",
            right_on="startFrame",
            by=["gameId", "period"],
        )
        .filter(pl.col("frameIdx") <= pl.col("endFrame"))
    )
    interior = pl.col("spot").str.contains("elbow|block")
    share = {
        who: picks.join(
            roles.select("setId", "startFrame", "playerId", "spot"),
            left_on=["setId", "startFrame", who],
            right_on=["setId", "startFrame", "playerId"],
        )
        .select(interior.mean())
        .item()
        for who in ("screener", "handler")
    }
    assert share["screener"] == pytest.approx(0.44, abs=0.01)
    assert share["handler"] == pytest.approx(0.09, abs=0.01)


@pytest.mark.dataset
def test_signatures_cover_every_set_with_a_labelled_frame(real_cache):
    """1,475 of 1,851 sets — a labelled frame and at least a second long — six
    paths each, a median 40 samples (8 s at 5 Hz)."""
    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook
    from kairoskit.window import orient

    s = Season(real_cache)
    sig = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).signatures().collect()
            for g in s.game_ids
        ]
    )
    per = sig.group_by("setId").agg(
        samples=pl.col("sample").n_unique(), slots=pl.col("slot").n_unique()
    )
    assert per.height == 1475 and (per["slots"] == 6).all()
    assert per["samples"].median() == 40


@pytest.mark.dataset
def test_a_sets_nearest_play_from_another_game_is_its_own_team_three_times_chance(
    real_cache,
):
    """Teams run their sets again: restricted to other games — so a team repeating
    itself within a game, or a game's own quirks, cannot count — a set's nearest
    is its own team's 4.8% of the time, against 1.6% by chance. Slot-by-slot
    matching scored exactly chance here."""
    import numpy as np

    from kairoskit.load import Season
    from kairoskit.models.playbook import Playbook, set_distances
    from kairoskit.window import orient

    s = Season(real_cache)
    sig = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).signatures().collect()
            for g in s.game_ids
        ]
    )
    d = set_distances(sig)
    assert d.height == 1475 * 1474 // 2
    meta = (
        sig.group_by("setId").agg(pl.col("offTeamId", "gameId").first()).sort("setId")
    )
    index = {x: i for i, x in enumerate(meta["setId"])}
    team, game = meta["offTeamId"].to_numpy(), meta["gameId"].to_numpy()
    square = np.full((len(meta), len(meta)), np.inf)
    i, j = (
        d["setId"].replace_strict(index).to_numpy(),
        d["otherId"].replace_strict(index).to_numpy(),
    )
    square[i, j] = square[j, i] = d["distance"].to_numpy()
    other = game[:, None] != game[None, :]
    nearest = np.where(other, square, np.inf).argmin(1)
    chance = ((team[:, None] == team[None, :]) & other).sum() / other.sum()
    assert (team[nearest] == team).mean() == pytest.approx(0.048, abs=0.003)
    assert chance == pytest.approx(0.016, abs=0.001)


@pytest.mark.dataset
def test_shot_pressure_matches_the_shipped_closest_defender(real_cache):
    """Tracking's closest defender at release is SkillCorner's `closestDefDist`
    on every shot whose location was not snapped to the three-point line, bar
    7 long heaves; the score is null only off-play releases."""
    from kairoskit.features import ShotFeatures
    from kairoskit.load import Tracked

    f = ShotFeatures(Tracked(cache=real_cache))
    p = f.pressure.join(
        f.shots.select(shotId="id", shipped="closestDefDist"), on="shotId"
    )
    assert p.height == f.shots.height == 1322
    exact = ((p["closestDist"] - p["shipped"]).abs() < 0.01).mean()
    assert exact == pytest.approx(0.935, abs=0.005)
    assert p["pressureMax"].null_count() == 18
    assert p["pressureMax"].is_between(0, 1).all()


@pytest.mark.dataset
def test_rim_help_is_decoded_wherever_matchups_are(real_cache):
    """Help at release is null only where `assignments` decodes nothing: someone
    outside the attacking half (mostly transition) or the release not in play."""
    from kairoskit.features import ShotFeatures
    from kairoskit.load import Tracked

    r = ShotFeatures(Tracked(cache=real_cache)).rim
    assert r.height == 1322
    assert r["rimHelp"].null_count() == 102
    assert r["rimDist"].null_count() == 0


def test_shot_kinematics_cover_every_shot(shot_features):
    """Velocity and acceleration end at the release and exist for every shot."""
    k = shot_features.kinematics
    assert k.height == shot_features.shots.height
    assert k.null_count().sum_horizontal().item() == 0
    assert k["closingSpeed"].median() > 0  # defenders close in


def test_shot_space_covers_every_shot(shot_features):
    """Team shapes and control at release exist for every shot."""
    sp = shot_features.space
    assert sp.height == shot_features.shots.height
    assert sp.null_count().sum_horizontal().item() == 0
    assert (
        sp["offHull"].median() > 2 * sp["defHull"].median()
    )  # attackers spread, defenders pack in


@pytest.mark.dataset
def test_shot_gravity_is_decoded_wherever_matchups_are(real_cache):
    """Gravity at release exists wherever `assignments` decodes the frame: the
    same 102 shots as `rim`'s help are null, the rest have every column."""
    from kairoskit.features import ShotFeatures
    from kairoskit.load import Tracked

    g = ShotFeatures(Tracked(cache=real_cache)).gravity
    assert g.height == 1322
    assert g.null_count().drop("shotId").row(0) == (102, 102, 102)


def test_shot_context_reads_only_actions_before_the_release(shot_features):
    """One row per shot; coverage `no pick` exactly where `hadPick` is false;
    passes counted are all caught by the release."""
    c = shot_features.context
    assert c.height == shot_features.shots.height
    assert ((c["pickCoverage"] == "no pick") == ~c["hadPick"]).all()
    assert (c["chanceSeconds"] >= 0).all() and (c["passesBefore"] >= 0).all()


@pytest.mark.dataset
def test_shot_structure_reads_the_frame_before_the_release(real_cache):
    """Phase and alignment for every shot, read the frame before the release, where
    the phase is not yet `finish` except after an earlier shot in the chance."""
    from kairoskit.features import ShotFeatures
    from kairoskit.load import Tracked

    st = ShotFeatures(Tracked(cache=real_cache)).structure
    assert st.height == st["shotId"].n_unique() == 1322
    phases = dict(st["phase"].value_counts().iter_rows())
    assert (
        phases["set"] == 878 and phases["transition"] == 45 and phases["finish"] == 19
    )
    assert (
        st["alignment"].null_count() == 0 and (st["alignment"] == "no set").sum() == 94
    )


@pytest.mark.dataset
def test_the_timeline_fixes_the_markings_that_point_minutes_away(real_cache):
    """12,785 events from 14 tables. 32 markings start minutes from their shipped
    possession and take both ids from their frame; every event's chance then lies
    in its possession."""
    from kairoskit.load import Tracked

    t = Tracked(cache=real_cache)
    tl = t.timeline
    assert tl.height == 12785
    shipped = pl.concat(
        [
            t.events(x).select("id", sp="possessionId")
            for x in (
                "off_ball_screens",
                "closeouts",
                "drives",
                "isolations",
                "passes",
                "shots",
                "rebounds",
                "free_throws",
            )
        ]
    )
    moved = tl.join(shipped, on="id").filter(pl.col("possessionId") != pl.col("sp"))
    assert moved.height == 32 and set(moved["type"].cast(str)) <= {
        "off_ball_screen",
        "closeout",
        "drive",
        "isolation",
    }
    chances = t.events("chances").select(chanceId="id", owner="possessionId")
    assert (
        tl.join(chances, on="chanceId")
        .filter(pl.col("owner") != pl.col("possessionId"))
        .height
        == 0
    )


def test_shot_sequences_agree_with_the_shot_features_at_the_release(shot_features):
    """One row per shot, in order; slot 0 is the shooter, with the same velocity
    `ShotFeatures` computes: the same backward-looking difference, built two ways."""
    import numpy as np

    from kairoskit.sequences import to_sequences

    seq = to_sequences(
        shot_features.handle, shot_features.shots, actor="shooterId", before=2.0
    )
    assert seq.event_ids.tolist() == shot_features.shots["id"].to_list()
    assert seq.mask[:, -1].all()
    shooter = (
        shot_features._defence.group_by("shotId")
        .agg(pl.col("svx", "svy", "sx", "sy").first())
        .join(
            pl.DataFrame({"shotId": seq.event_ids, "i": np.arange(len(seq.event_ids))}),
            on="shotId",
        )
        .sort("i")
    )
    assert shooter.height == len(seq.event_ids)
    np.testing.assert_allclose(
        seq.X[:, -1, 0, :2], shooter.select("sx", "sy").to_numpy(), atol=1e-4
    )
    moving = (
        shooter["svx"].to_numpy() != 0
    )  # ShotFeatures fills a missing velocity with 0
    np.testing.assert_allclose(
        seq.X[moving, -1, 0, 3:5],
        shooter.filter(moving).select("svx", "svy").to_numpy(),
        atol=1e-4,
    )

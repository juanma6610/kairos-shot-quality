"""Fixtures for the kairoskit suite.

Two worlds, deliberately kept apart:

* ``mini`` builds a miniature but schema-faithful source tree in ``tmp_path``.
  Unit tests run against it, need no dataset and are fast enough for CI.
* ``source`` points at the real 344 MB checkout and skips when it is absent.
  Anything using it must be marked ``@pytest.mark.integration``.
"""

import gzip
import json

import pytest

from kairoskit.paths import AGGREGATES, Cache, DataNotFoundError, Source
from kairoskit.paths import source as locate_source

HOME_TEAM, AWAY_TEAM = 1, 2
HOME_PLAYERS = {101: "9", 102: "7", 103: "5", 104: "12", 105: "21"}
AWAY_PLAYERS = {201: "4", 202: "11", 203: "6", 204: "8", 205: "33"}
GAME_IDS = (900001, 900002)
PERIODS = (1, 2)
LIVE_FRAMES = 8
DEAD_FRAMES = 2

#: Attack-normalised sign per (period, team). Opposite teams, flipped at half —
#: the convention `build_orientation` has to rediscover from the coordinates.
SIGNS = {(1, HOME_TEAM): 1, (1, AWAY_TEAM): -1, (2, HOME_TEAM): -1, (2, AWAY_TEAM): 1}


def _xy(player_id: int, frame: int) -> tuple[float, float]:
    """A deterministic, on-court position. Distinct per player and frame."""
    return (player_id % 100) + frame * 0.5 - 20.0, (player_id % 10) * 2.0 - 5.0


def _player(player_id: int, jersey: str, frame: int) -> dict:
    x, y = _xy(player_id, frame)
    return {
        "xyz": [x, y, 0.0],
        "speed": 4.0,
        "predError": 1.0,
        "jersey": jersey,
        "isDetected": 1,
        "playerId": player_id,
    }


def _frame(game_id: int, period: int, frame: int, *, live: bool) -> dict:
    row = {
        "frameIdx": frame,
        "wallClock": frame * 40,
        "gameClock": 600.0 - frame,
        "gameClockStopped": False,
        "period": period,
        "shotClock": 24.0 - frame,
        "ball": {
            "xyz": [1.0, 2.0, 4.0],
            "speed": 3.0,
            "isDetected": 0.0,
            "predError": -0.5,
        },
    }
    if not live:  # dead ball: both rosters empty
        return row | {"homePlayers": [], "awayPlayers": []}
    return row | {
        "homePlayers": [_player(p, j, frame) for p, j in HOME_PLAYERS.items()],
        "awayPlayers": [_player(p, j, frame) for p, j in AWAY_PLAYERS.items()],
    }


def _events(game_id: int) -> dict:
    """One shot and one pick per team per period, ids in SkillCorner's format.

    Shot ``location`` is the shooter's tracking (x, y) times the period sign,
    so `build_orientation` has something real to recover.
    """
    shots, picks, n = [], [], 0
    for period in PERIODS:
        for team, shooter in ((HOME_TEAM, 101), (AWAY_TEAM, 201)):
            frame = 3 if team == HOME_TEAM else 5
            sign = SIGNS[(period, team)]
            x, y = _xy(shooter, frame)
            shots.append(
                {
                    "id": f"shot-{game_id}-{period}-{n}",
                    "gameId": game_id,
                    "season": "2025-2026",
                    "period": period,
                    "chanceId": f"chance-{game_id}-{period}-{n}",
                    "possessionId": f"possession-{game_id}-{period}-{n}",
                    "startFrame": frame,
                    "endFrame": frame + 1,
                    "startWallClock": frame * 40,
                    "endWallClock": (frame + 1) * 40,
                    "startGameClock": 600.0 - frame,
                    "endGameClock": 599.0 - frame,
                    "location": [x * sign, y * sign],
                    "region": "rim",
                    "shotClock": 20.0,
                    "shooterId": shooter,
                    "offTeamId": team,
                    "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
                    # `outcome` is a Boolean in the delivered data, not the string
                    # "made" — a fixture that says otherwise lets the fast suite pass
                    # against a schema reality does not have. Varied independently of
                    # `fouled` so the two can be told apart.
                    "three": False,
                    "outcome": n < 2,
                    "fouled": n % 2 == 0,
                    "assisted": False,
                    "blocked": False,
                    "distance": 5.0,
                    "shotType": "layup",
                    "contested": False,
                    "closestDefId": 201 if team == HOME_TEAM else 101,
                    "closestDefDist": 3.0,
                    # `blocked` first, so `ShotFeatures.contest` has one to fold.
                    "contestLevel": ("blocked", "open", "plus", "average")[n],
                    "complexShotType": "layup",
                    "catchAndShoot": False,
                    "createdFromPaint": True,
                    "releaseTime": 0.4,
                    "dribblesBefore": 1,
                }
            )
            picks.append(
                {  # instantaneous: `frame`, no start/end
                    "id": f"pick-{game_id}-{period}-{n}",
                    "gameId": game_id,
                    "season": "2025-2026",
                    "period": period,
                    "chanceId": f"chance-{game_id}-{period}-{n}",
                    "possessionId": f"possession-{game_id}-{period}-{n}",
                    "gameClock": 600.0 - frame,
                    "frame": frame,
                    "wallClock": frame * 40,
                    "direct": True,
                    "location": [0.0, 0.0],
                    "region": "top",
                    "ballhandlerId": shooter,
                    "screenerId": shooter + 1,
                    "offTeamId": team,
                    "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
                }
            )
            n += 1
    # A span plus a third frame inside it, and one incomplete pass with no end.
    closeouts = [
        {
            "id": f"closeout-{game_id}-1-0",
            "gameId": game_id,
            "season": "2025-2026",
            "period": 1,
            "chanceId": f"chance-{game_id}-1-0",
            "possessionId": f"possession-{game_id}-1-0",
            "touchFrame": 4,
            "startFrame": 2,
            "endFrame": 6,
            "touchGameClock": 596.0,
            "startGameClock": 598.0,
            "endGameClock": 594.0,
            "ballhandlerId": 101,
            "ballhandlerDefId": 201,
            "offTeamId": HOME_TEAM,
            "defTeamId": AWAY_TEAM,
            "bhrAction": "shot",
        }
    ]
    passes = [
        {
            "id": f"pass-{game_id}-1-0",
            "gameId": game_id,
            "season": "2025-2026",
            "period": 1,
            "startFrame": 1,
            "endFrame": 4,
            "passerId": 101,
            "receiverId": 102,
            "complete": True,
            "offTeamId": HOME_TEAM,
            "defTeamId": AWAY_TEAM,
            "possessionId": f"possession-{game_id}-1-0",
            "chanceId": f"chance-{game_id}-1-0",
        },
        {
            "id": f"pass-{game_id}-1-1",
            "gameId": game_id,
            "season": "2025-2026",
            "period": 1,
            "startFrame": 2,
            "endFrame": None,
            "passerId": 102,
            "receiverId": None,
            "complete": False,
            "offTeamId": HOME_TEAM,
            "defTeamId": AWAY_TEAM,
            "possessionId": f"possession-{game_id}-1-0",
            "chanceId": f"chance-{game_id}-1-0",
        },
    ]
    # No frame column at all: a dimension table, one row per player per chance.
    chance_players = [
        {
            "id": f"chance_player-{game_id}-1-{i}",
            "gameId": game_id,
            "season": "2025-2026",
            "chanceId": f"chance-{game_id}-1-0",
            "possessionId": f"possession-{game_id}-1-0",
            "period": 1,
            "playerId": p,
            "offense": p in HOME_PLAYERS,
        }
        for i, p in enumerate([*HOME_PLAYERS, *AWAY_PLAYERS])
    ]

    # Possessions: contiguous within a period, `endFrame` == the next `startFrame`,
    # and deliberately not covering frames 0 and 7 — the real data leaves a period's
    # first and last live frames outside any possession, which is where
    # `_with_attacking_team` has to produce a null.
    possessions = [
        {
            "id": f"possession-{game_id}-{period}-{i}",
            "gameId": game_id,
            "season": "2025-2026",
            "period": period,
            "startFrame": start,
            "endFrame": end,
            "startGameClock": 600.0 - start,
            "endGameClock": 600.0 - end,
            "offTeamId": team,
            "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
            "ptsScored": 2,
        }
        for period in PERIODS
        for i, (start, end, team) in enumerate(((1, 4, HOME_TEAM), (4, 7, AWAY_TEAM)))
    ]

    # Chances, half-open like possessions but with a gap: home's 1-4 and away's
    # 5-7, so frame 4 (between them) and frames 0 and 7 have no chance.
    chances = [
        {
            "id": f"chance-{game_id}-{period}-{i}",
            "gameId": game_id,
            "season": "2025-2026",
            "period": period,
            "possessionId": f"possession-{game_id}-{period}-{i}",
            "startFrame": start,
            "endFrame": end,
            "offTeamId": team,
            "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
            "transition": i == 1,
        }
        for period in PERIODS
        for i, (start, end, team) in enumerate(((1, 4, HOME_TEAM), (5, 7, AWAY_TEAM)))
    ]

    # Touches inside the possessions: home's 101 holds frames 1-3 (guarded by 201),
    # away's 201 holds 5-6 (guarded by 101). Frame 4 is the ball in the air, frames
    # 0 and 7 lie outside any possession. `endFrame` is the last frame held.
    touches = [
        {
            "id": f"touch-{game_id}-{period}-{i}",
            "gameId": game_id,
            "season": "2025-2026",
            "period": period,
            "startFrame": start,
            "endFrame": end,
            "playerId": holder,
            "defenderId": defender,
            "offTeamId": team,
            "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
        }
        for period in PERIODS
        for i, (start, end, holder, defender, team) in enumerate(
            ((1, 3, 101, 201, HOME_TEAM), (5, 6, 201, 101, AWAY_TEAM))
        )
    ]

    # Matchups, closed spans. Home attacks 1-3: 201 guards 101 through frame 4 —
    # past the possession, so frame 4 (away attacking) must come back blank; 202
    # guards 102 on 1-2, then switches to 101 on 2-3, the switch winning frame 2.
    # Away attacks 4-6: 101 guards 201. Frames 0 and 7 have no matchup.
    matchups = [
        {
            "id": f"matchup-{game_id}-{period}-{i}",
            "gameId": game_id,
            "season": "2025-2026",
            "period": period,
            "chanceId": f"chance-{game_id}-{period}-0",
            "possessionId": f"possession-{game_id}-{period}-0",
            "startFrame": start,
            "endFrame": end,
            "defPlayerId": defender,
            "offPlayerId": attacker,
        }
        for period in PERIODS
        for i, (start, end, defender, attacker) in enumerate(
            ((1, 4, 201, 101), (1, 2, 202, 102), (2, 3, 202, 101), (4, 6, 101, 201))
        )
    ]

    # The box score around the shots: home's period-1 basket is an and-one (fouled
    # by 201, free throw made), away's period-2 miss is rebounded by home, and away
    # turns it over once. Points: home 2 + 1, away 2 — the `matches.json` score.
    def instant(kind: str, frame: int, team: int, **row) -> dict:
        return {
            "id": f"{kind}-{game_id}-1-0",
            "gameId": game_id,
            "season": "2025-2026",
            "period": 1,
            "frame": frame,
            "offTeamId": team,
            "possessionId": f"possession-{game_id}-1-0",
            "chanceId": f"chance-{game_id}-1-0",
            "defTeamId": AWAY_TEAM if team == HOME_TEAM else HOME_TEAM,
            **row,
        }

    box = {
        "free_throws": [
            instant("free_throw", 4, HOME_TEAM, shooterId=101, outcome=True)
        ],
        "fouls": [
            instant(
                "foul",
                3,
                HOME_TEAM,
                foulerId=201,
                fouledId=101,
                foulerTeamId=AWAY_TEAM,
                fouledTeamId=HOME_TEAM,
                shooting=True,
            )
        ],
        "rebounds": [
            instant(
                "rebound",
                6,
                AWAY_TEAM,
                teamId=HOME_TEAM,
                rebounderId=101,
                defensive=True,
                rebounded=True,
                fgReb=True,
            )
        ],
        "turnovers": [
            instant(
                "turnover",
                6,
                AWAY_TEAM,
                turnedOverId=201,
                stealerId=101,
                teamId=AWAY_TEAM,
                teamTo=False,
            )
        ],
    }

    return {
        "shots": shots,
        "picks": picks,
        "closeouts": closeouts,
        "touches": touches,
        "matchups": matchups,
        **box,
        "passes": passes,
        "chance_players": chance_players,
        "possessions": possessions,
        "chances": chances,
        "timeouts": [],
    }  # empty table on purpose


def _game_data(game_id: int) -> dict:
    def team(team_id: int, name: str, players: dict[int, str]) -> dict:
        return {
            "teamId": team_id,
            "teamName": name,
            "players": [
                {"playerId": p, "firstName": f"P{p}", "lastName": "Test", "jersey": j}
                for p, j in players.items()
            ],
        }

    return {
        "gameId": game_id,
        "date": "2026-02-08T17:00:00Z",
        "competitionEditionId": 211,
        "competitionId": 8,
        "competitionName": "Liga ACB",
        "seasonId": 51,
        "seasonName": "2025-2026",
        "homeTeam": team(HOME_TEAM, "Home BC", HOME_PLAYERS),
        "awayTeam": team(AWAY_TEAM, "Away BC", AWAY_PLAYERS),
    }


@pytest.fixture(scope="session")
def mini(tmp_path_factory) -> Source:
    """A miniature source checkout: two games, two periods, four players."""
    root = tmp_path_factory.mktemp("mini-source")
    data = root / "data"
    (data / "aggregates").mkdir(parents=True)

    for game_id in GAME_IDS:
        d = data / "matches" / str(game_id)
        d.mkdir(parents=True)
        with gzip.open(d / f"{game_id}_tracking_data.jsonl.gz", "wt") as fh:
            for period in PERIODS:
                for frame in range(LIVE_FRAMES + DEAD_FRAMES):
                    live = frame < LIVE_FRAMES
                    fh.write(
                        json.dumps(_frame(game_id, period, frame, live=live)) + "\n"
                    )
        (d / f"{game_id}_dynamic_events.json").write_text(json.dumps(_events(game_id)))
        (d / f"{game_id}_game_data.json").write_text(json.dumps(_game_data(game_id)))

    data.joinpath("matches.json").write_text(
        json.dumps(
            [
                {
                    "id": game_id,
                    "date_time": "2025-10-11T19:00:00Z",
                    "home_team": {"id": HOME_TEAM, "name": "Home BC"},
                    "away_team": {"id": AWAY_TEAM, "name": "Away BC"},
                    "home_score": 3,
                    "away_score": 2,
                    "competition_id": 8,
                    "competition_name": "Liga ACB",
                    "season_id": 51,
                    "competition_edition_id": 211,
                    "season": "2025-2026",
                    "status": "closed",
                }
                for game_id in GAME_IDS
            ]
        )
    )

    # One untracked player (303) so `tracked` has both values to distinguish.
    for kind in AGGREGATES:
        data.joinpath("aggregates", f"acb_{kind}aggregates_20252026.csv").write_text(
            "player_id,player_name,team_id,team_name,attempts\n"
            "101,P101 Test,1,Home BC,10\n"
            "303,P303 Bench,1,Home BC,4\n"
        )

    data.joinpath("player_id_aliases.csv").write_text(
        "player_id,player_name,canonical_player_id,canonical_player_name,acb_player_id\n"
        "102,P102 Test,101,P101 Test,20202039\n"
    )

    return Source(root)


@pytest.fixture(scope="session")
def mini_cache(mini, tmp_path_factory) -> Cache:
    """`mini`, converted once for the whole session."""
    from kairoskit.convert import convert

    cache = Cache(tmp_path_factory.mktemp("mini-cache"))
    convert(mini, cache)
    return cache


@pytest.fixture(scope="session")
def source() -> Source:
    """The real checkout. Skips the test when it is not on disk."""
    try:
        return locate_source()
    except DataNotFoundError as exc:
        pytest.skip(f"real dataset not available: {exc}")

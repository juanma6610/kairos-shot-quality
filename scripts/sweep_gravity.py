"""Build the expected-pressure baseline for `kairoskit.models.matchups.Matchups.gravity`.

    uv run python scripts/sweep_gravity.py

The mean pressure an attacker draws (`_drawn_pressure`'s `drawn`) per court zone
of the attacker and of the ball, on and off the ball, over every tracked game.
Written to `src/kairoskit/models/expected_pressure.csv`, which ships with the
package: users never rebuild it. Rerun when the pressure constants, the court
zones or how `drawn` is counted change.
"""

from importlib.resources import files

import polars as pl

from kairoskit.load import season
from kairoskit.models.matchups import Matchups
from kairoskit.window import orient

OUT = files("kairoskit.models") / "expected_pressure.csv"
#: Cells with less play than this are left out, so `gravity` is null there rather
#: than measured against a handful of frames: 5 s. Drops 9 of 195 cells, 257 of
#: 1,880,505 attacker-frames, nearly all with the ball in the backcourt.
MIN_FRAMES = 125


def main() -> None:
    s = season()
    # One game at a time: all ten at once hold 25 pressure rows per frame in memory.
    drawn = pl.concat(
        [
            Matchups(orient(s.game(g).tracking, s.game(g).signs))._drawn_pressure()
            for g in s.game_ids
        ]
    )
    expected = (
        drawn.group_by("attackerZone", "ballZone", "onBall")
        .agg(expectedPressure=pl.col("drawn").mean(), frames=pl.len())
        .filter(pl.col("frames") >= MIN_FRAMES)
        .sort("attackerZone", "ballZone", "onBall")
    )
    expected.write_csv(OUT, float_precision=4)
    print(f"{expected.height} cells over {drawn.height:,} attacker-frames -> {OUT}")
    print(expected["frames"].describe())


if __name__ == "__main__":
    main()

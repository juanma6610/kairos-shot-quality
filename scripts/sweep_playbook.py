"""Choose LOOSE_FIT, FIT_SIGMA, STAY_RATE, PRIMARY_WINDOW and OFF_PRIMARY_COST for
`kairoskit.models.playbook.Playbook.alignments`.

    uv run python scripts/sweep_playbook.py

There is no ground truth for alignments, so each setting is judged on what it
does, not on agreement:

segments
    how many, how long, share of set time unstructured, how many sets change
    alignment at all, A -> B -> A swaps (a segment that returns to the label
    before it) and inner segments under 1 s.
picks
    whether the alignment a pick happens in says where the pick happens:
    Cramer's V between the segment's alignment and the shipped
    `picks.locationType` (middle / wing / stepUp), over picks inside a labelled
    segment, and the share of horns picks in the middle against the rest.

Last, why FIT_SIGMA is fitted rather than measured: the spread of attackers
about their paired spot in stable segments, and how long that offset persists
(the residuals' integrated autocorrelation time). Widening the spread for
persistence, as `Matchups`' GUARD_SIGMA does, gives a sigma that merges every
change.
"""

import numpy as np
import polars as pl

from kairoskit.court import spots
from kairoskit.load import season
from kairoskit.models.model import best_pairing
from kairoskit.models.playbook import (
    ALIGNMENTS,
    FIT_SIGMA,
    LOOSE_FIT,
    STAY_RATE,
    TEMPLATES,
    Playbook,
)
from kairoskit.window import FPS, orient

SIGMAS = (5.0, 8.0, 12.0, 16.0)
STAYS = (0.998, 0.999, 0.9995)
WINDOWS = (1.0, 2.0, 3.0)
COSTS = (0.0, 4.0, 8.0, 16.0)
FITS = (8.0, 9.0, 10.0, 12.0)


def cramers_v(a: pl.Series, b: pl.Series) -> float:
    t = (
        pl.DataFrame({"a": a, "b": b})
        .group_by("a", "b")
        .len()
        .pivot("b", index="a", values="len")
        .fill_null(0)
    )
    m = t.drop("a").to_numpy().astype(float)
    expected = m.sum(1, keepdims=True) * m.sum(0, keepdims=True) / m.sum()
    chi2 = ((m - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / m.sum() / (min(m.shape) - 1)))


def report(label: str, a: pl.DataFrame, picks: pl.DataFrame) -> None:
    a = a.sort("setId", "startFrame").with_columns(
        prev=pl.col("alignment").shift().over("setId"),
        nxt=pl.col("alignment").shift(-1).over("setId"),
    )
    frames = a["endFrame"] - a["startFrame"] + 1
    per_set = a.group_by("setId").agg(
        n=pl.len(), named=pl.col("alignment").drop_nulls().n_unique()
    )
    unstructured = frames.filter(a["alignment"].is_null()).sum() / frames.sum()
    swaps = a.filter(
        pl.col("prev").is_not_null(), pl.col("prev") == pl.col("nxt")
    ).height
    inner = a.filter(pl.col("prev").is_not_null(), pl.col("nxt").is_not_null())
    short = ((inner["endFrame"] - inner["startFrame"] + 1) < FPS).mean()
    p = (
        picks.sort("frameIdx")
        .join_asof(
            a.drop_nulls("alignment")
            .sort("startFrame")
            .select("gameId", "period", "startFrame", "endFrame", "alignment"),
            left_on="frameIdx",
            right_on="startFrame",
            by=["gameId", "period"],
        )
        .filter(pl.col("frameIdx") <= pl.col("endFrame"))
    )
    mid = dict(
        p.group_by(horns=pl.col("alignment") == "horns")
        .agg((pl.col("locationType") == "middle").mean())
        .iter_rows()
    )
    print(
        f"{label:22s} | {a.height:6d} {per_set['n'].median():5.0f} {(frames / FPS).median():6.1f}s "
        f"{unstructured:7.0%} {(per_set['named'] > 1).mean():7.0%} {swaps:6d} {short:6.0%} | {p.height:5d} "
        f"{cramers_v(p['alignment'], p['locationType']):5.3f}  "
        f"{mid.get(True, float('nan')):.0%} / {mid.get(False, float('nan')):.0%}"
    )


def spread_and_persistence(
    games: list[pl.LazyFrame], min_seconds: float = 2.0, max_lag: int = 125
) -> tuple[float, float, int]:
    """Per-axis spread (ft) of attackers about their spot in named segments of at
    least `min_seconds`, one pairing per segment; the integrated autocorrelation
    time of those offsets (frames, summed while above 0.05); and the segments."""
    at = spots()
    points = np.array([[at[n] for n in names] for names in TEMPLATES.values()])
    offsets = []
    for f in games:
        p = Playbook(f)
        keys = p._frame_keys()
        att = (
            f.filter("inPlay", pl.col("teamId") == pl.col("offTeamId"))
            .select(*keys, "playerId", "x", "y")
            .filter(pl.len().over(keys) == 5)
            .sort(*keys, "playerId")
            .collect()
        )
        segments = (
            p.alignments()
            .collect()
            .drop_nulls("alignment")
            .filter(pl.col("endFrame") - pl.col("startFrame") + 1 >= min_seconds * FPS)
        )
        for r in segments.iter_rows(named=True):
            xy = (
                att.filter(
                    pl.col("gameId") == r["gameId"],
                    pl.col("period") == r["period"],
                    pl.col("frameIdx").is_between(r["startFrame"], r["endFrame"]),
                )
                .select("x", "y")
                .to_numpy()
                .reshape(-1, 5, 2)
            )
            spot = points[ALIGNMENTS.index(r["alignment"])] * (
                1,
                -1 if r["mirrored"] else 1,
            )
            # one pairing for the whole segment, so each player keeps their spot
            _, pair = best_pairing(
                ((xy[:, :, None] - spot[None, None]) ** 2).sum(-1).sum(0)
            )
            offsets.append(xy - spot[pair][None])
    spread = float(
        np.sqrt(np.mean(np.concatenate([o.reshape(-1, 2) for o in offsets]) ** 2))
    )
    num, den = np.zeros(max_lag + 1), np.zeros(max_lag + 1)
    for o in offsets:
        z = o - o.mean(0)
        for lag in range(min(max_lag + 1, len(z))):
            num[lag] += (z[lag:] * z[: len(z) - lag]).sum()
            den[lag] += len(z) - lag
    acf = (num / den) / (num[0] / den[0])
    cut = int(np.argmax(acf < 0.05)) if (acf < 0.05).any() else max_lag
    return spread, float(1 + 2 * acf[1:cut].sum()), len(offsets)


def main() -> None:
    s = season()
    games = [orient(s.game(g).tracking, s.game(g).signs) for g in s.game_ids]
    picks = s.tracked.events("picks").select(
        pl.col("gameId").cast(pl.Int32),
        pl.col("period").cast(pl.Int8),
        frameIdx=pl.col("startFrame").cast(pl.Int32),
        locationType="locationType",
    )
    header = (
        f"{'':22s} | {'segs':>6s} {'/set':>5s} {'seg p50':>7s} {'unstr':>7s} {'change':>7s} "
        f"{'A-B-A':>6s} {'<1s':>6s} | {'picks':>5s} {'V':>5s}  horns middle / others"
    )

    def run(label: str, **params) -> None:
        swept = type("Swept", (Playbook,), params)
        report(
            label, pl.concat([swept(f).alignments().collect() for f in games]), picks
        )

    print(
        f"FIT_SIGMA x STAY_RATE, one pass (no off-primary cost), fit {LOOSE_FIT:.0f} ft"
    )
    print(header)
    for sigma in SIGMAS:
        for stay in STAYS:
            run(
                f"sigma {sigma:.0f} stay {stay}",
                fit_sigma=sigma,
                stay_rate=stay,
                off_primary_cost=0.0,
            )

    print(
        f"\nPRIMARY_WINDOW x OFF_PRIMARY_COST at sigma {FIT_SIGMA:.0f}, stay {STAY_RATE}"
    )
    print(header)
    for window in WINDOWS:
        for cost in COSTS:
            run(
                f"window {window:.0f}s off {cost:.0f}/s",
                primary_window=window,
                off_primary_cost=cost,
            )

    print("\nLOOSE_FIT, the rest as chosen")
    print(header)
    for fit in FITS:
        run(f"fit {fit:.0f} ft", loose_fit=fit)

    spread, tau, n = spread_and_persistence(games)
    print(
        f"\nFIT_SIGMA, measured: {n} segments of 2 s or more; spread {spread:.1f} ft per axis, "
        f"offsets persist {tau:.0f} frames ({tau / FPS:.1f} s); widened as GUARD_SIGMA is, "
        f"sigma would be {spread * tau**0.5:.0f} ft"
    )


if __name__ == "__main__":
    main()

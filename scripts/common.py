"""What every section shares: points, zones, player ids, possession resampling and the figure panels.

The analysis is split by the README's four questions (`quality`, `creation`, `selection`, `making`); each
module computes, `submission.ipynb` presents.
"""

import io
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from PIL import Image
from skillcornerviz.utils import skillcorner_colors

from kairoskit.load import Season

#: Where the README figures live.
FIGURES = Path(__file__).resolve().parents[1] / "app" / "assets" / "figures"
#: Points an attempt is worth.
POINTS = pl.when("three").then(3).otherwise(2)
#: Attempts SkillCorner gave a `shotQuality`.
HAS_QUALITY = pl.col("shotQuality").is_not_null()
#: Shot types finished at the rim.
RIM_TYPES = ["layup", "dunk", "tip", "lob"]
INK = skillcorner_colors.primary_colors_hex_codes["PITCH SHADOW"]
GREEN = skillcorner_colors.primary_colors_hex_codes["PHYSICAL PITCH"]
GREY = skillcorner_colors.primary_colors_hex_codes["INNOVATION"]
RED = skillcorner_colors.red_hex_codes["80% TINT HEX"]
#: Text sizes for the notebook's matplotlib figures, drawn at notebook width (about 10 in) so nothing is scaled down.
READABLE = {
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
}


# ------------------------------------------------------------------ players and zones


def canonical(s: Season, name: str = "playerId") -> pl.DataFrame:
    """Each player id (column `name`) with `pid`, the canonical id its aliases share."""
    return s.players.select(
        pl.col("playerId").alias(name), pid=pl.coalesce("canonicalId", "playerId")
    )


def per_player(s: Season, table: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """An aggregates table summed per player: per-team rows added up, `total` rows (traded players' season
    totals) skipped, aliases merged onto `pid`. Sorted by `pid`, so seeded draws over players repeat."""
    return (
        table.filter(pl.col("team_name") != "total")
        .join(canonical(s, "player_id"), on="player_id", how="left")
        .with_columns(pid=pl.coalesce("pid", "player_id"))
        .group_by("pid")
        .agg(pl.col(columns).sum())
        .sort("pid")
    )


def zone() -> pl.Expr:
    """The season aggregates' zone of each shot, from its shipped `region`."""
    region = pl.col("region")
    return (
        pl.when(region.is_null())
        .then(pl.lit("other"))
        .when(region == "ra")
        .then(pl.lit("restricted_area"))
        .when(region == "key")
        .then(pl.lit("paint_non_ra"))
        .when(region.is_in(["far", "backcourt"]))
        .then(region)
        .when(region.str.contains("corner three"))
        .then(pl.lit("corner_3"))
        .when(region.str.contains("three"))
        .then(pl.lit("above_break_3"))
        .otherwise(pl.lit("mid_range"))
    )


# ------------------------------------------------------------------ intervals, resampling whole possessions


def resample(n: int, draws: int, seed: int = 0) -> np.ndarray:
    """`draws` x `n` bootstrap counts: how often each of `n` possessions is drawn, each draw `n` times."""
    rng = np.random.default_rng(seed)
    return np.stack(
        [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]
    )


def _weights(df: pl.DataFrame, draws: int, seed: int) -> np.ndarray:
    """`draws` x rows: each row's weight in each draw, its possession's count."""
    possessions, index = np.unique(df["possessionId"].to_numpy(), return_inverse=True)
    return resample(len(possessions), draws, seed)[:, index].astype(float)


def bootstrap(
    df: pl.DataFrame, by: str | None, columns: list[str], draws: int = 1000
) -> pl.DataFrame:
    """Per group of `by` (None: all rows), `shots` and the mean of each column with its 90% interval
    (`<column>Lo`, `<column>Hi`), resampling whole possessions."""
    w = _weights(df, draws, 0)
    groups = df[by].to_numpy() if by else np.zeros(df.height)
    rows = []
    for g in np.unique(groups):
        mask = groups == g
        row: dict = ({by: g} if by else {}) | {"shots": int(mask.sum())}
        for c in columns:
            v = df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()[mask]
            ok = ~np.isnan(v)
            wm = w[:, mask][:, ok]
            means = (wm @ v[ok]) / np.maximum(wm.sum(axis=1), 1)
            row[c] = float(v[ok].mean())
            row[f"{c}Lo"], row[f"{c}Hi"] = (
                float(x) for x in np.quantile(means, [0.05, 0.95])
            )
        rows.append(row)
    return pl.DataFrame(rows)


def gap(
    df: pl.DataFrame, column: str, a: pl.Expr, b: pl.Expr, draws: int = 1000
) -> tuple[float, float, float]:
    """Mean of `column` where `a` minus where `b`, with its 90% interval: both means from the same
    resampled possessions."""
    v = df[column].cast(pl.Float64).to_numpy()
    in_a, in_b = (df.select(e.alias("m"))["m"].to_numpy() for e in (a, b))
    w = _weights(df, draws, 0)
    diffs = (w[:, in_a] @ v[in_a]) / w[:, in_a].sum(axis=1) - (
        w[:, in_b] @ v[in_b]
    ) / w[:, in_b].sum(axis=1)
    lo, hi = np.quantile(diffs, [0.05, 0.95])
    return float(v[in_a].mean() - v[in_b].mean()), float(lo), float(hi)


# ------------------------------------------------------------------ figure panels (skillcornerviz)


@contextmanager
def no_show():
    """skillcornerviz calls `plt.show()` itself, which in a notebook would display every panel on its own;
    keep it quiet while a panel is drawn."""
    show, plt.show = plt.show, lambda *a, **k: None
    try:
        yield
    finally:
        plt.show = show


def to_image(fig) -> Image.Image:
    """A matplotlib figure as an RGB image at the README's resolution, closed afterwards."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def interval_dots(
    ax, labels: list[str], values, lo, hi, colors: list[str], fmt: str = "{:+.0f}"
) -> None:
    """One row per label, top to bottom: the estimate as a dot, its interval as a line, the value printed past
    the interval. Dots, not bars, so the axis need not start at zero."""
    y = list(range(len(labels)))[::-1]
    ax.hlines(y, lo, hi, colors=colors, linewidth=2)
    ax.scatter(
        values, y, s=80, color=colors, edgecolor="white", linewidth=1.5, zorder=3
    )
    span = max(hi) - min(lo)
    for yi, v, h in zip(y, values, hi):
        ax.text(h + 0.04 * span, yi, fmt.format(v), va="center", color=INK)
    ax.set_yticks(y, labels, color=INK)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.set_xlim(min(lo) - 0.1 * span, max(hi) + 0.25 * span)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.spines[["top", "right", "left"]].set_visible(False)

"""Draw the ten most similar half-court sets, to inspect `Playbook` retrieval by eye.

    uv run python scripts/similar_sets.py                 # the tightest group in the data
    uv run python scripts/similar_sets.py set-114086-1-10613   # a set and its nine nearest

The tightest group is the set whose nine nearest sets (`set_distances`) are
closest on average, and those nine. One half court per set: the five attackers'
paths coloured by role slot, the ball dashed, a dot where each path starts. The
title says where to find the set on film. Writes `figures/similar_sets.png`.

Also prints, for a few cluster counts, how the `clusters` families look.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import silhouette_score

from kairoskit.load import season
from kairoskit.models.playbook import TEMPLATES, Playbook, clusters, set_distances
from kairoskit.viz import court
from kairoskit.window import orient

#: Role slots 0-4 in the reference palette's fixed categorical order; the ball is
#: neutral ink, dashed, not a sixth hue.
SLOT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
BALL_COLOR, INK, MUTED = "#52514e", "#0b0b0b", "#52514e"
OUT = Path("figures/similar_sets.png")


def clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def main() -> None:
    s = season()
    sig = pl.concat(
        [
            Playbook(orient(s.game(g).tracking, s.game(g).signs)).signatures().collect()
            for g in s.game_ids
        ]
    )
    d = set_distances(sig)
    ids = sig["setId"].unique().sort().to_list()
    index = {sid: i for i, sid in enumerate(ids)}
    square = np.zeros((len(ids), len(ids)))
    i, j = (
        d["setId"].replace_strict(index).to_numpy(),
        d["otherId"].replace_strict(index).to_numpy(),
    )
    square[i, j] = square[j, i] = d["distance"].to_numpy()
    np.fill_diagonal(square, np.inf)

    if len(sys.argv) > 1:
        anchor = index[sys.argv[1]]
    else:
        anchor = int(np.sort(square, 1)[:, :9].mean(1).argmin())
    group = [anchor, *np.argsort(square[anchor])[:9]]
    distance = [0.0, *np.sort(square[anchor])[:9]]

    teams = sig.group_by("setId").agg(pl.col("offTeamId").first())
    team_of = dict(teams.iter_rows())
    same = np.mean([team_of[ids[g]] == team_of[ids[anchor]] for g in group[1:]])
    print(
        f"group around {ids[anchor]}: mean distance {np.mean(distance[1:]):.1f} ft, "
        f"{same:.0%} of the nine from the same team"
    )

    fig, axes = plt.subplots(2, 5, figsize=(20, 9), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, g, dist in zip(axes.ravel(), group, distance, strict=True):
        one = sig.filter(pl.col("setId") == ids[g]).sort("sample")
        head = one.row(0, named=True)
        court(ax, half=True)
        names = TEMPLATES[head["alignment"]]
        for slot in range(6):
            path = one.filter(pl.col("slot") == slot)
            x, y = path["x"].to_numpy(), path["y"].to_numpy()
            if slot == 5:
                ax.plot(x, y, color=BALL_COLOR, lw=1.2, ls=(0, (3, 2)), zorder=3)
                continue
            ax.plot(
                x, y, color=SLOT_COLORS[slot], lw=2, solid_capstyle="round", zorder=4
            )
            ax.scatter(
                x[:1],
                y[:1],
                s=40,
                color=SLOT_COLORS[slot],
                edgecolor="#fcfcfb",
                lw=1.5,
                zorder=5,
            )
            ax.annotate(
                names[slot],
                (x[-1], y[-1]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=7,
                color=MUTED,
                zorder=6,
            )
        seconds = (one["sample"].max() + 1) / 5
        label = "query" if g == anchor else f"{dist:.1f} ft"
        ax.set_title(
            f"{label} · {head['alignment']} · {seconds:.0f} s\n"
            f"game {head['gameId']} Q{head['period']} {clock(head['gameClock'])} · "
            f"team {head['offTeamId']}",
            fontsize=9,
            color=INK,
            loc="left",
        )
    handles = [
        plt.Line2D([], [], color=c, lw=2, label=f"slot {k}")
        for k, c in enumerate(SLOT_COLORS)
    ]
    handles.append(
        plt.Line2D([], [], color=BALL_COLOR, lw=1.2, ls=(0, (3, 2)), label="ball")
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    fig.suptitle(
        "The ten most similar sets — a dot marks where each path starts; each set's slots are "
        "named by its own alignment, and mirrored sets are shown on the template's side",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, facecolor=fig.get_facecolor())
    print(f"wrote {OUT}")

    print(
        "\nclusters: n, silhouette, largest / smallest family, same-team share within families"
    )
    for n in (8, 12, 20):
        c = clusters(sig, n)
        score = silhouette_score(
            np.where(np.isinf(square), 0, square),
            c.sort(pl.col("setId").replace_strict(index))["cluster"].to_numpy(),
            metric="precomputed",
        )
        sizes = c.group_by("cluster").len()["len"]
        team = c.group_by("cluster").agg(
            (pl.col("offTeamId").mode().first() == pl.col("offTeamId")).mean()
        )
        print(
            f"  n {n:2d}: silhouette {score:.3f}, sizes {sizes.max()} / {sizes.min()}, "
            f"same team as the family's commonest {team['offTeamId'].mean():.0%}"
        )


if __name__ == "__main__":
    main()

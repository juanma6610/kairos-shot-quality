"""Compare cost functions for who-guards-whom against SkillCorner's `guardingId`.

    uv run python scripts/sweep_matchups.py

Franks et al. (2015), "Characterizing the spatial structure of defensive skill in
professional basketball", put a defender guarding attacker k near
mu_k = g_o * O_k + g_b * B + g_h * H, a convex mix of the attacker, the ball and
the hoop, with g_o + g_b + g_h = 1; pairing defender j with k costs |D_j - mu_k|^2.
Each cost is scored frame by frame — per-defender argmin, which allows double
teams as the paper does, and Hungarian, one-to-one — then the paper's HMM is
built up step by step to the model `Matchups.assignments` ships, whose constants
(GUARD_SIGMA's sqrt(tau), OFF_PRIMARY_COST, SWITCH_WINDOW) the last grid chooses.

`guardingId` is SkillCorner's own model, not ground truth: the table reports
agreement, not accuracy. Known pairings make the paper's EM unnecessary: its
M-step with the shipped pairs as weights is one constrained least squares,
D - H = g_o (O - H) + g_b (B - H). Weights are fitted on alternate games and
every row is scored on the others.

The ball is never detected, so B comes two ways: `ball`, SkillCorner's
extrapolated ball, and `handler`, the ball handler's tracked position where
there is one, the ball otherwise.

Frames are the paper's: in play, all ten players in the attacking half — nobody
is guarding yet during the bring-up — five a side.
"""

import numpy as np
import polars as pl
from scipy.optimize import linear_sum_assignment

from kairoskit.court import FIBA
from kairoskit.load import season
from kairoskit.window import FPS, orient

FRAME = ["gameId", "period", "frameIdx"]
HOOP = np.array([FIBA.hoop_x, FIBA.hoop_y])
PAPER = (0.62, 0.11, 0.27)  # Franks et al., NBA, +/-0.02


def load() -> dict[str, np.ndarray]:
    """Half-court frames as arrays, one row per frame, defenders and attackers by id."""
    t = season().tracked
    frames = (
        orient(t.tracking.filter("inPlay"), t.signs)
        .select(
            *FRAME,
            "playerId",
            "teamId",
            "offTeamId",
            "x",
            "y",
            "guardingId",
            "ballHandlerId",
            "ballX",
            "ballY",
        )
        .with_columns(attack=pl.col("teamId") == pl.col("offTeamId"))
        .filter(
            (pl.col("x").max() < 0).over(FRAME),
            pl.len().over(FRAME) == 10,
            pl.col("attack").sum().over(FRAME) == 5,
            pl.col("ballX").is_not_null(),
        )
        .collect()
    )
    handler = frames.filter(pl.col("playerId") == pl.col("ballHandlerId")).select(
        *FRAME, hx="x", hy="y"
    )
    frames = (
        frames.join(handler, on=FRAME, how="left")
        .with_columns(
            pl.col("guardingId", "ballHandlerId").fill_null(-1),
            hx=pl.coalesce("hx", "ballX"),
            hy=pl.coalesce("hy", "ballY"),
        )
        .sort(*FRAME, "attack", "playerId")
    )  # defenders first, then attackers
    n = len(frames) // 10
    x, y, pid, guarding = (
        frames[c].to_numpy().reshape(n, 10)
        for c in ("x", "y", "playerId", "guardingId")
    )
    first = frames[::10]
    d = {
        "D": np.stack([x[:, :5], y[:, :5]], -1),
        "O": np.stack([x[:, 5:], y[:, 5:]], -1),
        "ball": first.select("ballX", "ballY").to_numpy(),
        "handler": first.select("hx", "hy").to_numpy(),
        "defIds": pid[:, :5],
        "attIds": pid[:, 5:],
        "guarding": guarding[:, :5],
        "handlerId": first["ballHandlerId"].to_numpy(),
        **{c: first[c].to_numpy() for c in FRAME},
    }
    # The shipped attacker as an index into `attIds`; -1 where unknown or off court.
    match = d["attIds"][:, None, :] == d["guarding"][:, :, None]
    d["target"] = np.where(match.any(-1), match.argmax(-1), -1)
    return d


def take(d: dict[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[rows] for k, v in d.items()}


def fit(d: dict[str, np.ndarray], ball: str | None) -> tuple[float, float, float]:
    """Weights by least squares on the shipped pairs, summing to one."""
    f, j = np.nonzero(d["target"] >= 0)
    k = d["target"][f, j]
    cols = [(d["O"][f, k] - HOOP).ravel()]
    if ball:
        cols.append((d[ball][f] - HOOP).ravel())
    g = np.linalg.lstsq(
        np.column_stack(cols), (d["D"][f, j] - HOOP).ravel(), rcond=None
    )[0]
    g_o, g_b = g[0], (g[1] if ball else 0.0)
    return float(g_o), float(g_b), float(1 - g_o - g_b)


def cost(
    d: dict[str, np.ndarray], gamma: tuple[float, float, float], ball: str | None
) -> np.ndarray:
    """|D_j - mu_k|^2 for every defender j and attacker k: frames x 5 x 5."""
    g_o, g_b, g_h = gamma
    mu = g_o * d["O"] + g_h * HOOP
    if ball:
        mu = mu + g_b * d[ball][:, None, :]
    return ((d["D"][:, :, None, :] - mu[:, None, :, :]) ** 2).sum(-1)


def score(d: dict[str, np.ndarray], assigned: np.ndarray) -> dict[str, float]:
    """Agreement with `guardingId`, on and off the ball, plus flicker and doubles."""
    known = d["guarding"] >= 0
    agree = assigned == d["guarding"]
    on = known & (d["guarding"] == d["handlerId"][:, None])
    off = known & (d["handlerId"][:, None] >= 0) & ~on
    # Consecutive frames of one stretch of play, same five defenders.
    cont = (
        (d["gameId"][1:] == d["gameId"][:-1])
        & (d["period"][1:] == d["period"][:-1])
        & (np.diff(d["frameIdx"]) == 1)
        & (d["defIds"][1:] == d["defIds"][:-1]).all(1)
    )
    both = (assigned[1:] >= 0) & (assigned[:-1] >= 0) & cont[:, None]
    changes = ((assigned[1:] != assigned[:-1]) & both).sum()
    s = np.sort(assigned, 1)
    return {
        "agree": agree[known].mean(),
        "onBall": agree[on].mean(),
        "offBall": agree[off].mean(),
        "switchesPerMin": changes / (both.sum() / FPS / 60),
        "doubleFrames": ((s[:, 1:] == s[:, :-1]) & (s[:, 1:] >= 0)).any(1).mean(),
    }


def runs(d: dict[str, np.ndarray]) -> np.ndarray:
    """Run id per frame: consecutive frames of one stretch of play, same ten players."""
    cont = (
        (d["gameId"][1:] == d["gameId"][:-1])
        & (d["period"][1:] == d["period"][:-1])
        & (np.diff(d["frameIdx"]) == 1)
        & (d["defIds"][1:] == d["defIds"][:-1]).all(1)
        & (d["attIds"][1:] == d["attIds"][:-1]).all(1)
    )
    return np.concatenate([[0], np.cumsum(~cont)])


def variance(
    d: dict[str, np.ndarray], gamma: tuple[float, float, float], ball: str | None
) -> float:
    """sigma^2 per coordinate of defenders about mu on the shipped pairs."""
    f, j = np.nonzero(d["target"] >= 0)
    return float(cost(d, gamma, ball)[f, j, d["target"][f, j]].mean() / 2)


def stay_rate(d: dict[str, np.ndarray]) -> float:
    """Share of consecutive defender-frames on which `guardingId` does not change."""
    run = runs(d)
    t = d["target"]
    both = (run[1:] == run[:-1])[:, None] & (t[1:] >= 0) & (t[:-1] >= 0)
    return float((t[1:] == t[:-1])[both].mean())


def stints(d: dict[str, np.ndarray]) -> np.ndarray:
    """Stint id per frame: same game, period and ten players, gaps in play allowed."""
    same = (
        (d["gameId"][1:] == d["gameId"][:-1])
        & (d["period"][1:] == d["period"][:-1])
        & (d["defIds"][1:] == d["defIds"][:-1]).all(1)
        & (d["attIds"][1:] == d["attIds"][:-1]).all(1)
    )
    return np.concatenate([[0], np.cumsum(~same)])


def primaries(
    k: np.ndarray, stint: np.ndarray, window: int | None = None
) -> np.ndarray:
    """Each defender's primary attacker per frame: one-to-one, most time together.

    Counts the frames each defender spends on each attacker, then a Hungarian
    matching on those counts makes the primaries a clean man-to-man. Over the
    whole stint by default; with `window`, over the frames within `window` of
    each frame in its stint, so a pairing held longer than `window` becomes the
    primary — a switch — while anything shorter stays off it — help.
    """
    onehot = (k[:, :, None] == np.arange(5)).astype(np.int32)  # frames x def x att
    if window is None:
        counts = np.zeros((stint.max() + 1, 5, 5))
        np.add.at(counts, stint, onehot)
        match = np.array([linear_sum_assignment(-ci)[1] for ci in counts])
        return match[stint]  # frames x def
    cs = np.concatenate([np.zeros((1, 5, 5), np.int32), onehot.cumsum(0)])
    i = np.arange(len(stint))
    first = np.flatnonzero(np.diff(stint, prepend=-1))
    start = first[stint]
    end = np.append(first[1:], len(stint))[stint]
    lo, hi = np.maximum(start, i - window), np.minimum(end, i + window + 1)
    counts = cs[hi] - cs[lo]
    return np.array([linear_sum_assignment(-ci)[1] for ci in counts])


def off_primary(primary: np.ndarray, lam: float) -> np.ndarray:
    """Log-prior bias: -lam nats per second on every attacker but the primary."""
    bias = np.full((*primary.shape, 5), -lam / FPS)
    np.put_along_axis(bias, primary[:, :, None], 0.0, axis=2)
    return bias


def viterbi(
    c: np.ndarray,
    run: np.ndarray,
    sigma2: float,
    rho: float,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Most likely attacker per defender per frame: the paper's HMM, decoded.

    Each defender is its own chain over the five attackers — doubles allowed —
    emitting N(mu_k, sigma2) — inflate sigma2 to temper correlated frames — and
    staying with probability `rho`, else moving to any other attacker alike.
    `bias`, frames x defenders x attackers, is added to the log emissions: a
    prior that holds on every frame. Chains restart at every break in a run.
    """
    log_e = -c / (2 * sigma2)  # frames x def x att
    if bias is not None:
        log_e = log_e + bias
    log_a = np.full((5, 5), np.log((1 - rho) / 4))
    np.fill_diagonal(log_a, np.log(rho))
    out = np.empty(c.shape[:2], dtype=int)
    starts = np.flatnonzero(np.diff(run, prepend=-1))
    for a, b in zip(starts, [*starts[1:], len(run)]):
        delta, back = log_e[a], np.empty((b - a, 5, 5), dtype=int)
        for t in range(a + 1, b):
            step = delta[:, :, None] + log_a  # def x from x to
            back[t - a] = step.argmax(1)
            delta = step.max(1) + log_e[t]
        k = delta.argmax(1)
        for t in range(b - 1, a - 1, -1):
            out[t] = k
            k = back[t - a][np.arange(5), k]
    return out


def main() -> None:
    d = load()
    games = np.unique(d["gameId"])
    train, test = (take(d, np.isin(d["gameId"], games[i::2])) for i in (0, 1))
    print(
        f"{len(d['gameId']):,} half-court frames; fit on {len(games[0::2])} games "
        f"({len(train['gameId']):,}), scored on {len(games[1::2])} ({len(test['gameId']):,})"
    )

    costs = {
        "distance": ((1.0, 0.0, 0.0), None),
        "hoop-shaded": (
            (PAPER[0] / (PAPER[0] + PAPER[2]), 0.0, PAPER[2] / (PAPER[0] + PAPER[2])),
            None,
        ),
        "Franks, ball": (PAPER, "ball"),
        "Franks, handler": (PAPER, "handler"),
        "fitted, no ball": (fit(train, None), None),
        "fitted, ball": (fit(train, "ball"), "ball"),
        "fitted, handler": (fit(train, "handler"), "handler"),
    }

    def row(
        name: str, rule: str, gamma: tuple[float, float, float], k: np.ndarray
    ) -> dict:
        return {
            "cost": name,
            "rule": rule,
            "gO": gamma[0],
            "gB": gamma[1],
            "gH": gamma[2],
            **score(test, np.take_along_axis(test["attIds"], k, 1)),
        }

    rows = [
        {"cost": "guardingId (reference)", "rule": "-", **score(test, test["guarding"])}
    ]
    for name, (gamma, ball) in costs.items():
        rows.append(row(name, "argmin", gamma, cost(test, gamma, ball).argmin(-1)))
    # One Hungarian row: with a squared cost every Franks mix gives the same
    # matching — the ball and hoop terms are shared by all attackers, and each
    # attacker is used once, so only the D.O cross term differs between matchings.
    c = cost(test, *costs["distance"])
    rows.append(
        row(
            "any",
            "hungarian",
            costs["distance"][0],
            np.array([linear_sum_assignment(ci)[1] for ci in c]),
        )
    )

    # HMM, the paper's model and the one `Matchups.assignments` ships: Franks weights,
    # B the ball handler (the extrapolated ball scores the same), sigma^2 from the
    # residuals on the training games and rho the rate `guardingId` itself stays
    # on an attacker — the paper's 0.96-0.99 flicker more.
    rho = stay_rate(train)
    print(f"guardingId stays on {rho:.4%} of consecutive frames")
    g, b = costs["Franks, handler"]
    sigma2 = variance(train, g, b)

    def decode(
        d: dict[str, np.ndarray],
        tau: float,
        lam: float = 0.0,
        window: int | None = None,
    ) -> np.ndarray:
        """One pass without a prior; two with one — the second charging lam nats
        a second off the primary matchup the first one finds."""
        c, run = cost(d, g, b), runs(d)
        k = viterbi(c, run, sigma2 * tau, rho)
        if not lam:
            return k
        primary = primaries(k, stints(d), None if window is None else window * FPS)
        return viterbi(c, run, sigma2 * tau, rho, off_primary(primary, lam))

    # tau: 25 frames a second are not 25 independent looks at a defender, so each
    # frame's evidence is weighted 1/tau. Alone it brings switches to
    # `guardingId`'s rate at tau = 10, but doubles stay near 30%: help defenders
    # sag nearer another man's spot than their own.
    for t in (1, 5, 10, 25):
        rows.append(row("Franks, handler", f"hmm tau={t}", g, decode(test, t)))

    # A primary-matchup prior over the whole stint stops help, and switches with
    # it: both leave the primary, so any lam that fixes one breaks the other.
    rows.append(
        row("Franks, handler", "hmm tau=10 stint primary lam=8", g, decode(test, 10, 8))
    )

    # A windowed primary tells them apart: a pairing held longer than the window
    # becomes the new primary and stops paying, a brief sag does not. (tau, lam,
    # window) is chosen on the training games to match both `guardingId`'s switch
    # rate and its share of frames with a double — never on agreement.
    ref = score(train, train["guarding"])
    grid = []
    for t in (5, 10):
        for w in (1, 2, 3):
            for lam in (8, 16):
                r = score(
                    train,
                    np.take_along_axis(train["attIds"], decode(train, t, lam, w), 1),
                )
                miss = abs(r["switchesPerMin"] / ref["switchesPerMin"] - 1) + abs(
                    r["doubleFrames"] / ref["doubleFrames"] - 1
                )
                grid.append((miss, t, lam, w, r))
    print(
        f"\nwindowed primary, training games (guardingId {ref['switchesPerMin']:.2f} "
        f"switches/min, {ref['doubleFrames']:.1%} doubles):"
    )
    print("     tau  lam  window  switches/min  doubles")
    for miss, t, lam, w, r in grid:
        print(
            f"    {t:>4} {lam:>4} {w:>5} s  {r['switchesPerMin']:>11.2f}  "
            f"{r['doubleFrames']:>6.1%}  miss {miss:.2f}"
        )
    _, t, lam, w = min(grid, key=lambda x: x[0])[:4]
    print(
        f"chosen: GUARD_SIGMA widened by sqrt({t}), OFF_PRIMARY_COST = {lam}, SWITCH_WINDOW = {w}\n"
    )
    rows.append(
        row(
            "Franks, handler",
            f"hmm tau={t} window={w}s lam={lam}",
            g,
            decode(test, t, lam, w),
        )
    )

    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=140):
        print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()

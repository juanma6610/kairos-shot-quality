"""Fit ACCELERATION_TIME and CONTROL_KAPPA for `kairoskit.models.control.Control`.

    uv run python scripts/sweep_control.py

PROVISIONAL: both constants are placeholders until there are enough real
contests to fit them; see their comments.

Court control claims to say which team would get to a point first. The test:
take an in-play frame, drop random points on the court, and watch
the next `HORIZON` seconds for the first player to come within `RADIUS` of each.
Points someone already stands on, and points nobody reaches, are no contest and
are dropped. The label is whether that player was an attacker.

For each motion model the scale s of P(attack) = 1 / (1 + exp(-(T_def - T_att) / s))
is fitted by maximum likelihood on five games and scored by log-loss on the
other five. `uncertainty` then scores normal arrivals with Clark's minimum per
team, sd = sqrt(sigma0^2 + (w predError)^2 + (kappa T)^2), on the same split:
kappa alone wins, and it is CONTROL_KAPPA. The motion model with the best held-out log-loss wins. The fit is
then repeated with an intercept a, the attack's advantage at equal times, which
is reported and kept out of court control.

The weakness: nobody is racing for a random point, so the label partly records
where players were already heading. `rebounds()` checks the motion models on a
contest both teams really want: who wins the rebound, from positions at release,
leave one game out, with the box-out intercept. It is too small to fit the
constants but big enough to choose the motion model.
"""

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_ndtr

from kairoskit.court import FIBA
from kairoskit.load import season
from kairoskit.models.kinematics import (
    Kinematics,
    arrival_time,
    oriented_velocity,
    time_to_reach,
)

HORIZON, RADIUS = 3.0, 3.0  # seconds to watch, feet that count as arriving
ANCHORS, POINTS = 3000, 20  # frames per game, points per frame
TAUS = (0.5, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0)


def contests(
    radius: float = RADIUS, horizon: float = HORIZON, seed: int = 1
) -> dict[str, np.ndarray]:
    """Anchor positions and velocities (contests x 10 x 2), attack mask, point, label, game."""
    rng = np.random.default_rng(seed)
    h = round(horizon * 25)
    tracking = season().tracked.tracking
    out = {
        k: [] for k in ("xy", "v", "pe", "detected", "attack", "point", "won", "game")
    }
    for gid in tracking.select("gameId").unique().collect()["gameId"].sort():
        g = tracking.filter(pl.col("gameId") == gid)
        error = g.select(
            "period",
            "frameIdx",
            "playerId",
            "isDetected",
            pe=pl.col("predError").clip(0.0),
        )
        f = (
            Kinematics(g.with_columns(isDetected=pl.lit(True)).drop("predError"))
            .velocity()
            .select(
                "period",
                "frameIdx",
                "teamId",
                "playerId",
                "offTeamId",
                "inPlay",
                "x",
                "y",
                "vx",
                "vy",
            )
            .join(error, on=["period", "frameIdx", "playerId"], how="left")
            .collect()
            .sort("frameIdx", "teamId", "playerId")
            .filter(pl.len().over("frameIdx") == 10)
        )
        head, n = f[::10], len(f) // 10
        fi, period = head["frameIdx"].to_numpy(), head["period"].to_numpy()
        xy = f.select("x", "y").to_numpy().reshape(n, 10, 2)
        v = f.select("vx", "vy").to_numpy().reshape(n, 10, 2)
        pe = f["pe"].to_numpy().reshape(n, 10)
        detected = f["isDetected"].fill_null(False).to_numpy().reshape(n, 10)
        attack = (
            (f["teamId"] == f["offTeamId"]).fill_null(False).to_numpy().reshape(n, 10)
        )
        # An anchor needs the next h frames unbroken, in the same period.
        step = np.r_[(np.diff(fi) == 1) & (np.diff(period) == 0), False].astype(int)
        unbroken = np.zeros(n, bool)
        unbroken[: n - h + 1] = np.convolve(step, np.ones(h, int), "valid") == h
        ok = (
            unbroken
            & head["inPlay"].to_numpy()
            & ~np.isnan(v).any((1, 2))
            & (attack.sum(1) == 5)
        )
        for i in rng.choice(np.flatnonzero(ok), min(ANCHORS, ok.sum()), replace=False):
            pts = rng.uniform(
                [-FIBA.x_limit, -FIBA.y_limit],
                [FIBA.x_limit, FIBA.y_limit],
                (POINTS, 2),
            )
            d = np.linalg.norm(
                xy[i : i + h + 1, None] - pts[None, :, None], axis=-1
            )  # time x pts x players
            near = d.min(-1) <= radius
            first = near.argmax(0)
            contested = near.any(0) & (first > 0)
            who = d[first, np.arange(POINTS)].argmin(-1)
            for p in np.flatnonzero(contested):
                (
                    out["xy"].append(xy[i]),
                    out["v"].append(v[i]),
                    out["attack"].append(attack[i]),
                )
                out["pe"].append(pe[i]), out["detected"].append(detected[i])
                (
                    out["point"].append(pts[p]),
                    out["won"].append(attack[i, who[p]]),
                    out["game"].append(gid),
                )
    return {k: np.array(a) for k, a in out.items()}


def lead(T: np.ndarray, attack: np.ndarray) -> np.ndarray:
    """T_def - T_att: each team's fastest arrival, per contest."""
    return np.where(attack, np.inf, T).min(1) - np.where(attack, T, np.inf).min(1)


def fit(
    L: np.ndarray, won: np.ndarray, test: np.ndarray, intercept: bool
) -> tuple[float, float, float]:
    """(a, s, held-out log-loss) of P(attack) = sigmoid(a + L / s), fitted on ~test."""

    def nll(params, m):
        a, b = params if intercept else (0.0, params[0])
        p = np.clip(1 / (1 + np.exp(-np.clip(a + b * L[m], -50, 50))), 1e-9, 1 - 1e-9)
        return -(won[m] * np.log(p) + (1 - won[m]) * np.log(1 - p)).mean()

    r = minimize(nll, [0.0, 1.0] if intercept else [1.0], args=(~test,))
    a, b = r.x if intercept else (0.0, r.x[0])
    return a, 1 / b, nll(r.x, test)


def clark_min(mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of the first of independent normal arrivals (last axis): Clark (1961)."""
    from scipy.special import ndtr

    m1, s1 = mu[..., 0], sd[..., 0]
    for i in range(1, mu.shape[-1]):
        m2, s2 = mu[..., i], sd[..., i]
        a = np.sqrt(s1**2 + s2**2)
        alpha = (m1 - m2) / a
        phi, Phi = np.exp(-(alpha**2) / 2) / np.sqrt(2 * np.pi), ndtr(alpha)
        m = m1 * (1 - Phi) + m2 * Phi - a * phi
        second = (
            (m1**2 + s1**2) * (1 - Phi) + (m2**2 + s2**2) * Phi - (m1 + m2) * a * phi
        )
        m1, s1 = m, np.sqrt(np.maximum(second - m**2, 1e-8))
    return m1, s1


def gaussian_z(
    T: np.ndarray,
    pe: np.ndarray,
    attack: np.ndarray,
    sigma0: float,
    w: float,
    kappa: float,
) -> np.ndarray:
    """z of P(attack first) = Phi(z): each arrival N(T, sigma0^2 + (w pe)^2 + (kappa T)^2), each
    team's first by Clark, z = (first_def - first_att) / sqrt(sd_att^2 + sd_def^2). Five a side."""
    order = np.argsort(~attack, axis=1, kind="stable")  # attackers first
    T, pe = np.take_along_axis(T, order, 1), np.take_along_axis(pe, order, 1)
    sd = np.sqrt(sigma0**2 + (w * pe) ** 2 + (kappa * T) ** 2)
    ma, sa = clark_min(T[:, :5], sd[:, :5])
    md, sdd = clark_min(T[:, 5:], sd[:, 5:])
    return (md - ma) / np.sqrt(sa**2 + sdd**2)


def fit_gaussian(
    T, pe, attack, won, test, free=("sigma0", "w", "kappa"), intercept=False
):
    """Fit the free parameters (others 0) on ~test; (params, held-out log-loss)."""
    names = ("sigma0", "w", "kappa")

    def unpack(x):
        q = dict(zip(free, np.exp(x[: len(free)])))
        return [q.get(k, 0.0) for k in names], (x[-1] if intercept else 0.0)

    def nll(x, m):
        (s0, w, k), a = unpack(x)
        z = a + gaussian_z(T[m], pe[m], attack[m], max(s0, 1e-3), w, k)
        return -(won[m] * log_ndtr(z) + (1 - won[m]) * log_ndtr(-z)).mean()

    x0 = np.log(
        [{"sigma0": 0.3, "w": 0.05, "kappa": 0.1}[k] for k in free]
    ).tolist() + ([0.0] if intercept else [])
    r = minimize(
        nll,
        x0,
        args=(~test,),
        method="Nelder-Mead",
        options={"xatol": 1e-3, "fatol": 1e-6},
    )
    (s0, w, k), a = unpack(r.x)
    return {"sigma0": s0, "w": w, "kappa": k, "a": a}, nll(r.x, test)


def uncertainty(c: dict, tau: float) -> None:
    """Does predError help? Clark/Gaussian arrivals against the logistic, same contests and split."""
    won, attack = c["won"].astype(float), c["attack"]
    test = np.isin(c["game"], np.unique(c["game"])[::2])
    px, py = c["point"][:, None, 0], c["point"][:, None, 1]
    T = arrival_time(
        c["xy"][..., 0],
        c["xy"][..., 1],
        c["v"][..., 0],
        c["v"][..., 1],
        px,
        py,
        tau=tau,
    )
    pe = np.nan_to_num(c["pe"])
    # lblommesteyn's published constants: 0.15 s, error / 10 ft/s, 1.5x when extrapolated, 0.10 T
    pe_inflated = np.where(c["detected"], pe, 1.5 * pe)
    z = gaussian_z(T[test], pe_inflated[test], attack[test], 0.15, 0.1, 0.10)
    rows = [
        {
            "model": "logistic, constant s",
            "logloss": fit(lead(T, attack), won, test, intercept=False)[2],
        },
        {
            "model": "lblommesteyn constants",
            "logloss": -(
                won[test] * log_ndtr(z) + (1 - won[test]) * log_ndtr(-z)
            ).mean(),
        },
    ]
    for free in [
        ("sigma0",),
        ("kappa",),
        ("sigma0", "kappa"),
        ("sigma0", "w"),
        ("sigma0", "w", "kappa"),
    ]:
        params, ll = fit_gaussian(T, pe, attack, won, test, free)
        rows.append(
            {
                "model": "gaussian " + " + ".join(free),
                "logloss": ll,
                **{k: round(v, 4) for k, v in params.items() if k != "a"},
            }
        )
    print(
        f"uncertainty-aware control, tau={tau}; held-out log-loss on {test.sum():,} contests:"
    )
    print(pl.DataFrame(rows).with_columns(pl.col("logloss").round(4)).sort("logloss"))
    # Where predError is large the two should part: extrapolated players near the point
    first = np.argmin(T, axis=1)
    blind = ~c["detected"][np.arange(len(T)), first]
    print(f"first arrival extrapolated in {blind.mean():.1%} of contests")


def rebounds() -> None:
    """Spearman against Fujimura on 629 rebounds: held-out log-loss, intercept allowed."""
    from kairoskit.models.control import Control

    t = season().tracked
    reb = (
        t.events("rebounds")
        .filter(pl.col("rebounded"), pl.col("fgReb"), pl.col("location").is_not_null())
        .select(
            "shotId",
            rx=pl.col("location").list.get(0),
            ry=pl.col("location").list.get(1),
            offensive=~pl.col("defensive"),
        )
    )
    shots = t.shots.join(reb, left_on="id", right_on="shotId")
    w = t.event_windows(shots, before=0.2, after=0.2)
    r = (
        oriented_velocity(w, Control(w)._frame_keys())
        .filter(pl.col("frameOffset") == 0)
        .collect()
        .join(
            shots.select(eventId="id", rx="rx", ry="ry", offensive="offensive"),
            on="eventId",
        )
        .with_columns(attack=pl.col("teamId") == pl.col("offTeamId"))
        .filter(pl.len().over("eventId") == 10)
        .sort("eventId", "attack", "playerId")
    )
    col = lambda c: r[c].to_numpy().reshape(-1, 10)
    x, y, vx, vy, attack = col("x"), col("y"), col("vx"), col("vy"), col("attack")
    rx, ry, won, game = (
        col("rx")[:, :1],
        col("ry")[:, :1],
        col("offensive")[:, 0].astype(float),
        col("gameId")[:, 0],
    )

    def held_out(L: np.ndarray | None) -> float:
        loss = 0.0
        for g in np.unique(game):
            test = game == g
            if L is None:
                p = np.full(test.sum(), won[~test].mean())
            else:
                a, s, _ = fit(L, won, test, intercept=True)
                p = 1 / (1 + np.exp(-np.clip(a + L[test] / s, -50, 50)))
            loss -= (won[test] * np.log(p) + (1 - won[test]) * np.log(1 - p)).sum()
        return loss / len(won)

    print(
        f"{len(won)} rebounds, attack won {won.mean():.1%}; leave-one-game-out log-loss:"
    )
    print(f"  base rate                {held_out(None):.4f}")
    print(
        f"  spearman (time_to_reach) {held_out(lead(time_to_reach(x, y, vx, vy, rx, ry), attack)):.4f}"
    )
    for tau in (0.7, 1.0, 1.4, 2.0):
        print(
            f"  fujimura tau={tau:<11}{held_out(lead(arrival_time(x, y, vx, vy, rx, ry, tau=tau), attack)):.4f}"
        )


def main() -> None:
    c = contests()
    won = c["won"].astype(float)
    games = np.unique(c["game"])
    test = np.isin(c["game"], games[::2])
    px, py = c["point"][:, None, 0], c["point"][:, None, 1]
    x, y, vx, vy = c["xy"][..., 0], c["xy"][..., 1], c["v"][..., 0], c["v"][..., 1]
    base = won[~test].mean()
    print(
        f"{len(won):,} contests, attack first in {won.mean():.1%}; "
        f"base-rate log-loss {-(won[test] * np.log(base) + (1 - won[test]) * np.log(1 - base)).mean():.4f}"
    )

    models = {"spearman (time_to_reach)": time_to_reach(x, y, vx, vy, px, py)}
    models |= {
        f"fujimura tau={tau}": arrival_time(x, y, vx, vy, px, py, tau=tau)
        for tau in TAUS
    }
    rows = []
    for name, T in models.items():
        L = lead(T, c["attack"])
        _, s, ll = fit(L, won, test, intercept=False)
        a, s_a, ll_a = fit(L, won, test, intercept=True)
        rows.append(
            {
                "model": name,
                "s": round(s, 3),
                "logloss": round(ll, 4),
                "s_with_a": round(s_a, 3),
                "attack_first_at_tie": round(1 / (1 + np.exp(-a)), 3),
                "logloss_with_a": round(ll_a, 4),
            }
        )
    table = pl.DataFrame(rows).sort("logloss")
    pl.Config.set_tbl_rows(30), pl.Config.set_fmt_str_lengths(30)
    print(table)

    best = table.row(0, named=True)
    tau = float(best["model"].split("=")[1])
    L = lead(models[best["model"]], c["attack"])
    p = 1 / (1 + np.exp(-L / best["s"]))
    bins = (
        pl.DataFrame({"p": p[test], "won": won[test]})
        .with_columns(bin=(pl.col("p") * 10).floor().clip(0, 9))
        .group_by("bin")
        .agg(predicted=pl.col("p").mean(), observed=pl.col("won").mean(), n=pl.len())
        .sort("bin")
    )
    print("calibration, held-out games:", bins, sep="\n")
    print(
        f"ACCELERATION_TIME = {tau}  logistic scale = {best['s']:.2f}  (the form CONTROL_KAPPA replaced)"
    )
    uncertainty(c, tau)
    rebounds()


if __name__ == "__main__":
    main()

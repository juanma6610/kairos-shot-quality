"""Colours and chrome for every view, from one validated palette.

Shot quality is magnitude, so it takes one hue, light to dark (the blue ramp).
"Us" and "them" are identity, so they take the first two categorical slots in a
fixed order. Attack and defence on the court follow `acbkit.viz`'s convention of
telling them apart by role, not by home and away.
"""

SURFACE = "#fcfcfb"
PAGE = "#f9f9f7"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

#: Categorical slots 1 and 2: the team under inspection, and its opponent.
US = "#2a78d6"
THEM = "#eb6834"
#: On the court: attack, defence and the ball.
ATTACK = "#2a78d6"
DEFENCE = "#eb6834"
BALL = "#eda100"
#: The ten-game typical, drawn behind everything.
TYPICAL = "#898781"
TYPICAL_BAND = "rgba(137, 135, 129, 0.15)"

#: Sequential blue ramp, steps 100 to 700, for shot quality as P(make).
QUALITY_RAMP = [
    "#cde2fb",
    "#9ec5f4",
    "#6da7ec",
    "#3987e5",
    "#256abf",
    "#184f95",
    "#0d366b",
]
QUALITY_SCALE = [[i / (len(QUALITY_RAMP) - 1), c] for i, c in enumerate(QUALITY_RAMP)]


def quality_colors(values, lo: float, hi: float) -> list[str]:
    """Each value's colour on `QUALITY_RAMP`, `lo` to `hi` spanning it, as CSS
    `rgb()` strings: for marks Plotly cannot colour from a colour axis, such as a
    marker's outline."""
    steps = [tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in QUALITY_RAMP]
    out = []
    for v in values:
        t = 0.0 if v is None else min(max((v - lo) / (hi - lo), 0.0), 1.0)
        pos = t * (len(steps) - 1)
        i, frac = min(int(pos), len(steps) - 2), pos - min(int(pos), len(steps) - 2)
        rgb = [
            round(a + (b - a) * frac)
            for a, b in zip(steps[i], steps[i + 1], strict=True)
        ]
        out.append(f"rgb({rgb[0]},{rgb[1]},{rgb[2]})")
    return out


#: Who arrives first, 0 the defence to 1 the attack: the two team hues with a
#: neutral midpoint, for the control disc.
CONTROL_SCALE = [[0.0, DEFENCE], [0.5, "#f0efec"], [1.0, ATTACK]]
#: Dimmed players and trails: the team hue at reduced opacity.
ATTACK_DIM = "rgba(42, 120, 214, 0.35)"
DEFENCE_DIM = "rgba(235, 104, 52, 0.35)"

#: Court lines: recessive, one shade darker than the grid.
COURT_LINE = "#b5b3ab"
COURT_LINE_WIDTH = 1.5

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def clock(seconds: float | None) -> str:
    """Game clock seconds remaining as shown on the clock, `m:ss`."""
    if seconds is None:
        return "–"
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def pct(p: float | None) -> str:
    return "–" if p is None else f"{100 * p:.0f}%"

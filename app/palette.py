"""Colours, chrome and type for every view, from one validated palette.

A film room, not a dashboard: dark surfaces so the court carries the light, one
warm floor, two team hues and one ball colour. Shot quality is magnitude, so it
takes one hue, dark to light on these surfaces. "Us" and "them" are identity,
so they take the first two categorical slots in a fixed order; on the court the
same two hues mean attack and defence, never home and away.

`.streamlit/config.toml` repeats the surface and ink values for Streamlit's own
widgets; keep the two in step.
"""

# Surfaces and ink, dark mode.
PAGE = "#14161a"
SURFACE = "#1b1e23"
RAISED = "#22262c"
INK = "#ece9e2"
INK_SECONDARY = "#b9b6ad"
MUTED = "#8a877e"
GRID = "#2a2d33"
AXIS = "#3a3d44"

#: Categorical slots 1 and 2, stepped for a dark surface: the team under
#: inspection, and its opponent.
US = "#3987e5"
THEM = "#d95926"
#: On the court: attack, defence and the ball.
ATTACK = "#3987e5"
DEFENCE = "#d95926"
BALL = "#eda100"
#: The ten-game typical, drawn behind everything.
TYPICAL = "#8a877e"
TYPICAL_BAND = "rgba(138, 135, 126, 0.18)"
#: Dimmed players and trails: the team hue at reduced opacity.
ATTACK_DIM = "rgba(57, 135, 229, 0.38)"
DEFENCE_DIM = "rgba(217, 89, 38, 0.38)"

#: Sequential blue ramp for shot quality as P(make), steps 600 to 150: on a dark
#: surface the low end recedes into it and the high end comes forward.
QUALITY_RAMP = [
    "#184f95",
    "#256abf",
    "#3987e5",
    "#5598e7",
    "#6da7ec",
    "#9ec5f4",
    "#b7d3f6",
]
QUALITY_SCALE = [[i / (len(QUALITY_RAMP) - 1), c] for i, c in enumerate(QUALITY_RAMP)]

#: Who arrives first, 0 the defence to 1 the attack: the two team hues with the
#: surface as the neutral midpoint, for the control disc.
CONTROL_SCALE = [[0.0, DEFENCE], [0.5, "#383835"], [1.0, ATTACK]]

#: The court: a warm floor, lines a shade above it.
COURT_FLOOR = "#2b2622"
COURT_LINE = "#8a8378"
COURT_LINE_WIDTH = 1.5

#: Barlow for everything, its condensed cut for headings and the big numbers.
#: Loaded by `app/style.py`.
FONT = "Barlow, system-ui, sans-serif"
FONT_DISPLAY = "Barlow Condensed, Barlow, system-ui, sans-serif"


def quality_colors(values, lo: float, hi: float) -> list[str]:
    """Each value's colour on `QUALITY_RAMP`, `lo` to `hi` spanning it, as CSS
    `rgb()` strings: for marks Plotly cannot colour from a colour axis, such as a
    marker's outline."""
    steps = [tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in QUALITY_RAMP]
    out = []
    for v in values:
        t = 0.0 if v is None else min(max((v - lo) / (hi - lo), 0.0), 1.0)
        pos = t * (len(steps) - 1)
        i = min(int(pos), len(steps) - 2)
        frac = pos - i
        rgb = [
            round(a + (b - a) * frac)
            for a, b in zip(steps[i], steps[i + 1], strict=True)
        ]
        out.append(f"rgb({rgb[0]},{rgb[1]},{rgb[2]})")
    return out


def clock(seconds: float | None) -> str:
    """Game clock seconds remaining as shown on the clock, `m:ss`."""
    if seconds is None:
        return "–"
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def pct(p: float | None) -> str:
    return "–" if p is None else f"{100 * p:.0f}%"

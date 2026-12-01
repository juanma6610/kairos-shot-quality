"""Colours, chrome and type for every view, from SkillCorner's viz palette.

The source colors are in `SkillCorner/skillcornerviz`'s
`skillcorner_colors.py`: pitch green, digital-pitch green, secondary hues and
innovation grey.

`.streamlit/config.toml` repeats the surface and ink values for Streamlit's own
widgets; keep the two in step.
"""

# Neutral charcoal surfaces keep SkillCorner colors to accents and data.
PAGE = "#14161a"
SURFACE = "#1b1e23"
RAISED = "#22262c"
INK = "#ece9e2"
INK_SECONDARY = "#b9b6ad"
MUTED = "#8a877e"
GRID = "#2a2d33"
AXIS = "#3a3d44"

#: Team identity: the team under inspection, and its opponent.
US = "#00C800"
THEM = "#4D5CFF"
#: The Game view's two teams, home and away. Home is not the accent green, which
#: is the app's own colour: there it would read as "ours" or "good".
HOME = "#D65DB1"
HOME_FILL = "rgba(214, 93, 177, 0.25)"
AWAY = THEM
AWAY_FILL = "rgba(77, 92, 255, 0.25)"
#: On the court: attack, defence and the ball.
ATTACK = "#00C800"
DEFENCE = "#4D5CFF"
BALL = "#FFA324"
#: The ball's path in flight, release to now: a pass in the ball's orange, a
#: shot in the coral that opens `QUALITY_RAMP`.
PASS_TRAIL = BALL
SHOT_TRAIL = "#E5645A"
#: The ten-game typical, drawn behind everything.
TYPICAL = "#8a877e"
TYPICAL_BAND = "rgba(138, 135, 126, 0.18)"
#: Dimmed players and trails: the team hue at reduced opacity.
ATTACK_DIM = "rgba(0, 200, 0, 0.38)"
#: An open passing lane's funnel on the Shot view: faint, so overlaps stay light.
LANE_FILL = "rgba(0, 200, 0, 0.16)"
DEFENCE_DIM = "rgba(77, 92, 255, 0.38)"
#: Court control on the Play view: each team's Voronoi cells, faint enough to
#: keep the floor readable under them.
CONTROL_ATTACK = "rgba(0, 200, 0, 0.13)"
CONTROL_DEFENCE = "rgba(77, 92, 255, 0.13)"
CONTROL_EDGE = "rgba(255, 255, 255, 0.55)"

#: Neutral grey at low quality, then SkillCorner greens up to ultra green.
QUALITY_RAMP = [
    "#E5645A",
    "#EB8A52",
    "#EDB655",
    "#CFCF5E",
    "#8FD16A",
    "#4CC273",
]
QUALITY_SCALE = [[i / (len(QUALITY_RAMP) - 1), c] for i, c in enumerate(QUALITY_RAMP)]

#: Play timeline phase and alignment fills, ordered from shadow to highlight.
PHASE_FILL = ["#262930", "#2e323a", "#373c45", "#414751", "#4b525d"]
ALIGNED = "rgba(0, 200, 0, 0.22)"
UNSTRUCTURED = "#2e323a"

#: Hardwood courts use dark painted lines for contrast; the key, the centre circle
#: and the area inside the arc are painted a shade darker, as a real floor.
COURT_FLOOR = "#e2dbd2"
COURT_ARC = "#dbd2c7"
COURT_PAINT = "#cbbba8"
COURT_LINE = "#735A3B"
COURT_LINE_WIDTH = 2.0
#: The soft shadow under each player disc.
SHADOW = "rgba(20, 22, 26, 0.28)"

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

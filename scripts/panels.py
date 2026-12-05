"""Figure panels in SkillCorner's style (skillcornerviz), shared by the README figures.

Each panel is drawn as its own figure and returned as an image, because skillcornerviz builds its own figure
and cannot draw into a shared one; `join` puts two panels side by side at the same height.
"""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from skillcornerviz.standard_plots import bar_plot
from skillcornerviz.utils import skillcorner_colors

INK = skillcorner_colors.primary_colors_hex_codes["PITCH SHADOW"]
RED = skillcorner_colors.red_hex_codes["80% TINT HEX"]


def to_image(fig) -> Image.Image:
    """A matplotlib figure as an RGB image, closed afterwards."""
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def bar_panel(
    d,
    metric: str,
    label: str,
    title: str,
    primary: list,
    secondary: list,
    figsize,
    limits: tuple[float, float],
    order: list | None = None,
) -> Image.Image:
    """One skillcornerviz bar chart with signed whole-number labels past each bar: `primary` rows green,
    `secondary` rows red, the rest grey. `d` has a `name` column; `order`, top to bottom, keeps the rows in that
    order instead of sorting them by value."""
    fig, ax = bar_plot.plot_bar_chart(
        d,
        metric,
        label=label,
        primary_highlight_group=primary,
        secondary_highlight_group=secondary,
        secondary_highlight_color=RED,
        data_point_id="name",
        data_point_label="name",
        plot_title=title,
        # the library draws its first row at the bottom
        order=None if order is None else list(reversed(order)),
        figsize=figsize,
        fontsize=8,
    )
    ax.title.set_fontweight("bold")
    for text in list(ax.texts):  # the library's decimals, replaced below
        text.remove()
    low, high = limits
    span = high - low
    for bar in ax.patches:
        v = bar.get_width()
        ax.text(
            v + (0.012 if v >= 0 else -0.012) * span,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.0f}",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(low - 0.08 * span, high + 0.08 * span)
    ax.grid(axis="x", color="#e6e6e6", linestyle="-", linewidth=0.6)
    ax.grid(axis="y", visible=False)
    return to_image(fig)


def join(left: Image.Image, right: Image.Image, gap: int = 60) -> Image.Image:
    """Two panels side by side, the right one scaled to the left one's height."""
    right = right.resize((round(right.width * left.height / right.height), left.height))
    out = Image.new("RGB", (left.width + gap + right.width, left.height), "white")
    out.paste(left, (0, 0))
    out.paste(right, (left.width + gap, 0))
    return out

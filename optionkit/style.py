"""
One shared look for every chart: thin 2px lines, hairline solid grid, grey axis text,
a colour-blind-checked palette used in a fixed order, a title that says what is plotted,
and a footer with the data source and caveats. Magnitudes (the 3D surface, volatility
bands) use a single-hue blue ramp, light to dark.
"""
import os
import textwrap

import matplotlib

matplotlib.use("Agg")                      # write PNG files, no pop-up windows
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]      # validated order (adjacent pairs CVD-safe)
INK, INK_2 = "#191919", "#666666"          # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BAND_LIGHT, BAND_DARK = "#dcebfc", "#b6d5f8"
BLUES = LinearSegmentedColormap.from_list("blues_ramp", BLUE_RAMP)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2, "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


DEMO = False          # set by set_demo(); labels every chart as synthetic
DEMO_FOOTER = ("SYNTHETIC DEMO DATA made by optionkit/demo.py to show what the charts look like. "
               "These are not real TSMC, market or Malaysian trade figures.")


def set_demo(on):
    global DEMO
    DEMO = bool(on)


def titles(fig, title, subtitle=""):
    if DEMO:
        title += "  [synthetic demo data]"
    fig.text(0.05, 0.97, title, ha="left", va="top", fontsize=14, weight="bold", color=INK)
    if subtitle:
        fig.text(0.05, 0.925, textwrap.fill(subtitle, 120), ha="left", va="top",
                 fontsize=10, color=INK_2, linespacing=1.4)


def figure(title, subtitle="", ncols=1, nrows=1, size=(10, 6), **kw):
    """Figure with a left-aligned title and subtitle above the plot area."""
    fig, axes = plt.subplots(nrows, ncols, figsize=size, **kw)
    titles(fig, title, subtitle)
    return fig, axes


def finish(fig, path, footer, top=0.84, bottom=0.14, layout=True, **adjust):
    """Add the source/caveat footer, lay out and save."""
    if DEMO:
        footer = DEMO_FOOTER
        fig.text(0.5, 0.5, "SYNTHETIC DEMO DATA", ha="center", va="center", rotation=20,
                 fontsize=40, color="#ec4647", alpha=0.22, weight="bold", zorder=100)
    fig.text(0.05, 0.02, textwrap.fill(footer, 175), ha="left", va="bottom", fontsize=8,
             color=INK_2, linespacing=1.4)
    if layout:
        fig.subplots_adjust(left=adjust.pop("left", 0.08), right=adjust.pop("right", 0.95),
                            top=top, bottom=bottom, **adjust)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  chart -> {path}")


def end_labels(ax, x, items, min_gap=0.07, dx=6):
    """Direct labels for line ends, nudged apart so they never overlap.
    items: list of (y, text). min_gap is a fraction of the y-axis height."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap
    items = sorted(items)
    ys = [y for y, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0.0, ys[-1] - (hi - gap / 2))
    ys = [y - shift for y in ys]
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - gap)
    for (_, text), y in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                    ha="left", fontsize=9, color=INK_2, annotation_clip=False)


def ref_line(ax, value, text="", axis="x", where=0.98):
    """Thin solid reference line (spot, forward, zero...) with an optional label."""
    if axis == "x":
        ax.axvline(value, color=AXIS, lw=1, zorder=1)
        if text:
            ax.annotate(text, (value, where), xycoords=("data", "axes fraction"), xytext=(4, 0),
                        textcoords="offset points", fontsize=8, color=INK_2, va="top")
    else:
        ax.axhline(value, color=AXIS, lw=1, zorder=1)
        if text:
            ax.annotate(text, (where, value), xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", fontsize=8, color=INK_2, ha="right")


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK, pad=6)


def note(ax, text, x=0.02, y=0.96, ha="left", va="top"):
    """Small block of secondary text inside the plot (key numbers)."""
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=9, color=INK_2,
            linespacing=1.5, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID, lw=0.8))

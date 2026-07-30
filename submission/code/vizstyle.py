"""
Shared matplotlib styling for every figure in the report.

The palette is a validated categorical set (adjacent-pair CVD ΔE 9.1, normal
vision ΔE 22.9 on the light chart surface).  Three of the hues sit below 3:1
contrast against the surface, so the "relief rule" applies: every figure that
uses them also carries a legend *and* either direct labels or a companion table
of the same numbers in the report body.  Because the report is printed, every
multi-series line chart additionally varies line style, so series identity never
depends on hue alone.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- categorical slots, assigned in fixed order (never cycled) -------------
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

# Secondary (print / CVD) encoding that accompanies the hues.
DASHES = [(None, None), (5, 2), (1.6, 1.6), (7, 2, 1.6, 2),
          (4, 1.5, 1.5, 1.5), (9, 3), (2.5, 2.5), (6, 2, 1, 2)]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

# --- chart chrome & ink ----------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# --- sequential ramp (single hue, light -> dark) for heatmaps --------------
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
             "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
             "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

# Baseline / reference marks (persistence model, chosen model, ...)
REFERENCE = "#52514e"
HIGHLIGHT = "#d03b3b"


def apply_style() -> None:
    """Install the report-wide rcParams.  Call once per figure script."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.labelsize": 9,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 4.5,
        "text.color": INK,
    })


def series_style(i: int) -> dict:
    """Colour + dash + marker for categorical slot ``i`` (0-indexed)."""
    return {
        "color": SERIES[i % len(SERIES)],
        "dashes": DASHES[i % len(DASHES)],
        "marker": MARKERS[i % len(MARKERS)],
    }


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """Bold left-aligned title with an optional muted subtitle underneath."""
    ax.set_title(title, color=INK, pad=20 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=8, color=INK_SECONDARY)


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")

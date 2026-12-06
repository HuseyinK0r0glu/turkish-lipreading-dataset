"""Static chart style for the pilot's PNGs (matplotlib, Agg backend).

One fixed colour per model (colour follows the model in every chart, never its rank),
from a categorical palette checked with the dataviz validator (light surface: all
checks pass; four slots are under 3:1 contrast, so every chart labels its categories
on the axis and ships its numbers as a CSV next to the PNG). One y-axis per chart;
hairline grid; thin marks.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .common import atomic_output  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_COLORS = {
    "baseline": INK2,
    "bicubic": SERIES[0],
    "realesr_general_x4v3": SERIES[1],
    "realesrgan_x4plus": SERIES[2],
    "realesrgan_x2plus": SERIES[3],
    "basicvsrpp": SERIES[4],
    "seedvr2": SERIES[5],
    "flashvsr": SERIES[6],
}
TIER_COLORS = {"low": "#1b64be", "mid": "#519ced", "high": "#b6d5f8"}  # one hue, ordered


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, SERIES[7])


def style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def new_figure(w: float = 9.0, h: float = 4.5, ncols: int = 1, sharey: bool = False):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), sharey=sharey, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes[0]


def save(fig, path: Path, overwrite: bool = False) -> Path:
    fig.tight_layout()
    with atomic_output(path, overwrite=overwrite) as tmp:
        fig.savefig(tmp, dpi=130, facecolor=SURFACE, format="png")
    plt.close(fig)
    return Path(path)

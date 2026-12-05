#!/usr/bin/env python
"""
Supplementary figure: the MERFISH cohort and cortical depth (one composite figure, panels a-d).

  a, b  Braak stage and Thal phase of the 27 MERFISH donors           (redrawn from ../data/audit_donors.csv)
  c     depth range covered by each of the 69 sections                (redrawn from ../data/audit_sections.csv)
  d     layer marker genes along normalised depth, by Braak group
        d needs cell-level MERFISH data that are not in ../data; it is taken from the image of the MERFISH quality
        audit (../data/FigS13c_layer_markers.png), with its working title cropped off.
  (Layers and glutamatergic subclasses along depth are shown for one section in the cortical-column figure.)
Usage:  python make_figS13.py    ->  ../figures/supplementary/FigS13_merfish_cohort_depth.{png,pdf}
"""
import logging
import os

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
SUP = os.path.join(HERE, "..", "figures", "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4
BLUE, GREY, RED, INK, QUIET, GRID = "#257de0", "#c9c9c9", "#ec4647", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.5,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def letter(ax, s, x=-0.18, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def stage_bars(ax, v, levels, xlabel):
    n = [int((v == k).sum()) for k in levels]
    ax.bar(range(len(levels)), n, color=BLUE, width=0.7, lw=0)
    for i, c in enumerate(n):
        if c:
            ax.text(i, c + 0.2, str(c), ha="center", va="bottom", fontsize=5.5)
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([str(k) for k in levels])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Donors")
    ax.set_ylim(0, max(n) * 1.2)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))


def image_panel(ax, path, box):
    im = Image.open(path).convert("RGB").crop(box)
    ax.imshow(np.asarray(im), interpolation="lanczos")
    ax.set_axis_off()


def main():
    d = pd.read_csv(os.path.join(DATA, "audit_donors.csv"))
    s = pd.read_csv(os.path.join(DATA, "audit_sections.csv"))
    fig = plt.figure(figsize=(180 * MM, 88 * MM))
    a = fig.add_axes([0.07, 0.705, 0.16, 0.25])
    b = fig.add_axes([0.31, 0.705, 0.16, 0.25])
    c = fig.add_axes([0.58, 0.705, 0.38, 0.25])
    stage_bars(a, d.braak, range(7), "Braak stage")
    stage_bars(b, d.thal, range(6), "Thal phase")
    s = s.sort_values(["braak", "depth_q99"]).reset_index(drop=True)
    full = (s.depth_q01 <= 0.1) & (s.depth_q99 >= 0.9)
    for i, r in s.iterrows():
        c.plot([i, i], [r.depth_q01, r.depth_q99], color=BLUE if full[i] else RED, lw=1.1, solid_capstyle="butt")
    c.set_ylim(1.05, -0.08)
    c.set_xlim(-1, len(s))
    c.set_xticks([])
    c.set_xlabel(f"Sections ({len(s)}), ordered by Braak stage of the donor")
    c.set_ylabel("Normalised depth\n(1st–99th percentile)")
    for y in (0.1, 0.9):
        c.axhline(y, color=GRID, lw=0.6, zorder=0)
    c.text(len(s) - 0.5, -0.06, f"{int(full.sum())} sections span depth 0.1–0.9 (blue)", ha="right", va="bottom",
           fontsize=5.5, color=QUIET)
    # d: the nine layer-marker panels of the MERFISH audit, rearranged in two rows (working title removed)
    mk = Image.open(os.path.join(DATA, "FigS13c_layer_markers.png")).convert("RGB")
    rows, cols = [(70, 500), (520, 950), (965, 1400)], [(0, 612), (612, 1224), (1224, 1836), (1836, 2448)]
    tiles = [mk.crop((x0, y0, x1, y1)) for (y0, y1) in rows for (x0, x1) in cols][:9]
    w, h = 0.188, 0.273
    dd = []
    for i, t in enumerate(tiles):
        ax = fig.add_axes([0.02 + (i % 5) * (w + 0.007), 0.33 - (i // 5) * (h + 0.01), w, h])
        ax.imshow(np.asarray(t), interpolation="lanczos")
        ax.set_anchor("N")
        ax.set_axis_off()
        dd.append(ax)
    for ax, l, x in ((a, "a", -0.42), (b, "b", -0.42), (c, "c", -0.16), (dd[0], "d", 0.0)):
        letter(ax, l, x=x, y=1.01 if ax is dd[0] else 1.06)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS13_merfish_cohort_depth.{ext}"), dpi=450)
    plt.close(fig)
    print("written FigS13_merfish_cohort_depth")


if __name__ == "__main__":
    main()

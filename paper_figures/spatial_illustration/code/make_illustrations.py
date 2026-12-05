#!/usr/bin/env python
"""
Two illustration figures redrawn with ProgVI v2.1 data (they replace the v2 'section_layers' and
'spatial_progvi2_*' pictures, which are not used in the paper).

FigS_layers  (R6 supplementary, Methods illustration)
  a  annotated cortical layer of every cell (MERFISH 'Layer annotation')
  b  normalised depth from pia, in the 10 depth bins used by the tissue model (17_spatiotemporal_maps.py)
  c  glutamatergic subclasses grouped by their home layer
  The section is rotated so the pia is at the top (direction of increasing depth fitted on the cells).

Fig_trajectory_on_tissue  (Fig. 1 / graphical abstract; an illustration, not evidence)
  column 1  ProgVI change of a gene in one subclass along the progression path: median and 95% range over
            the 5 seeds + 30 donor bootstrap runs; dot = midpoint t50 (consensus)
  columns 2-5  the same change at four points of the path, drawn on the cells of that subclass in a
            low-pathology MERFISH section (other cells grey). ProgVI trajectories are per subclass, so every cell
            of the subclass gets the same value: the picture shows WHERE the cells that change sit in the cortex,
            not a measured spatial change. Pairs: significant in the donor-level test (q_prog <= 0.1), ProgVI
            direction agrees with the test, significant in >= 3/5 seeds, and from different layers / classes.

Reads ../data: section_<id>.csv.gz (19_export_sections.py), trajectories.csv, pairs.csv
Writes ../figures: FigS_layers.png/.pdf, Fig_trajectory_on_tissue.png/.pdf
Usage:  python make_illustrations.py [--layers_section ID] [--tissue_section ID]
"""
import argparse
import glob
import os

import logging
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm, TwoSlopeNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")

INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
BG = "#e4e4e4"                                                   # cells not highlighted
DIVERGE = LinearSegmentedColormap.from_list("bwr_ref", ["#1b64be", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])
# ordinal blue ramp (reference sequential steps 250 -> 700), one step per layer
LAYER_ORDER = ["L1", "L2/3", "L4", "L5", "L6", "WM"]
LAYER_COL = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1757ac", "#0e3d7e"]
# glutamatergic subclasses grouped by home layer; ordinal orange ramp (second sequential context)
GLUT_GROUPS = [("L2/3 IT", ["L2/3 IT"]), ("L4 IT", ["L4 IT"]), ("L5 IT / ET / NP", ["L5 IT", "L5 ET", "L5/6 NP"]),
               ("L6 IT / CT", ["L6 IT", "L6 IT Car3", "L6 CT"]), ("L6b", ["L6b"])]
GLUT_COL = ["#fbc6a3", "#f7a06c", "#f47230", "#c9531a", "#8f3a10"]
SNRNA_TO_MERFISH = {"Immune": ["Microglia-PVM"], "VLMC & Perivascular": ["VLMC"]}
QPTS = [0.25, 0.5, 0.75, 1.0]

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5, "axes.titlesize": 6.5,
    "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": QUIET, "ytick.color": QUIET,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def load_section(sid):
    f = os.path.join(DATA, f"section_{sid}.csv.gz")
    S = pd.read_csv(f, low_memory=False)
    S["layer"] = S.layer.astype(str).replace({"nan": np.nan})
    return S


def orient(S):
    """Rotate so depth from pia increases downward (fit depth ~ x + y on the cells that have depth)."""
    x, y = S.x.to_numpy(float), S.y.to_numpy(float)
    m = S.depth.notna().to_numpy()
    cx, cy = x.mean(), y.mean()
    if m.sum() > 50:
        A = np.c_[x[m] - cx, y[m] - cy, np.ones(m.sum())]
        b = np.linalg.lstsq(A, S.depth.to_numpy(float)[m], rcond=None)[0]
        ang = np.arctan2(b[1], b[0])                              # direction of increasing depth
    else:
        ang = -np.pi / 2
    rot = -np.pi / 2 - ang                                        # map that direction to -y (down)
    c, s = np.cos(rot), np.sin(rot)
    X, Y = c * (x - cx) - s * (y - cy), s * (x - cx) + c * (y - cy)
    S = S.copy()
    S["X"], S["Y"] = X, Y
    return S


def column(S):
    """Cells of the annotated cortical column (cells with a normalised depth; the cells the tissue model uses)."""
    return S[S.depth.notna()]


def section_axes(ax, S):
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    pad = 0.02 * (S.Y.max() - S.Y.min())
    ax.set_xlim(S.X.min() - pad, S.X.max() + pad)
    ax.set_ylim(S.Y.min() - pad, S.Y.max() + pad)


def scalebar(ax, S, um=500):
    """Assumes coordinates in micrometres (SEA-AD MERFISH obsm['spatial'])."""
    x0, y0 = S.X.min(), S.Y.min()
    ax.plot([x0, x0 + um], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + um / 2, y0 - 0.015 * (S.Y.max() - S.Y.min()), f"{um} µm", ha="center", va="top", fontsize=5.5)


def dot_size(n):
    return float(np.clip(9000 / max(n, 1), 0.15, 2.0))


# ----------------------------------------------------------------------------- figure S: layers
def fig_layers(S, sid):
    S = orient(S)
    K = column(S)
    asp_full = (S.X.max() - S.X.min()) / (S.Y.max() - S.Y.min())
    asp_col = (K.X.max() - K.X.min()) / (K.Y.max() - K.Y.min())
    hmap = 3.0
    fig = plt.figure(figsize=(hmap * (asp_full + 2 * asp_col) + 0.6, hmap + 1.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[asp_full, asp_col, asp_col], height_ratios=[hmap, 0.62],
                          wspace=0.08, hspace=0.03, top=1 - 0.32 / (hmap + 1.0), bottom=0.01, left=0.03, right=0.97)
    axs = [fig.add_subplot(gs[0, j]) for j in range(3)]
    leg = [fig.add_subplot(gs[1, j]) for j in range(3)]
    for a in leg:
        a.axis("off")
    meta = S.iloc[0]
    ms = 4
    # a whole section, annotated column coloured by layer
    ax = axs[0]
    ds = dot_size(len(S))
    ax.scatter(S.X, S.Y, s=ds, c=BG, lw=0, rasterized=True)
    hs = []
    for lay, col in zip(LAYER_ORDER, LAYER_COL):
        d = K[K.layer == lay]
        ax.scatter(d.X, d.Y, s=ds, c=col, lw=0, rasterized=True)
        hs.append(plt.Line2D([], [], ls="", marker="o", ms=ms, color=col, label=f"{lay} ({len(d):,})"))
    section_axes(ax, S)
    scalebar(ax, S, 1000)
    ax.set_title("Whole section; annotated column by layer", loc="left")
    leg[0].legend(handles=hs, loc="upper left", ncol=3, frameon=False, handletextpad=0.1, columnspacing=0.8)
    panel_label(ax, "a")
    # b column, depth bins
    ds = dot_size(len(K)) * 1.6
    ax = axs[1]
    nb = 10
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.25, 0.95, nb)))
    norm = BoundaryNorm(np.linspace(0, 1, nb + 1), nb)
    m = K.depth < 1
    ax.scatter(K.X[~m], K.Y[~m], s=ds, c=BG, lw=0, rasterized=True)
    sc = ax.scatter(K.X[m], K.Y[m], s=ds, c=K.depth[m], cmap=cmap, norm=norm, lw=0, rasterized=True)
    section_axes(ax, K)
    scalebar(ax, K, 500)
    ax.set_title("Depth from pia\n(10 model bins)", loc="left")
    cax = leg[1].inset_axes([0.0, 0.80, 1.0, 0.12])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 0.4, 0.6, 1])
    cb.ax.set_xticklabels(["0 pia", "0.4", "0.6", "1"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    leg[1].text(0.0, 0.45, "grey: white matter (removed\nfrom the tissue model)", transform=leg[1].transAxes,
                fontsize=5.5, color=QUIET, va="top")
    panel_label(ax, "b")
    # c column, glutamatergic subclasses
    ax = axs[2]
    ax.scatter(K.X, K.Y, s=ds, c=BG, lw=0, rasterized=True)
    hs = []
    for (lab, members), col in zip(GLUT_GROUPS, GLUT_COL):
        d = K[K.subclass.isin(members)]
        ax.scatter(d.X, d.Y, s=ds * 1.2, c=col, lw=0, rasterized=True)
        hs.append(plt.Line2D([], [], ls="", marker="o", ms=ms, color=col, label=f"{lab} ({len(d):,})"))
    section_axes(ax, K)
    ax.set_title("Glutamatergic\nsubclasses", loc="left")
    leg[2].legend(handles=hs, loc="upper left", ncol=1, frameon=False, handletextpad=0.1, labelspacing=0.25)
    panel_label(ax, "c")
    br = str(meta.braak).replace("Braak", "").strip()
    th = str(meta.thal).replace("Thal", "").strip()
    # section, donor and cell numbers are given in the figure legend
    print(f"MERFISH section {sid} | donor {meta.donor}, Braak {br}, Thal {th} | {len(S):,} cells, "
          f"{len(K):,} in the annotated column")
    save(fig, "FigS_layers")


# ----------------------------------------------------------------------------- figure: trajectories on tissue
def fig_trajectory(S, sid, R, P):
    S = column(orient(S))
    ds = dot_size(len(S)) * 1.6
    pairs = list(P[["celltype", "gene"]].itertuples(index=False, name=None))
    asp = (S.X.max() - S.X.min()) / max(S.Y.max() - S.Y.min(), 1e-9)      # map width / height
    hrow = 1.6
    wmap = hrow * asp
    fig = plt.figure(figsize=(1.9 + 0.35 + 4 * (wmap + 0.08) + 0.3, (hrow + 0.42) * len(pairs) + 0.75))
    gs = fig.add_gridspec(len(pairs), 6, width_ratios=[1.9, 0.35] + [wmap] * 4, wspace=0.08, hspace=0.42,
                          top=1 - 0.4 / ((hrow + 0.42) * len(pairs) + 0.75), bottom=0.1, left=0.08, right=0.95)
    meta = S.iloc[0]
    for i, (ct, g) in enumerate(pairs):
        r = R[(R.subclass == ct) & (R.gene == g)]
        W = r.pivot_table(index="q", columns="run", values="f")
        q = W.index.to_numpy()
        med, lo, hi = W.median(axis=1).to_numpy(), W.quantile(0.025, axis=1).to_numpy(), W.quantile(0.975, axis=1).to_numpy()
        info = P[(P.celltype == ct) & (P.gene == g)].iloc[0]
        vmax = float(np.nanmax(np.abs(med))) or 0.1                 # colour scale: largest median change
        ylim = float(np.nanmax(np.abs(np.r_[lo, hi, med]))) * 1.08
        # trajectory
        ax = fig.add_subplot(gs[i, 0])
        ax.axhline(0, color=AXIS, lw=0.6)
        ax.fill_between(q, lo, hi, color=BLUE, alpha=0.18, lw=0)
        ax.plot(q, med, color=BLUE, lw=1.6)
        t50 = float(info.path_t50_consensus)
        ax.plot([t50], [np.interp(t50, q, med)], "o", ms=3.5, color=BLUE, mec="white", mew=0.6)
        for qq in QPTS:
            ax.axvline(qq, color=GRID, lw=0.6, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-ylim, ylim)
        ax.set_ylabel("ln fold change")
        ax.grid(False)
        ax.set_title(f"$\\bf{{{g}}}$ in {ct}   ·   q$_{{prog}}$ = {info.q_prog:.2g}, t$_{{50}}$ = {t50:.2f}",
                     loc="left", fontsize=6.5)
        if i == len(pairs) - 1:
            ax.set_xlabel("disease progression (path quantile)")
            ax.set_xticks([0] + QPTS)
        else:
            ax.set_xticks([0] + QPTS)
            ax.set_xticklabels([])
        if i == 0:
            panel_label(ax, "a", x=-0.18, y=1.08)
        # maps
        members = SNRNA_TO_MERFISH.get(ct, [ct])
        on = S.subclass.isin(members).to_numpy()
        norm = TwoSlopeNorm(0, -vmax, vmax)
        for j, qq in enumerate(QPTS):
            ax = fig.add_subplot(gs[i, 2 + j])
            v = float(np.interp(qq, q, med))
            ax.scatter(S.X[~on], S.Y[~on], s=ds, c=BG, lw=0, rasterized=True)
            ax.scatter(S.X[on], S.Y[on], s=ds * 2.2, c=np.full(on.sum(), v), cmap=DIVERGE, norm=norm, lw=0,
                       rasterized=True)
            section_axes(ax, S)
            ax.set_title(f"{v:+.2f}", fontsize=6, color=INK, pad=1)
            if i == len(pairs) - 1:
                ax.text(0.5, -0.04, f"progression {qq:.2f}", transform=ax.transAxes, ha="center", va="top",
                        fontsize=6.5)
            if i == 0 and j == 0:
                panel_label(ax, "b", x=-0.04, y=1.0)
            if j == 3:
                ax.text(1.02, 0.5, f"{on.sum():,} cells", transform=ax.transAxes, rotation=90, va="center",
                        fontsize=5.5, color=QUIET)
    cax = fig.add_axes([0.55, 0.035, 0.3, 0.008])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=TwoSlopeNorm(0, -1, 1), cmap=DIVERGE), cax=cax,
                      orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.set_xticklabels(["largest decrease", "0", "largest increase"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.ax.set_title("change of the subclass (scale per row)", fontsize=5.5, color=QUIET, pad=2)
    fig.text(0.08, 0.995, f"ProgVI v2.1 trajectories drawn on the cortical column of MERFISH section {sid} "
             f"(layout only); illustration, model prediction",
             fontsize=6, color=QUIET, va="top")
    save(fig, "Fig_trajectory_on_tissue")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers_section", default=None, help="default: the exported section with most cells in the annotated column")
    ap.add_argument("--tissue_section", default=None, help="default: same as --layers_section")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(DATA, "section_*.csv.gz")))
    if not files:
        raise SystemExit("no data/section_*.csv.gz: run 19_export_sections.py on the server and copy them here")
    sids = [os.path.basename(f)[len("section_"):-len(".csv.gz")] for f in files]
    info = pd.read_csv(os.path.join(DATA, "sections.csv")) if os.path.exists(os.path.join(DATA, "sections.csv")) \
        else None
    if args.layers_section is None:
        args.layers_section = (info.sort_values("n_depth").section.iloc[-1] if info is not None else sids[0])
    if args.tissue_section is None:
        args.tissue_section = args.layers_section
    print("layers section:", args.layers_section, "| tissue section:", args.tissue_section)
    fig_layers(load_section(args.layers_section), args.layers_section)
    R = pd.read_csv(os.path.join(DATA, "trajectories.csv"))
    P = pd.read_csv(os.path.join(DATA, "pairs.csv"))
    fig_trajectory(load_section(args.tissue_section), args.tissue_section, R, P)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Figure 1 and Supplementary Figures S1-S2 of Results R1 (Nature Communications layout: 180 mm wide, Arial 5-7 pt).

Main figure (what the reader needs to follow the paper)
  a  study overview: input -> ProgVI -> two kinds of output -> independent validation (schematic)
  b  the two disease times of the 84 SEA-AD donors and the cohort progression path (data)
  c  a real trajectory, read for total change, onset (t50) and width (t20-t80):
     NPTX2 in L4 IT neurons, 5 seeds + 30 donor bootstraps (data)
  (v3: the former panels c, an illustration of the curve family, and e, the trajectory painted on one
   MERFISH section, were removed; panel_c_illustration() and panel_e_merfish() are kept but not used.)
Supplementary
  S1 model architecture with the generative equations
  S2 the family of trajectory shapes and the four example trajectories of the paper

Reads only ../data; writes ../figures/Fig1.{png,pdf} and ../figures/supplementary/FigS{1,2}_*.{png,pdf}
Usage:  python make_fig1.py        (numpy, pandas, matplotlib)
"""
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle  # noqa: E402
from matplotlib import patheffects  # noqa: E402

HALO = [patheffects.withStroke(linewidth=1.6, foreground="white")]   # keeps labels readable over points

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUP = os.path.join(OUT, "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4

INK, QUIET, LIGHT, AXIS, GRID, BG = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#bdbdbd", "#ececec", "#ededed"
BLUE, ORANGE = "#257de0", "#f47230"
AMY, TAU = "#e0a100", "#1b64be"
TINT = {"in": "#f5f5f5", "model": "#eaf2fc", "test": "#fdf0e8", "traj": "#eaf2fc", "val": "#f5f5f5"}
CT = ["#1b64be", "#7fb5f0", "#f47230", "#00b894", "#e0a100", "#9c9c9c"]          # cell-type dots in icons
DIVERGE = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#b3b3b3", "#f59a9a", "#c42f30"])
BRAAK = LinearSegmentedColormap.from_list("braak", ["#d6e8fd", "#7fb5f0", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.5,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic", "legend.frameon": False,
})


def letter(fig, ax, s, dx=-0.0, dy=0.0):
    """Panel letter at the top-left corner of the axes' bounding box (figure coordinates)."""
    b = ax.get_position()
    fig.text(b.x0 + dx, b.y1 + dy, s, fontsize=8, fontweight="bold", va="bottom", ha="left")


def m_shape(t, c, s):
    lo = 1 / (1 + np.exp(s * c))
    hi = 1 / (1 + np.exp(-s * (1 - c)))
    return (1 / (1 + np.exp(-s * (t - c))) - lo) / (hi - lo)


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.6, r=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=LIGHT, lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ============================================================================ a  overview schematic
def icon_donor(ax, x, y, seed, braak, thal):
    rng = np.random.default_rng(seed)
    rbox(ax, x, y, 9.5, 9.5, "white", ec=AXIS, lw=0.5, r=1.2)
    pts = rng.uniform(0.9, 8.6, (26, 2))
    for (px, py), c in zip(pts, rng.choice(len(CT), 26, p=[.3, .2, .2, .12, .1, .08])):
        ax.add_patch(Circle((x + px, y + py), 0.42, color=CT[c], lw=0))
    ax.text(x + 4.75, y - 1.0, f"Thal {thal}\nBraak {braak}", fontsize=4.6, ha="center", va="top", color=QUIET,
            linespacing=1.2)


def icon_axes(ax, x, y, w, h):
    ax.plot([x, x, x + w], [y + h, y, y], color=QUIET, lw=0.5)
    T = pd.read_csv(os.path.join(DATA, "donor_tau_glut_seed0.csv"), index_col=0)
    ax.scatter(x + 0.6 + T.tau_A * (w - 1.2), y + 0.6 + T.tau_T * (h - 1.2), s=0.8, c=T.Braak, cmap=BRAAK, lw=0)
    ax.text(x + w / 2, y - 0.6, "τ_A".replace("_A", "$_A$"), fontsize=4.8, ha="center", va="top", color=AMY)
    ax.text(x - 0.6, y + h / 2, "τ$_T$", fontsize=4.8, ha="right", va="center", color=TAU)


def icon_curve(ax, x, y, w, h, color=BLUE, dot=True):
    t = np.linspace(0, 1, 60)
    ax.plot([x, x, x + w], [y + h, y, y], color=QUIET, lw=0.5)
    m = m_shape(t, 0.45, 9)
    ax.plot(x + t * w, y + 0.5 + m * (h - 1.2), color=color, lw=1.1)
    if dot:
        t50 = 0.45
        ax.add_patch(Circle((x + t50 * w, y + 0.5 + 0.5 * (h - 1.2)), 0.55, color=color, ec="white", lw=0.3,
                            zorder=5))


def icon_test(ax, x, y, w, h):
    rng = np.random.default_rng(3)
    ax.plot([x, x, x + w], [y + h, y, y], color=QUIET, lw=0.5)
    t = rng.uniform(0.05, 0.95, 22)
    v = 0.75 - 0.5 * t + rng.normal(0, 0.08, 22)
    ax.scatter(x + t * w, y + v * h, s=1.6, color=ORANGE, lw=0)
    ax.plot([x + 0.03 * w, x + 0.97 * w], [y + 0.735 * h, y + 0.265 * h], color=INK, lw=0.7)


def panel_a(ax):
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 46)
    ax.axis("off")
    hd = dict(fontsize=6.3, fontweight="bold", va="top")
    sub = dict(fontsize=5.3, va="top", color=QUIET, linespacing=1.3)
    # --- input
    rbox(ax, 0, 2, 38, 42, TINT["in"])
    ax.text(2.5, 41.5, "Input", **hd)
    ax.text(2.5, 37.2, "SEA-AD middle temporal gyrus\n84 donors, snRNA-seq", **sub)
    for i, (b, t) in enumerate([(1, 0), (4, 3), (6, 5)]):
        icon_donor(ax, 2.8 + i * 11.6, 17.5, i + 4, ["0", "IV", "VI"][i], t)
    ax.text(19, 7.2, "nuclei of 24 cell types per donor\n+ amyloid (Thal) and tau (Braak) stage", ha="center",
            fontsize=5.0, va="top", color=QUIET, linespacing=1.3)
    arrow(ax, (38.8, 23), (43.2, 23))
    # --- ProgVI
    rbox(ax, 44, 2, 50, 42, TINT["model"])
    ax.text(46.5, 41.5, "ProgVI", **hd)
    ax.text(46.5, 37.2, "donor-aware generative model", **sub)
    icon_axes(ax, 50.5, 21.5, 10, 10)
    ax.text(64, 30.5, "Each donor:", fontsize=5.5, fontweight="bold", va="top")
    ax.text(64, 26.8, "two disease times,\namyloid (τ$_A$) and tau (τ$_T$)", fontsize=5.3, va="top", linespacing=1.3)
    icon_curve(ax, 50.5, 6.5, 10, 10)
    ax.text(64, 15.5, "Each cell type × gene:", fontsize=5.5, fontweight="bold", va="top")
    ax.text(64, 11.8, "a trajectory along each axis\n(amplitude, onset, steepness)", fontsize=5.3, va="top",
            linespacing=1.3)
    arrow(ax, (94.8, 30), (99.2, 34.5))
    arrow(ax, (94.8, 16), (99.2, 11.5))
    # --- outputs
    rbox(ax, 100, 24.5, 50, 19.5, TINT["test"])
    ax.text(102.5, 41.5, "Does a gene change?", **hd)
    ax.text(102.5, 37.2, "donor-level test on pseudobulk\nexpression; stage-derived τ\n→ q value, direction, axis",
            **sub)
    icon_test(ax, 138.5, 27.5, 9, 9.5)
    rbox(ax, 100, 2, 50, 19.5, TINT["traj"])
    ax.text(102.5, 19, "How does it change?", **hd)
    ax.text(102.5, 14.7, "ProgVI trajectory of\nsignificant genes\n→ onset (t$_{50}$), width, shape", **sub)
    icon_curve(ax, 138.5, 5, 9, 9.5)
    arrow(ax, (150.8, 23), (155.2, 23))
    # --- validation
    rbox(ax, 156, 2, 24, 42, TINT["val"])
    ax.text(158.3, 41.5, "Tested against", **hd)
    items = ["held-out pathology,\ncognition, APOE4", "tissue (MERFISH)", "independent cohort\n(ROSMAP)",
             "simpler analyses"]
    ys = [35.5, 26.5, 20.0, 10.8]
    for t, yy in zip(items, ys):
        ax.add_patch(Circle((159.4, yy - 1.1), 0.7, color=BLUE, lw=0))
        ax.text(161.2, yy, t, fontsize=5.3, va="top", linespacing=1.25)


# ============================================================================ b  disease times
def panel_b(ax, cax):
    T = pd.read_csv(os.path.join(DATA, "donor_tau_glut_seed0.csv"), index_col=0)
    sc = ax.scatter(T.tau_A, T.tau_T, s=7, c=T.Braak, cmap=BRAAK, vmin=0, vmax=6, lw=0.25, edgecolor="white",
                    zorder=2)
    q = np.linspace(0, 1, 51)
    pa, pt = np.quantile(T.tau_A, q), np.quantile(T.tau_T, q)
    ax.plot(pa, pt, color=ORANGE, lw=1.3, zorder=3, solid_capstyle="round")
    for qq, (dx, dy, ha) in zip((0, 0.5, 1), [(0.04, -0.02, "left"), (0.035, -0.07, "left"), (-0.04, 0.03, "right")]):
        i = int(round(qq * 50))
        ax.scatter(pa[i], pt[i], s=12, color=ORANGE, zorder=4, lw=0.4, edgecolor="white")
        ax.text(pa[i] + dx, pt[i] + dy, f"q = {qq:g}", fontsize=5.3, color=ORANGE, ha=ha, va="center",
                zorder=5, path_effects=HALO)
    ax.text(0.97, 0.035, "progression path", color=ORANGE, fontsize=5.3, ha="right", transform=ax.transAxes,
            path_effects=HALO)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_aspect("equal")
    ax.set_xlabel("Amyloid disease time τ$_A$")
    ax.set_ylabel("Tau disease time τ$_T$")
    cb = plt.colorbar(sc, cax=cax, ticks=[0, 2, 4, 6])
    cb.ax.set_yticklabels(["0", "II", "IV", "VI"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.2, pad=1)
    cb.set_label("Braak stage", fontsize=5.3, labelpad=2)


# ============================================================================ c  reading a trajectory
def panel_c_illustration(ax):
    t = np.linspace(0, 1, 300)
    a = 1.0
    c, s = 0.45, 9
    y = a * m_shape(t, c, s)
    ax.plot(t, m_shape(t, 0.45, 0.6), color=AXIS, lw=0.8, ls=(0, (3, 2)))
    ax.plot(t, m_shape(t, 0.3, 30), color=AXIS, lw=0.8)
    ax.text(0.27, 0.93, "switch-like", fontsize=5.0, color=LIGHT, ha="right", va="top")
    ax.text(0.80, 0.66, "linear", fontsize=5.0, color=LIGHT, ha="left", va="top")
    ax.plot(t, y, color=BLUE, lw=1.5)
    t20, t50, t80 = (np.interp(v, y, t) for v in (0.2, 0.5, 0.8))
    for tt, v in ((t20, 0.2), (t80, 0.8)):
        ax.plot(tt, v, "o", ms=2.4, color="white", mec=BLUE, mew=0.7, zorder=5)
    ax.plot(t50, 0.5, "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=6)
    ax.annotate("", (t80, -0.11), (t20, -0.11), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6,
                                                                  shrinkA=0, shrinkB=0))
    ax.text((t20 + t80) / 2, -0.15, "width (t$_{20}$–t$_{80}$)", fontsize=5.2, ha="center", va="top")
    ax.plot([t50, t50], [-0.04, 0.5], color=BLUE, lw=0.5, ls=(0, (1.5, 1.5)))
    ax.text(t50 - 0.03, 0.56, "onset t$_{50}$", fontsize=5.3, ha="right", va="bottom", color=BLUE)
    ax.annotate("", (1.05, 1.0), (1.05, 0.0), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6,
                                                                shrinkA=0, shrinkB=0), annotation_clip=False)
    ax.text(1.08, 0.5, "total\nchange", fontsize=5.2, ha="left", va="center", linespacing=1.15)
    ax.axhline(0, color=AXIS, lw=0.5, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.32, 1.08)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Progression path q")
    ax.set_ylabel("Expression change", labelpad=4)


# ============================================================================ d, e  NPTX2 example
def nptx2():
    R = pd.read_csv(os.path.join(DATA, "trajectories.csv"))
    r = R[(R.gene == "NPTX2") & (R.subclass == "L4 IT")].pivot_table(index="q", columns="run", values="f")
    q = r.index.to_numpy()
    P = pd.read_csv(os.path.join(DATA, "pairs.csv"))
    p = P[(P.gene == "NPTX2") & (P.celltype == "L4 IT")].iloc[0]
    return q, r.median(axis=1).to_numpy(), r.quantile(0.025, axis=1).to_numpy(), r.quantile(0.975, axis=1).to_numpy(), p


def panel_c(ax):
    q, med, lo, hi, p = nptx2()
    fc = np.log2(np.e)                                       # natural log -> log2
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.fill_between(q, lo * fc, hi * fc, color=BLUE, alpha=0.16, lw=0)
    ax.plot(q, med * fc, color=BLUE, lw=1.5)
    t20, t50, t80 = (float(p[f"path_t{k}_consensus"]) for k in (20, 50, 80))
    for tt in (t20, t80):                                    # ends of the width
        ax.plot(tt, np.interp(tt, q, med) * fc, "o", ms=2.6, color="white", mec=BLUE, mew=0.7, zorder=5)
    ax.plot(t50, np.interp(t50, q, med) * fc, "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=6)
    ax.text(t50 + 0.05, np.interp(t50, q, med) * fc + 0.02, "t$_{50}$ = " + f"{t50:.2f}", fontsize=5.3,
            color=BLUE, va="bottom", path_effects=HALO)
    # width t20-t80, drawn above the curve with guides down to it
    yw = 0.33
    for tt in (t20, t80):
        ax.plot([tt, tt], [np.interp(tt, q, med) * fc, yw], color=BLUE, lw=0.4, ls=(0, (1.5, 1.5)), zorder=1)
    ax.annotate("", (t80, yw), (t20, yw), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0))
    ax.text((t20 + t80) / 2, yw + 0.04, f"width t$_{{20}}$–t$_{{80}}$ = {t20:.2f}–{t80:.2f}", fontsize=5.0,
            ha="center", va="bottom")
    # total change from q = 0 to q = 1
    end = float(med[-1]) * fc
    ax.annotate("", (1.06, end), (1.06, 0), xycoords="data",
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0), annotation_clip=False)
    ax.text(1.09, end / 2, "total\nchange\n" + f"{end:.2f}".replace("-", "\u2212"), fontsize=5.0, ha="left", va="center", linespacing=1.15,
            transform=ax.transData, clip_on=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.65, 0.5)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Progression path q")
    ax.set_ylabel("Change in expression (log$_2$)")
    ax.text(0.02, 0.03, f"donor-level test q = {p.q_prog:.2f}\nsignificant in {int(round(p.sig_stability * 5))}/5 runs",
            transform=ax.transAxes, fontsize=5.0, color=QUIET, va="bottom", linespacing=1.3)
    ax.set_title("NPTX2 in L4 IT neurons", loc="left", fontsize=6.3, pad=3)


def orient(S):
    x, y = S.x.to_numpy(float), S.y.to_numpy(float)
    m = S.depth.notna().to_numpy()
    cx, cy = x.mean(), y.mean()
    A = np.c_[x[m] - cx, y[m] - cy, np.ones(m.sum())]
    b = np.linalg.lstsq(A, S.depth.to_numpy(float)[m], rcond=None)[0]
    rot = -np.pi / 2 - np.arctan2(b[1], b[0])
    c, s = np.cos(rot), np.sin(rot)
    S = S.copy()
    S["X"], S["Y"] = c * (x - cx) - s * (y - cy), s * (x - cx) + c * (y - cy)
    return S[S.depth.notna() & (S.layer != "WM")]


def panel_e_merfish(fig, axes, cax):
    q, med, _, _, _ = nptx2()
    fc = np.log2(np.e)
    S = orient(pd.read_csv(os.path.join(DATA, "section_H20.33.001.CX28.MTG.02.007.1.02.03.csv.gz"),
                           low_memory=False))
    on = (S.subclass == "L4 IT").to_numpy()
    vmax = 1.0
    norm = TwoSlopeNorm(0, -vmax, vmax)
    for j, (ax, qq) in enumerate(zip(axes, (0, 0.5, 1))):
        v = float(np.interp(qq, q, med)) * fc
        ax.scatter(S.X[~on], S.Y[~on], s=0.12, c=BG, lw=0, rasterized=True)
        sc = ax.scatter(S.X[on], S.Y[on], s=0.45, c=np.full(on.sum(), v), cmap=DIVERGE, norm=norm, lw=0,
                        rasterized=True)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"q = {qq:g}", fontsize=5.6, pad=2)
        if j == 0:
            for lay in ["L1", "L2/3", "L4", "L5", "L6"]:
                yy = S.Y[S.layer == lay].median()
                ax.text(S.X.min() - 25, yy, lay, fontsize=4.8, ha="right", va="center", color=QUIET)
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.0, pad=1)
    cb.set_label("Predicted change in L4 IT cells (log$_2$)", fontsize=5.2, labelpad=2)


# ============================================================================ main figure
def fig1():
    W, H = 180 * MM, 118 * MM
    fig = plt.figure(figsize=(W, H))
    ax_a = fig.add_axes([0.0, 0.595, 1.0, 0.39])
    panel_a(ax_a)
    y0, h = 0.10, 0.40
    ax_b = fig.add_axes([0.075, y0, 0.26, h])                 # square: 0.26 x 180 mm = 0.40 x 118 mm
    cax_b = fig.add_axes([0.345, y0 + h * 0.5, 0.008, h * 0.36])
    ax_c = fig.add_axes([0.53, y0, 0.33, h])
    panel_b(ax_b, cax_b)
    panel_c(ax_c)
    fig.text(0.008, 0.975, "a", fontsize=8, fontweight="bold", va="top")
    top = ax_c.get_position().y1 + 0.045
    for x, l in ((0.005, "b"), (0.455, "c")):
        fig.text(x, top, l, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"Fig1.{ext}"), dpi=450)
    plt.close(fig)


# ============================================================================ Supplementary Fig. S1: architecture
def figS1():
    fig = plt.figure(figsize=(180 * MM, 82 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 82)
    ax.axis("off")
    b = dict(fontsize=5.8, ha="center", va="center", linespacing=1.3)

    def node(x, y, w, h, t, fc):
        rbox(ax, x, y, w, h, fc, ec=AXIS, lw=0.5, r=1.4)
        ax.text(x + w / 2, y + h / 2, t, **b)

    ax.text(3, 79, "Donor branch", fontsize=6.3, fontweight="bold", va="top")
    node(3, 52, 26, 20, "32 cells sampled\nfrom donor d\n(every step)", TINT["in"])
    node(36, 52, 30, 20, "set transformer\n(self-attention +\nattention pooling)\n+ observed stages, age, sex", TINT["model"])
    node(73, 52, 26, 20, "disease times\nτ$_A$, τ$_T$ in (0, 1)\nlogit-normal prior (sd 1.6)", "#fdf3dc")
    node(106, 56, 34, 16, "stage links\nThal ~ ordinal(τ$_A$)\nBraak ~ ordinal(τ$_T$)\nCPS ~ linear(τ$_A$, τ$_T$)", "white")
    arrow(ax, (29.4, 62), (35.6, 62))
    arrow(ax, (66.4, 62), (72.6, 62))
    arrow(ax, (99.4, 64), (105.6, 64))
    ax.text(3, 45, "Cell branch", fontsize=6.3, fontweight="bold", va="top")
    node(3, 20, 26, 18, "counts x$_n$ of cell n\n(cell type k, batch)", TINT["in"])
    node(36, 20, 30, 18, "cell encoder\n(2 × 256 units)", TINT["model"])
    node(73, 20, 26, 18, "cell state z$_n$\n(10 dimensions,\ncell-type prior)", "#fdf3dc")
    arrow(ax, (29.4, 29), (35.6, 29))
    arrow(ax, (66.4, 29), (72.6, 29))
    ax.text(86, 17.5, "adversary with gradient reversal:\nz must not predict τ", fontsize=5.2, ha="center",
            va="top", color=QUIET, linespacing=1.3)
    rbox(ax, 146 - 40, 4, 72, 46, "#eef8f4", ec=AXIS, lw=0.5, r=1.4)
    ax.text(142, 47.5, "Decoder (cell type k, gene g)", fontsize=6.0, fontweight="bold", ha="center", va="top")
    eq = [("log-rate", r"$\eta_{ng} = b_{kg} + h_g(z_n) + f_{kg}(\tau_d, z_n) + u_{dkg}$"),
          ("counts", r"$x_{ng} \sim \mathrm{NB}(\ell_n\,\mathrm{softmax}(\eta_n)_g,\ \theta_{kg})$"),
          ("trajectory", r"$f_{kg} = \sum_{a\in\{A,T\}} (a_{kga} + V_{ga}\cdot z_n)\ m(\tau_a; c_{kga}, s_{kga})$"),
          ("amplitude prior", r"$a_{kga} \sim \pi_a\,\mathcal{N}(0, 0.02^2) + (1-\pi_a)\,\mathcal{N}(0, \sigma_a^2)$"),
          ("donor effect", r"$u_{dkg} \sim \mathcal{N}(0, \sigma_{kg}^2)$, $\sigma_{kg}$ learned")]
    for i, (lab, e) in enumerate(eq):
        yy = 40.5 - i * 7.6
        ax.text(108.5, yy, lab, fontsize=5.0, color=QUIET, va="center", style="italic")
        ax.text(124, yy, e, fontsize=5.6, va="center")
    arrow(ax, (99.4, 58), (105.6, 44), rad=-0.15)
    arrow(ax, (99.4, 29), (105.6, 29))
    ax.text(3, 8.5, "Shape: m(t; c, s) = [σ(s(t − c)) − σ(−sc)] / [σ(s(1 − c)) − σ(−sc)], monotone with m(0) = 0\n"
            "and m(1) = 1; onset c, steepness s (s → 0: straight line).", fontsize=5.2, color=QUIET, va="center",
            linespacing=1.35)
    ax.text(3, 2.5, "Amortised variational inference; one model per cell class (Supplementary Notes 1–2).",
            fontsize=5.2, color=QUIET, va="center")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS1_model_architecture.{ext}"), dpi=450)
    plt.close(fig)


# ============================================================================ Supplementary Fig. S2: shapes + examples
def figS2():
    fig, ax = plt.subplots(1, 2, figsize=(150 * MM, 52 * MM), gridspec_kw={"wspace": 0.38})
    t = np.linspace(0, 1, 200)
    for c, s, col, lab in [(0.3, 20, TAU, "early, switch-like (c = 0.3, s = 20)"),
                           (0.5, 6, BLUE, "mid, graded (c = 0.5, s = 6)"), (0.75, 14, AMY, "late (c = 0.75, s = 14)")]:
        ax[0].plot(t, m_shape(t, c, s), color=col, lw=1.3, label=lab)
    ax[0].plot(t, m_shape(t, 0.5, 0.5), color=LIGHT, lw=0.9, ls=(0, (3, 2)), label="s → 0: straight line")
    ax[0].set_xlabel("Disease time τ$_a$")
    ax[0].set_ylabel("Shape m(τ$_a$)")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(-0.02, 1.05)
    ax[0].legend(loc="lower right", fontsize=5.0, handlelength=1.4)
    R = pd.read_csv(os.path.join(DATA, "trajectories.csv"))
    fc = np.log2(np.e)
    cols = {"NPTX2": BLUE, "PDE10A": TAU, "LMO3": ORANGE, "CREB5": "#00b894"}
    for (ct, g), r in R.groupby(["subclass", "gene"]):
        p = r.pivot_table(index="q", columns="run", values="f")
        q = p.index.to_numpy()
        ax[1].fill_between(q, p.quantile(0.025, axis=1) * fc, p.quantile(0.975, axis=1) * fc, color=cols[g],
                           alpha=0.12, lw=0)
        ax[1].plot(q, p.median(axis=1) * fc, color=cols[g], lw=1.3, label=f"{g} ({ct})")
    ax[1].axhline(0, color=AXIS, lw=0.5)
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("Progression path q")
    ax[1].set_ylabel("Change in expression (log$_2$)")
    ax[1].legend(loc="lower left", fontsize=5.0, ncol=2, columnspacing=0.8, handlelength=1.2)
    for a_, s in zip(ax, "ab"):
        a_.text(-0.2, 1.04, s, transform=a_.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS2_trajectory_shapes.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    figS1()
    figS2()
    print("written Fig1, FigS1, FigS2")

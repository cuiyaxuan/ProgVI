#!/usr/bin/env python
"""
Figure 5 and Supplementary Fig. 14 (Results: how the changes appear in cortical tissue).
Nature Communications layout: 180 mm wide, Arial 5-7 pt.

  Fig. 5a  the interpretable tissue model (schematic): tissue signal at a cortical depth = sum over cell types of
           local share (MERFISH) x baseline expression (snRNA-seq) x ProgVI change; a change of the depth profile is
           split into a composition part and an expression part
  Fig. 5b  agreement of four tissue models with the measured change of depth gradients (validation.csv,
           validation_summary.csv; 51 MERFISH panel genes, 27 donors)
  Fig. 5c  for the 73 genes with a significant within-cell-type change: size of the composition and expression parts
           of the predicted change in depth gradient (genome_maps.csv)
  Fig. 5d  the 706 layer-specific genes by the cell type that carries their signal (genome_maps.csv)
  Supplementary Fig. 14  measured versus predicted change of the depth gradient (ranks; composition-only model)

Reads only ../data.  Usage: python make_fig5.py  (numpy, pandas, scipy, matplotlib; uses Arial when installed)
"""
import logging
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUP = os.path.join(OUT, "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4

INK, QUIET, LIGHT, AXIS, GRID = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#bdbdbd", "#ececec"
COMP, EXPR = "#00a383", "#7d3cb5"            # composition part (teal) / expression part (purple)
BLUE, ORANGE = "#257de0", "#f47230"
CT = {"Astrocyte": "#00b894", "Glut. neuron": "#257de0", "GABA neuron": "#f47230"}

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.8, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
})
MODEL_LABEL = {"comp": "Composition only", "full_gated": "+ significant ProgVI changes",
               "full": "+ all ProgVI curves", "linear": "+ linear snRNA-seq slopes"}


def rbox(ax, x, y, w, h, fc, ec="none", lw=0.6, r=1.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=LIGHT, lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=color, lw=lw, shrinkA=0, shrinkB=0))


# ============================================================================ a  schematic
def column(ax, x0, y0, w, h, seed, astro_extra=0.0, title=""):
    """A cortical column with layers and cells; astro_extra raises the share of astrocytes in the upper layers."""
    rng = np.random.default_rng(seed)
    layers = [("L1", 0.10), ("L2/3", 0.30), ("L4", 0.12), ("L5", 0.16), ("L6", 0.32)]
    y = y0 + h
    for i, (lab, frac) in enumerate(layers):
        hh = h * frac
        ax.add_patch(Rectangle((x0, y - hh), w, hh, fc="#f7f7f7" if i % 2 == 0 else "#efefef", ec="none"))
        if title == "early":
            ax.text(x0 - 1.0, y - hh / 2, lab, fontsize=4.8, ha="right", va="center", color=QUIET)
        n = int(26 * frac / 0.3 * w / 14) + 3
        depth_mid = (y0 + h - (y - hh / 2)) / h
        p_astro = (0.55 if i == 0 else 0.12) + (astro_extra if i <= 1 else 0)
        p_glut = 0.0 if i == 0 else 0.62
        p = np.array([p_astro, p_glut, max(0.05, 1 - p_astro - p_glut)])
        p = p / p.sum()
        kinds = rng.choice(3, n, p=p)
        for k in kinds:
            cx, cy = x0 + rng.uniform(0.8, w - 0.8), y - rng.uniform(0.6, hh - 0.6)
            ax.add_patch(Circle((cx, cy), 0.55, color=list(CT.values())[k], lw=0))
        y -= hh
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=AXIS, lw=0.5))
    ax.text(x0 + w / 2, y0 + h + 1.2, title, ha="center", va="bottom", fontsize=5.6, fontweight="bold")


def panel_a(ax):
    ax.set_xlim(0, 118)
    ax.set_ylim(0, 50)
    ax.axis("off")
    column(ax, 6, 6, 14, 36, 1, 0.0, "early")
    column(ax, 25, 6, 14, 36, 2, 0.25, "late")
    ax.text(5, 2.5, "pia at top; MERFISH cells of the annotated column", fontsize=4.8, color=QUIET, va="center")
    for i, (k, c) in enumerate(CT.items()):
        ax.add_patch(Circle((43.5, 39 - i * 3.4), 0.7, color=c, lw=0))
        ax.text(45, 39 - i * 3.4, k, fontsize=5.0, va="center")
    # equation
    rbox(ax, 58, 30, 59, 14, "#f5f5f5")
    ax.text(87.5, 41.5, "Tissue signal of gene g at depth j", ha="center", va="top", fontsize=5.8, fontweight="bold")
    ax.text(87.5, 36.5, "= Σ$_{cell\\ types\\ k}$  share$_k$(j, t) × baseline$_{kg}$ × change$_{kg}$(t)", ha="center",
            va="top", fontsize=5.8)
    ax.text(73.5, 31.4, "MERFISH", ha="center", va="bottom", fontsize=4.8, color=COMP)
    ax.text(91.5, 31.4, "snRNA-seq", ha="center", va="bottom", fontsize=4.8, color=QUIET)
    ax.text(106.5, 31.4, "ProgVI", ha="center", va="bottom", fontsize=4.8, color=EXPR)
    arrow(ax, (40.5, 24), (57.5, 24))
    # decomposition
    rbox(ax, 58, 4, 27, 21, "#e6f6f2")
    ax.text(71.5, 22.5, "Composition part", ha="center", va="top", fontsize=5.8, fontweight="bold", color=COMP)
    ax.text(71.5, 18.0, "late cell shares,\nearly expression", ha="center", va="top", fontsize=5.2, linespacing=1.3)
    ax.text(71.5, 9.5, "cell types gained or\nlost at some depths", ha="center", va="top", fontsize=4.9, color=QUIET,
            linespacing=1.3)
    rbox(ax, 90, 4, 27, 21, "#f1e8f8")
    ax.text(103.5, 22.5, "Expression part", ha="center", va="top", fontsize=5.8, fontweight="bold", color=EXPR)
    ax.text(103.5, 18.0, "early cell shares,\nlate expression", ha="center", va="top", fontsize=5.2, linespacing=1.3)
    ax.text(103.5, 9.5, "significant changes\nwithin cell types", ha="center", va="top", fontsize=4.9, color=QUIET,
            linespacing=1.3)
    ax.text(87.5, 14.5, "+", ha="center", va="center", fontsize=9, color=QUIET)
    ax.text(87.5, 27.3, "change of the depth profile, early → late", ha="center", va="center", fontsize=5.0,
            color=QUIET)


# ============================================================================ b  model comparison
def panel_b(ax):
    S = pd.read_csv(os.path.join(DATA, "validation_summary.csv")).set_index("model")
    order = ["comp", "full_gated", "full", "linear"]
    col = {"comp": COMP, "full_gated": EXPR, "full": LIGHT, "linear": LIGHT}
    ys = np.arange(len(order))[::-1]
    for y, m in zip(ys, order):
        r = S.loc[m]
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col[m], lw=1.1)
        ax.plot(r.spearman_beta, y, "o", ms=4.2, color=col[m], mec="white", mew=0.5, zorder=3)
        ax.text(0.98, y, f"p = {r.p_perm:.2f}", ha="right", va="center", fontsize=5.2, color=QUIET,
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_LABEL[m] for m in order], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.1, 0.95)
    ax.set_xticks([0, 0.25, 0.5])
    ax.set_ylim(-0.6, 3.6)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Agreement with measured change\nof depth gradients (Spearman ρ)")
    d = S.loc["full_gated - comp"]
    ax.text(0.98, 1.0, f"gain from significant changes:\nΔρ = {d.spearman_beta:.3f} (95% CI {d.ci_lo:.3f}–{d.ci_hi:.3f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.0, color=QUIET, linespacing=1.3)


# ============================================================================ c  parts for significant genes
def panel_c(ax):
    G = pd.read_csv(os.path.join(DATA, "genome_maps.csv"))
    s = G[G.n_gated_pairs > 0]
    c, e = s.d_gradient_comp_only.abs().to_numpy(), s.d_gradient_expr_only.abs().to_numpy()
    rng = np.random.default_rng(0)
    j0, j1 = rng.uniform(-0.08, 0.08, len(c)), 1 + rng.uniform(-0.08, 0.08, len(e))
    for x0, x1, a_, b_ in zip(j0, j1, c, e):
        ax.plot([x0, x1], [a_, b_], color=GRID, lw=0.4, zorder=1)
    ax.scatter(j0, c, s=6, color=COMP, lw=0, zorder=2)
    ax.scatter(j1, e, s=6, color=EXPR, lw=0, zorder=2)
    for x, v, col in ((0, np.median(c), COMP), (1, np.median(e), EXPR)):
        ax.plot([x - 0.22, x + 0.22], [v, v], color=INK, lw=1.1, zorder=3)
        ax.text(x + 0.27, v, f"{v:.3f}", fontsize=5.2, va="center")
    for x, v in zip(j1, e):
        if v > 0.6:
            ax.annotate(f"{v:.2f}", (x, 0.6), (x + 0.12, 0.585), fontsize=4.8, color=QUIET, va="center",
                        annotation_clip=False, arrowprops=dict(arrowstyle="-|>", color=QUIET, lw=0.4,
                                                               mutation_scale=4))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Composition\npart", "Expression\npart"], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 1.6)
    ax.set_ylim(-0.01, 0.6)
    ax.set_ylabel("|Change in depth gradient|")
    ax.text(0.02, 0.99, f"{len(s)} genes with a significant\nchange within a cell type", transform=ax.transAxes,
            ha="left", va="top", fontsize=5.0, color=QUIET, linespacing=1.3)


# ============================================================================ d  carriers of layer-specific genes
def panel_d(ax):
    G = pd.read_csv(os.path.join(DATA, "genome_maps.csv"))
    L = G[G.layer_specific]
    v = L.carrier_subclass.value_counts()
    top = v.head(5)
    other = v.iloc[5:].sum()
    names = list(top.index) + (["Other"] if other else [])
    vals = list(top.values) + ([other] if other else [])
    ys = np.arange(len(names))[::-1]
    ax.barh(ys, vals, color=[COMP] + [LIGHT] * (len(vals) - 1), height=0.62, lw=0)
    for y, n in zip(ys, vals):
        ax.text(n + 10, y, str(n), va="center", fontsize=5.3)
    ax.set_yticks(ys)
    ax.set_yticklabels(names, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 720)
    ax.set_xticks([0, 300, 600])
    ax.set_xlabel("Layer-specific genes")
    drv = (L.driver == "cell loss").mean()
    ax.text(0.98, 0.02, f"{len(L)} genes; {drv:.0%} driven\nby cell composition", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.2, color=QUIET, linespacing=1.3)


def fig5():
    fig = plt.figure(figsize=(180 * MM, 118 * MM))
    axa = fig.add_axes([0.0, 0.55, 0.64, 0.43])
    axb = fig.add_axes([0.82, 0.62, 0.17, 0.33])
    axc = fig.add_axes([0.08, 0.10, 0.30, 0.36])
    axd = fig.add_axes([0.60, 0.10, 0.30, 0.33])
    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    panel_d(axd)
    for x, y, l in ((0.005, 0.975, "a"), (0.655, 0.975, "b"), (0.005, 0.50, "c"), (0.475, 0.50, "d")):
        fig.text(x, y, l, fontsize=8, fontweight="bold", va="top")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig5.{ext}"), dpi=450)
    plt.close(fig)


def figS14():
    V = pd.read_csv(os.path.join(DATA, "validation.csv"))
    x, y = stats.rankdata(V.beta_comp), stats.rankdata(V.beta_measured)
    sig = (V.p_measured < 0.05).to_numpy()
    fig, ax = plt.subplots(figsize=(70 * MM, 66 * MM))
    ax.scatter(x[~sig], y[~sig], s=9, color=LIGHT, lw=0, label="measured change p ≥ 0.05")
    ax.scatter(x[sig], y[sig], s=11, color=COMP, lw=0, label=f"measured change p < 0.05 ({sig.sum()})")
    rho = stats.spearmanr(V.beta_comp, V.beta_measured)[0]
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}\n{len(V)} genes, 27 donors", transform=ax.transAxes, va="top",
            fontsize=5.5, color=QUIET, linespacing=1.3)
    ax.set_xlabel("Predicted change of depth gradient\n(composition-only model; rank)")
    ax.set_ylabel("Measured change of depth gradient (rank)")
    ax.legend(loc="lower right", fontsize=5.2)
    ax.set_xlim(0, len(V) + 1)
    ax.set_ylim(0, len(V) + 1)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS14_measured_vs_predicted.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig5()
    figS14()
    print("written Fig5 and Supplementary Fig. 14")

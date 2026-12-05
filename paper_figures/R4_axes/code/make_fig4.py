#!/usr/bin/env python
"""
Figure 4 and Supplementary Figures 9-11 (Results: amyloid versus tau attribution).
Nature Communications layout: 180 mm wide, Arial 5-7 pt. Colours as in Fig. 2: amber = amyloid axis, blue = tau axis,
purple = both, grey = shared (neither axis significant alone).

  Fig. 4a  axis calls of the 92 significant pairs by class (donor-level two-axis test, alpha = 0.05)
  Fig. 4b  donor-level slopes along the two stage-derived axes for all 92 pairs; PDE10A (10 subclasses) ringed;
           selected genes labelled
  Fig. 4c  share of each change attributed to the amyloid axis by the donor-level test and by the ProgVI amplitudes
  Supplementary Fig. 9   axis calls per subclass
  Supplementary Fig. 10  slopes of representative genes in every subclass
  Supplementary Fig. 11  pair-by-pair agreement of the two attributions

Reads only ../data.  Usage: python make_fig4.py  (numpy, pandas, scipy, matplotlib; uses Arial when installed)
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUP = os.path.join(OUT, "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4

INK, QUIET, LIGHT, AXIS, GRID = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#bdbdbd", "#ececec"
AMY, TAU, BOTH, SHARED = "#d99a00", "#1b64be", "#8e44ad", "#b3b3b3"
CALL_COL = {"tau": TAU, "amyloid": AMY, "both": BOTH, "shared": SHARED}
CALL_NAME = {"tau": "Tau only", "amyloid": "Amyloid only", "both": "Both", "shared": "Shared"}
CLASS_NAME = {"glut": "Glutamatergic", "gaba": "GABAergic", "nonneuronal": "Non-neuronal"}

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.8, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
})


def load():
    return pd.read_csv(os.path.join(DATA, "fig5_axis_pairs.csv"))


# ============================================================================ a  calls by class
def panel_a(ax, P):
    rows = [("glut", "Glutamatergic"), ("gaba", "GABAergic"), ("nonneuronal", "Non-neuronal")]
    calls = ["tau", "shared", "both", "amyloid"]
    ys = [2.4, 1.2, 0]
    for (cls, name), y in zip(rows, ys):
        d = P[P["class"] == cls]
        x = 0
        for c in calls:
            n = int((d.axis == c).sum())
            if n:
                ax.barh(y, n, left=x, color=CALL_COL[c], height=0.62, lw=0)
                if n >= 3:
                    ax.text(x + n / 2, y, str(n), ha="center", va="center", fontsize=5.4,
                            color="white" if c in ("tau", "both") else INK)
            x += n
        ax.text(x + 0.8, y, f"{len(d)}", va="center", fontsize=5.4, color=QUIET)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 64)
    ax.set_ylim(-0.6, 3.0)
    ax.set_xlabel("Significant genes")
    n = P[P["class"] != "nonneuronal"]
    k = int((n.lead_axis == "T").sum())
    p = stats.binomtest(k, len(n)).pvalue
    ax.text(0.99, 0.02, f"neurons: tau leads in\n{k} of {len(n)} (binomial p = {p:.3f})", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.3, color=QUIET, linespacing=1.3)
    h = [Patch(color=CALL_COL[c], label=CALL_NAME[c]) for c in ("tau", "amyloid", "both", "shared")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=5.3, handlelength=1.0,
              handleheight=0.8, columnspacing=0.9)


# ============================================================================ b  slope plane
def panel_b(ax, P):
    lim = (-2.2, 1.6)
    ax.axhline(0, color=AXIS, lw=0.5, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.5, zorder=0)
    ax.plot(lim, lim, color=AXIS, lw=0.5, ls=(0, (3, 3)), zorder=0)
    for c in ("shared", "both", "amyloid", "tau"):
        d = P[P.axis == c]
        ax.scatter(d.lm_beta_A, d.lm_beta_T, s=9, color=CALL_COL[c], edgecolor="white", lw=0.3, zorder=2)
    pde = P[P.gene == "PDE10A"]
    ax.scatter(pde.lm_beta_A, pde.lm_beta_T, s=26, facecolor="none", edgecolor=INK, lw=0.6, zorder=3)
    ax.annotate(f"PDE10A\n({len(pde)} subclasses)", (pde.lm_beta_A.iloc[0], pde.lm_beta_T.iloc[0]), (0.25, -1.85),
                fontsize=5.3, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=QUIET, lw=0.4,
                                                                       shrinkA=1, shrinkB=3))
    lab = {("L4 IT", "NPTX2"): (-1.55, -1.3), ("L4 IT", "BDNF"): (0.25, -1.2), ("L5 IT", "ALPL"): (-1.95, 0.45),
           ("L6 CT", "ERBB4"): (-1.95, 0.75), ("Chandelier", "NOX4"): (-1.95, 0.15),
           ("Immune", "PTPRG"): (0.55, 1.35), ("Astrocyte", "CREB5"): (0.95, 1.0)}
    for (ct, g), (tx, ty) in lab.items():
        r = P[(P.celltype == ct) & (P.gene == g)].iloc[0]
        ax.annotate(f"{g} ({ct})", (r.lm_beta_A, r.lm_beta_T), (tx, ty), fontsize=5.0, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=LIGHT, lw=0.4, shrinkA=1, shrinkB=2))
    ax.text(-0.1, -2.12, "changes with tau", fontsize=5.0, color=TAU, ha="right", va="bottom", style="italic")
    ax.text(-2.12, -0.5, "changes with\namyloid", fontsize=5.0, color=AMY, ha="left", va="top", style="italic")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xticks([-2, -1, 0, 1])
    ax.set_yticks([-2, -1, 0, 1])
    ax.set_xlabel("Slope along amyloid axis τ$_A$")
    ax.set_ylabel("Slope along tau axis τ$_T$")


# ============================================================================ c  test vs model attribution
def panel_c(ax, P):
    d = P[["share_A_donor", "share_A_model"]].dropna()
    rng = np.random.default_rng(0)
    for i, (col, name, c) in enumerate([("share_A_donor", "Donor-level\ntest", INK), ("share_A_model", "ProgVI\namplitudes", QUIET)]):
        v = d[col].to_numpy()
        x = i + rng.uniform(-0.17, 0.17, len(v))
        ax.scatter(x, v, s=5, color=LIGHT if i else "#7a7a7a", lw=0, alpha=0.9, zorder=2)
        q1, m, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=1.3, zorder=3)
        ax.plot([i, i], [q1, q3], color=INK, lw=0.8, zorder=3)
        ax.text(i + 0.32, m, f"{m:.2f}", fontsize=5.4, va="center", ha="left")
    for a_, b_ in zip(d.share_A_donor.to_numpy()[:0], d.share_A_model.to_numpy()[:0]):
        pass
    p = stats.wilcoxon(d.share_A_model, d.share_A_donor).pvalue
    ax.plot([0, 0, 1, 1], [1.04, 1.07, 1.07, 1.04], color=QUIET, lw=0.5)
    ax.text(0.5, 1.085, f"Wilcoxon p = {p:.0e}".replace("e-0", " × 10$^{-") + "}$", ha="center", va="bottom",
            fontsize=5.2, color=QUIET)
    ax.axhline(0.5, color=AXIS, lw=0.5, ls=(0, (3, 3)), zorder=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Donor-level\ntest", "ProgVI\namplitudes"], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.6)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("Share of change on amyloid axis")
    ax.text(1.55, 0.03, "tau", fontsize=5.0, color=TAU, ha="right", style="italic")
    ax.text(1.55, 0.97, "amyloid", fontsize=5.0, color=AMY, ha="right", va="top", style="italic")


def fig4():
    P = load()
    fig = plt.figure(figsize=(180 * MM, 68 * MM))
    axa = fig.add_axes([0.105, 0.52, 0.27, 0.34])
    axb = fig.add_axes([0.45, 0.14, 0.27, 0.80])
    axc = fig.add_axes([0.81, 0.14, 0.17, 0.72])
    panel_a(axa, P)
    panel_b(axb, P)
    panel_c(axc, P)
    # small explanatory text under a
    fig.text(0.02, 0.36, "Two-axis donor-level test on stage-derived disease times\n"
                         "(log expression ~ covariates + τ$_A$ + τ$_T$, α = 0.05):\n"
                         "tau only, p$_T$ < α ≤ p$_A$;  amyloid only, p$_A$ < α ≤ p$_T$;\n"
                         "shared, neither axis significant alone.", fontsize=5.2, color=QUIET, va="top",
             linespacing=1.4)
    fig.text(0.005, 0.965, "a", fontsize=8, fontweight="bold", va="top")
    fig.text(0.40, 0.965, "b", fontsize=8, fontweight="bold", va="top")
    fig.text(0.745, 0.965, "c", fontsize=8, fontweight="bold", va="top")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig4.{ext}"), dpi=450)
    plt.close(fig)


# ============================================================================ supplementary
def figS9():
    C = pd.read_csv(os.path.join(DATA, "fig5a_axis_counts.csv"))
    order = {"glut": 0, "gaba": 1, "nonneuronal": 2}
    C = C.assign(o=C["class"].map(order)).sort_values(["o", "tau"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(85 * MM, 75 * MM))
    ys = np.arange(len(C))[::-1]
    for y, r in zip(ys, C.itertuples()):
        x = 0
        for c in ("tau", "shared", "both", "amyloid"):
            n = getattr(r, c)
            ax.barh(y, n, left=x, color=CALL_COL[c], height=0.7, lw=0)
            x += n
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.celltype}" for r in C.itertuples()], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Significant genes")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    h = [Patch(color=CALL_COL[c], label=CALL_NAME[c]) for c in ("tau", "amyloid", "both", "shared")]
    ax.legend(handles=h, loc="lower right", fontsize=5.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS9_axis_calls_by_subclass.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS10():
    B = pd.read_csv(os.path.join(DATA, "fig5bc_genes.csv"))
    cmap = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])
    order = ["glut", "gaba", "nonneuronal"]
    cts = (B[["class", "celltype"]].drop_duplicates().assign(o=lambda t: t["class"].map({c: i for i, c in enumerate(order)}))
           .sort_values(["o", "celltype"]).celltype.tolist())
    genes = ["PDE10A", "NPTX2", "KCNN2", "RPH3A", "UST", "ST8SIA2", "PTPRG", "CD9", "CREB5"]
    fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 62 * MM), sharey=True, gridspec_kw={"wspace": 0.1})
    v = 1.5
    for ax, col, ttl in zip(axs, ["lm_beta_A", "lm_beta_T"], ["Slope along amyloid axis τ$_A$", "Slope along tau axis τ$_T$"]):
        M = B.pivot_table(index="gene", columns="celltype", values=col).reindex(index=genes, columns=cts)
        Q = B.pivot_table(index="gene", columns="celltype", values="q_prog").reindex(index=genes, columns=cts)
        im = ax.imshow(np.clip(M.to_numpy(float), -v, v), cmap=cmap, vmin=-v, vmax=v, aspect="auto")
        for (i, j), q in np.ndenumerate(Q.to_numpy(float)):
            if np.isfinite(q) and q <= 0.1:
                ax.text(j, i + 0.12, "*", ha="center", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(cts)))
        ax.set_xticklabels(cts, rotation=90, fontsize=5.3, color=INK)
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(genes, color=INK)
        ax.set_title(ttl, loc="left", fontsize=6.3, x=0.03)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.015)
    cb.set_label("Donor-level slope (log$_2$ CPM per unit disease time)", fontsize=5.5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5, length=0)
    for a_, s in zip(axs, "ab"):
        a_.text(-0.1, 1.05, s, transform=a_.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS10_representative_genes.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS11(P):
    d = P.dropna(subset=["share_A_donor", "share_A_model"])
    col = {"glut": "#257de0", "gaba": "#f47230", "nonneuronal": "#00b894"}
    fig, ax = plt.subplots(figsize=(70 * MM, 66 * MM))
    for c in ("gaba", "glut", "nonneuronal"):
        g = d[d["class"] == c]
        ax.scatter(g.share_A_donor, g.share_A_model, s=9, color=col[c], edgecolor="white", lw=0.3,
                   label=f"{CLASS_NAME[c]} ({len(g)})")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=0.5, ls=(0, (3, 3)))
    rho = stats.spearmanr(d.share_A_donor, d.share_A_model)[0]
    ax.text(0.03, 0.97, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=5.5, color=QUIET)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Amyloid share, donor-level test")
    ax.set_ylabel("Amyloid share, ProgVI amplitudes")
    ax.legend(loc="lower right", fontsize=5.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS11_attribution_agreement.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    P = load()
    fig4()
    figS9()
    figS10()
    figS11(P)
    print("written Fig4 and Supplementary Figs 9-11")

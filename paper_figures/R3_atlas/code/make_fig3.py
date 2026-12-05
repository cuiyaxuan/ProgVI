#!/usr/bin/env python
"""
Figure 3 and Supplementary Figures 5-8 (Results: which cell types and genes change, and when).
Nature Communications layout: 180 mm wide, Arial 5-7 pt. One colour code throughout: blue = decrease,
red = increase (direction from the donor-level test).

  Fig. 3a  significant cell type-gene pairs per subclass (q_prog <= 0.1), by direction; solid = significant in
           >= 3 of 5 training runs
  Fig. 3b  timing of the 71 pairs whose ProgVI trajectory agrees in direction with the test, on the progression
           path with Braak-stage shading. Top: % of pairs past t20 / t50 / t80 at each point (panel_b_progress).
           Bottom: t50 of each pair by subclass with subclass medians (panel_b_groups).
           (v3, 2 Dec: replaces the one-row-per-gene timeline, kept as panel_b but no longer used.)
  Fig. 3c  gene sets enriched among the changing genes
  Supplementary Fig. 5  calibration and reproducibility: significant pairs per training run and after permutation
  Supplementary Fig. 6  trajectory shape classes (centroids; onset versus width)
  Supplementary Fig. 7  direction agreement between ProgVI and the donor-level test
  Supplementary Fig. 8  onset of subclasses and classes with donor-bootstrap intervals

Reads only ../data.  Usage: python make_fig3.py  (numpy, pandas, matplotlib; uses Arial when installed)
"""
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUP = os.path.join(OUT, "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4

INK, QUIET, LIGHT, AXIS, GRID = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#bdbdbd", "#ececec"
DOWN, UP = "#1b64be", "#c42f30"
DOWN_L, UP_L = "#b7d2f3", "#f2bcbc"
CLASS_COL = {"glut": "#257de0", "gaba": "#f47230", "nonneuronal": "#00b894"}
CLASS_NAME = {"glut": "Glutamatergic", "gaba": "GABAergic", "nonneuronal": "Non-neuronal"}
ORDER = {"glut": ["L2/3 IT", "L4 IT", "L5 IT", "L6 IT", "L6 IT Car3", "L6 CT", "L6b"],
         "gaba": ["Vip", "Sncg", "Lamp5", "Lamp5 Lhx6", "Chandelier", "Pvalb", "Sst", "Pax6"],
         "nonneuronal": ["Astrocyte", "Immune"]}

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.6, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 0, "xtick.color": QUIET, "ytick.color": INK,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
})


def load():
    P = pd.read_csv(os.path.join(DATA, "fig4_pairs.csv"))
    P["concordant"] = np.sign(P.lm_beta_prog) == np.sign(P.path_change_consensus)
    P["robust"] = P.sig_stability >= 0.6
    return P


# ============================================================================ a  counts per subclass
def panel_a(ax, P):
    y, ys, labs = 0, [], []
    for cls in ("glut", "gaba", "nonneuronal"):
        ax.text(-16.5, y, CLASS_NAME[cls], fontsize=5.9, fontweight="bold", va="center", ha="left")
        y -= 1
        for ct in ORDER[cls]:
            d = P[P.celltype == ct]
            if len(d) == 0:
                continue
            dn, up = d[d.direction == "down"], d[d.direction == "up"]
            nd_r, nd = int(dn.robust.sum()), len(dn)
            nu_r, nu = int(up.robust.sum()), len(up)
            ax.barh(y, -nd, color=DOWN_L, height=0.72, lw=0)
            ax.barh(y, -nd_r, color=DOWN, height=0.72, lw=0)
            ax.barh(y, nu, color=UP_L, height=0.72, lw=0)
            ax.barh(y, nu_r, color=UP, height=0.72, lw=0)
            ys.append(y)
            labs.append(ct)
            y -= 1
        y -= 0.4
    ax.axvline(0, color=QUIET, lw=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labs)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-16.5, 6.5)
    ax.set_ylim(y + 0.6, 0.8)
    ax.set_xticks([-15, -10, -5, 0, 5])
    ax.set_xticklabels(["15", "10", "5", "0", "5"])
    ax.set_xlabel("Significant genes")
    ax.text(-0.3, 1.2, "decrease", ha="right", fontsize=5.6, color=DOWN, transform=ax.transData)
    ax.text(0.3, 1.2, "increase", ha="left", fontsize=5.6, color=UP, transform=ax.transData)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    h = [Patch(color=QUIET, label="≥ 3 of 5 runs"), Patch(color="#d4d4d4", label="< 3 of 5 runs")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=5.3, handlelength=1.0,
              handleheight=0.8)


# ============================================================================ b  timing
def panel_b(ax, P):
    C = P[P.concordant].copy()
    counts = C.celltype.value_counts()
    big = [ct for cls in ("glut", "gaba") for ct in ORDER[cls] if counts.get(ct, 0) >= 3]
    C["group"] = np.where(C.celltype.isin(big), C.celltype, "Other")
    label_genes = {("L4 IT", "NPTX2"), ("L4 IT", "BDNF"), ("L6 IT", "PDE10A"), ("Sncg", "IGFBP5"),
                   ("Lamp5", "OPRK1"), ("L5 IT", "NPTX2"), ("Vip", "PDE10A")}
    y = 0
    ys, labs = [], []
    for g in big + ["Other"]:
        d = C[C.group == g].sort_values("path_t50_consensus", ascending=False)
        top = y
        for r in d.itertuples():
            col = DOWN if r.direction == "down" else UP
            ax.plot([r.path_t20_consensus, r.path_t80_consensus], [y, y], color=col, lw=1.0, alpha=0.45,
                    solid_capstyle="round")
            ax.plot(r.path_t50_consensus, y, "o", ms=2.2, color=col, mec="white", mew=0.25, zorder=3)
            if (r.celltype, r.gene) in label_genes or (g == "Other" and r.celltype in ("Astrocyte", "Immune")):
                tag = r.gene if g != "Other" else f"{r.gene} ({r.celltype})"
                ax.text(r.path_t80_consensus + 0.015, y, tag, fontsize=4.6, va="center", style="italic"
                        if False else "normal", color=INK)
            y -= 1
        bottom = y + 1
        if g != "Other":
            med = d.path_t50_consensus.median()
            ax.plot([med, med], [top + 0.5, bottom - 0.5], color=INK, lw=0.9, zorder=4)
        ys.append((top + bottom) / 2)
        labs.append(f"{g} ({len(d)})" if g != "Other" else f"Other ({len(d)})")
        if g != "Other":
            ax.axhline(bottom - 0.85, color=GRID, lw=0.5, zorder=0)
        y -= 0.7
    m = C.path_t50_consensus.median()
    ax.axvline(m, color=LIGHT, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.text(m + 0.01, y + 0.9, f"all genes: median {m:.2f}", fontsize=5.0, color=QUIET, ha="left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels(labs)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.5, 2.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Progression path q")
    h = [Line2D([], [], color=QUIET, marker="o", ms=2.4, lw=1.0, alpha=0.8, label="t$_{50}$ and t$_{20}$–t$_{80}$ of one gene"),
         Line2D([], [], color=INK, lw=0.9, label="median of subclass")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 0.985), fontsize=5.2, handlelength=1.6, ncol=2,
              columnspacing=1.2)



# ============================================================================ b (v2)  progress and timing by Braak stage
# Braak stage boundaries on the progression path. The path takes the q-th quantile of tau_T, and stage-derived
# tau_T is ordered by Braak stage, so the boundaries are the cumulative shares of donors up to each stage
# (84 SEA-AD donors: Braak 0-III 12, IV 23, V 34, VI 15).
BRAAK_BANDS = [(0.0, 12 / 84, "0–III"), (12 / 84, 35 / 84, "IV"), (35 / 84, 69 / 84, "V"), (69 / 84, 1.0, "VI")]
BAND_FILL = ["#f7f7f7", "#ffffff", "#f7f7f7", "#ffffff"]


def braak_bands(ax, labels=True):
    for (a, b, lab), fc in zip(BRAAK_BANDS, BAND_FILL):
        ax.axvspan(a, b, color=fc, zorder=0, lw=0)
        if a > 0:
            ax.axvline(a, color=AXIS, lw=0.5, zorder=0.5)
        if labels:
            ax.text((a + b) / 2, 1.02, f"Braak {lab}" if lab != "VI" else "VI", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=5.6, color=QUIET)


def panel_b_progress(ax, P):
    C = P[P.concordant]
    braak_bands(ax)
    q = np.linspace(0, 1, 401)
    spec = [("path_t20_consensus", "started (t$_{20}$)", LIGHT, (0, (3, 1.5)), 1.1),
            ("path_t50_consensus", "half-way (t$_{50}$)", INK, "-", 1.5),
            ("path_t80_consensus", "mostly complete (t$_{80}$)", QUIET, (0, (1, 1)), 1.2)]
    for col, lab, c, ls, lw in spec:
        y = [(C[col] <= x).mean() * 100 for x in q]
        ax.plot(q, y, color=c, ls=ls, lw=lw, label=lab, zorder=3)
    b = BRAAK_BANDS[1][1]
    vals = [round((C[c] <= b).mean() * 100) for c, *_ in spec]
    ax.plot([b] * 3, vals, "o", ms=2.6, color=INK, mec="white", mew=0.4, zorder=4)
    ax.text(b + 0.2, 16, f"end of Braak IV:\n{vals[0]}% started\n{vals[1]}% half-way\n{vals[2]}% complete",
            fontsize=5.0, color=INK, va="center", ha="left", linespacing=1.3,
            bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 50, 100])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels([])
    ax.set_ylabel("Changes (%, of 71)")
    ax.legend(loc="upper left", fontsize=5.0, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)


def panel_b_groups(ax, P):
    C = P[P.concordant].copy()
    counts = C.celltype.value_counts()
    big = [ct for cls in ("glut", "gaba") for ct in ORDER[cls] if counts.get(ct, 0) >= 3]
    C["group"] = np.where(C.celltype.isin(big), C.celltype, "Other")
    braak_bands(ax, labels=False)
    groups = big + ["Other"]
    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        d = C[C.group == g]
        y = -i
        jit = rng.uniform(-0.22, 0.22, len(d))
        cols = [DOWN if v == "down" else UP for v in d.direction]
        ax.scatter(d.path_t50_consensus, y + jit, s=7, c=cols, edgecolor="white", lw=0.3, zorder=3, alpha=0.9)
        if g != "Other":
            m = d.path_t50_consensus.median()
            ax.plot([m, m], [y - 0.36, y + 0.36], color=INK, lw=1.4, zorder=4, solid_capstyle="butt")
    allm = C.path_t50_consensus.median()
    ax.axvline(allm, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.text(allm + 0.012, 0.55, f"all 71: median {allm:.2f}", fontsize=5.0, color=INK, va="bottom")
    cls_of = {ct: cls for cls, cts in ORDER.items() for ct in cts}
    labs = [f"{g} ({(C.group == g).sum()})" for g in groups]
    ax.set_yticks([-i for i in range(len(groups))])
    ax.set_yticklabels(labs)
    n_glut = sum(cls_of.get(g) == "glut" for g in groups)
    ax.axhline(-n_glut + 0.5, color=AXIS, lw=0.5, zorder=1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-len(groups) + 0.4, 0.9)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Progression path q (position among the 84 donors)")
    h = [Line2D([], [], marker="o", ls="", ms=3, mfc=DOWN, mec="white", label="decrease"),
         Line2D([], [], marker="o", ls="", ms=3, mfc=UP, mec="white", label="increase"),
         Line2D([], [], color=INK, lw=1.4, label="subclass median")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 0.995), fontsize=5.0, ncol=3, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.0)


# ============================================================================ c  enrichment
def panel_c(ax):
    E = pd.read_csv(os.path.join(DATA, "fig4d_enrichment.csv"))
    pick = [("Reactome_2022:Post NMDA Receptor Activation Events R-HSA-438064", "S2: mid, graded | down",
             "Post-NMDA-receptor events", "down"),
            ("GO_Biological_Process_2023:Dephosphorylation (GO:0016311)", "S2: mid, graded | down",
             "Dephosphorylation", "down"),
            ("Reactome_2022:GPCR Downstream Signaling R-HSA-388396", "S1: early, switch-like | down",
             "GPCR downstream signalling", "down"),
            ("GO_Biological_Process_2023:Negative Regulation Of Gene Expression (GO:0010629)", "S2: mid, graded | up",
             "Negative regulation of gene expression", "up")]
    for i, (s, l, name, d) in enumerate(pick):
        r = E[(E.set == s) & (E.list == l)].iloc[0]
        y = -1.35 * i
        v = -np.log10(r.q)
        ax.barh(y, v, color=DOWN if d == "down" else UP, height=0.45, lw=0)
        ax.text(0.0, y + 0.3, name, fontsize=5.7, va="bottom", ha="left", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.3))
        ax.text(v + 0.06, y, r.genes.replace(",", ", "), fontsize=5.0, va="center", color=QUIET)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 4.2)
    ax.set_ylim(-4.45, 1.0)
    ax.axvline(1, color=LIGHT, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.text(1.04, 0.95, "q = 0.1", fontsize=4.8, color=QUIET, va="top")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("−log$_{10}$ q (hypergeometric test)")


def fig3():
    P = load()
    fig = plt.figure(figsize=(180 * MM, 112 * MM))
    axa = fig.add_axes([0.105, 0.43, 0.30, 0.53])
    axc = fig.add_axes([0.03, 0.075, 0.375, 0.24])
    axb1 = fig.add_axes([0.555, 0.655, 0.43, 0.27])
    axb2 = fig.add_axes([0.555, 0.075, 0.43, 0.545])
    panel_a(axa, P)
    panel_b_progress(axb1, P)
    panel_b_groups(axb2, P)
    panel_c(axc)
    fig.text(0.005, 0.975, "a", fontsize=8, fontweight="bold", va="top")
    fig.text(0.005, 0.355, "c", fontsize=8, fontweight="bold", va="top")
    fig.text(0.445, 0.975, "b", fontsize=8, fontweight="bold", va="top")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig3.{ext}"), dpi=450)
    plt.close(fig)


# ============================================================================ supplementary
def figS5():
    S = pd.read_csv(os.path.join(DATA, "seed_counts.csv"))
    perm = {c: pd.read_csv(os.path.join(DATA, f"label_permutation_{c}.csv")) for c in CLASS_NAME}
    fig, ax = plt.subplots(figsize=(80 * MM, 58 * MM))
    for i, c in enumerate(("gaba", "glut", "nonneuronal")):
        v = S[S["class"] == c]["n_sig_q_prog_0.1"].to_numpy()
        x = i + np.linspace(-0.12, 0.12, len(v))
        ax.scatter(x, v, s=12, color=CLASS_COL[c], edgecolor="white", lw=0.4, zorder=3)
        ax.plot([i - 0.2, i + 0.2], [np.median(v)] * 2, color=INK, lw=0.9)
        pm = perm[c]
        pv = pm[pm.run.str.startswith("permuted")]["q_prog<=0.1"].to_numpy()
        ax.scatter(i + 0.32 + np.linspace(-0.05, 0.05, len(pv)), pv, s=8, marker="x", color=QUIET, lw=0.6, zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels([CLASS_NAME[c] for c in ("gaba", "glut", "nonneuronal")])
    ax.set_ylabel("Significant pairs per run (q ≤ 0.1)")
    ax.set_ylim(-3, 68)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2, colors=QUIET)
    h = [Line2D([], [], marker="o", ls="", color=QUIET, ms=3.5, label="training run (5 per class)"),
         Line2D([], [], color=INK, lw=0.9, label="median"),
         Line2D([], [], marker="x", ls="", color=QUIET, ms=3.5, label="disease time permuted across donors")]
    ax.legend(handles=h, loc="upper right", fontsize=5.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS5_calibration_reproducibility.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS6(P):
    Cn = pd.read_csv(os.path.join(DATA, "fig4b_centroids.csv"))
    qcols = [c for c in Cn.columns if c.startswith("q")]
    q = np.array([float(c[1:]) for c in qcols])
    col = {"S1: early, switch-like": "#1b64be", "S2: mid, graded": "#f47230", "S3: late, switch-like": "#00b894"}
    fig, axs = plt.subplots(1, 2, figsize=(150 * MM, 55 * MM), gridspec_kw={"wspace": 0.35})
    for r in Cn.itertuples():
        v = Cn.loc[r.Index, qcols].to_numpy(float)
        axs[0].plot(q, v, color=col[r.shape_class], lw=1.4, label=f"{r.shape_class} ({r.n_pairs})")
    axs[0].set_xlabel("Progression path q")
    axs[0].set_ylabel("Fraction of total change")
    axs[0].set_xlim(0, 1)
    axs[0].legend(loc="upper left", fontsize=5.2)
    C = P[P.concordant]
    for k, g in C.groupby("shape_class"):
        axs[1].scatter(g.path_t50_consensus, g.path_width_consensus, s=10, color=col[k], edgecolor="white", lw=0.3,
                       label=f"{k} ({len(g)})")
    axs[1].set_xlim(0, 1)
    axs[1].set_ylim(0, 0.6)
    axs[1].set_xlabel("Onset t$_{50}$")
    axs[1].set_ylabel("Width (t$_{80}$ − t$_{20}$)")
    axs[1].legend(loc="upper right", fontsize=5.2)
    for a_, s in zip(axs, "ab"):
        a_.grid(color=GRID, lw=0.5)
        a_.set_axisbelow(True)
        a_.tick_params(axis="y", length=2, colors=QUIET)
        a_.text(-0.2, 1.04, s, transform=a_.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS6_shape_classes.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS7(P):
    fig, axs = plt.subplots(1, 2, figsize=(130 * MM, 55 * MM), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.4})
    c = P.concordant.to_numpy()
    ax = axs[0]
    ax.scatter(P.lm_beta_prog[c] * np.log2(np.e) / np.log2(np.e), P.path_change_consensus[c] * np.log2(np.e), s=9,
               color=QUIET, edgecolor="white", lw=0.3, label=f"same direction ({c.sum()})")
    ax.scatter(P.lm_beta_prog[~c], P.path_change_consensus[~c] * np.log2(np.e), s=11, color="#f47230",
               edgecolor="white", lw=0.3, label=f"opposite direction ({(~c).sum()})")
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.axvline(0, color=AXIS, lw=0.5)
    ax.set_xlabel("Donor-level slope (natural log per unit disease time)")
    ax.set_ylabel("ProgVI change along the path (log$_2$)")
    ax.legend(loc="upper left", fontsize=5.2)
    ax = axs[1]
    v = [np.log10(P.cpm[c]), np.log10(P.cpm[~c])]
    bp = ax.boxplot(v, widths=0.5, patch_artist=True, medianprops={"color": INK, "lw": 0.9},
                    flierprops={"ms": 2, "mec": QUIET}, whiskerprops={"lw": 0.6}, capprops={"lw": 0.6},
                    boxprops={"lw": 0.6})
    for b, col in zip(bp["boxes"], ["#d9d9d9", "#f9c3a6"]):
        b.set_facecolor(col)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["same\ndirection", "opposite\ndirection"])
    ax.set_ylabel("Expression (log$_{10}$ counts per million)")
    for a_, s in zip(axs, "ab"):
        a_.tick_params(axis="y", length=2, colors=QUIET)
        a_.text(-0.25, 1.04, s, transform=a_.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS7_direction_concordance.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS8():
    G = pd.read_csv(os.path.join(DATA, "fig6a_groups.csv"))
    G = G[~G.group.str.startswith("[set]")].sort_values("onset", ascending=False)
    fig, ax = plt.subplots(figsize=(90 * MM, 62 * MM))
    ys = np.arange(len(G))
    lab = []
    for y, r in zip(ys, G.itertuples()):
        cl = "glut" if "glut" in r.group else ("gaba" if "gaba" in r.group else "nonneuronal")
        ax.plot([r.lo, r.hi], [y, y], color=CLASS_COL[cl], lw=1.2, solid_capstyle="butt")
        ax.plot(r.onset, y, "o", ms=3.2, color=CLASS_COL[cl], mec="white", mew=0.4, zorder=3)
        g = r.group.replace("[class] ", "").replace("glut", "glutamatergic").replace("gaba", "GABAergic")
        g = g.replace(" (GABAergic)", "").replace(" (glutamatergic)", "")
        if g.endswith(" down") or g.endswith(" up"):
            g = "All " + g.replace(" down", ", decreases").replace(" up", ", increases")
        lab.append(f"{g} ({r.n_pairs})")
    ax.set_yticks(ys)
    ax.set_yticklabels(lab)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.15, 0.65)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Onset t$_{50}$ (95% donor-bootstrap interval)")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS8_group_onsets.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    P = load()
    fig3()
    figS5()
    figS6(P)
    figS7(P)
    figS8()
    print("written Fig3 and Supplementary Figs 5-8")

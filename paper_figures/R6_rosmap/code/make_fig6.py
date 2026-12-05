#!/usr/bin/env python
"""
Figure 6 and Supplementary Figures 22-26 (Results: replication in ROSMAP, an independent cohort and brain region).
Nature Communications layout: 180 mm wide, Arial 5-7 pt. Reads only ../data (written by prepare_data.py).

Figure 6
  a  seaad_pairs_in_rosmap_all.csv   the 50 testable SEA-AD units in ROSMAP: signed -log10 p, with the matched null
  b  evidence_tiers.csv               agreement with ROSMAP rises with the strength of the SEA-AD evidence
  c  direction_check_pairs.csv        donor-test direction versus ProgVI trajectory direction
  d  subtype_gene_classes_*.csv       SEA-AD core genes: observed vs composition-only change and supporting subtypes
                                      (exp2 dataset), plus the classification of all significant neuronal results
Supplementary
  22 hits_by_celltype.csv, u1_u2_replication.csv          sequencing-depth confound and its correction
  23 tau_shared_donors_*.csv, tau_summary.csv, tau_baseline_single.csv   disease time in ROSMAP
  24 replication_summary.csv, u1_u2_*.csv                 replication by donor group; the two groups that share no donor
  25 subtype_composition_*.csv, subtype_gene_classes_*.csv   subtype composition; c, observed vs composition-only change
  26 laminar_patterns_*.csv                               onset by laminar identity of neurons

Usage:  python make_fig6.py          (numpy, pandas, matplotlib, scipy; uses Arial when installed)
"""
import glob
import logging
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUPP = os.path.join(OUT, "supplementary")
os.makedirs(SUPP, exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, QUIET, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
TYPE_COL = {"Exc": BLUE, "Inh": ORANGE, "Ast": AQUA, "Mic": AQUA, "OPC": AQUA, "Oli": AQUA, "Vasc": AQUA}

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "legend.fontsize": 5.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "legend.frameon": False,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.color": QUIET, "ytick.color": QUIET,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def rd(f):
    return pd.read_csv(os.path.join(DATA, f))


def panel_label(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=450 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, OUT))


# ----------------------------------------------------------------------------- Figure 6
LIGHT_BLUE, LIGHT_ORANGE = "#a9cbf2", "#f9c3a6"
COMP_GREY = "#8c8c8c"

D_ROWS = [  # (neuron class, gene) from the exp2 dataset (14 subtypes per class)
    ("glut", "SPRY4-AS1"), ("glut", "PDE10A"), ("glut", "NPTX2"), ("glut", "RPH3A"), ("glut", "UST"), ("glut", "BDNF"),
    ("gaba", "SPRY4-AS1"), ("gaba", "PDE10A"), ("gaba", "RPH3A"),
]


def load_subtype_classes():
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(DATA, "subtype_gene_classes_*.csv")))])


def panel_d_genes(ax_bar, ax_dot, G):
    E = G[G.dataset == "exp2"].set_index(["neuron_class", "gene"])
    R = E.loc[D_ROWS].reset_index()
    n = len(R)
    ys = np.arange(n)[::-1].astype(float)
    ys[:6] += 0.6  # gap between excitatory and inhibitory blocks
    h = 0.34
    for y, r in zip(ys, R.itertuples()):
        col = BLUE if r.neuron_class == "glut" else ORANGE
        ax_bar.barh(y + h / 2, r.beta_obs_lib, height=h, color=col, lw=0)
        ax_bar.barh(y - h / 2, r.beta_comp, height=h, color=COMP_GREY, lw=0)
        # subtype dots
        k, m = int(r.n_support), int(r.n_sub_tested)
        for i in range(m):
            filled = i < k
            ax_dot.scatter(i, y, s=7, marker="o", color=col if filled else "white",
                           edgecolors=col if filled else AXIS, linewidths=0.5, zorder=3)
        ax_dot.text(m + 0.4, y, f"{k}/{m}", va="center", fontsize=5.0, color=INK)
    ax_bar.plot([0, 0], [-0.7, ys.max() + 0.45], color="#8c8c8c", lw=0.5)
    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels(R.gene, fontsize=5.4, color=INK)
    ax_bar.tick_params(axis="y", length=0)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.set_xlim(-3.0, 0.35)
    ax_bar.set_xticks([-3, -2, -1, 0])
    ax_bar.set_xticklabels(["−3", "−2", "−1", "0"])
    ax_bar.set_xlabel("Change along disease time (log expression)", fontsize=5.5)
    ax_bar.set_ylim(-0.7, ys.max() + 2.55)
    # block labels
    ax_bar.text(-3.0, ys[0] + 0.55, "Excitatory", fontsize=5.3, color=BLUE, va="bottom", ha="left", fontweight="bold")
    ax_bar.text(-3.0, ys[6] + 0.55, "Inhibitory", fontsize=5.3, color=ORANGE, va="bottom", ha="left", fontweight="bold")
    # header: what the bars mean
    from matplotlib.patches import Rectangle
    yh = ys.max() + 2.2
    for i, (lab, c) in enumerate([("observed change", None), ("expected from subtype composition alone", COMP_GREY)]):
        x0 = -3.0
        yh_i = yh - 0.62 * i
        if c is None:
            ax_bar.add_patch(Rectangle((x0, yh_i - 0.17), 0.09, 0.34, color=BLUE, lw=0, clip_on=False))
            ax_bar.add_patch(Rectangle((x0 + 0.09, yh_i - 0.17), 0.09, 0.34, color=ORANGE, lw=0, clip_on=False))
        else:
            ax_bar.add_patch(Rectangle((x0, yh_i - 0.17), 0.18, 0.34, color=c, lw=0, clip_on=False))
        ax_bar.text(x0 + 0.25, yh_i, lab, fontsize=4.9, va="center", ha="left", color=INK)
    # dots axis
    ax_dot.set_ylim(ax_bar.get_ylim())
    ax_dot.set_xlim(-0.8, 17.5)
    ax_dot.axis("off")
    yh = ys.max() + 2.2
    ax_dot.scatter([0], [yh], s=7, color=INK, lw=0)
    ax_dot.text(0.5, yh, "same direction in this subtype (p < 0.05)", fontsize=4.9, va="center")
    ax_dot.scatter([0], [yh - 0.62], s=7, color="white", edgecolors=AXIS, linewidths=0.5)
    ax_dot.text(0.5, yh - 0.62, "not significant   (one dot per subtype)", fontsize=4.9, va="center",
                color=QUIET)


def panel_d_summary(ax, G):
    order = [("within-subtype", "within subtypes", "#4d4d4d"), ("unresolved", "unresolved", "#cfcfcf"),
             ("mixed", "mixed", "#a0a0a0"), ("composition", "composition", "#d94f2a")]
    n = len(G)
    left = 0
    for key, lab, c in order:
        k = int((G["class"] == key).sum())
        ax.barh(0, k, left=left, height=0.6, color=c, lw=0)
        left += k
    ax.set_xlim(0, n)
    ax.set_ylim(-0.6, 0.9)
    ax.axis("off")
    w = int((G["class"] == "within-subtype").sum())
    comp = int((G["class"] == "composition").sum())
    unres = int((G["class"] == "unresolved").sum())
    ax.text(0, 0.42, f"All {n:,} significant neuronal results (both datasets)", fontsize=5.2, color=INK,
            va="bottom", ha="left")
    ax.text(w / 2, 0, f"{w:,} change within subtypes", fontsize=5.0, color="white", va="center", ha="center")
    ax.text(n, -0.42, f"{unres} unresolved, 2 mixed, {comp} composition-driven", fontsize=4.8, color=QUIET,
            va="top", ha="right")



def panel_a(ax):
    m = rd("seaad_pairs_in_rosmap_all.csv")
    s = rd("replication_summary.csv")
    s = s[(s.donors == "all") & (s.covariates == "depth")].iloc[0]
    m["score"] = -np.log10(m.rosmap_p) * np.where(m.same_dir, 1, -1)
    m = m.sort_values("score", ascending=False).reset_index(drop=True)
    x = np.arange(len(m))
    cols = [TYPE_COL[t] for t in m.rtype]
    ax.vlines(x, 0, m.score, color=cols, lw=1.0)
    ax.scatter(x, m.score, s=6, c=cols, zorder=3, lw=0)
    ax.axhline(0, color="#8c8c8c", lw=0.5)
    for y in (-np.log10(0.05), np.log10(0.05)):
        ax.axhline(y, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.text(len(m) - 0.5, -np.log10(0.05) * 1.08, "p = 0.05", fontsize=4.8, color=QUIET, ha="right", va="bottom")
    ax.set_yscale("symlog", linthresh=2)
    ax.set_yticks([-2, -1, 0, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["2", "1", "0", "1", "2", "5", "10", "20", "50"])
    ax.set_ylim(-2.6, 400)
    ax.set_xlim(-1, len(m))
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("ROSMAP −log$_{10}$ p\n(SEA-AD direction ↑, opposite ↓)")
    ys = [70, 34, 16, 8]
    for (i, r), yt in zip(m.head(4).iterrows(), ys):
        ax.annotate(f"{r.gene} ({r.rtype})", xy=(i, r.score), xytext=(8, yt), fontsize=5.0, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=1.5))
    txt = (f"{int(s.same_dir)} of {int(s.units_tested)} in the SEA-AD direction\n"
           f"(random genes: {s.same_dir_null_mean:.0f}, 95% range {s.same_dir_null_lo:.0f}–{s.same_dir_null_hi:.0f}; p < 0.001)\n"
           f"{int(s.rep_p05)} also with p < 0.05 (random: {s.rep_p05_null_mean:.0f})")
    ax.text(0.98, 0.50, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.2, color=QUIET,
            linespacing=1.35)
    for k, c in [("Excitatory", BLUE), ("Inhibitory", ORANGE), ("Glia", AQUA)]:
        ax.scatter([], [], s=10, c=c, label=k)
    ax.legend(loc="upper right", handletextpad=0.1, borderaxespad=0.1, ncol=3, columnspacing=0.8)


def panel_b(ax):
    t = rd("evidence_tiers.csv").iloc[::-1].reset_index(drop=True)
    x = np.arange(len(t))
    ax.plot(x, t.null_same_dir * 100, color=MUTED, lw=1.0, ls=(0, (3, 2)))
    ax.text(x[-1] + 0.1, t.null_same_dir.iloc[-1] * 100 - 4, "random\ngenes", fontsize=5.0, color=QUIET, va="top",
            ha="center", linespacing=1.15)
    ax.errorbar(x, t.same_dir * 100, yerr=[(t.same_dir - t.same_dir_lo) * 100, (t.same_dir_hi - t.same_dir) * 100],
                fmt="o", ms=3.6, color=BLUE, ecolor=BLUE, elinewidth=0.8, capsize=0, zorder=3)
    ax.plot(x, t.same_dir * 100, color=BLUE, lw=1.0)
    lab = {"≥ 0.5": "≥ 0.5", "0.05–0.5": "0.05–0.5", "0.01–0.05": "0.01–0.05", "0.001–0.01": "10$^{-3}$–0.01",
           "p < 0.001": "< 10$^{-3}$", "q ≤ 0.1": "q ≤ 0.1"}
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab.get(a, a)}\n({n:,})" for a, n in zip(t.tier, t.units)], fontsize=5.0)
    ax.set_xlabel("SEA-AD evidence: p value of the donor-level test\n(number of cell type–gene units)")
    ax.set_ylim(40, 100)
    ax.set_xlim(-0.4, len(t) - 0.4)
    ax.set_ylabel("Same direction in ROSMAP (%)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_c(ax):
    d = rd("direction_check_pairs.csv")
    conc, disc = d[d.concordant], d[~d.concordant]
    bars = [("Concordant\npairs", conc.test_dir_replicates.sum(), len(conc), BLUE),
            ("Discordant pairs:\ntest direction", disc.test_dir_replicates.sum(), len(disc), BLUE),
            ("Discordant pairs:\ntrajectory direction", disc.progvi_dir_replicates.sum(), len(disc), MUTED)]
    for i, (lab, k, n, c) in enumerate(bars):
        lo, hi = stats.binomtest(int(k), int(n)).proportion_ci()
        ax.bar(i, k / n * 100, width=0.58, color=c, lw=0)
        ax.errorbar(i, k / n * 100, yerr=[[k / n * 100 - lo * 100], [hi * 100 - k / n * 100]], color=INK, lw=0.6,
                    capsize=0)
        ax.text(i, hi * 100 + 3, f"{int(k)}/{int(n)}", ha="center", fontsize=5.6)
    ax.axhline(50, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(range(3))
    ax.set_xticklabels([b[0] for b in bars], fontsize=5.2, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Direction recurs in ROSMAP (%)")


def panel_scatter_composition(ax):
    """Supplementary Fig. 25c (formerly Fig. 6d): observed change versus change expected from composition."""
    G = load_subtype_classes()
    lim = 3.2
    for (nc, ds), m in G.groupby(["neuron_class", "dataset"]):
        c = BLUE if nc == "glut" else ORANGE
        ax.scatter(m.beta_obs_lib.clip(-lim, lim), m.beta_comp.clip(-lim, lim), s=3, c=c, lw=0, alpha=0.55,
                   rasterized=True)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.text(2.0, 2.45, "if composition\nexplained all", fontsize=4.8, color=QUIET, ha="right", rotation=0)
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.axvline(0, color=AXIS, lw=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed change of neuronal gene")
    ax.set_ylabel("Change predicted from\nsubtype composition alone")
    n = len(G)
    w = int((G["class"] == "within-subtype").sum())
    comp = int(G["class"].isin(["composition"]).sum())
    ax.text(0.03, 0.03, f"{w:,} of {n:,} significant results change\nwithin subtypes; {comp} composition-driven",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5.0, color=QUIET, linespacing=1.3)
    for lab, c in [("Excitatory", BLUE), ("Inhibitory", ORANGE)]:
        ax.scatter([], [], s=10, c=c, label=lab)
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1)


def fig6():
    fig = plt.figure(figsize=(180 * MM, 120 * MM))
    axa = fig.add_axes([0.085, 0.585, 0.50, 0.38])
    axb = fig.add_axes([0.69, 0.60, 0.29, 0.36])
    axc = fig.add_axes([0.075, 0.08, 0.27, 0.38])
    axd1 = fig.add_axes([0.505, 0.165, 0.19, 0.30])   # d, bars: observed vs composition-only change
    axd2 = fig.add_axes([0.705, 0.165, 0.28, 0.30])   # d, dots: supporting subtypes
    axd3 = fig.add_axes([0.505, 0.012, 0.47, 0.06])   # d, summary of all significant neuronal results
    panel_a(axa)
    panel_b(axb)
    panel_c(axc)
    G = load_subtype_classes()
    panel_d_genes(axd1, axd2, G)
    panel_d_summary(axd3, G)
    for x, y, l in ((0.005, 0.985, "a"), (0.625, 0.985, "b"), (0.005, 0.49, "c"), (0.405, 0.49, "d")):
        fig.text(x, y, l, fontsize=8, fontweight="bold", va="top")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig6.{ext}"), dpi=450)
    plt.close(fig)


# ----------------------------------------------------------------------------- Supplementary Fig. 24
def panel_b_old(ax):
    s = rd("replication_summary.csv")
    s = s[s.covariates == "depth"].set_index("donors").loc[["all", "U1", "U2"]]
    labels = {"all": "All\n629", "U1": "Dataset 1\nonly, 200", "U2": "Dataset 2\nonly, 179"}
    metrics = [("same_dir", "same direction"), ("rep_p05", "and p < 0.05"), ("rep_q10", "and q ≤ 0.1")]
    off = {"same_dir": -0.22, "rep_p05": 0.0, "rep_q10": 0.22}
    shade = {"same_dir": "#1757ac", "rep_p05": "#338ced", "rep_q10": "#84b9f3"}
    n = s.units_tested.iloc[0]
    for gi, (d, r) in enumerate(s.iterrows()):
        for k, lab in metrics:
            x = gi + off[k]
            ax.add_patch(plt.Rectangle((x - 0.08, r[f"{k}_null_lo"] / n * 100), 0.16,
                                       (r[f"{k}_null_hi"] - r[f"{k}_null_lo"]) / n * 100, color=GRID, lw=0))
            ax.plot([x - 0.08, x + 0.08], [r[f"{k}_null_mean"] / n * 100] * 2, color=MUTED, lw=0.8)
            ax.scatter(x, r[k] / n * 100, s=16, color=shade[k], zorder=3, lw=0, label=lab if gi == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels([labels[d] for d in s.index])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel(f"% of {n} SEA-AD units")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.scatter([], [], marker="s", s=14, color=GRID, label="matched null (95%)")
    ax.legend(loc="upper center", frameon=False, handletextpad=0.1, borderaxespad=0.0, ncol=2, columnspacing=0.6,
              bbox_to_anchor=(0.5, -0.32))
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("ROSMAP donors")
    ax.set_title("Against a matched null", loc="left")


def panel_e_old(ax):
    u = pd.read_csv(os.path.join(DATA, "u1_u2_effects.csv.gz"))
    rep = rd("u1_u2_replication.csv").drop_duplicates("celltype").set_index("celltype")
    ch = rd("u1_u2_chance.csv").set_index("celltype")
    lim = 3.2
    for ct, c in [("Inh", ORANGE), ("Exc", BLUE)]:
        m = u[(u.celltype == ct) & (u.sig_U1 | u.sig_U2)]
        ax.scatter(m.lm_beta_prog_U1.clip(-lim, lim), m.lm_beta_prog_U2.clip(-lim, lim), s=4, c=c, lw=0, alpha=0.75,
                   label=f"{ct}: {len(m)} genes, ρ = {rep.loc[ct, 'spearman_union']:.2f}\n  same sign {rep.loc[ct, 'a_same_sign_in_b']:.0%}"
                         f" (chance {ch.loc[ct, 'chance_U1_to_U2_same_sign']:.0%})")
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.axvline(0, color=AXIS, lw=0.5)
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Effect, dataset-1-only donors (n = 200)")
    ax.set_ylabel("Effect, dataset-2-only donors (n = 179)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), frameon=False, fontsize=5.4,
              handletextpad=0.1, borderaxespad=0.0, markerscale=2)
    ax.set_title("Independent donor groups", loc="left")


def figS24_groups():
    fig = plt.figure(figsize=(150 * MM, 72 * MM))
    a = fig.add_axes([0.08, 0.30, 0.36, 0.60])
    b = fig.add_axes([0.60, 0.30, 0.36, 0.60])
    panel_b_old(a)
    panel_e_old(b)
    a.set_title("SEA-AD units by ROSMAP donor group", loc="left")
    b.set_title("The two donor groups that share no donor", loc="left")
    fig.text(0.0, 0.97, "a", fontsize=8, fontweight="bold", va="top")
    fig.text(0.50, 0.97, "b", fontsize=8, fontweight="bold", va="top")
    save(fig, os.path.join(SUPP, "FigS24_donor_groups"))


# ----------------------------------------------------------------------------- supplementary
def figS1_tau():
    T = rd("tau_summary.csv").set_index("class")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"wspace": 0.45, "width_ratios": [1, 1, 1.3]})
    # donor-level ROSMAP disease times are controlled data and are not distributed with this repository;
    # with ROSMAP access, prepare_data.py writes them to ../data and panels a-b are drawn
    shared = os.path.join(DATA, "tau_shared_donors_glut.csv")
    if not os.path.exists(shared):
        for ax, lab in [(axs[0], "τ$_A$"), (axs[1], "τ$_T$")]:
            ax.text(0.5, 0.5, f"{lab}: donor-level ROSMAP data\n(controlled access; see prepare_data.py)",
                    ha="center", va="center", fontsize=5.8, transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
    s = rd("tau_shared_donors_glut.csv") if os.path.exists(shared) else None
    for ax, k, lab in ([(axs[0], "A", "τ$_A$"), (axs[1], "T", "τ$_T$")] if s is not None else []):
        ax.scatter(s[f"tau_{k}_exp2"], s[f"tau_{k}_mit"], s=4, c=BLUE, lw=0, alpha=0.7)
        lo, hi = np.nanmin(s[[f"tau_{k}_exp2", f"tau_{k}_mit"]].to_numpy()), np.nanmax(s[[f"tau_{k}_exp2", f"tau_{k}_mit"]].to_numpy())
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.5, ls=(0, (3, 2)))
        ax.set_xlabel(f"{lab}, model trained on dataset 1")
        ax.set_ylabel(f"{lab}, model trained on dataset 2")
        ax.set_aspect("equal")
        icc = T.loc["glut", f"icc_tau{k}_shared"]
        ax.text(0.03, 0.97, f"250 shared donors (Exc)\nICC = {icc:.2f}", transform=ax.transAxes, va="top", fontsize=5.8)
    panel_label(axs[0], "a")
    panel_label(axs[1], "b")
    b = rd("tau_baseline_single.csv")
    b = b[b.outcome.isin(["MMSE", "AD_dementia"])]
    preds = [("stage_score", "Braak + CERAD"), ("tau_stage_mean", "τ from stages only"), ("tau_mean", "τ (stages + expression)")]
    ax = axs[2]
    for j, (oc, mk) in enumerate([("MMSE", "o"), ("AD_dementia", "s")]):
        for i, (p, lab) in enumerate(preds):
            v = b[(b.outcome == oc) & (b.predictor == p)]
            for k, (cls, c) in enumerate([("glut", BLUE), ("gaba", ORANGE), ("nonneuronal", AQUA)]):
                r = v[v["class"] == cls].rho.abs()
                ax.scatter(i + (j - 0.5) * 0.3 + (k - 1) * 0.07, r, s=10, c=c, marker=mk, lw=0)
    ax.set_xticks(range(3))
    ax.set_xticklabels([p[1] for p in preds], rotation=15, ha="right")
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("|Spearman ρ| with cognition\n(held out)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for lab, c, mk in [("Exc", BLUE, "o"), ("Inh", ORANGE, "o"), ("glia", AQUA, "o"), ("MMSE", MUTED, "o"),
                       ("AD dementia", MUTED, "s")]:
        ax.scatter([], [], s=10, c=c, marker=mk, label=lab)
    ax.legend(loc="lower left", frameon=False, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.1)
    panel_label(ax, "c")
    save(fig, os.path.join(SUPP, "FigS23_tau_rosmap"))


def figS2_depth():
    h = rd("hits_by_celltype.csv")
    h[["donors", "cov"]] = h.set_analysis.str.split("/", expand=True)
    order = ["Exc", "Inh", "Ast", "Mic", "OPC", "Oli", "Vasc"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=False, gridspec_kw={"wspace": 0.35})
    for ax, d, lab in zip(axs, ["all", "U1", "U2"], ["All donors (n = 629)", "Dataset-1-only donors (n = 200)", "Dataset-2-only donors (n = 179)"]):
        v = h[h.donors == d].pivot_table(index="celltype", columns="cov", values="hits").reindex(order)
        x = np.arange(len(order))
        ax.bar(x - 0.19, v["default"], width=0.36, color=MUTED, lw=0, label="without depth covariates")
        ax.bar(x + 0.19, v["depth"], width=0.36, color=BLUE, lw=0, label="with depth covariates")
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_title(lab, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Genes at q ≤ 0.1")
    axs[1].legend(loc="upper right", frameon=False)
    for ax, l in zip(axs, "abc"):
        panel_label(ax, l)
    save(fig, os.path.join(SUPP, "FigS22_depth_confound"))


def figS3_composition():
    fig = plt.figure(figsize=(7.2, 3.6))
    axs = [fig.add_axes([0.13, 0.12, 0.22, 0.80]), fig.add_axes([0.50, 0.12, 0.22, 0.80])]
    axc = fig.add_axes([0.80, 0.30, 0.19, 0.52])
    for ax, nc, lab in [(axs[0], "glut", "Excitatory subtypes"), (axs[1], "gaba", "Inhibitory subtypes")]:
        rows = []
        for ds, mk in [("exp2", "s"), ("mit", "o")]:
            k = rd(f"subtype_composition_{nc}_{ds}.csv")
            k = k[k.subtype != "other"].copy()
            k["ds"] = ds
            rows.append(k)
        k = pd.concat(rows).sort_values("logit_slope_prog").reset_index(drop=True)
        y = np.arange(len(k))
        cols = [ORANGE if q <= 0.1 else (BLUE if nc == "glut" else "#84b9f3") for q in k.q]
        ax.errorbar(k.logit_slope_prog, y, xerr=1.96 * k.se, fmt="none", ecolor=AXIS, elinewidth=0.6)
        ax.scatter(k.logit_slope_prog, y, s=8, c=[ORANGE if q <= 0.1 else INK for q in k.q], lw=0, zorder=3)
        ax.axvline(0, color=AXIS, lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{s} ({'D1' if d == 'exp2' else 'D2'})" for s, d in zip(k.subtype, k.ds)], fontsize=4.6)
        ax.set_xlabel("Change of subtype share\n(logit per unit disease time)")
        ax.set_title(lab, loc="left")
    panel_label(axs[0], "a", x=-0.35)
    panel_label(axs[1], "b", x=-0.35)
    panel_scatter_composition(axc)
    panel_label(axc, "c", x=-0.3)
    save(fig, os.path.join(SUPP, "FigS25_subtype_composition"))


def figS4_laminar():
    p = rd("laminar_patterns_mit_all.csv")
    core = ["SPRY4-AS1", "PDE10A", "RPH3A", "UST", "NPTX2"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"wspace": 0.4, "width_ratios": [1, 1.2]})
    ax = axs[0]
    cnt = p.pattern.value_counts()
    order = [c for c in cnt.index]
    ax.barh(range(len(order)), [cnt[o] for o in order], color=[BLUE if o == "synchronous" else MUTED for o in order], lw=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o.replace("->", " → ").capitalize() for o in order])
    ax.invert_yaxis()
    ax.set_xlabel("Genes (dataset 2, four laminar identities)")
    for i, o in enumerate(order):
        ax.text(cnt[o] + 4, i, str(cnt[o]), va="center", fontsize=5.8)
    panel_label(ax, "a", x=-0.45)
    ax = axs[1]
    lay = ["L2/3", "L4", "L5", "L6"]
    for gi, g in enumerate(core):
        r = p[p.gene == g]
        if r.empty:
            continue
        d = dict(kv.split(":") for kv in str(r.t50_by_layer.iloc[0]).split(";"))
        xs = [lay.index(k) for k in d]
        ax.plot(xs, [float(v) for v in d.values()], "o-", ms=3, lw=0.9, color=[BLUE, ORANGE, AQUA, "#6a4ce2", INK][gi],
                label=g)
    ax.set_xticks(range(4))
    ax.set_xticklabels(lay)
    ax.set_ylim(2, 5.5)
    ax.set_ylabel("Half-change Braak stage")
    ax.set_xlabel("Laminar identity of the neuron subtype")
    ax.legend(loc="lower right", frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.8)
    panel_label(ax, "b", x=-0.2)
    save(fig, os.path.join(SUPP, "FigS26_laminar_onsets"))


if __name__ == "__main__":
    fig6()
    figS1_tau()
    figS24_groups()
    figS2_depth()
    figS3_composition()
    figS4_laminar()

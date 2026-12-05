#!/usr/bin/env python
"""
Figure 7 and Supplementary Figures 27-29 (Results: comparison with simple analyses). Nature Communications layout:
180 mm wide, Arial 5-7 pt. Reads ../data only.

  Fig. 7a  power and reliability: per analysis, discoveries testable in ROSMAP split into replicated / not replicated,
           with the number expected by chance (v3; the former log-scale scatter is kept as panel_power, unused)
  Fig. 7b  replicated share among the top K units (equal numbers of findings)
  Fig. 7c  the stage spacing learned by ProgVI (why it has more power)
  Fig. 7d  ProgVI and the Braak + Thal score find the same signal; ProgVI passes the threshold more often
  Supplementary Fig. 27  replicated units among the top K: ProgVI minus each baseline (Fisher tests)
  Supplementary Fig. 28  the comparison with a Braak-only ROSMAP reference
  Supplementary Fig. 29  all nine analyses
Usage:  python make_fig7.py   (numpy, pandas, matplotlib; uses Arial when installed)
"""
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
F = os.path.join(HERE, "..", "figures")
S = os.path.join(F, "supplementary")
os.makedirs(S, exist_ok=True)

MM = 1 / 25.4
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
                     "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5, "svg.fonttype": "none",
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5,
                     "xtick.color": "#555555", "ytick.color": "#555555", "pdf.fonttype": 42, "legend.frameon": False})
TXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
QUIET = "#5f5f5f"

MAIN = ["cell_casecontrol", "pb_casecontrol", "pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "progvi_tau"]
ALL = MAIN + ["progvi_tau_post", "progvi_paper"]
LAB = {"cell_casecontrol": "Cell-level test, AD vs control", "pb_casecontrol": "Donor-level, AD vs control",
       "pb_braak": "Donor-level, Braak", "pb_thal": "Donor-level, Thal", "pb_stagescore": "Donor-level, Braak + Thal score",
       "pb_cps": "Donor-level, CPS", "progvi_tau": "Donor-level, ProgVI disease time",
       "progvi_tau_post": "ProgVI posterior disease time*", "progvi_paper": "ProgVI published tables"}
SHORT = {"cell_casecontrol": "Cell-level", "pb_casecontrol": "AD vs control", "pb_braak": "Braak", "pb_thal": "Thal",
         "pb_stagescore": "Braak + Thal", "pb_cps": "CPS", "progvi_tau": "ProgVI"}
COL = {"cell_casecontrol": "#c42f30", "pb_casecontrol": "#f47230", "pb_braak": "#a6a6a6", "pb_thal": "#a6a6a6",
       "pb_stagescore": "#4d4d4d", "pb_cps": "#00b894", "progvi_tau": "#257de0", "progvi_tau_post": "#8ec1f5",
       "progvi_paper": "#5aa0ea"}
LS = {"pb_thal": (0, (3, 1.5))}
AMY, TAU = "#e0a100", "#1b64be"


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", color=TXT, va="bottom")


def load(ref):
    return (pd.read_csv(os.path.join(D, f"discoveries_{ref}.csv")).set_index("method"),
            pd.read_csv(os.path.join(D, f"topk_{ref}.csv")))


def panel_counts(ax, methods):
    pc = pd.read_csv(os.path.join(D, "pair_level_counts.csv")).set_index("method")
    disc, _ = load("ref_stagescore")
    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        n = pc.loc[m, "pairs_discovered"]
        if n > 0:
            ax.barh(yi, n, color=COL[m], height=0.62)
        lab = f"{n:,}"
        ax.text(max(n, 1) * 1.25, yi, lab, va="center", fontsize=6.5, color=TXT)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 4e5)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[m] for m in methods])
    ax.set_xlabel("SEA-AD discoveries (q ≤ 0.1)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_replication(ax, methods, ref="ref_stagescore", labels=False):
    disc, _ = load(ref)
    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        r = disc.loc[m]
        n = r.discoveries_in_rosmap
        ax.plot([r.disc_rep_p05_chance * 100] * 2, [yi - 0.3, yi + 0.3], color=MUTED, lw=1.2, solid_capstyle="butt")
        if n == 0:
            ax.text(2, yi, "no discoveries", va="center", fontsize=6.2, color=MUTED, style="italic")
            continue
        v, lo, hi = r.disc_rep_p05 * 100, r.disc_rep_p05_lo * 100, r.disc_rep_p05_hi * 100
        ax.plot([lo, hi], [yi, yi], color=COL[m], lw=1.4)
        ax.plot(v, yi, "o", color=COL[m], ms=5, mec="white", mew=0.6)
        ax.text(101, yi, f"{int(round(r.disc_rep_p05 * n))}/{int(n)}", va="center", fontsize=6.2, color=TXT)
    ax.set_xlim(0, 100)
    ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[m] for m in methods] if labels else [])
    ax.set_xlabel("Replicated in ROSMAP (%)\n(same direction, p < 0.05)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_topk(ax, methods, ref="ref_stagescore", legend=True, ymax=70):
    _, K = load(ref)
    for m in methods:
        k = K[K.method == m]
        ax.plot(k.K, k.rep_p05 * 100, color=COL[m], ls=LS.get(m, "-"), lw=2.0 if m == "progvi_tau" else 1.0,
                marker="o", ms=2.8 if m == "progvi_tau" else 2.0, zorder=5 if m == "progvi_tau" else 3,
                label=SHORT.get(m, LAB[m]))
    ch = K[K.method.isin(methods)].groupby("K").rep_p05_chance.mean()
    ax.plot(ch.index, ch.values * 100, color=MUTED, ls=(0, (2, 2)), lw=0.9, label="Chance")
    ax.set_xscale("log")
    ax.set_xticks([25, 100, 400, 1600])
    ax.set_xticklabels(["25", "100", "400", "1,600"])
    ax.minorticks_off()
    ax.set_ylim(10, ymax)
    ax.set_xlabel("Top K units ranked by SEA-AD p")
    ax.set_ylabel("Replicated in ROSMAP (%)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.24), handlelength=2.0,
                  columnspacing=0.9)


def panel_fisher(ax):
    f = pd.read_csv(os.path.join(D, "topk_fisher.csv"))
    base = ["pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "cell_casecontrol", "pb_casecontrol"]
    Ks = [100, 200, 400]
    w = 0.24
    x = np.arange(len(base))
    for i, K in enumerate(Ks):
        g = f[f.K == K].set_index("baseline").loc[base]
        diff = g.progvi_replicated - g.baseline_replicated
        bars = ax.bar(x + (i - 1) * w, diff, w * 0.92, color=["#cfe3fa", "#7fb5f0", "#257de0"][i], label=f"K = {K}")
        for xi, (d, p) in enumerate(zip(diff, g.fisher_p)):
            if p < 0.1:
                ax.text(xi + (i - 1) * w, d + 1.0, "*" if p < 0.05 else "+", ha="center", fontsize=7, color=TXT)
    ax.axhline(0, color="#8a8a8a", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[b] for b in base], rotation=30, ha="right")
    ax.set_ylabel("ProgVI minus baseline\n(replicated units among top K)")
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.0, columnspacing=0.8)
    ax.set_ylim(-5, 82)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.97, "* Fisher p < 0.05\n+ p < 0.1", transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
            color=MUTED)


def panel_spacing(ax):
    s = pd.read_csv(os.path.join(D, "stage_spacing.csv"))
    s = s[s["class"] == "glut"]
    for axis, col, mx, mk in (("tau (Braak)", TAU, 6, "o"), ("amyloid (Thal)", AMY, 5, "s")):
        g = s[s.axis == axis].sort_values("stage")
        xs = g.stage / mx
        ax.plot(xs, g.tau_stage, color=col, lw=1.4, marker=mk, ms=4, mec="white", mew=0.5,
                label="Braak → τ$_T$" if "Braak" in axis else "Thal → τ$_A$")
        for xi, yi, n in zip(xs, g.tau_stage, g.n_donors):
            if "Braak" in axis:
                ax.text(xi + 0.02, yi - 0.06, str(n), fontsize=5.4, color=col)
            else:
                ax.text(xi - 0.075, yi + 0.03, str(n), fontsize=5.4, color=col)
    ax.plot([0, 1], [0.07, 0.86], color=MUTED, ls=(0, (2, 2)), lw=0.9, label="Equal spacing")
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 1 / 3, 2 / 3, 1])
    ax.set_xticklabels(["0", "⅓", "⅔", "max"])
    ax.set_xlabel("Stage (fraction of maximum)\nnumbers: donors per stage")
    ax.set_ylabel("Neuropathology-derived disease time\n(mean per stage)")
    ax.legend(fontsize=6, loc="upper left")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel_overlap(ax):
    a = pd.read_csv(os.path.join(D, "units_progvi_tau.csv.gz"))
    s = pd.read_csv(os.path.join(D, "units_pb_stagescore.csv.gz"))
    m = a.merge(s[["rtype", "gene", "p_min", "dir", "discovered"]], on=["rtype", "gene"], suffixes=("", "_ss"))
    lx = -np.log10(m.p_min_ss) * m.dir_ss
    ly = -np.log10(m.p_min) * m.dir
    ax.scatter(lx, ly, s=1.2, color="#cccccc", lw=0, rasterized=True)
    d = m[m.discovered]
    for rep, col, lab in ((False, "#9fc6f3", "ProgVI discovery, not replicated"),
                          (True, "#1b64be", "ProgVI discovery, replicated")):
        dd = d[d.rep_p05 == rep]
        ax.scatter(-np.log10(dd.p_min_ss) * dd.dir_ss, -np.log10(dd.p_min) * dd.dir, s=9, color=col, lw=0.3,
                   edgecolor="white", label=f"{lab} ({len(dd)})", zorder=4)
    ss = m[m.discovered_ss]
    ax.scatter(-np.log10(ss.p_min_ss) * ss.dir_ss, -np.log10(ss.p_min) * ss.dir, s=22, facecolor="none",
               edgecolor="#1a1a1a", lw=0.7, label=f"Braak + Thal discovery ({len(ss)})", zorder=5)
    lim = 9
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.6, ls=(0, (2, 2)))
    ax.axhline(0, color="#8a8a8a", lw=0.4)
    ax.axvline(0, color="#8a8a8a", lw=0.4)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Braak + Thal score, signed −log10 p")
    ax.set_ylabel("ProgVI disease time, signed −log10 p")
    ax.legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.2), markerscale=1.0, handletextpad=0.2)
    offs = {"CREB5": (-5.2, 0.5), "PTPRG": (-6.4, 0.1), "LMO3": (-5.6, -0.5), "NPTX2": (-3.6, 7.2), "PDE10A": (-3.4, 6.0)}
    for lab, (dx, dy) in offs.items():
        r = d[d.gene == lab].sort_values("p_min").head(1)
        if len(r):
            r = r.iloc[0]
            x0, y0 = -np.log10(r.p_min_ss) * r.dir_ss, -np.log10(r.p_min) * r.dir
            ax.annotate(f"{lab} ({r.rtype})", (x0, y0), (x0 + dx, y0 + dy), fontsize=5.4, color=TXT, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.4, shrinkA=0, shrinkB=2))


def panel_power(ax):
    """Former Fig. 7a (v2, no longer used): discoveries (x, log scale) versus replication (y), one point per analysis."""
    disc, _ = load("ref_stagescore")
    pc = pd.read_csv(os.path.join(D, "pair_level_counts.csv")).set_index("method")
    pos = {"cell_casecontrol": (1.35, 0.0, "left"), "pb_braak": (1.35, -0.02, "left"), "pb_thal": (1.35, 0.0, "left"),
           "pb_stagescore": (1.35, 0.03, "left"), "pb_cps": (1.35, -0.04, "left"), "progvi_tau": (1.35, 0.0, "left")}
    short = {"cell_casecontrol": "Cell-level test,\nAD vs control", "pb_braak": "Braak", "pb_thal": "Thal",
             "pb_stagescore": "Braak + Thal score", "pb_cps": "CPS", "progvi_tau": "ProgVI disease time"}
    for m in ["cell_casecontrol", "pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "progvi_tau"]:
        r = disc.loc[m]
        n = pc.loc[m, "pairs_discovered"]
        y, lo, hi, ch = r.disc_rep_p05 * 100, r.disc_rep_p05_lo * 100, r.disc_rep_p05_hi * 100, r.disc_rep_p05_chance * 100
        big = m == "progvi_tau"
        ax.plot([n, n], [lo, hi], color=COL[m], lw=1.4 if big else 0.9, alpha=0.9, solid_capstyle="butt")
        ax.plot(n, y, "o", ms=6 if big else 4.2, color=COL[m], mec="white", mew=0.5, zorder=4)
        ax.plot([n / 1.25, n * 1.25], [ch, ch], color=QUIET, lw=1.0, zorder=3)
        fx, dy, ha = pos[m]
        if m == "pb_braak":
            ax.text(n, lo - 3, short[m], fontsize=5.4, va="top", ha="center", color=TXT)
            continue
        ax.text(n * fx, y + dy * 100, short[m], fontsize=5.4, va="center", ha=ha,
                fontweight="bold" if big else "normal", color=TXT, linespacing=1.1)
    ax.text(0.98, 0.03, "donor-level AD vs control: no discoveries", fontsize=5.0, color=QUIET, va="bottom",
            ha="right", transform=ax.transAxes)
    ax.set_xscale("log")
    ax.set_xlim(1.8, 2e5)
    ax.set_ylim(0, 102)
    ax.set_xlabel("SEA-AD discoveries (cell type–gene pairs, q ≤ 0.1)")
    ax.set_ylabel("Discoveries replicated in ROSMAP (%)\n(same direction, p < 0.05)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.plot([], [], "o", color=QUIET, ms=3.5, label="discoveries (bar, 95% interval)")
    ax.plot([], [], color=QUIET, lw=1.0, label="random genes of the same cell type\nand expression level")
    ax.legend(loc="upper right", fontsize=5.2, handlelength=1.4)


A_ROWS = ["pb_casecontrol", "pb_thal", "pb_braak", "pb_stagescore", "pb_cps", "progvi_tau", "cell_casecontrol"]
A_NAME = {"pb_casecontrol": "AD vs control", "pb_thal": "Thal phase", "pb_braak": "Braak stage",
        "pb_stagescore": "Braak + Thal score", "pb_cps": "CPS", "progvi_tau": "ProgVI disease time",
        "cell_casecontrol": "Cell-level test,\nAD vs control"}
A_DARK = {"pb_braak": "#7a7a7a", "pb_thal": "#7a7a7a"}


def panel_power_bars(ax):
    """Fig. 7a (v3): per analysis, discoveries testable in ROSMAP split into replicated / not replicated, with chance."""
    disc, _ = load("ref_stagescore")
    pc = pd.read_csv(os.path.join(D, "pair_level_counts.csv")).set_index("method")
    W = 44.0                      # axis length used for the donor-level scale (units)
    ys = {m: i for i, m in enumerate(reversed(A_ROWS))}
    ys["cell_casecontrol"] -= 0.35   # gap before the cell-level row
    for m in A_ROWS:
        y = ys[m]
        r = disc.loc[m]
        found = int(pc.loc[m, "pairs_discovered"])
        n = int(r.discoveries_in_rosmap) if r.discoveries_in_rosmap == r.discoveries_in_rosmap else 0
        col = A_DARK.get(m, COL[m])
        big = m == "progvi_tau"
        ax.text(-1.2, y + 0.13, A_NAME[m].split("\n")[0] if m != "cell_casecontrol" else "Cell-level test", ha="right",
                va="center", fontsize=6.0, color=TXT, fontweight="bold" if big else "normal")
        ax.text(-1.2, y - 0.2, f"{found:,} found in SEA-AD", ha="right", va="center", fontsize=4.9, color=QUIET)
        if n == 0:
            ax.text(0.6, y, "no discoveries", va="center", fontsize=5.4, color=QUIET, style="italic")
            continue
        rep = int(round(r.disc_rep_p05 * n))
        scale = 1.0 if m != "cell_casecontrol" else W / n
        h = 0.56 if big else 0.46
        ax.barh(y, rep * scale, height=h, color=col, lw=0)
        ax.barh(y, (n - rep) * scale, left=rep * scale, height=h, color=col, alpha=0.25, lw=0)
        ch = r.disc_rep_p05_chance * n * scale
        ax.plot([ch, ch], [y - h / 2 - 0.08, y + h / 2 + 0.08], color=TXT, lw=0.8, solid_capstyle="butt", zorder=4)
        end = n * scale
        pct, chp = r.disc_rep_p05 * 100, r.disc_rep_p05_chance * 100
        if m == "cell_casecontrol":
            for dx in (-0.6, 0.6):      # break marks: this bar is drawn on its own scale
                ax.plot([W * 0.7 + dx - 0.5, W * 0.7 + dx + 0.5], [y - 0.32, y + 0.32], color="white", lw=1.6,
                        zorder=5)
            ax.text(end + 1.0, y + 0.13, f"{rep:,} of {n:,} replicated ({pct:.0f}%)", va="center", fontsize=5.4,
                    color=TXT)
            ax.text(end + 1.0, y - 0.2, f"chance {chp:.0f}% · bar not to scale", va="center", fontsize=4.9,
                    color=QUIET)
        else:
            ax.text(end + 1.0, y + 0.13, f"{rep} of {n} replicated ({pct:.0f}%)", va="center", fontsize=5.4,
                    color=TXT, fontweight="bold" if big else "normal")
            ax.text(end + 1.0, y - 0.2, f"chance {chp:.0f}%", va="center", fontsize=4.9, color=QUIET)
    ax.axhline(ys["cell_casecontrol"] + 0.6, color=GRID, lw=0.6)
    ax.set_xlim(0, 88)
    ax.set_ylim(ys["cell_casecontrol"] - 0.6, len(A_ROWS) - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.spines["bottom"].set_bounds(0, 50)
    ax.set_xlabel("SEA-AD discoveries testable in ROSMAP (cell type–gene units)")
    # legend, one line above the rows
    from matplotlib.patches import Rectangle
    ly = len(A_ROWS) - 0.05
    ax.add_patch(Rectangle((0, ly - 0.15), 2.6, 0.3, color="#5f5f5f", lw=0, clip_on=False))
    ax.text(3.3, ly, "replicated in ROSMAP", va="center", fontsize=5.0)
    ax.add_patch(Rectangle((31, ly - 0.15), 2.6, 0.3, color="#5f5f5f", alpha=0.25, lw=0, clip_on=False))
    ax.text(34.3, ly, "not replicated", va="center", fontsize=5.0)
    ax.plot([53.3, 53.3], [ly - 0.2, ly + 0.2], color=TXT, lw=0.8, clip_on=False)
    ax.text(54.6, ly, "expected by chance", va="center", fontsize=5.0)


def fig7():
    fig = plt.figure(figsize=(180 * MM, 120 * MM))
    a = fig.add_axes([0.16, 0.60, 0.33, 0.37])
    b = fig.add_axes([0.60, 0.67, 0.375, 0.30])
    c = fig.add_axes([0.075, 0.08, 0.34, 0.38])
    d = fig.add_axes([0.60, 0.08, 0.30, 0.38])
    panel_power_bars(a)
    panel_topk(b, MAIN)
    b.get_legend().remove()
    b.legend(fontsize=5.2, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.2), handlelength=1.8,
             columnspacing=1.0)
    panel_spacing(c)
    panel_overlap(d)
    d.get_legend().remove()
    d.legend(fontsize=5.0, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    for x, y, l in ((0.005, 0.99, "a"), (0.52, 0.99, "b"), (0.005, 0.49, "c"), (0.52, 0.49, "d")):
        fig.text(x, y, l, fontsize=8, fontweight="bold", va="top")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(F, f"Fig7.{ext}"), dpi=450)
    plt.close(fig)


def figS27():
    fig, ax = plt.subplots(figsize=(85 * MM, 62 * MM))
    panel_fisher(ax)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(S, f"FigS27_topk_differences.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)



def figS1():
    """Same comparisons with the Braak-only ROSMAP reference."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.35})
    panel_replication(ax[0], MAIN, ref="ref_braak", labels=True)
    panel_topk(ax[1], MAIN, ref="ref_braak", ymax=80)
    letter(ax[0], "a", x=-0.95)
    letter(ax[1], "b", x=-0.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(S, f"FigS28_braak_reference.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS2():
    """All nine analyses, including the ProgVI posterior disease time and the published ProgVI tables."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.2, 0.8, 1.15], "wspace": 0.15})
    panel_counts(ax[0], ALL)
    panel_replication(ax[1], ALL)
    pos = ax[2].get_position()
    ax[2].set_position([pos.x0 + 0.07, pos.y0, pos.width - 0.07, pos.height])
    _, K = load("ref_stagescore")
    for m in ["pb_stagescore", "pb_cps", "progvi_tau", "progvi_tau_post", "progvi_paper"]:
        k = K[K.method == m]
        ax[2].plot(k.K, k.rep_p05 * 100, color=COL[m], lw=1.6 if m == "progvi_tau" else 1.0, marker="o", ms=2.2,
                   label=SHORT.get(m, LAB[m]))
    ch = K.groupby("K").rep_p05_chance.mean()
    ax[2].plot(ch.index, ch.values * 100, color=MUTED, ls=(0, (2, 2)), lw=0.9, label="Chance")
    ax[2].set_xscale("log")
    ax[2].set_xticks([25, 100, 400, 1600])
    ax[2].set_xticklabels(["25", "100", "400", "1,600"])
    ax[2].minorticks_off()
    ax[2].set_ylim(10, 75)
    ax[2].set_xlabel("Top K units ranked by SEA-AD p")
    ax[2].set_ylabel("Replicated in ROSMAP (%)")
    ax[2].grid(color=GRID, lw=0.5)
    ax[2].legend(fontsize=5.6, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
    letter(ax[0], "a", x=-1.05)
    letter(ax[1], "b", x=-0.08)
    letter(ax[2], "c", x=-0.25)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(S, f"FigS29_all_analyses.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig7()
    figS27()
    figS1()
    figS2()
    print("figures written")

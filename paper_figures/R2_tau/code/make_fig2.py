#!/usr/bin/env python
"""
Figure 2 and Supplementary Figures 3-4 (Results: validation of disease time). Nature Communications layout:
180 mm wide, Arial 5-7 pt. One visual code throughout: colour = axis (amber amyloid, blue tau);
filled circle = ProgVI disease time, open diamond = neuropathological stage.

Reads only ../data (outputs of 08_validate_tau.py: one model per cell class, three seeds each, CPS held out).

  Fig. 2a  donors in the (tau_A, tau_T) plane, mean over 3 classes x 3 seeds; donors with discordant stages
  Fig. 2b  correlation with held-out regional pathology of the matching kind: disease time vs stage
  Fig. 2c  axis specificity: partial correlation with own minus other pathology (bootstrap contrasts)
  Fig. 2d  last MMSE score and APOE4 carrier status
  Main panels b-d show the glutamatergic model with 95% bootstrap intervals; small open circles, the GABAergic
  and non-neuronal models.
  Supplementary Fig. 3  reproducibility of disease time across the nine runs
  Supplementary Fig. 4  all correlations for the three class models (pathology, specificity, clinical, co-pathology)

Usage:  python make_fig2.py        (numpy, pandas, matplotlib; uses Arial when installed)
"""
import glob
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")
SUP = os.path.join(OUT, "supplementary")
os.makedirs(SUP, exist_ok=True)
MM = 1 / 25.4
CLASSES = ["glut", "gaba", "nonneuronal"]
CLASS_LABEL = {"glut": "Glutamatergic", "gaba": "GABAergic", "nonneuronal": "Non-neuronal"}

INK, QUIET, LIGHT, AXIS, GRID = "#1a1a1a", "#5f5f5f", "#9a9a9a", "#bdbdbd", "#ececec"
AMY, TAU = "#d99a00", "#1b64be"
DISC_A, DISC_T = "#f47230", "#111111"
BRAAK = LinearSegmentedColormap.from_list("braak", ["#d6e8fd", "#7fb5f0", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6, "axes.titlesize": 6.3,
    "axes.labelsize": 6, "xtick.labelsize": 5.5, "ytick.labelsize": 5.8, "legend.fontsize": 5.5,
    "axes.edgecolor": "#8c8c8c", "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 0, "xtick.color": QUIET, "ytick.color": INK,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
})


def load():
    T = {c: pd.read_csv(os.path.join(DATA, f"tau_validation_{c}.csv")) for c in CLASSES}
    K = {c: pd.read_csv(os.path.join(DATA, f"tau_contrasts_{c}.csv")) for c in CLASSES}
    fs = sorted(glob.glob(os.path.join(DATA, "donor_tau_*_seed*.csv")))
    D = pd.concat([pd.read_csv(f, index_col=0).assign(run=os.path.basename(f)[10:-4]) for f in fs])
    return T, K, D


def corr(T, c, tau, var, ctrl="-"):
    t = T[c]
    r = t[(t.tau == tau) & (t.variable == var) & (t.controlling == ctrl)].iloc[0]
    return r.estimate_avg_tau, r.ci_lo, r.ci_hi


def contrast(K, c, name):
    r = K[c][K[c].contrast == name].iloc[0]
    return r.difference, r.ci_lo, r.ci_hi


def mark(ax, y, est, lo, hi, color, stage, others=()):
    """One row: estimate with 95% interval; open circles for the other class models."""
    ax.plot([lo, hi], [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=2)
    if stage:
        ax.plot(est, y, "D", ms=3.6, mfc="white", mec=color, mew=0.9, zorder=3)
    else:
        ax.plot(est, y, "o", ms=4.0, mfc=color, mec="white", mew=0.5, zorder=3)
        for k, o in enumerate(others):   # below the row and staggered, so no marker covers another or the bar
            ax.plot(o, y - OFF - 0.14 * k, "o", ms=2.1, mfc="white", mec=color, mew=0.5, zorder=4)


OFF = 0.28   # vertical offset of the other class models below their row


def rows_axis(ax, labels, ys, groups, zero=False):
    """Row labels; grid lines drawn only behind each group of rows, so group titles never cross a line."""
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.spines["left"].set_visible(False)
    for top, bot in groups:
        for x in ax.get_xticks():
            if zero and abs(x) < 1e-9:
                continue
            ax.plot([x, x], [top + 0.45, bot - 0.55], color=GRID, lw=0.5, zorder=0)
        if zero:
            ax.plot([0, 0], [top + 0.45, bot - 0.55], color=LIGHT, lw=0.6, zorder=1)


def title(ax, y, text):
    """Group title above its rows, left-aligned with the left end of the axis."""
    ax.text(0.0, y, text, transform=ax.get_yaxis_transform(), fontsize=5.8, fontweight="bold", va="center",
            ha="left")


# ============================================================================ panels
def panel_a(ax, D):
    M = D.groupby(level=0)[["tau_A", "tau_T", "Braak", "Thal"]].mean()
    ax.scatter(M.tau_A, M.tau_T, s=9, c=M.Braak, cmap=BRAAK, vmin=0, vmax=6, edgecolor="white", lw=0.3, zorder=2)
    d1 = (M.Thal >= 4) & (M.Braak <= 3)
    d2 = (M.Braak >= 5) & (M.Thal <= 2)
    ax.scatter(M.tau_A[d1], M.tau_T[d1], s=34, facecolor="none", edgecolor=DISC_A, lw=0.8, zorder=3)
    ax.scatter(M.tau_A[d2], M.tau_T[d2], s=34, facecolor="none", edgecolor=DISC_T, lw=0.8, zorder=3)
    lim = (0.15, 0.90)   # headroom above the donors for the Braak colour bar
    ax.plot(lim, lim, color=AXIS, lw=0.5, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xticks([0.2, 0.5, 0.8])
    ax.set_yticks([0.2, 0.5, 0.8])
    ax.tick_params(axis="y", length=2, colors=QUIET)
    ax.set_aspect("equal")
    ax.set_xlabel("Amyloid disease time τ$_A$")
    ax.set_ylabel("Tau disease time τ$_T$")
    ax.annotate("amyloid ahead\nof tau", (M.tau_A[d1].max() + 0.015, M.tau_T[d1].mean()), (0.72, 0.37),
                fontsize=5.2, color=DISC_A, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=DISC_A, lw=0.5, shrinkA=2, shrinkB=4))
    ax.annotate("tau ahead\nof amyloid", (M.tau_A[d2].mean() - 0.02, M.tau_T[d2].min() - 0.015), (0.255, 0.465),
                fontsize=5.2, color=DISC_T, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=DISC_T, lw=0.5, shrinkA=2, shrinkB=4))
    r = np.corrcoef(M.tau_A, M.tau_T)[0, 1]
    ax.text(0.97, 0.03, f"r = {r:.2f}\n84 donors", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.3,
            color=QUIET, linespacing=1.25)
    sm = plt.cm.ScalarMappable(cmap=BRAAK, norm=plt.Normalize(0, 6))
    cax = ax.inset_axes([0.05, 0.915, 0.32, 0.03])
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 3, 6])
    cb.ax.set_xticklabels(["0", "III", "VI"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=5.0, pad=1)
    cax.set_title("Braak stage", fontsize=5.2, pad=2, loc="left")


def panel_b(ax, T):
    spec = [("Regional Aβ", "tau_A", "Thal_num", "CPS_Local_ABeta", AMY, "τ$_A$", "Thal"),
            ("Regional pTau", "tau_T", "Braak_num", "CPS_Local_pTau", TAU, "τ$_T$", "Braak")]
    ys, labs = [], []
    y = 0
    for name, tau, stage, var, col, tl, sl in spec:
        e, lo, hi = corr(T, "glut", tau, var)
        mark(ax, y, e, lo, hi, col, False, [corr(T, c, tau, var)[0] for c in ("gaba", "nonneuronal")])
        e, lo, hi = corr(T, "glut", stage, var)
        mark(ax, y - 1, e, lo, hi, col, True)
        ys += [y, y - 1]
        labs += [tl, sl]
        title(ax, y + 0.95, name)
        y -= 3
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.75, 1.0])
    rows_axis(ax, labs, ys, [(0, -1), (-3, -4)])
    ax.set_ylim(min(ys) - 0.75, 1.5)
    ax.set_xlabel("Spearman ρ with pathology")


def panel_c(ax, K):
    spec = [("τ$_A$", "tau_A specificity | tau_T: ABeta - pTau", AMY, False),
            ("Thal", "Thal specificity | Braak: ABeta - pTau", AMY, True),
            ("τ$_T$", "tau_T specificity | tau_A: pTau - ABeta", TAU, False),
            ("Braak", "Braak specificity | Thal: pTau - ABeta", TAU, True)]
    ys = [0, -1, -3, -4]
    for (lab, name, col, st), y in zip(spec, ys):
        e, lo, hi = contrast(K, "glut", name)
        others = [] if st else [contrast(K, c, name)[0] for c in ("gaba", "nonneuronal")]
        mark(ax, y, e, lo, hi, col, st, others)
    ax.set_xlim(-0.2, 0.7)
    ax.set_xticks([0, 0.3, 0.6])
    rows_axis(ax, [s[0] for s in spec], ys, [(0, -1), (-3, -4)], zero=True)
    title(ax, 0.95, "Amyloid axis: Aβ − pTau")
    title(ax, -2.05, "Tau axis: pTau − Aβ")
    ax.set_ylim(-4.75, 1.5)
    ax.set_xlabel("Specificity (Δ partial ρ,\nother axis held fixed)")


def panel_d(ax, T):
    spec = [("Last MMSE score", "Last MMSE Score", [("tau_A", AMY, False, "τ$_A$"), ("tau_T", TAU, False, "τ$_T$"),
                                                    ("Braak_num", TAU, True, "Braak")]),
            ("APOE4 carrier", "APOE4_carrier", [("tau_A", AMY, False, "τ$_A$"), ("tau_T", TAU, False, "τ$_T$"),
                                                ("Thal_num", AMY, True, "Thal")])]
    ys, labs = [], []
    y = 0
    for name, var, items in spec:
        title(ax, y + 0.95, name)
        for tau, col, st, lab in items:
            e, lo, hi = corr(T, "glut", tau, var)
            others = [] if st else [corr(T, c, tau, var)[0] for c in ("gaba", "nonneuronal")]
            mark(ax, y, e, lo, hi, col, st, others)
            ys.append(y)
            labs.append(lab)
            y -= 1
        y -= 1
    ax.set_xlim(-0.7, 0.7)
    ax.set_xticks([-0.6, -0.3, 0, 0.3, 0.6])
    ax.set_xticklabels(["−0.6", "", "0", "", "0.6"])
    rows_axis(ax, labs, ys, [(0, -2), (-4, -6)], zero=True)
    ax.set_ylim(min(ys) - 0.75, 1.5)
    ax.set_xlabel("Spearman ρ")


def fig2():
    T, K, D = load()
    fig = plt.figure(figsize=(180 * MM, 70 * MM))
    y0, h = 0.25, 0.65
    axa = fig.add_axes([0.055, y0, 0.215, h])
    axb = fig.add_axes([0.355, y0, 0.16, h])
    axc = fig.add_axes([0.60, y0, 0.16, h])
    axd = fig.add_axes([0.83, y0, 0.16, h])
    panel_a(axa, D)
    panel_b(axb, T)
    panel_c(axc, K)
    panel_d(axd, T)
    for x, l in ((0.005, "a"), (0.305, "b"), (0.555, "c"), (0.785, "d")):
        fig.text(x, 0.955, l, fontsize=8, fontweight="bold", va="top")
    handles = [Line2D([], [], marker="o", ls="", ms=4, mfc=QUIET, mec="white", label="ProgVI disease time"),
               Line2D([], [], marker="D", ls="", ms=3.4, mfc="white", mec=QUIET, mew=0.9, label="Neuropathological stage"),
               Line2D([], [], marker="o", ls="", ms=2.4, mfc="none", mec=QUIET, mew=0.5,
                      label="Other two class models"),
               Line2D([], [], color=AMY, lw=2, label="Amyloid axis"), Line2D([], [], color=TAU, lw=2, label="Tau axis")]
    leg = fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.30, -0.005), ncol=5, fontsize=5.5,
                     handletextpad=0.4, columnspacing=1.6, handlelength=1.4)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig2.{ext}"), dpi=450)
    # each panel (without its letter) and the legend as separate files, for slides or manual layout
    pan = os.path.join(OUT, "panels")
    os.makedirs(pan, exist_ok=True)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inch = fig.dpi_scale_trans.inverted()
    for name, art in (("a", axa), ("b", axb), ("c", axc), ("d", axd), ("legend", leg)):
        box = art.get_tightbbox(r).transformed(inch).padded(1.2 * MM)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(os.path.join(pan, f"Fig2_{name}.{ext}"), dpi=450, bbox_inches=box)
    plt.close(fig)


# ============================================================================ supplementary
def figS3(D):
    fig, axs = plt.subplots(1, 2, figsize=(150 * MM, 68 * MM), gridspec_kw={"wspace": 0.55})
    lab = {f"{c}_seed{s}": f"{CLASS_LABEL[c]}, run {s + 1}" for c in CLASSES for s in range(3)}
    for ax, tau, name in zip(axs, ["tau_A", "tau_T"], ["Amyloid disease time τ$_A$", "Tau disease time τ$_T$"]):
        P = D.reset_index().pivot_table(index=D.index.name or "index", columns="run", values=tau)
        P = P[[k for k in lab if k in P.columns]]
        C = P.corr().to_numpy()
        im = ax.imshow(C, vmin=0.8, vmax=1, cmap=LinearSegmentedColormap.from_list("b", ["#eef5fe", "#257de0", "#0e3d7e"]))
        ax.set_xticks(range(len(P.columns)))
        ax.set_xticklabels([lab[k] for k in P.columns], rotation=90, fontsize=5.2)
        ax.set_yticks(range(len(P.columns)))
        ax.set_yticklabels([lab[k] for k in P.columns], fontsize=5.2)
        ax.set_title(f"{name}; minimum r = {C.min():.2f}", loc="left", fontsize=6.2)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=5, length=0)
        cb.set_label("Pearson r across donors", fontsize=5.5)
    for a_, s in zip(axs, "ab"):
        a_.text(-0.45, 1.05, s, transform=a_.transAxes, fontsize=8, fontweight="bold", va="bottom")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS3_tau_reproducibility.{ext}"), dpi=450, bbox_inches="tight")
    plt.close(fig)


def figS4(T):
    groups = [
        ("Held-out regional pathology", [("τ$_A$ · Aβ", "tau_A", "CPS_Local_ABeta", "-"), ("Thal · Aβ", "Thal_num", "CPS_Local_ABeta", "-"),
                                         ("τ$_T$ · pTau", "tau_T", "CPS_Local_pTau", "-"), ("Braak · pTau", "Braak_num", "CPS_Local_pTau", "-")]),
        ("Beyond the stages", [("τ$_A$ · Aβ | Thal", "tau_A", "CPS_Local_ABeta", "Thal_num"),
                               ("τ$_T$ · pTau | Braak", "tau_T", "CPS_Local_pTau", "Braak_num")]),
        ("Axis specificity", [("τ$_A$ · Aβ | τ$_T$", "tau_A", "CPS_Local_ABeta", "tau_T"), ("τ$_A$ · pTau | τ$_T$", "tau_A", "CPS_Local_pTau", "tau_T"),
                              ("τ$_T$ · pTau | τ$_A$", "tau_T", "CPS_Local_pTau", "tau_A"), ("τ$_T$ · Aβ | τ$_A$", "tau_T", "CPS_Local_ABeta", "tau_A"),
                              ("Thal · Aβ | Braak", "Thal_num", "CPS_Local_ABeta", "Braak_num"), ("Thal · pTau | Braak", "Thal_num", "CPS_Local_pTau", "Braak_num"),
                              ("Braak · pTau | Thal", "Braak_num", "CPS_Local_pTau", "Thal_num"), ("Braak · Aβ | Thal", "Braak_num", "CPS_Local_ABeta", "Thal_num")]),
        ("Clinical and genetic", [(f"{a} · {v}", t, var, "-") for v, var in (("MMSE", "Last MMSE Score"), ("CASI", "Last CASI Score"),
                                                                            ("dementia", "Dementia"), ("APOE4", "APOE4_carrier"))
                                 for a, t in (("τ$_A$", "tau_A"), ("τ$_T$", "tau_T"), ("Thal", "Thal_num"), ("Braak", "Braak_num"))]),
        ("Co-pathology", [(f"{a} · {v}", t, var, "-") for v, var in (("Lewy bodies", "Lewy_any"), ("LATE", "LATE_any"))
                          for a, t in (("τ$_A$", "tau_A"), ("τ$_T$", "tau_T"), ("Thal", "Thal_num"), ("Braak", "Braak_num"))]),
    ]
    cols = {"glut": "#257de0", "gaba": "#f47230", "nonneuronal": "#00b894"}
    n = sum(len(g[1]) for g in groups) + 2 * len(groups)
    fig = plt.figure(figsize=(120 * MM, n * 3.3 * MM + 12 * MM))
    ax = fig.add_axes([0.32, 0.06, 0.64, 0.92])
    y, ys, labs = 0, [], []
    for gname, items in groups:
        ax.text(-0.98, y, gname, fontsize=6.2, fontweight="bold", va="center")
        y -= 1
        for lab, tau, var, ctrl in items:
            stage = tau.endswith("_num")
            if stage:
                e, lo, hi = corr(T, "glut", tau, var, ctrl)
                ax.plot([lo, hi], [y, y], color=LIGHT, lw=0.9)
                ax.plot(e, y, "D", ms=3.2, mfc="white", mec=QUIET, mew=0.8)
            else:
                for k, c in enumerate(CLASSES):
                    e, lo, hi = corr(T, c, tau, var, ctrl)
                    yy = y + (1 - k) * 0.22
                    ax.plot([lo, hi], [yy, yy], color=cols[c], lw=0.8)
                    ax.plot(e, yy, "o", ms=2.6, mfc=cols[c], mec="white", mew=0.3)
            ys.append(y)
            labs.append(lab)
            y -= 1
        y -= 1
    ax.axvline(0, color=LIGHT, lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels(labs, fontsize=5.3)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1, 1)
    ax.set_ylim(y + 1, 1)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("Spearman ρ (partial ρ where another variable is held fixed), 95% bootstrap interval")
    handles = [Line2D([], [], marker="o", ls="-", lw=0.8, ms=2.6, color=cols[c], label=f"τ, {CLASS_LABEL[c]} model")
               for c in CLASSES] + [Line2D([], [], marker="D", ls="-", lw=0.8, ms=3, color=LIGHT, mfc="white",
                                           mec=QUIET, label="Stage")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.975), fontsize=5.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(SUP, f"FigS4_all_correlations.{ext}"), dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    T, K, D = load()
    fig2()
    figS3(D)
    figS4(T)
    print("written Fig2, Supplementary Figs 3-4")

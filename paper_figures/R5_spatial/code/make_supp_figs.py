#!/usr/bin/env python
"""
Supplementary figures for Results R6, drawn from the tables in ../data -> ../figures/supplementary/

(numbered as Supplementary Figs. 16, 18, 19 and 20 in the paper)
  FigS3  genome_maps.csv                 layer-specific genes: superficial vs deep change, by carrier cell type
  FigS5  composition_change.csv          share change by cortical depth bin (10 equal bins, white matter removed)
  FigS6  layer_composition.csv           composition by annotated layer, share within the cell's own class
  FigS7  layer_boundaries_sections.csv   layer boundaries per donor along CPS
         audit_donors.csv                donor CPS

(FigS1 and FigS2 are pipeline outputs of 15_merfish_audit.py and 17_spatiotemporal_maps.py, copied as images;
FigS4 is drawn by make_fig6.py.)
Usage:  python make_supp_figs.py
"""
import logging
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures", "supplementary")
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, QUIET, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
DIVERGE = LinearSegmentedColormap.from_list("bwr_ref", ["#1b64be", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])
LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
BOUNDS = ["L1|L2/3", "L2/3|L4", "L4|L5", "L5|L6"]
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": QUIET, "ytick.color": QUIET,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42})


def heat(ax, M, star, v, cbar_label, fig):
    im = ax.imshow(np.clip(M.to_numpy(float), -v, v), cmap=DIVERGE, vmin=-v, vmax=v, aspect="auto")
    for (i, j), val in np.ndenumerate(M.to_numpy(float)):
        if not np.isfinite(val):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=GRID, lw=0.4,
                                       hatch="////", zorder=2))
        elif star.to_numpy(bool)[i, j]:
            ax.text(j, i + 0.05, "*", ha="center", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(M.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(cbar_label)
    cb.outline.set_visible(False)


def s3():
    G = pd.read_csv(os.path.join(DATA, "genome_maps.csv"))
    Lg = G[G.layer_specific]
    top = Lg.carrier_subclass.value_counts().index[:3].tolist()
    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    rest = Lg[~Lg.carrier_subclass.isin(top)]
    ax.scatter(G.d_superficial, G.d_deep, s=2, color=GRID, lw=0, rasterized=True, label="All genes")
    ax.scatter(rest.d_superficial, rest.d_deep, s=6, color=MUTED, lw=0, label="Other carrier cell types")
    for k, c in zip(top, [BLUE, ORANGE, AQUA]):
        t = Lg[Lg.carrier_subclass == k]
        ax.scatter(t.d_superficial, t.d_deep, s=7, color=c, lw=0, label=f"{k} ({len(t)})")
    lim = float(np.nanpercentile(np.abs(G[["d_superficial", "d_deep"]].to_numpy()), 99.5))
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.6, ls=(0, (3, 3)))
    ax.axhline(0, color=AXIS, lw=0.5)
    ax.axvline(0, color=AXIS, lw=0.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Predicted change, superficial cortex (depth < 0.4; log)")
    ax.set_ylabel("Predicted change, deep cortex (depth > 0.6; log)")
    ax.legend(frameon=False, loc="upper left", markerscale=2, handletextpad=0.1)
    fig.tight_layout()
    [fig.savefig(os.path.join(OUT, f"FigS16_layer_specific_genes.{ext}"), dpi=450) for ext in ("png", "pdf")]
    plt.close(fig)


def s5():
    C = pd.read_csv(os.path.join(DATA, "composition_change.csv"))
    M = C.pivot(index="subclass", columns="bin", values="diff") * 100
    E = C.pivot(index="subclass", columns="bin", values="excludes_0")
    R = C.pivot(index="subclass", columns="bin", values="held_fixed_rare")
    order = M.abs().max(axis=1).sort_values(ascending=False).index
    M, E, R = M.loc[order], E.loc[order], R.loc[order]
    M = M.where(~R.to_numpy(bool))
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    heat(ax, M, E, 6, "Share change, late − early (percentage points)", fig)
    centres = C.groupby("bin").depth_centre.first()
    ax.set_xticks(range(len(centres)))
    ax.set_xticklabels([f"{c:.2f}" for c in centres])
    ax.set_xlabel("Normalised cortical depth (pia → white matter)")
    fig.tight_layout()
    [fig.savefig(os.path.join(OUT, f"FigS18_composition_depth_bins.{ext}"), dpi=450) for ext in ("png", "pdf")]
    plt.close(fig)


def s6():
    L = pd.read_csv(os.path.join(DATA, "layer_composition.csv"))
    A = L[(L.denominator == "class") & (L.share_mean >= 0.01)]
    cls = A.groupby("subclass")["class"].first().map({"Neuronal: Glutamatergic": 0, "Neuronal: GABAergic": 1, "Non-neuronal and Non-neural": 2})
    rows = cls.sort_values(kind="stable").index
    M = A.pivot(index="subclass", columns="layer", values="log2_late_over_early").reindex(index=rows, columns=LAYERS)
    P = A.pivot(index="subclass", columns="layer", values="p_perm").reindex(index=rows, columns=LAYERS)
    fig, ax = plt.subplots(figsize=(4.2, 0.22 * len(M) + 1.2))
    heat(ax, M, P < 0.05, 1, "log$_2$ share within class, late / early", fig)
    ax.set_xticks(range(len(LAYERS)))
    ax.set_xticklabels(LAYERS)
    fig.tight_layout()
    [fig.savefig(os.path.join(OUT, f"FigS19_composition_within_class.{ext}"), dpi=450) for ext in ("png", "pdf")]
    plt.close(fig)


def s7():
    S = pd.read_csv(os.path.join(DATA, "layer_boundaries_sections.csv"))
    D = pd.read_csv(os.path.join(DATA, "audit_donors.csv")).set_index("donor")
    S = S[S.valid]
    W = S.groupby("donor").apply(lambda g: pd.Series({b: np.average(g[b], weights=g.cells) for b in BOUNDS}),
                                 include_groups=False)
    W["cps"] = D.reindex(W.index).cps
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for ax, b in zip(axs, BOUNDS):
        x, y = W.cps.to_numpy(float), W[b].to_numpy(float)
        ax.scatter(x, y, s=12, color=BLUE, edgecolor="white", lw=0.5)
        k, c0 = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 10)
        ax.plot(xs, c0 + k * xs, color=INK, lw=0.8)
        ax.invert_yaxis()
        ax.set_title(f"{b.replace('|', ' | ')} boundary", loc="left", fontsize=6.5)
        ax.text(-0.28 if b == BOUNDS[0] else -0.2, 1.08, "abcd"[BOUNDS.index(b)], transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="bottom")
        ax.set_xlabel("CPS")
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("Boundary, normalised depth\n(pia at top)")
    fig.tight_layout()
    [fig.savefig(os.path.join(OUT, f"FigS20_layer_boundaries.{ext}"), dpi=450) for ext in ("png", "pdf")]
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    s3(), s5(), s6(), s7()
    print("written", OUT)

#!/usr/bin/env python
"""Supplementary Fig. 17 (direct MERFISH tests of composition and layer thickness); derived from the earlier
make_fig6.py, whose panels a-c are now drawn by make_fig5.py. Usage: python make_figS17.py"""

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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "figures")

# palette (validated reference palette: categorical blue / orange; diverging blue <-> red, grey midpoint)
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, QUIET, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
DIVERGE = LinearSegmentedColormap.from_list("bwr_ref", ["#1b64be", "#84b9f3", "#efefef", "#f59a9a", "#c42f30"])

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 6.5, "axes.titlesize": 6.5,
    "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": QUIET, "ytick.color": QUIET,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})

MODEL_LABEL = {"comp": "Composition only",
               "full_gated": "+ significant ProgVI changes",
               "full": "+ all ProgVI curves",
               "linear": "+ linear snRNA slopes"}
LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]


def panel_label(ax, s):
    ax.text(-0.02, 1.0, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def main():
    V = pd.read_csv(os.path.join(DATA, "validation.csv"))
    S = pd.read_csv(os.path.join(DATA, "validation_summary.csv")).set_index("model")
    G = pd.read_csv(os.path.join(DATA, "genome_maps.csv"))
    L = pd.read_csv(os.path.join(DATA, "layer_composition.csv"))
    Tt = pd.read_csv(os.path.join(DATA, "layer_thickness_tests.csv")).set_index("measure")
    donors = pd.read_csv(os.path.join(DATA, "audit_donors.csv"))
    t10, t90 = np.percentile(donors.cps.dropna(), [10, 90])
    dT = t90 - t10

    W, H = 7.2, 5.3
    fig = plt.figure(figsize=(W, H))

    def axes_in(x0, y0, w, h, f=None, hh=None):          # position in inches
        f, hh = (f or fig), (hh or H)
        return f.add_axes([x0 / W, y0 / hh, w / W, h / hh])

    # ---------------------------------------------------------------- a  validation scatter (ranks)
    ax = axes_in(0.62, 2.95, 2.0, 2.05)
    rx, ry = stats.rankdata(V.beta_comp), stats.rankdata(V.beta_measured)
    sig = (V.p_measured < 0.05).to_numpy()
    ax.scatter(rx[~sig], ry[~sig], s=10, color=MUTED, lw=0, label="Measured p ≥ 0.05")
    ax.scatter(rx[sig], ry[sig], s=14, color=BLUE, lw=0.6, edgecolor="white", label="Measured p < 0.05")
    for g in ["RFX3", "ROBO1"]:
        i = np.where(V.gene.to_numpy() == g)[0]
        if len(i):
            ax.annotate(g, (rx[i[0]], ry[i[0]]), xytext=(-4, -1), textcoords="offset points", fontsize=5.6,
                        color=INK, ha="right", va="center", fontstyle="italic")
    r = S.loc["comp"]
    n = len(V)
    ax.set_xlim(0, n + 1)
    ax.set_ylim(0, n + 1)
    ax.set_xlabel("Predicted change of depth gradient\n(cell composition only; rank)")
    ax.set_ylabel("Measured change of depth gradient\n(MERFISH; rank)")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=5.6)
    tidy(ax, "both")
    ax.set_title(f"ρ = {r.spearman_beta:.2f}, permutation p = {r.p_perm:.2f}  ({n} genes, 27 donors)",
                 color=QUIET, loc="left", fontsize=6)
    panel_label(ax, "a")

    # ---------------------------------------------------------------- b  model comparison
    ax = axes_in(4.55, 2.95, 2.0, 2.05)
    order = ["comp", "full_gated", "full", "linear"]
    ys = np.arange(len(order))[::-1]
    for y, m in zip(ys, order):
        r = S.loc[m]
        c = BLUE if m == "comp" else (ORANGE if m == "full_gated" else MUTED)
        ax.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax.scatter([r.spearman_beta], [y], s=22, color=c, zorder=3, edgecolor="white", lw=0.6)
        ax.text(0.98, y + 0.22, f"p = {r.p_perm:.2f}", va="bottom", ha="right", fontsize=5.6, color=QUIET)
    ax.axvline(0, color=AXIS, lw=0.6)
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_LABEL[m] for m in order])
    ax.set_xlim(-0.15, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Agreement with MERFISH\n(Spearman ρ, 95% CI)")
    d = S.loc["full_gated - comp"]
    ax.set_title(f"Gain from significant changes: Δρ = {d.spearman_beta:.3f}", color=QUIET, loc="left",
                 fontsize=6)
    tidy(ax, "x")
    panel_label(ax, "b")

    # ---------------------------------------------------------------- c  genome-wide decomposition
    ax = axes_in(0.62, 0.5, 1.75, 1.75)
    x, y = G.d_gradient_comp_only.to_numpy(), G.d_gradient_expr_only.to_numpy()
    ls = G.layer_specific.to_numpy(bool)
    gated = (G.n_gated_pairs > 0).to_numpy()
    lim = float(np.nanpercentile(np.abs(np.r_[x, y]), 99.5))
    ax.plot([-lim, lim], [-lim, lim], color=AXIS, lw=0.6, ls=(0, (3, 3)))
    ax.plot([-lim, lim], [lim, -lim], color=AXIS, lw=0.6, ls=(0, (3, 3)))
    ax.scatter(x[~ls], y[~ls], s=2.5, color=MUTED, lw=0, alpha=0.6, rasterized=True,
               label=f"All genes ({len(G):,})")
    ax.scatter(x[ls], y[ls], s=4, color=BLUE, lw=0, alpha=0.85, rasterized=True,
               label=f"Layer-specific ({int(ls.sum())})")
    ax.scatter(x[gated], y[gated], s=12, facecolor="none", edgecolor=ORANGE, lw=0.8,
               label=f"Significant in snRNA ({int(gated.sum())})")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Gradient change, composition only")
    ax.set_ylabel("Gradient change, expression only")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, handletextpad=0.1,
              borderaxespad=0, markerscale=1.6, fontsize=5.6)
    ex = int(((G.driver == "expression") & ls).sum())
    ax.set_title(f"Expression-driven layer-specific: {ex}", color=QUIET, loc="left", fontsize=6)
    tidy(ax, "both")
    panel_label(ax, "c")

    # ---------------------------------------------------------------- d  carriers of the layer-specific genes
    ax = axes_in(4.55, 0.5, 2.0, 1.75)
    cnt = G[G.layer_specific].carrier_subclass.value_counts().head(6)[::-1]
    ax.barh(cnt.index, cnt.values, height=0.6, color=[BLUE if i == len(cnt) - 1 else MUTED for i in range(len(cnt))])
    for i, v in enumerate(cnt.values):
        ax.text(v + 10, i, str(v), va="center", fontsize=6, color=INK)
    ax.set_xlim(0, cnt.max() * 1.18)
    ax.set_xlabel("Layer-specific genes (n)")
    ax.set_title("Cell type carrying each gene's signal", color=QUIET, loc="left", fontsize=6)
    tidy(ax, "x")
    panel_label(ax, "d")

    os.makedirs(OUT, exist_ok=True)
    plt.close(fig)                       # the old main figure is no longer written (see make_fig5.py)

    # ================================================================ Supplementary Fig. S4 (weaker evidence)
    H2 = 3.5
    fig = plt.figure(figsize=(W, H2))

    def axes_s(x0, y0, w, h):
        return axes_in(x0, y0, w, h, fig, H2)

    # ---------------------------------------------------------------- S4a  composition by annotated layer
    ax = axes_s(0.95, 0.95, 1.5, 2.3)
    A = L[(L.denominator == "layer") & (L.share_mean >= 0.01)]
    cls_order = {"Neuronal: Glutamatergic": 0, "Neuronal: GABAergic": 1, "Non-neuronal and Non-neural": 2}
    subs = (A.groupby("subclass").agg(cls=("class", "first"), m=("log2_late_over_early", lambda s: s.abs().max()))
            .assign(o=lambda t: t.cls.map(cls_order)).sort_values(["o", "m"], ascending=[True, False]))
    keep = subs.groupby("cls", sort=False).head(5).index.tolist()
    M = A.pivot(index="subclass", columns="layer", values="log2_late_over_early").reindex(index=keep, columns=LAYERS)
    P = A.pivot(index="subclass", columns="layer", values="p_perm").reindex(index=keep, columns=LAYERS)
    v = 1.0
    im = ax.imshow(np.clip(M.to_numpy(float), -v, v), cmap=DIVERGE, vmin=-v, vmax=v, aspect="auto")
    for (i, j), val in np.ndenumerate(M.to_numpy(float)):
        if not np.isfinite(val):
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=GRID, lw=0.4,
                                       hatch="////", zorder=2))
        elif P.to_numpy(float)[i, j] < 0.05:
            ax.text(j, i + 0.05, "*", ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(LAYERS)))
    ax.set_xticklabels(LAYERS)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels(keep)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=axes_s(1.15, 0.42, 1.1, 0.07), orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("log2 share, late / early", fontsize=6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    ax.set_title("Composition by layer (* p < 0.05)", color=QUIET, loc="left", fontsize=6)
    panel_label(ax, "a")

    # ---------------------------------------------------------------- S4b  selected supragranular pairs
    ax = axes_s(3.75, 0.62, 1.15, 2.63)
    picks = [("L2/3", "Sst"), ("L2/3", "Pvalb"), ("L2/3", "Vip"), ("L2/3", "L2/3 IT"),
             ("L1", "Astrocyte"), ("L2/3", "Astrocyte")]
    B = L[L.denominator == "layer"].set_index(["layer", "subclass"])
    ys = np.arange(len(picks))[::-1]
    for y, key in zip(ys, picks):
        r = B.loc[key]
        lo, mid, hi = (np.exp((r.slope_logit + k * 1.96 * r.se) * dT) for k in (-1, 0, 1))
        c = BLUE if mid < 1 else RED
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax.scatter([mid], [y], s=22, color=c, zorder=3, edgecolor="white", lw=0.6)
        ax.text(9.5, y + 0.22, f"p = {r.p_perm:.2f}", va="bottom", ha="right", fontsize=5.6, color=QUIET)
    ax.axvline(1, color=AXIS, lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xlim(1 / 8, 10)
    ax.set_xticks([1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8])
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{s} in {l_}" for l_, s in picks])
    ax.set_ylim(-0.6, len(picks) - 0.4)
    ax.set_xlabel("Odds ratio of share, late vs early\n(95% CI)")
    ax.set_title("Supragranular layers", color=QUIET, loc="left", fontsize=6)
    tidy(ax, "x")
    panel_label(ax, "b")

    # ---------------------------------------------------------------- S4c  relative layer thickness
    ax = axes_s(5.6, 0.62, 1.5, 2.63)
    xs = np.arange(len(LAYERS))
    for i, lay in enumerate(LAYERS):
        r = Tt.loc[f"thick_{lay}"]
        scale = dT / r["mean"] * 100
        mid, lo, hi = r.slope * scale, (r.slope - 1.96 * r.se) * scale, (r.slope + 1.96 * r.se) * scale
        c = BLUE if mid < 0 else RED
        ax.plot([i, i], [lo, hi], color=c, lw=1.6, solid_capstyle="round")
        ax.scatter([i], [mid], s=22, color=c, zorder=3, edgecolor="white", lw=0.6)
        ax.text(i, hi + 3, f"p = {r.p_perm:.2f}", ha="center", va="bottom", fontsize=5.4, color=QUIET)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(LAYERS)
    ax.set_xlim(-0.6, len(LAYERS) - 0.4)
    ax.set_ylim(-40, 65)
    ax.set_ylabel("Relative thickness change,\nlate vs early (%, 95% CI)")
    ax.set_title("Relative layer thickness", color=QUIET, loc="left", fontsize=6)
    tidy(ax, "y")
    panel_label(ax, "c")

    so = os.path.join(OUT, "supplementary")
    os.makedirs(so, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(so, f"FigS17_direct_composition_thickness.{ext}"), dpi=450 if ext == "png" else None)
    plt.close(fig)
    print(f"early / late = CPS P10 / P90 = {t10:.3f} / {t90:.3f}; written Supplementary Fig. 17")


if __name__ == "__main__":
    main()

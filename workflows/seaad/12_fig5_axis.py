#!/usr/bin/env python
"""
Fig. 5 (CPU): amyloid vs tau attribution, from the replicate runs of 10_replicates.py.

Axis call per significant pair (primary run = seed 0; donor-level p_A / p_T of the 2-axis model
  log2 CPM ~ covariates + tau_A + tau_T, tau from the stages only):
  amyloid      p_A < alpha and p_T >= alpha
  tau          p_T < alpha and p_A >= alpha
  both         both < alpha
  shared       neither alone (the change follows the joint progression; common when Braak and Thal correlate)
  lead axis    A if p_A < p_T else T (forced call, as in the logs of step 3)
Model-based share: |amp_A| / (|amp_A| + |amp_T|), median over seed runs.

  a  axis calls per subclass (stacked bars) + Fisher test neurons (glut, gaba) vs non-neuronal for the lead axis
  b  representative neuronal genes   c  representative glial / immune genes:
     donor-level slopes along tau_A and tau_T per subclass (heatmaps), significant pairs marked,
     and the model amplitudes with their spread over seed runs
  d  2-D trajectory surfaces f(tau_A, tau_T) of the representative pairs (seed 0), donors overlaid

Outputs: figures/fig5/  fig5_axis_pairs.csv  fig5a_axis_counts.csv  fig5bc_genes.csv  *.png

Usage:
  python 12_fig5_axis.py
  python 12_fig5_axis.py --neuron_genes PDE10A NPTX2 KCNN2 --glia_genes PTPRG CD9 CREB5 --alpha 0.01
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from progvi import trajstats as ts  # noqa: E402

NEURON = ["PDE10A", "NPTX2", "KCNN2", "RPH3A", "UST", "ST8SIA2"]
GLIA = ["PTPRG", "CD9", "CREB5"]
NEURONAL_CLASSES = ("glut", "gaba")


def axis_call(pA, pT, alpha):
    a, t = pA < alpha, pT < alpha
    return np.select([a & ~t, t & ~a, a & t], ["amyloid", "tau", "both"], "shared")


def heat(ax, M, title, sig=None, vmax=None):
    vmax = vmax or np.nanmax(np.abs(M.to_numpy())) or 1.0
    im = ax.imshow(M.to_numpy(float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=8)
    if sig is not None:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                s = sig.iat[i, j]
                if isinstance(s, str) and s:
                    ax.text(j, i, s, ha="center", va="center", fontsize=8)
    ax.set_title(title, fontsize=9)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(C.OUT_BASE, "replicates"))
    ap.add_argument("--classes", nargs="+", default=C.CLASSES)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--neuron_genes", nargs="*", default=NEURON)
    ap.add_argument("--glia_genes", nargs="*", default=GLIA)
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig5"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    allT, sig_pairs, amp_seed, surf, taus = [], [], [], {}, {}
    for cls in args.classes:
        seeds, _ = ts.load_runs(args.root, cls)
        if not seeds:
            print(f"[skip] {cls}: no seed runs")
            continue
        T = ts.primary_table(seeds, cls)
        allT.append(T)
        A = np.stack([r.table.set_index(["celltype", "gene"]).reindex(pd.MultiIndex.from_frame(T[["celltype", "gene"]]))
                      [["amp_A", "amp_T"]].to_numpy(float) for r in seeds])          # seeds x rows x 2
        amp_seed.append(pd.DataFrame({"class": cls, "celltype": T.celltype, "gene": T.gene,
                                      "amp_A_med": np.nanmedian(A[..., 0], 0), "amp_T_med": np.nanmedian(A[..., 1], 0),
                                      "amp_A_sd": np.nanstd(A[..., 0], 0), "amp_T_sd": np.nanstd(A[..., 1], 0),
                                      "n_seeds": len(seeds)}))
        S = seeds[0].surfaces()
        if S is not None:
            surf[cls] = S
        taus[cls] = seeds[0].tau
    if not allT:
        sys.exit("no runs found")
    T = pd.concat(allT, ignore_index=True)
    AM = pd.concat(amp_seed, ignore_index=True)
    T = T.merge(AM, on=["class", "celltype", "gene"], how="left")
    T["share_A_model"] = np.abs(T.amp_A_med) / (np.abs(T.amp_A_med) + np.abs(T.amp_T_med) + 1e-12)
    T["share_A_donor"] = np.abs(T.lm_beta_A) / (np.abs(T.lm_beta_A) + np.abs(T.lm_beta_T) + 1e-12)
    T["axis"] = axis_call(T.p_A.to_numpy(float), T.p_T.to_numpy(float), args.alpha)
    T["lead_axis"] = np.where(T.p_A < T.p_T, "A", "T")
    S = T[ts.significant(T, args.q, args.p)].copy()
    S["direction"] = np.where(S.lm_beta_prog > 0, "up", "down")
    S.to_csv(os.path.join(args.out, "fig5_axis_pairs.csv"), index=False)
    print(f"{len(S)} significant pairs; axis calls: {S.axis.value_counts().to_dict()}; "
          f"lead axis: {S.lead_axis.value_counts().to_dict()}")

    # ------------------------------------------------------------------ a
    cats = ["amyloid", "both", "shared", "tau"]
    cnt = pd.crosstab([S["class"], S.celltype], S.axis).reindex(columns=cats, fill_value=0)
    cnt["lead_A"] = S.groupby(["class", "celltype"]).lead_axis.apply(lambda s: (s == "A").sum())
    cnt["lead_T"] = S.groupby(["class", "celltype"]).lead_axis.apply(lambda s: (s == "T").sum())
    cnt["median_share_A_model"] = S.groupby(["class", "celltype"]).share_A_model.median()
    cnt = cnt.reset_index()
    cnt.to_csv(os.path.join(args.out, "fig5a_axis_counts.csv"), index=False)
    neu = S["class"].isin(NEURONAL_CLASSES)
    tab = np.array([[((S.lead_axis == "A") & neu).sum(), ((S.lead_axis == "T") & neu).sum()],
                    [((S.lead_axis == "A") & ~neu).sum(), ((S.lead_axis == "T") & ~neu).sum()]])
    fisher = stats.fisher_exact(tab) if tab.sum(axis=1).min() > 0 else (np.nan, np.nan)
    msg = (f"lead axis A / T: neurons {tab[0].tolist()}, non-neuronal {tab[1].tolist()}; "
           f"Fisher OR {fisher[0]:.2f}, p {fisher[1]:.3g}")
    print(msg)
    with open(os.path.join(args.out, "fig5a_test.txt"), "w") as fh:
        fh.write(msg + "\n")
    fr = cnt[cats].div(cnt[cats].sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(cnt) + 1.4))
    left = np.zeros(len(cnt))
    colors = {"amyloid": "#d68910", "both": "#7d3c98", "shared": "#bfc9ca", "tau": "#1f618d"}
    for c in cats:
        ax.barh(range(len(cnt)), fr[c], left=left, color=colors[c], label=c)
        left += fr[c].to_numpy()
    ax.set_yticks(range(len(cnt)), [f"{c} ({k}, n={n})" for c, k, n in zip(cnt.celltype, cnt["class"], cnt[cats].sum(axis=1))],
                  fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f"share of significant genes (axis call at alpha = {args.alpha})")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Fig. 5a  amyloid vs tau attribution\n" + msg, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig5a_axis.png"), dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------ b, c
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(14, 2.2 + 0.45 * max(len(args.neuron_genes), len(args.glia_genes)) * 2))
    for r_, (genes, lab) in enumerate([(args.neuron_genes, "b  neuronal genes"), (args.glia_genes, "c  glial / immune genes")]):
        sub = T[T.gene.isin(genes)]
        if not len(sub):
            for a in axes[r_]:
                a.axis("off")
            continue
        rows.append(sub.assign(panel=lab))
        order = [g for g in genes if g in set(sub.gene)]
        cts = list(dict.fromkeys(sub.sort_values("class").celltype))
        mark = lambda d: np.where(d.q_prog <= args.q, "*", np.where(d.p_prog < 0.01, "·", ""))
        for c_, (col, ttl) in enumerate([("lm_beta_A", "slope along tau_A (amyloid)"), ("lm_beta_T", "slope along tau_T (tau)")]):
            M = sub.pivot_table(index="gene", columns="celltype", values=col).reindex(index=order, columns=cts)
            sg = sub.assign(m=mark(sub)).pivot_table(index="gene", columns="celltype", values="m", aggfunc="first") \
                .reindex(index=order, columns=cts).fillna("")
            vmax = np.nanmax(np.abs(sub[["lm_beta_A", "lm_beta_T"]].to_numpy())) or 1
            im = heat(axes[r_, c_], M, f"Fig. 5{lab[0]}  {ttl}", sg, vmax)
        plt.colorbar(im, ax=axes[r_].tolist(), label="donor-level slope (log scale)")
    fig.subplots_adjust(hspace=0.6)
    fig.suptitle(f"donor-level slopes per subclass (* q_prog <= {args.q}, · p_prog < 0.01)", fontsize=10)
    fig.savefig(os.path.join(args.out, "fig5bc_genes.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    if rows:
        cols = ["panel", "class", "celltype", "gene", "lm_beta_A", "lm_beta_T", "p_A", "p_T", "p_prog", "q_prog",
                "axis", "lead_axis", "amp_A_med", "amp_A_sd", "amp_T_med", "amp_T_sd", "n_seeds", "path_change", "path_t50"]
        pd.concat(rows)[[c for c in cols if c in T.columns or c == "panel"]].sort_values(["panel", "gene", "p_prog"]) \
            .to_csv(os.path.join(args.out, "fig5bc_genes.csv"), index=False)

    # ------------------------------------------------------------------ d: 2-D surfaces
    panels = []
    for g in args.neuron_genes + args.glia_genes:
        best = None
        for cls, Sx in surf.items():
            m = Sx["gene"].astype(str) == g
            for idx in np.where(m)[0]:
                ct = str(Sx["celltype"][idx])
                row = T[(T["class"] == cls) & (T.celltype == ct) & (T.gene == g)]
                p = float(row.p_prog.iloc[0]) if len(row) else 1.0
                if best is None or p < best[3]:
                    best = (cls, ct, idx, p)
        if best:
            panels.append((g, *best))
    if panels:
        n = len(panels)
        nc = min(5, n)
        nr = int(np.ceil(n / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.0 * nr), squeeze=False)
        for a in axes.ravel()[n:]:
            a.axis("off")
        for a, (g, cls, ct, idx, p) in zip(axes.ravel(), panels):
            Sx = surf[cls]
            Z = Sx["S"][idx].astype(float)
            grid = Sx["grid"]
            v = np.abs(Z).max() or 1
            cf = a.contourf(grid, grid, Z.T, levels=15, cmap="RdBu_r", vmin=-v, vmax=v)
            a.contour(grid, grid, Z.T, levels=7, colors="k", linewidths=0.3)
            tau = taus.get(cls)
            if tau is not None:
                a.scatter(tau.tau_A, tau.tau_T, s=5, c="k", alpha=0.5)
            a.set_title(f"{g} | {ct}\np_prog = {p:.2g}", fontsize=8)
            a.set_xlabel("tau_A (amyloid)", fontsize=7)
            a.set_ylabel("tau_T (tau)", fontsize=7)
            plt.colorbar(cf, ax=a, fraction=0.046)
        fig.suptitle("Fig. 5d  trajectory surfaces f(tau_A, tau_T) (change vs (0, 0); dots = donors)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig5d_surfaces.png"), dpi=200)
        plt.close(fig)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

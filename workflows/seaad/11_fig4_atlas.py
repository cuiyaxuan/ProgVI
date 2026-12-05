#!/usr/bin/env python
"""
Fig. 4 (CPU): trajectory atlas and shape classes, from the replicate runs of 10_replicates.py.

  a  significant (subclass, gene) pairs per subclass (q_prog <= --q, primary run = seed 0) and direction
     (donor-level slope lm_beta_prog), with stability = share of seed runs in which the pair is also significant
  b  shape classes: the consensus curve of every significant pair along the progression path (median over
     seed runs) is sign-aligned and scaled to go 0 -> 1, then clustered with k-means (k by silhouette, or --k);
     functional PCA (PCA on the same curves) for the overview. Each class is named by its timing (t50) and
     profile (t80 - t20). Stability: share of replicate runs (seeds + bootstraps) in which the pair's curve is
     closest to the same class centroid.
  c  composition of shape class x direction x subclass
  d  enrichment per shape class (and per class x direction): hypergeometric test against all genes expressed
     (cpm >= 1) in the analysed subclasses, BH per list. Needs GMT files (--gmt; see get_gmt.sh).

Outputs: figures/fig4/
  fig4_pairs.csv  fig4a_counts.csv  fig4b_centroids.csv  fig4c_composition.csv  fig4d_enrichment.csv
  fig4a_counts.png  fig4b_shapes.png  fig4c_composition.png  fig4d_enrichment.png

Usage:
  python 11_fig4_atlas.py
  python 11_fig4_atlas.py --gmt gmt/GO_Biological_Process_2023.txt gmt/Reactome_2022.txt
  python 11_fig4_atlas.py --p 0.001          # exploratory tier: p_prog < 0.001 instead of q_prog <= 0.1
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


def name_cluster(centroid, q):
    st = ts.curve_stats(centroid[None], q)
    t50, w = float(st["path_t50"][0]), float(st["path_width"][0])
    timing = "early" if t50 < 0.35 else ("late" if t50 > 0.55 else "mid")
    prof = "switch-like" if w < 0.25 else ("gradual" if w > 0.5 else "graded")
    return f"{timing}, {prof}", t50, w


def kmeans_select(X, k=None, kmax=6, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    n = len(X)
    if k is not None:
        ks = [min(k, n)]
    else:
        ks = [kk for kk in range(2, min(kmax, n - 1) + 1)]
    best, scores = None, {}
    for kk in ks:
        km = KMeans(kk, n_init=50, random_state=seed).fit(X)
        sc = silhouette_score(X, km.labels_) if 1 < kk < n else np.nan
        scores[kk] = sc
        if best is None or (np.isfinite(sc) and sc > best[1]):
            best = (km, sc)
    return best[0], scores


def enrichment(lists, sets, background, min_size=10, max_size=500, min_overlap=3):
    bg = {g.upper() for g in background}
    rows = []
    for lname, genes in lists.items():
        L = {g.upper() for g in genes} & bg
        if len(L) < 3:
            continue
        for sname, S in sets.items():
            S = S & bg
            if not (min_size <= len(S) <= max_size):
                continue
            k = len(L & S)
            if k < min_overlap:
                continue
            p = stats.hypergeom.sf(k - 1, len(bg), len(S), len(L))
            rows.append({"list": lname, "set": sname, "overlap": k, "list_size": len(L), "set_size": len(S),
                         "fold": k / (len(L) * len(S) / len(bg)), "p": p,
                         "genes": ",".join(sorted(L & S))})
    E = pd.DataFrame(rows)
    if len(E):
        E["q"] = E.groupby("list")["p"].transform(lambda p: ts.bh(p.to_numpy()))
        E = E.sort_values(["list", "p"])
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(C.OUT_BASE, "replicates"))
    ap.add_argument("--classes", nargs="+", default=C.CLASSES)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--p", type=float, default=None, help="exploratory: p_prog < p instead of q_prog <= q")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--gmt", nargs="*", default=[])
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig4"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------------ significant pairs + consensus curves
    pairs, curves, reps, bg = [], [], [], set()
    for cls in args.classes:
        seeds, boots = ts.load_runs(args.root, cls)
        if not seeds:
            print(f"[skip] {cls}: no seed runs in {args.root}/{cls}")
            continue
        T = ts.primary_table(seeds, cls)
        bg |= set(T.loc[T.cpm >= 1, "gene"].astype(str))
        S = T[ts.significant(T, args.q, args.p)].copy()
        if not len(S):
            print(f"{cls}: 0 significant pairs")
            continue
        key = list(zip(S.celltype, S.gene))
        stab = np.zeros(len(S))
        for r in seeds:
            R = r.table.set_index(["celltype", "gene"])
            m = ts.significant(R, args.q, args.p)
            stab += np.array([bool(m.get(k_, False)) for k_ in key], float)
        S["sig_stability"] = stab / len(seeds)
        S["direction"] = np.where(S.lm_beta_prog > 0, "up", "down")
        Cs = np.stack([r.pair_curves(S.celltype, S.gene) for r in seeds])        # seeds x P x n
        q = seeds[0].curves()["q"]
        curves.append(np.nanmedian(Cs, 0))
        pairs.append(S)
        reps.append({"seeds": seeds, "boots": boots, "S": S})
        print(f"{cls}: {len(S)} significant pairs | {len(seeds)} seed runs, {len(boots)} bootstrap runs")
    if not pairs:
        sys.exit("no significant pairs: nothing to plot")
    P = pd.concat(pairs, ignore_index=True)
    Cc = np.concatenate(curves)
    st = ts.curve_stats(Cc, q)
    for c in ts.PATH_COLS:
        P[c + "_consensus"] = st[c]

    # ------------------------------------------------------------------ a: counts
    A = P.groupby(["class", "celltype", "direction"]).size().unstack(fill_value=0)
    for c in ("up", "down"):
        if c not in A:
            A[c] = 0
    A["total"] = A.up + A.down
    A["mean_stability"] = P.groupby(["class", "celltype"]).sig_stability.mean()
    A = A.reset_index()
    A.to_csv(os.path.join(args.out, "fig4a_counts.csv"), index=False)
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(A) + 1.2))
    y = np.arange(len(A))
    ax.barh(y, A.up, color="#c0392b", label="up")
    ax.barh(y, -A.down, color="#2471a3", label="down")
    ax.set_yticks(y, [f"{c}  ({k})" for c, k in zip(A.celltype, A["class"])])
    ax.axvline(0, color="k", lw=0.6)
    ax.invert_yaxis()
    ax.set_xlabel("significant genes (down | up)")
    ax.set_title(f"Fig. 4a  {'p_prog < %g' % args.p if args.p else 'q_prog <= %g' % args.q}")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig4a_counts.png"), dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------ b: shape classes
    X, sign = ts.shape_vectors(Cc)
    ok = np.isfinite(X).all(1) & (np.abs(Cc[:, -1] - Cc[:, 0]) > 1e-6)
    P["shape_class"] = "NA"
    cent_rows = []
    if ok.sum() >= 6:
        km, scores = kmeans_select(X[ok], args.k)
        print(f"k-means silhouette: { {k: round(v, 3) for k, v in scores.items()} } -> k = {km.n_clusters}")
        cents = km.cluster_centers_
        info = [name_cluster(c, q) for c in cents]
        order = np.argsort([i[1] for i in info])                               # by timing
        names = {}
        for rank, j in enumerate(order):
            names[j] = f"S{rank + 1}: {info[j][0]}"
        lab = np.array([names[j] for j in km.labels_])
        P.loc[ok, "shape_class"] = lab
        for j in order:
            cent_rows.append({"shape_class": names[j], "t50": info[j][1], "width": info[j][2],
                              "n_pairs": int((km.labels_ == j).sum()), **{f"q{v:.2f}": c for v, c in zip(q, cents[j])}})
        # stability over replicate runs
        agree, nrun = np.zeros(len(P)), np.zeros(len(P))
        off = 0
        for rp in reps:
            n = len(rp["S"])
            for r in rp["seeds"] + rp["boots"]:
                Cr = r.pair_curves(rp["S"].celltype, rp["S"].gene)
                Xr, _ = ts.shape_vectors(Cr)
                d = ((Xr[:, None, :] - cents[None]) ** 2).sum(-1)
                lr = np.array([names[j] for j in d.argmin(1)])
                good = np.isfinite(d).all(1)
                agree[off:off + n] += (lr == P.shape_class.to_numpy()[off:off + n]) & good
                nrun[off:off + n] += good
            off += n
        P["shape_stability"] = np.where(nrun > 0, agree / np.maximum(nrun, 1), np.nan)
        print(f"shape-class stability over replicate runs: mean {np.nanmean(P.shape_stability):.2f}")
        from sklearn.decomposition import PCA
        pca = PCA(2).fit(X[ok])
        Z = pca.transform(X[ok])
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
        cols = plt.cm.tab10(np.arange(len(order)))
        for c_, j in zip(cols, order):
            m = km.labels_ == j
            for row in X[ok][m][:200]:
                ax[0].plot(q, row, color=c_, alpha=0.08, lw=0.7)
            ax[0].plot(q, cents[j], color=c_, lw=2.5, label=f"{names[j]} (n={m.sum()})")
            ax[1].scatter(Z[m, 0], Z[m, 1], s=12, color=c_, label=names[j])
        ax[0].set_xlabel("progression (cohort quantile q)")
        ax[0].set_ylabel("normalised change (0 -> 1, sign-aligned)")
        ax[0].legend(frameon=False, fontsize=8)
        ax[0].set_title("Fig. 4b  shape classes")
        ax[1].set_xlabel(f"fPC1 ({pca.explained_variance_ratio_[0]:.0%})")
        ax[1].set_ylabel(f"fPC2 ({pca.explained_variance_ratio_[1]:.0%})")
        ax[1].set_title("functional PCA of the normalised curves")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig4b_shapes.png"), dpi=200)
        plt.close(fig)
    else:
        print(f"only {int(ok.sum())} usable curves: shape clustering skipped (try --p 0.001)")
    pd.DataFrame(cent_rows).to_csv(os.path.join(args.out, "fig4b_centroids.csv"), index=False)

    # ------------------------------------------------------------------ c: composition
    comp = P.groupby(["shape_class", "direction", "class", "celltype"]).size().rename("n").reset_index()
    comp.to_csv(os.path.join(args.out, "fig4c_composition.csv"), index=False)
    if (P.shape_class != "NA").any():
        M = pd.crosstab(P.celltype, [P.shape_class, P.direction])
        Mf = M.div(M.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(1.1 * Mf.shape[1] + 3, 0.35 * len(Mf) + 1.8))
        im = ax.imshow(Mf.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M.iat[i, j]:
                    ax.text(j, i, M.iat[i, j], ha="center", va="center", fontsize=7,
                            color="w" if Mf.iat[i, j] > 0.5 else "k")
        ax.set_xticks(range(Mf.shape[1]), [f"{a}\n{b}" for a, b in Mf.columns], fontsize=7, rotation=45, ha="right")
        ax.set_yticks(range(len(Mf)), Mf.index, fontsize=8)
        plt.colorbar(im, ax=ax, label="share of the subclass's significant genes")
        ax.set_title("Fig. 4c  shape class x direction per subclass")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig4c_composition.png"), dpi=200)
        plt.close(fig)

    # ------------------------------------------------------------------ d: enrichment
    sets = ts.read_gmt(args.gmt)
    if sets and (P.shape_class != "NA").any():
        lists = {f"{s}": P.loc[P.shape_class == s, "gene"].unique() for s in P.shape_class.unique() if s != "NA"}
        lists.update({f"{s} | {d}": P.loc[(P.shape_class == s) & (P.direction == d), "gene"].unique()
                      for s in P.shape_class.unique() if s != "NA" for d in ("up", "down")})
        E = enrichment(lists, sets, bg)
        E.to_csv(os.path.join(args.out, "fig4d_enrichment.csv"), index=False)
        if len(E):
            top = E[E.list.isin([k for k in lists if "|" not in k])].groupby("list").head(5)
            fig, ax = plt.subplots(figsize=(9, 0.3 * len(top) + 1.5))
            yy = np.arange(len(top))
            sc = ax.scatter(top.fold, yy, s=12 * top.overlap, c=-np.log10(top.q.clip(1e-20)), cmap="viridis")
            ax.set_yticks(yy, [f"[{l.split(':')[0]}] {s.split(':', 1)[-1][:60]}" for l, s in zip(top.list, top.set)],
                          fontsize=7)
            ax.invert_yaxis()
            ax.set_xlabel("fold enrichment (dot size = overlap)")
            plt.colorbar(sc, ax=ax, label="-log10 q")
            ax.set_title("Fig. 4d  top gene sets per shape class")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, "fig4d_enrichment.png"), dpi=200)
            plt.close(fig)
        print(f"enrichment: {len(E)} tested set x list combinations, {int((E.q <= 0.1).sum()) if len(E) else 0} with q <= 0.1")
    else:
        print("enrichment skipped (no --gmt files; see get_gmt.sh)")

    P.to_csv(os.path.join(args.out, "fig4_pairs.csv"), index=False)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

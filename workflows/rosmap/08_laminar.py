"""Step 8 (CPU, ~10-30 min per class): in which cortical layer does each gene change first along Braak?

No direction is assumed: a gene can fall or rise, start in superficial layers and move deeper, start deep
and move up, change in all layers at once, change in one layer only, or change in opposite directions.

Layer = identity of the neuron (snRNA has no coordinates):
  mit  : fine labels with layer tokens, e.g. 'Exc L2-3 CBLN2' -> L2/3, 'Exc L4-5 RORB' -> L5, 'Exc L6b' -> L6
         (glut: L2/3, L4, L5, L6; gaba: L1, L4, L5 - few interneuron types carry a layer)
  exp2 : CUX2+ (upper, L2-4) vs CUX2- (deep, L5-6); glut only
Per file, class, layer: donor pseudobulk log-CPM ~ Braak bin (0-I, II, III, IV, V-VI) + age + sex
+ log(cells) + log(median UMIs) [depth covariates: see step 6] ->
  delta   change of every gene in every layer at every Braak bin vs bin 0-I (the table step 9 projects)
  trend   linear Braak slope, p, q (BH over gene x layer) -> 'changed' = q <= 0.1 and |change| >= 0.1
  t50     Braak stage at which a monotone fit of the layer profile reaches half of its total change
  order   slope of t50 against layer depth over the changed layers, 95% CI from 200 donor bootstraps
pattern per gene (rising and falling genes separately):
  superficial->deep (CI of the order slope > 0) | deep->superficial (CI < 0) | synchronous |
  single layer | opposite directions

    python 08_laminar.py --cls glut          # or gaba; bash submit.sh run_08_laminar.sbatch (array 0-1)
outputs: diagnostics/laminar/<cls>/{delta_table_<file>.csv, layer_trend_<file>.csv, patterns_<file>.csv,
         patterns_mit_vs_exp2.csv, L1_patterns.png, L2_profiles_<file>.png, L3_heatmap_<file>.png, report.md}
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import tools_obs as T  # noqa: E402
from progvi.flex.data import from_prepared  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FINE_SOURCE = getattr(C, "FINE_SOURCE", {"mit": "cell_type_high_resolution", "exp2": "cell_state"})
MIN_CELLS = 10          # cells of a layer group per donor
MIN_CPM = 5.0           # mean CPM of a gene in a layer group to be tested
Q, MIN_CHANGE = 0.1, 0.1
N_BOOT = 200
BINS = [b[0] for b in T.STAGE_BINS]
CENTERS = np.array([b[2] for b in T.STAGE_BINS])
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------ data
def layer_labels(data, cls):
    """per prepared cell: (file, layer group) from the original labels."""
    lay = pd.Series(None, index=data.cell_ids, dtype=object)
    src = {}
    for b, path in C.H5AD.items():
        m, r = T.prepared_rows(data.cell_ids, b)
        if not m.any():
            continue
        if b == "exp2":
            if cls != "glut":
                continue
            raw = T.read_obs(path, C.CELLTYPE_SOURCE["exp2"])            # CUX2+ / CUX2-
            v = pd.Series(raw[r]).astype(str).str.strip().str.upper().map({"CUX2+": "upper", "CUX2-": "deep"})
            src[b] = f"{C.CELLTYPE_SOURCE['exp2']} (CUX2+ upper / CUX2- deep)"
        else:
            col = FINE_SOURCE.get(b)
            raw = T.read_obs(path, col) if col else None
            if raw is None:
                continue
            v = pd.Series(raw[r]).astype(str).map(T.layer_of_label)
            src[b] = col
        lay.iloc[np.where(m)[0]] = v.to_numpy()
    return lay, src


def pseudobulk(data, rows, D):
    """donor pseudobulk over the given cells -> counts (donors x genes), donor index, n cells, median UMIs."""
    dn = np.asarray(data.donor_names)[data.donor[rows]]
    u, inv = np.unique(dn, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(rows)), (inv, np.arange(len(rows)))), shape=(len(u), len(rows)))
    Y = np.asarray((M @ data.X[rows]).todense(), float)
    n = np.bincount(inv)
    umi = pd.Series(data.obs["n_umi"].to_numpy()[rows]).groupby(inv).median().to_numpy()
    keep = (n >= MIN_CELLS) & np.isin(u, D.index)
    return Y[keep], u[keep], n[keep], umi[keep]


def covariates(D, donors, ncell, umi):
    cols = [T.zcol(D.loc[donors, c]) for c in ("age", "sex") if c in D]
    cols += [T.zcol(np.log(ncell)), T.zcol(np.log(umi))]
    return np.column_stack(cols)


def fit_layer(Y, donors, ncell, umi, D, idx=None):
    """OLS of log-CPM on Braak-bin dummies + covariates (+ separately on Braak as a number).
    idx: donor rows to use (bootstrap). Returns delta (bins-1 x genes), se, slope, p."""
    if idx is not None:
        Y, donors, ncell, umi = Y[idx], donors[idx], ncell[idx], umi[idx]
    lib = Y.sum(1, keepdims=True)
    L = np.log((Y + 0.5) / (lib + 1) * 1e6)
    bins = D.loc[donors, "bin"].to_numpy()
    Z = covariates(D, donors, ncell, umi)
    dummies = np.column_stack([(bins == b).astype(float) for b in BINS[1:]])
    X = np.column_stack([np.ones(len(donors)), dummies, Z])
    XtX = np.linalg.pinv(X.T @ X)
    Bh = XtX @ X.T @ L
    res = L - X @ Bh
    dof = max(len(donors) - X.shape[1], 1)
    s2 = (res ** 2).sum(0) / dof
    se = np.sqrt(np.outer(np.diag(XtX), s2))
    k = len(BINS) - 1
    out = dict(delta=Bh[1:1 + k], se=se[1:1 + k])
    if idx is None:
        br = D.loc[donors, "Braak"].to_numpy(float)
        X2 = np.column_stack([np.ones(len(donors)), br, Z])
        X2tX2 = np.linalg.pinv(X2.T @ X2)
        B2 = X2tX2 @ X2.T @ L
        r2 = L - X2 @ B2
        s22 = (r2 ** 2).sum(0) / max(len(donors) - X2.shape[1], 1)
        t = B2[1] / np.sqrt(X2tX2[1, 1] * s22)
        out["slope"] = B2[1]
        out["p"] = 2 * T.stats.t.sf(np.abs(t), max(len(donors) - X2.shape[1], 1))
        out["n_per_bin"] = {b: int((bins == b).sum()) for b in BINS}
    return out


# ------------------------------------------------------------------------------------------ analysis
def analyse_file(data, lay, b, cls, D, out, md):
    rows_b = np.where((np.asarray(data.batch_names)[data.batch] == b) & lay.notna().to_numpy())[0]
    if not len(rows_b):
        return None
    layers = sorted(pd.unique(lay.to_numpy()[rows_b]), key=lambda x: T.LAYER_RANK.get(x, 99))
    log(f"[{cls}/{b}] {len(rows_b):,} cells with a layer: " +
        str(pd.Series(lay.to_numpy()[rows_b]).value_counts().to_dict()))
    PB, delta_rows, trend_rows = {}, [], []
    for L_ in layers:
        rows = rows_b[lay.to_numpy()[rows_b] == L_]
        Y, donors, ncell, umi = pseudobulk(data, rows, D)
        ok_d = D.loc[donors, "bin"].notna().to_numpy()
        Y, donors, ncell, umi = Y[ok_d], donors[ok_d], ncell[ok_d], umi[ok_d]
        cpm = (Y / Y.sum(1, keepdims=True) * 1e6).mean(0)
        gk = np.where(cpm >= MIN_CPM)[0]
        if len(donors) < 40 or not len(gk):
            log(f"   {L_}: {len(donors)} donors -> skipped")
            continue
        Y = Y[:, gk]
        f = fit_layer(Y, donors, ncell, umi, D)
        genes = np.asarray(data.genes)[gk]
        PB[L_] = dict(Y=Y, donors=donors, ncell=ncell, umi=umi, genes=genes)
        log(f"   {L_}: {len(donors)} donors {f['n_per_bin']}, {len(gk)} genes")
        for j, bn in enumerate(BINS[1:]):
            delta_rows.append(pd.DataFrame({"gene": genes, "layer": L_, "depth_rank": T.LAYER_RANK[L_], "bin": bn,
                                            "bin_center": CENTERS[j + 1], "delta": f["delta"][j], "se": f["se"][j]}))
        prof = np.vstack([np.zeros(len(gk)), f["delta"]])
        t50 = np.array([T.half_change_stage(prof[:, g], CENTERS) for g in range(len(gk))])
        trend_rows.append(pd.DataFrame({"gene": genes, "layer": L_, "depth_rank": T.LAYER_RANK[L_],
                                        "n_donors": len(donors), "cpm": cpm[gk], "slope_braak": f["slope"],
                                        "p": f["p"], "delta_end": f["delta"][-1], "t50": t50}))
    if not trend_rows:
        return None
    Dt = pd.concat(delta_rows, ignore_index=True)
    Dt.insert(0, "file", b)
    Dt.to_csv(os.path.join(out, f"delta_table_{b}.csv"), index=False)
    Tr = pd.concat(trend_rows, ignore_index=True)
    Tr["q"] = T.bh(Tr.p.to_numpy())
    Tr["changed"] = (Tr.q <= Q) & (Tr.delta_end.abs() >= MIN_CHANGE)

    # bootstrap of the onset order (donors resampled within each layer's donor set, stratified by bin)
    rng = np.random.default_rng(0)
    cand = Tr[Tr.changed].groupby("gene").filter(lambda g: len(g) >= 2 and g.delta_end.gt(0).nunique() == 1)
    cgenes = sorted(cand.gene.unique())
    boot = {g: [] for g in cgenes}
    if cgenes:
        gi = {L_: {g: i for i, g in enumerate(PB[L_]["genes"])} for L_ in PB}
        lay_of = cand.groupby("gene").layer.apply(list).to_dict()
        for it in range(N_BOOT):
            t50b = {}
            for L_, d in PB.items():
                bins = D.loc[d["donors"], "bin"].to_numpy()
                idx = np.concatenate([rng.choice(np.where(bins == bn)[0], (bins == bn).sum(), replace=True)
                                      for bn in BINS if (bins == bn).any()])
                f = fit_layer(d["Y"], d["donors"], d["ncell"], d["umi"], D, idx)
                t50b[L_] = (f["delta"], gi[L_])
            for g in cgenes:
                xs, ys = [], []
                for L_ in lay_of[g]:
                    dlt, m = t50b[L_]
                    prof = np.r_[0.0, dlt[:, m[g]]]
                    xs.append(T.LAYER_RANK[L_])
                    ys.append(T.half_change_stage(prof, CENTERS))
                xs, ys = np.array(xs, float), np.array(ys, float)
                ok = np.isfinite(ys)
                boot[g].append(np.polyfit(xs[ok], ys[ok], 1)[0] if ok.sum() >= 2 else np.nan)
            if (it + 1) % 50 == 0:
                log(f"   bootstrap {it + 1}/{N_BOOT}")

    pats = []
    for g, d in Tr[Tr.changed].groupby("gene"):
        d = d.sort_values("depth_rank")
        row = {"gene": g, "n_changed_layers": len(d), "layers": ",".join(d.layer),
               "direction": "up" if (d.delta_end > 0).all() else "down" if (d.delta_end < 0).all() else "mixed",
               "min_q": d.q.min(), "t50_by_layer": ";".join(f"{l}:{t:.2f}" for l, t in zip(d.layer, d.t50)),
               "delta_end_by_layer": ";".join(f"{l}:{v:.2f}" for l, v in zip(d.layer, d.delta_end))}
        if len(d) == 1:
            row["pattern"] = f"single layer ({d.layer.iloc[0]})"
        elif row["direction"] == "mixed":
            row["pattern"] = "opposite directions"
        else:
            ok = d.t50.notna()
            row["order_slope"] = np.polyfit(d.depth_rank[ok], d.t50[ok], 1)[0] if ok.sum() >= 2 else np.nan
            bs = np.array(boot.get(g, []), float)
            bs = bs[np.isfinite(bs)]
            if len(bs) >= N_BOOT / 2:
                lo, hi = np.percentile(bs, [2.5, 97.5])
                row["order_ci_lo"], row["order_ci_hi"] = lo, hi
                row["pattern"] = ("superficial->deep" if lo > 0 else "deep->superficial" if hi < 0 else "synchronous")
            else:
                row["pattern"] = "synchronous (onset not estimable)"
            row["amplitude_slope"] = np.polyfit(d.depth_rank, d.delta_end.abs(), 1)[0]
        pats.append(row)
    P = pd.DataFrame(pats)
    if len(P):
        P["seaad_core"] = P.gene.map(C.SEAAD_CORE)
        P["in_merfish_panel"] = P.gene.isin(MERFISH_PANEL)
        P = P.sort_values(["pattern", "min_q"])
    Tr.to_csv(os.path.join(out, f"layer_trend_{b}.csv"), index=False)
    P.to_csv(os.path.join(out, f"patterns_{b}.csv"), index=False)
    tab = pd.crosstab(P.pattern, P.direction) if len(P) else pd.DataFrame()
    log(f"[{cls}/{b}] genes changed in >= 1 layer: {len(P)}\n{tab.to_string()}")
    md += [f"## {b}: layers {layers}\n", "genes changed (q <= 0.1, |change| >= 0.1) per pattern and direction:\n",
           tab.to_string(), "",
           "changed genes per layer: " + str(Tr[Tr.changed].groupby("layer").size().to_dict()), ""]
    for pat in ("superficial->deep", "deep->superficial", "synchronous", "opposite directions"):
        s = P[P.pattern == pat].head(15) if len(P) else []
        if len(s):
            md += [f"### {pat}: top genes\n",
                   s[[c for c in ("gene", "direction", "layers", "t50_by_layer", "delta_end_by_layer", "order_slope",
                                  "order_ci_lo", "order_ci_hi", "seaad_core", "in_merfish_panel") if c in s]]
                   .round(3).to_string(index=False), ""]
    core = P[P.seaad_core.notna()] if len(P) else []
    if len(core):
        md += ["### SEA-AD core genes\n", core[["gene", "pattern", "direction", "t50_by_layer", "delta_end_by_layer"]]
               .to_string(index=False), ""]
    pan = P[P.in_merfish_panel] if len(P) else []
    md += [f"MERFISH panel genes among the changed genes: {len(pan)}"
           + (f" ({', '.join(pan.gene.head(40))})" if len(pan) else ""), ""]
    figures_file(cls, b, Dt, Tr, P, out)
    return dict(delta=Dt, trend=Tr, patterns=P)


# ------------------------------------------------------------------------------------------ figures
def figures_file(cls, b, Dt, Tr, P, out):
    if not len(P):
        return
    layers = sorted(Tr.layer.unique(), key=lambda x: T.LAYER_RANK.get(x, 99))
    cmap = plt.get_cmap("viridis")
    col = {L_: cmap(i / max(len(layers) - 1, 1)) for i, L_ in enumerate(layers)}
    pats = [p for p in ("superficial->deep", "deep->superficial", "synchronous", "opposite directions")
            if (P.pattern == p).any()]
    genes = [g for p in pats for g in P[P.pattern == p].head(6).gene]
    if genes:
        nc = 6
        nr = int(np.ceil(len(genes) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.1 * nc, 2.7 * nr), squeeze=False)
        for ax, g in zip(axes.ravel(), genes):
            for L_ in layers:
                d = Dt[(Dt.gene == g) & (Dt.layer == L_)].sort_values("bin_center")
                if not len(d):
                    continue
                ax.errorbar(np.r_[CENTERS[0], d.bin_center], np.r_[0, d.delta], yerr=np.r_[0, d.se], color=col[L_],
                            marker="o", ms=3, lw=1.2, capsize=2, label=L_)
                t = Tr[(Tr.gene == g) & (Tr.layer == L_)].t50
                if len(t) and np.isfinite(t.iloc[0]):
                    ax.axvline(t.iloc[0], color=col[L_], lw=0.6, ls=":")
            ax.axhline(0, color="grey", lw=0.5)
            ax.set_title(f"{g}\n{P.set_index('gene').pattern[g]}", fontsize=8)
            ax.set_xticks(CENTERS, BINS, fontsize=6)
        for ax in axes.ravel()[len(genes):]:
            ax.axis("off")
        axes[0, 0].legend(fontsize=6)
        fig.suptitle(f"{cls} / {b}: change vs Braak 0-I per layer (dotted: half-change stage)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"L2_profiles_{b}.png"), dpi=130)
        plt.close(fig)
    top = P[P.pattern.isin(pats)].groupby("pattern").head(12)
    if len(top):
        cols = [(L_, bn) for L_ in layers for bn in BINS[1:]]
        M = np.full((len(top), len(cols)), np.nan)
        Di = Dt.set_index(["gene", "layer", "bin"]).delta
        for i, g in enumerate(top.gene):
            for j, (L_, bn) in enumerate(cols):
                M[i, j] = Di.get((g, L_, bn), np.nan)
        vm = np.nanpercentile(np.abs(M), 95) if np.isfinite(M).any() else 1
        fig, ax = plt.subplots(figsize=(0.45 * len(cols) + 4, 0.28 * len(top) + 2))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vm, vmax=vm, aspect="auto")
        ax.set_yticks(range(len(top)), [f"{g} [{p}]" for g, p in zip(top.gene, top.pattern)], fontsize=6)
        ax.set_xticks(range(len(cols)), [f"{L_} {bn}" for L_, bn in cols], rotation=75, fontsize=6)
        for k in range(1, len(layers)):
            ax.axvline(k * (len(BINS) - 1) - 0.5, color="k", lw=0.8)
        plt.colorbar(im, ax=ax, label="log-CPM change vs Braak 0-I")
        ax.set_title(f"{cls} / {b}: layer x Braak bin")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"L3_heatmap_{b}.png"), dpi=130)
        plt.close(fig)


def fig_patterns(cls, res, out):
    fig, axes = plt.subplots(1, len(res), figsize=(6.5 * len(res), 4), squeeze=False)
    for ax, (b, r) in zip(axes[0], res.items()):
        P = r["patterns"]
        if not len(P):
            continue
        tab = pd.crosstab(P.pattern, P.direction)
        tab.plot.barh(ax=ax, stacked=True, color={"down": "#2471a3", "up": "#c0392b", "mixed": "#7f8c8d"})
        ax.set_title(f"{cls} / {b}: genes per laminar pattern")
        ax.set_xlabel("genes")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "L1_patterns.png"), dpi=130)
    plt.close(fig)


def compare_files(res, out, md):
    """mit (L2/3..L6) vs exp2 (upper vs deep): same order for genes changed in both?"""
    if not {"mit", "exp2"} <= set(res):
        return
    tm, te = res["mit"]["trend"], res["exp2"]["trend"]
    up = tm[tm.changed & tm.layer.isin(["L2/3", "L4"])].groupby("gene").t50.mean()
    dp = tm[tm.changed & tm.layer.isin(["L5", "L6"])].groupby("gene").t50.mean()
    m_order = (dp - up).dropna().rename("mit_deep_minus_upper")
    e = te[te.changed].pivot_table(index="gene", columns="layer", values="t50")
    if not {"upper", "deep"} <= set(e.columns):
        return
    e_order = (e["deep"] - e["upper"]).dropna().rename("exp2_deep_minus_upper")
    J = pd.concat([m_order, e_order], axis=1).dropna()
    sd = tm[tm.changed].groupby("gene").delta_end.mean().rename("mit_change")
    se_ = te[te.changed].groupby("gene").delta_end.mean().rename("exp2_change")
    J = J.join(sd).join(se_)
    J.to_csv(os.path.join(out, "patterns_mit_vs_exp2.csv"))
    if len(J):
        big = J[(J.mit_deep_minus_upper.abs() >= 0.5) | (J.exp2_deep_minus_upper.abs() >= 0.5)]
        agree = (np.sign(big.mit_deep_minus_upper) == np.sign(big.exp2_deep_minus_upper)).mean() if len(big) else np.nan
        r = T.stats.spearmanr(J.mit_deep_minus_upper, J.exp2_deep_minus_upper)[0] if len(J) > 5 else np.nan
        md += ["## mit vs exp2: onset difference deep - upper (Braak stages)\n",
               f"genes changed in upper and deep layers of both files: {len(J)}; Spearman of the onset difference "
               f"{r:.2f}; same order among genes with a difference >= 0.5 stage in either file: {agree:.2f} (n={len(big)})",
               "(with --donor_set all the two files share 250 donors: technical replication; with unique: independent)", ""]


MERFISH_PANEL = set()


def main():
    global MERFISH_PANEL
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int, help="0 glut, 1 gaba")
    g.add_argument("--cls", choices=["glut", "gaba"])
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--donor_set", choices=["all", "unique"], default="all",
                    help="unique: exp2 with U1 donors only, mit with U2 donors only (no shared donors: independent)")
    args = ap.parse_args()
    globals()["N_BOOT"] = args.boot
    cls = ["glut", "gaba"][args.task] if args.task is not None else args.cls
    out = os.path.join(C.OUT_BASE, "diagnostics", "laminar", cls, *(["unique"] if args.donor_set == "unique" else []))
    os.makedirs(out, exist_ok=True)
    mp = getattr(C, "MERFISH_H5AD", None)
    if mp and os.path.exists(mp):
        try:
            MERFISH_PANEL = set(T.read_var_names(mp))
            log(f"MERFISH panel: {len(MERFISH_PANEL)} genes")
        except Exception as e:  # noqa: BLE001
            log("could not read the MERFISH panel:", repr(e))
    D = pd.read_csv(C.DONOR_TABLE, index_col=0)
    D.index = D.index.astype(str)
    D["Braak"] = pd.to_numeric(D.Braak, errors="coerce").where(lambda v: v >= 0)
    D["bin"] = D.Braak.map(T.stage_bin)
    data = from_prepared(os.path.join(C.PREP_DIR, f"{cls}.h5ad"), C.DONOR_TABLE, max_cells=None)
    log(f"{cls}: {data.n_cells:,} cells, {len(data.donor_names)} donors, {len(data.genes)} genes")
    lay, src = layer_labels(data, cls)
    md = [f"# {cls}: laminar order of gene changes along Braak (donors: {args.donor_set})\n",
          f"layer sources: {src}; Braak bins {BINS}; covariates age, sex, log cells, log median UMIs; "
          f"changed = q <= {Q} (Braak trend) and |change at V-VI| >= {MIN_CHANGE}; onset = half-change stage; "
          f"order CI from {N_BOOT} donor bootstraps\n"]
    res = {}
    for b in C.H5AD:
        Db = D
        if args.donor_set == "unique":
            Db = D[D.group == {"exp2": "U1", "mit": "U2"}.get(b, "none")]
            md.append(f"donor set for {b}: {len(Db)} donors only in this file (independent of the other file)")
        r = analyse_file(data, lay, b, cls, Db, out, md)
        if r is not None:
            res[b] = r
    if res:
        fig_patterns(cls, res, out)
        compare_files(res, out, md)
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()

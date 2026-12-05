"""Step 7 (CPU, ~30-60 min per class): are the neuronal "progression genes" expression changes inside cells, or
changes in the mix of neuron subtypes (e.g. loss of vulnerable SST interneurons / RORB L4 neurons)?

Exc and Inh were each modelled as ONE cell type, because the two files label neuron subtypes differently.
Each file has its own fine labels, so the decomposition is done inside each file with its native labels
(mit: cell_type_high_resolution, 54 types; exp2: cell_state) - two independent answers, no label transfer.
Uses prepared/<cls>.h5ad + models/<cls>/donor_tau.csv (tau from stages only); no retraining.

Per file and class:
  composition   share of every subtype per donor ~ progression (+ age, sex): which subtypes are lost / gained
  merged test   the step-3 style donor test on the whole class (one cell type), restricted to this file
  subtype tests the same test inside every subtype
  composition-only effect: for each gene, the change of the merged pseudobulk expected from the subtype shares
                alone (subtype profiles held fixed) - compared with the observed merged change
  gene classes  for each merged hit: within-subtype (supported inside subtypes, little composition part),
                composition (not seen inside any subtype, composition explains >= half), mixed, unresolved

    python 07_neuron_subtypes.py --cls glut      # or gaba;  bash submit.sh run_07_subtypes.sbatch (array 0-1)
outputs: diagnostics/neurons/<cls>/{composition_<file>.csv, fine_tests_<file>.csv.gz, gene_classes_<file>.csv,
         N1_composition.png, N2_composition_vs_observed.png, N3_gene_classes.png, N4_core_genes.png, report.md}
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
from progvi.flex import calibrate  # noqa: E402
from progvi.flex.data import CellData, _codes, from_prepared, restrict_donors  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FINE_SOURCE = getattr(C, "FINE_SOURCE", {"mit": "cell_type_high_resolution", "exp2": "cell_state"})
MIN_SUB_CELLS = 1500      # prepared cells of a subtype (per file) to test it
MIN_SUB_DONORS = 60       # donors with >= 10 cells of the subtype
Q = 0.1
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def relabel(d, labels):
    ct, ctn = _codes(labels)
    return CellData(d.X, d.genes, d.cell_ids, ct, ctn, d.batch, d.batch_names, d.donor, d.donor_names, d.qc,
                    d.donors, d.obs)


def file_subset(data, b):
    rows = np.where(np.array(data.batch_names)[data.batch] == b)[0]
    sub = data.subset(rows)
    return restrict_donors(sub, {sub.donor_names[i] for i in np.unique(sub.donor)})


def design(D, dn, prog):
    cols = [np.ones(len(dn))] + [T.zcol(D.loc[dn, c]) for c in ("age", "sex", "quality") if c in D]
    return np.column_stack(cols + [prog])


def composition(d, lab, D, tau):
    """subtype share per donor ~ prog (+ age, sex, quality); also on tau_A and tau_T jointly."""
    dn = np.array(d.donor_names)[d.donor]
    tab = pd.crosstab(dn, lab)
    N = tab.sum(1)
    tab = tab[N >= 20]
    N = tab.sum(1)
    donors = tab.index.astype(str)
    tA, tT = tau.loc[donors, "tau_A"].to_numpy(float), tau.loc[donors, "tau_T"].to_numpy(float)
    X1 = design(D, donors, (tA + tT) / 2)
    X2 = np.column_stack([X1[:, :-1], tA, tT])
    rows = []
    for s in tab.columns:
        p = (tab[s] + 0.5) / (N + 1)
        y = np.log(p / (1 - p)).to_numpy(float)
        b1, se1, p1, n = T.ols(y, X1)
        b2, se2, p2, _ = T.ols(y, X2)
        r, _, _ = T.spearman(p, (tA + tT) / 2)
        rows.append({"subtype": s, "cells": int(tab[s].sum()), "donors_ge10": int((tab[s] >= 10).sum()),
                     "mean_share": float((tab[s] / N).mean()), "logit_slope_prog": b1[-1], "se": se1[-1],
                     "p": p1[-1], "slope_tau_A": b2[-2], "p_tau_A": p2[-2], "slope_tau_T": b2[-1],
                     "p_tau_T": p2[-1], "rho_share_prog": r, "n_donors": n})
    R = pd.DataFrame(rows)
    R["q"] = T.bh(R.p.to_numpy())
    return R.sort_values("p"), tab


def comp_only_effect(d, lab, D, tau, tab):
    """observed vs composition-predicted change of the merged pseudobulk (log scale, per unit of prog)."""
    dn = np.array(d.donor_names)[d.donor]
    donors = tab.index.astype(str).to_numpy()
    subs = list(tab.columns)
    dmap = {x: i for i, x in enumerate(donors)}
    smap = {x: i for i, x in enumerate(subs)}
    ok = np.isin(dn, donors)
    rows = np.where(ok)[0]
    di = np.array([dmap[x] for x in dn[ok]])
    si = np.array([smap[x] for x in lab[ok]])
    X = d.X[rows]
    lib_cell = np.asarray(X.sum(1)).ravel()
    # merged pseudobulk per donor
    M = sp.csr_matrix((np.ones(len(di)), (di, np.arange(len(di)))), shape=(len(donors), len(di)))
    Y = np.asarray((M @ X).todense(), float)
    # subtype profiles (pooled over donors) and mean UMIs per cell
    Ms = sp.csr_matrix((np.ones(len(si)), (si, np.arange(len(si)))), shape=(len(subs), len(si)))
    P = np.asarray((Ms @ X).todense(), float)
    mu = P / np.maximum(P.sum(1, keepdims=True), 1)
    L = np.bincount(si, weights=lib_cell, minlength=len(subs)) / np.maximum(np.bincount(si, minlength=len(subs)), 1)
    n = tab.to_numpy(float)                                       # donors x subtypes (cell counts)
    w = n * L[None, :]
    pred = (w / w.sum(1, keepdims=True)) @ mu * 1e6               # expected CPM from composition only
    lib = Y.sum(1)
    obs = np.log2((Y + 0.5) / (lib[:, None] + 1) * 1e6)
    prd = np.log2(pred + 0.5 / (lib[:, None] + 1) * 1e6)
    tA, tT = tau.loc[donors, "tau_A"].to_numpy(float), tau.loc[donors, "tau_T"].to_numpy(float)
    Xd = design(D, donors, (tA + tT) / 2)
    XtX = np.linalg.pinv(Xd.T @ Xd)
    b_obs = (obs.T @ Xd @ XtX.T)[:, -1] * np.log(2)
    b_prd = (prd.T @ Xd @ XtX.T)[:, -1] * np.log(2)
    spec = np.log2((mu + 1e-7) / (mu.mean(0, keepdims=True) + 1e-7))
    top = np.array(subs)[np.argmax(spec, 0)]
    return pd.DataFrame({"gene": d.genes, "beta_obs_lib": b_obs, "beta_comp": b_prd,
                         "top_subtype": top, "top_specificity_log2": spec.max(0)})


def classify(merged, fine, comp):
    m = merged[(merged.cpm >= 1) & (merged.q_prog <= Q)][["gene", "lm_beta_prog", "p_prog", "q_prog", "p_A", "p_T", "cpm"]]
    f = fine[fine.cpm >= 1].merge(m[["gene", "lm_beta_prog"]], on="gene", suffixes=("", "_merged"))
    same = np.sign(f.lm_beta_prog) == np.sign(f.lm_beta_prog_merged)
    f["support"] = same & (f.p_prog < 0.05)
    f["oppose"] = ~same & (f.p_prog < 0.05)
    agg = f.groupby("gene").agg(n_sub_tested=("celltype", "size"), n_support=("support", "sum"),
                                n_oppose=("oppose", "sum"))
    sup = f[f.support].sort_values("p_prog").groupby("gene").celltype.apply(lambda s: ", ".join(s.head(4)))
    G = m.merge(agg, on="gene", how="left").merge(comp, on="gene", how="left")
    G["supported_in"] = G.gene.map(sup).fillna("")
    G[["n_sub_tested", "n_support", "n_oppose"]] = G[["n_sub_tested", "n_support", "n_oppose"]].fillna(0).astype(int)
    G["comp_ratio"] = G.beta_comp / G.beta_obs_lib.where(G.beta_obs_lib.abs() > 1e-6)
    big = G.comp_ratio >= 0.5
    cls = np.where((G.n_support >= 1) & ~big, "within-subtype",
          np.where((G.n_support == 0) & big, "composition",
          np.where((G.n_support >= 1) & big, "mixed", "unresolved")))
    G["class"] = cls
    G["seaad_core"] = G.gene.map(C.SEAAD_CORE)
    return G.sort_values("p_prog")


def run_file(cls, data, b, fine_all, D, tau, out, md):
    d = file_subset(data, b)
    m, _ = T.prepared_rows(d.cell_ids, b)
    lab = np.asarray(fine_all.loc[d.cell_ids].to_numpy(), dtype=object)
    dn = np.array(d.donor_names)[d.donor]
    vc = pd.Series(lab).value_counts()
    per_d = pd.crosstab(dn, lab)
    nd = (per_d >= 10).sum(0)
    keep = [s for s in vc.index if vc[s] >= MIN_SUB_CELLS and nd.get(s, 0) >= MIN_SUB_DONORS and s.lower() != "nan"]
    lab_k = np.where(np.isin(lab, keep), lab, "other")
    log(f"[{cls}/{b}] {d.n_cells:,} cells, {len(d.donor_names)} donors, {len(vc)} labels -> {len(keep)} subtypes tested "
        f"({(lab_k == 'other').mean():.1%} cells in 'other')")
    md.append(f"## {b}: {d.n_cells:,} cells, {len(d.donor_names)} donors, {len(keep)} subtypes (+ other)\n")

    comp, tab = composition(d, lab_k, D, tau)
    comp.to_csv(os.path.join(out, f"composition_{b}.csv"), index=False)
    md += ["### composition change with progression (logit share; q over subtypes)\n",
           comp.round(4).to_string(index=False), ""]

    merged = calibrate.donor_tests(d, tau)
    fine_d = relabel(d, lab_k)
    rows = np.where(lab_k != "other")[0]
    fine = calibrate.donor_tests(fine_d.subset(rows), tau)
    fine.to_csv(os.path.join(out, f"fine_tests_{b}.csv.gz"), index=False)
    ce = comp_only_effect(d, lab_k, D, tau, tab)
    G = classify(merged, fine, ce)
    G.to_csv(os.path.join(out, f"gene_classes_{b}.csv"), index=False)
    vc2 = G["class"].value_counts()
    log(f"[{cls}/{b}] merged hits {len(G)}: {vc2.to_dict()}")
    hits_sub = fine[(fine.cpm >= 1) & (fine.q_prog <= Q)].groupby("celltype").size()
    md += [f"### merged hits (q_prog <= {Q}) in this file: {len(G)}\n", vc2.to_string(), "",
           "hits inside each subtype (q_prog <= 0.1):\n", hits_sub.to_string(), "",
           "top 30 merged hits:\n",
           G.head(30)[["gene", "lm_beta_prog", "q_prog", "beta_obs_lib", "beta_comp", "comp_ratio", "n_support",
                       "n_sub_tested", "supported_in", "top_subtype", "class"]].round(3).to_string(index=False), ""]
    core = G[G.seaad_core.notna()]
    if len(core):
        md += ["SEA-AD core genes among the merged hits:\n",
               core[["gene", "seaad_core", "lm_beta_prog", "beta_comp", "n_support", "supported_in", "class"]]
               .round(3).to_string(index=False), ""]
    return dict(comp=comp, G=G, fine=fine, merged=merged)


def figures(cls, res, out):
    files = list(res)
    # N1 composition
    fig, axes = plt.subplots(1, len(files), figsize=(7 * len(files), 0.32 * max(len(r["comp"]) for r in res.values()) + 2),
                             squeeze=False)
    for ax, b in zip(axes[0], files):
        c = res[b]["comp"].sort_values("logit_slope_prog")
        col = np.where(c.q <= 0.05, np.where(c.logit_slope_prog < 0, "#2471a3", "#c0392b"), "lightgrey")
        ax.barh(range(len(c)), c.logit_slope_prog, xerr=1.96 * c.se, color=col)
        ax.set_yticks(range(len(c)), c.subtype, fontsize=7)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("change of logit share per unit progression (colour: q <= 0.05)")
        ax.set_title(f"{cls} / {b}: subtype composition")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "N1_composition.png"), dpi=130)
    plt.close(fig)
    # N2 composition-predicted vs observed
    colors = {"within-subtype": "#1e8449", "composition": "#c0392b", "mixed": "#d68910", "unresolved": "#7f8c8d"}
    fig, axes = plt.subplots(1, len(files), figsize=(6 * len(files), 5.4), squeeze=False)
    for ax, b in zip(axes[0], files):
        G = res[b]["G"]
        for k, v in colors.items():
            g = G[G["class"] == k]
            ax.scatter(g.beta_obs_lib, g.beta_comp, s=6, color=v, label=f"{k} ({len(g)})")
        lim = np.nanpercentile(np.abs(G[["beta_obs_lib", "beta_comp"]].to_numpy()), 99) if len(G) else 1
        ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.7)
        ax.axhline(0, color="grey", lw=0.5)
        ax.axvline(0, color="grey", lw=0.5)
        for _, r in G.head(12).iterrows():
            ax.text(r.beta_obs_lib, r.beta_comp, r.gene, fontsize=6)
        ax.set_xlabel("observed change of the merged pseudobulk")
        ax.set_ylabel("change expected from subtype composition alone")
        ax.set_title(f"{cls} / {b}: merged hits")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "N2_composition_vs_observed.png"), dpi=130)
    plt.close(fig)
    # N3 classes
    fig, ax = plt.subplots(figsize=(6, 3.5))
    left = np.zeros(len(files))
    for k, v in colors.items():
        n = np.array([(res[b]["G"]["class"] == k).sum() for b in files])
        ax.barh(files, n, left=left, color=v, label=k)
        left += n
    ax.set_xlabel(f"merged hits (q_prog <= {Q})")
    ax.legend(fontsize=7)
    ax.set_title(f"{cls}: what drives the merged progression genes")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "N3_gene_classes.png"), dpi=130)
    plt.close(fig)
    # N4 core genes + top hits across subtypes
    fig, axes = plt.subplots(1, len(files), figsize=(10 * len(files), 9), squeeze=False)
    for ax, b in zip(axes[0], files):
        F, G = res[b]["fine"], res[b]["G"]
        genes = list(dict.fromkeys([g for g in C.SEAAD_CORE if g in set(F.gene)] + list(G.gene.head(20))))
        F = F[F.gene.isin(genes) & (F.cpm >= 1)].assign(score=lambda x: np.sign(x.lm_beta_prog) * -np.log10(x.p_prog.clip(lower=1e-20)))
        M = F.pivot_table(index="gene", columns="celltype", values="score").reindex(genes)
        im = ax.imshow(M.to_numpy(float), cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
        ax.set_yticks(range(len(M)), [f"{g}{' *' if g in C.SEAAD_CORE else ''}" for g in M.index], fontsize=7)
        ax.set_xticks(range(M.shape[1]), M.columns, rotation=75, ha="right", fontsize=6)
        ax.set_title(f"{cls} / {b}: inside subtypes (* SEA-AD core)")
        plt.colorbar(im, ax=ax, label="sign x -log10 p_prog")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "N4_core_genes.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int, help="0 glut, 1 gaba")
    g.add_argument("--cls", choices=["glut", "gaba"])
    args = ap.parse_args()
    cls = ["glut", "gaba"][args.task] if args.task is not None else args.cls
    out = os.path.join(C.OUT_BASE, "diagnostics", "neurons", cls)
    os.makedirs(out, exist_ok=True)
    t = pd.read_csv(os.path.join(C.MODEL_DIR, cls, "donor_tau.csv"), index_col=0)
    t.index = t.index.astype(str)
    tau = t[["tau_A_stage", "tau_T_stage"]].rename(columns={"tau_A_stage": "tau_A", "tau_T_stage": "tau_T"})
    D = pd.read_csv(C.DONOR_TABLE, index_col=0)
    D.index = D.index.astype(str)
    data = from_prepared(os.path.join(C.PREP_DIR, f"{cls}.h5ad"), C.DONOR_TABLE, max_cells=None)
    data = restrict_donors(data, set(tau.index))
    log(f"{cls}: {data.n_cells:,} cells, {len(data.donor_names)} donors")
    fine_all = pd.Series("nan", index=data.cell_ids, dtype=object)
    for b, path in C.H5AD.items():
        m, r = T.prepared_rows(data.cell_ids, b)
        col = FINE_SOURCE.get(b)
        v = T.read_obs(path, col) if col else None
        if v is None:
            log(f"{b}: fine-label column {col!r} not found -> skipped")
            continue
        fine_all.iloc[np.where(m)[0]] = pd.Series(v[r]).astype(str).str.strip().to_numpy()
    md = [f"# {cls}: subtype composition vs expression\n",
          f"fine labels: {FINE_SOURCE}; subtypes need >= {MIN_SUB_CELLS} prepared cells and >= {MIN_SUB_DONORS} "
          f"donors with >= 10 cells; tau = stages only (models/{cls}/donor_tau.csv)\n"]
    res = {}
    for b in C.H5AD:
        if (fine_all[T.prepared_rows(data.cell_ids, b)[0]] == "nan").all():
            continue
        res[b] = run_file(cls, data, b, fine_all, D, tau, out, md)
    if len(res) == 2:                                             # do the two files agree on the class of a gene?
        a, b = list(res)
        J = res[a]["G"][["gene", "class", "lm_beta_prog"]].merge(res[b]["G"][["gene", "class", "lm_beta_prog"]],
                                                                 on="gene", suffixes=(f"_{a}", f"_{b}"))
        J.to_csv(os.path.join(out, "gene_classes_both_files.csv"), index=False)
        md += [f"## genes that are merged hits in both files: {len(J)} "
               f"(same direction {(np.sign(J[f'lm_beta_prog_{a}']) == np.sign(J[f'lm_beta_prog_{b}'])).mean():.2f})\n",
               pd.crosstab(J[f"class_{a}"], J[f"class_{b}"]).to_string(), ""]
    figures(cls, res, out)
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()

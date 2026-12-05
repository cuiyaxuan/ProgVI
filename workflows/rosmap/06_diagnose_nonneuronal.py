"""Step 6 (CPU, ~20-40 min): why do the U2 (mit-only) donors show a global down-shift of non-neuronal genes?

Everything is read from files written by steps 1 and 3 (no retraining):
  prepared/nonneuronal.h5ad, prepared/donors.csv, models/nonneuronal/donor_tau.csv (tau from stages only)
and the obs of the two original h5ad files (config.H5AD; read with h5py, columns only).

A. per donor x file x cell type: cells in the full file, share of the class, median UMIs, median mito fraction
   (+ mit cells without a cell-type label) -> association with Braak / progression, per donor group
B. donor-level metadata of each file (processing / library batches, RIN, ...) -> association with the donor group
   (U2 vs S) and with Braak inside the file: looks for a technical variable confounded with pathology
C. donor tests on four donor sets: U2 (mit cells), U1 (exp2 cells), S with mit cells only, S with exp2 cells
   only (same donors, same tau: isolates the file), each with
     default        = as in step 4 (median-of-ratios offset, covariates age / sex / quality)
     lib            = total-count offset instead of median-of-ratios
     depth_cov      = + per cell type log(cells per donor) and log(median UMIs per cell) as covariates
     vasc_split     = Vasc split into End / Per / Fib / SMC
   and, per test, the "global shift" (median effect over all expressed genes) and how the effect depends on
   expression level (a depth / detection artefact makes low-expressed genes fall).

    python 06_diagnose_nonneuronal.py            # or: bash submit.sh run_06_diag.sbatch
outputs: diagnostics/nonneuronal/{qc_per_donor.csv, qc_association.csv, metadata_scan_<file>.csv,
         shift_summary.csv, tests_<set>_<analysis>.csv.gz, D1_qc_vs_braak.png, D2_effect_vs_expression.png,
         D3_global_shift.png, report.md}
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import tools_obs as T  # noqa: E402
from progbench import glm  # noqa: E402
from progvi.flex import calibrate  # noqa: E402
from progvi.flex.data import CellData, _codes, from_prepared, restrict_donors  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLS = "nonneuronal"
OUT = os.path.join(C.OUT_BASE, "diagnostics", CLS)
VASC_SPLIT = {"endothelial": "End", "end": "End", "pericytes": "Per", "per": "Per", "fibroblast": "Fib",
              "fib": "Fib", "smc": "SMC"}
T0 = time.time()
MD = []


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def stage_tau():
    t = pd.read_csv(os.path.join(C.MODEL_DIR, CLS, "donor_tau.csv"), index_col=0)
    t.index = t.index.astype(str)
    tau = t[["tau_A_stage", "tau_T_stage"]].rename(columns={"tau_A_stage": "tau_A", "tau_T_stage": "tau_T"})
    return tau, t


def relabel(d, labels):
    ct, ctn = _codes(labels)
    return CellData(d.X, d.genes, d.cell_ids, ct, ctn, d.batch, d.batch_names, d.donor, d.donor_names, d.qc,
                    d.donors, d.obs)


def batch_subset(data, b, keep):
    rows = np.where(np.array(data.batch_names)[data.batch] == b)[0]
    sub = data.subset(rows)
    present = {sub.donor_names[i] for i in np.unique(sub.donor)}
    return restrict_donors(sub, present & set(keep))


# ---------------------------------------------------------------------------------------------- A
def qc_tables(data, D):
    rows = []
    for b, path in C.H5AD.items():
        dn = T.read_obs(path, C.DONOR_COL)
        u, inv = np.unique(dn.astype(str), return_inverse=True)
        dn = np.array([T.norm_id(x) for x in u], dtype=object)[inv]
        raw = T.read_obs(path, C.CELLTYPE_SOURCE[b]).astype(str)
        low = pd.Series(raw).str.strip().str.lower()
        harm = low.map(C.CELLTYPE_MAP).fillna("dropped").to_numpy()
        cls = pd.Series(harm).map(C.SUBCLASS_CLASS).fillna("none").to_numpy()
        df = pd.DataFrame({"donor": dn, "type": harm, "cls": cls, "unlabelled": low.isin(["nan", "", "none"]).to_numpy()})
        tot = df.groupby("donor").size()
        unl = df.groupby("donor").unlabelled.mean()
        nn = df[df.cls == CLS]
        ncls = nn.groupby("donor").size()
        ct = nn.groupby(["donor", "type"]).size().rename("n_cells_full").reset_index()
        ct["share_of_class"] = ct.n_cells_full / ct.donor.map(ncls)
        ct["batch"] = b
        ct["cells_donor_file"] = ct.donor.map(tot)
        ct["frac_unlabelled_file"] = ct.donor.map(unl)
        rows.append(ct)
        log(f"A. {b}: {len(tot)} donors, {len(nn):,} {CLS} cells; unlabelled cells {df.unlabelled.mean():.1%}")
    Q = pd.concat(rows, ignore_index=True)
    o = data.obs.assign(batch=np.array(data.batch_names)[data.batch], donor=data.obs.donor.astype(str))
    pq = o.groupby(["batch", "donor", "subclass"]).agg(n_cells_prepared=("n_umi", "size"),
                                                       median_umi=("n_umi", "median"),
                                                       median_mito=("frac_mito", "median")).reset_index()
    pq = pq.rename(columns={"subclass": "type"})
    Q = Q.merge(pq, on=["batch", "donor", "type"], how="left")
    Q = Q[Q.donor.isin(D.index)]
    for c in ("group", "Braak", "CERAD", "prog_stage", "Dementia", "age", "sex"):
        Q[c] = Q.donor.map(D[c])
    Q["Braak"] = Q.Braak.where(Q.Braak >= 0)
    Q.to_csv(os.path.join(OUT, "qc_per_donor.csv"), index=False)

    metrics = {"log_n_cells": np.log10(Q.n_cells_full), "share_of_class": Q.share_of_class,
               "log_median_umi": np.log10(Q.median_umi), "median_mito": Q.median_mito,
               "frac_unlabelled_file": Q.frac_unlabelled_file}
    A = []
    sets = {"exp2 all": (Q.batch == "exp2"), "exp2 U1": (Q.batch == "exp2") & (Q.group == "U1"),
            "exp2 S": (Q.batch == "exp2") & (Q.group == "S"), "mit all": (Q.batch == "mit"),
            "mit S": (Q.batch == "mit") & (Q.group == "S"), "mit U2": (Q.batch == "mit") & (Q.group == "U2")}
    for sname, m in sets.items():
        for t in sorted(Q.type.unique()):
            mm = m & (Q.type == t)
            for k, v in metrics.items():
                if k == "frac_unlabelled_file" and t != "Ast":     # donor-level: report once
                    continue
                for y in ("Braak", "prog_stage"):
                    r, p, n = T.spearman(v[mm], Q.loc[mm, y])
                    A.append({"set": sname, "type": t if k != "frac_unlabelled_file" else "(file)", "metric": k,
                              "vs": y, "rho": r, "p": p, "n": n})
    A = pd.DataFrame(A)
    A.to_csv(os.path.join(OUT, "qc_association.csv"), index=False)
    # U2 vs S inside mit: are the donors technically different?
    G = []
    for t in sorted(Q.type.unique()):
        for k, v in metrics.items():
            a = v[(Q.batch == "mit") & (Q.group == "U2") & (Q.type == t)].dropna()
            s = v[(Q.batch == "mit") & (Q.group == "S") & (Q.type == t)].dropna()
            if len(a) > 5 and len(s) > 5:
                G.append({"type": t, "metric": k, "median_U2": a.median(), "median_S": s.median(),
                          "p_mwu": T.stats.mannwhitneyu(a, s).pvalue})
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "qc_U2_vs_S_mit.csv"), index=False)
    sig = A[(A.p < 0.01) & (A.vs == "prog_stage")].sort_values("p")
    MD.extend(["## A. Cell numbers / depth / mito vs progression (Spearman, p < 0.01)\n",
               sig.round(4).to_string(index=False) if len(sig) else "(none)", "",
               "### mit: U2 vs S donors (Mann-Whitney)\n", G.round(4).to_string(index=False) if len(G) else "", ""])
    fig_qc(Q, metrics)
    return Q


def fig_qc(Q, metrics):
    types = sorted(Q.type.unique())
    mets = ["log_n_cells", "share_of_class", "log_median_umi", "median_mito"]
    fig, axes = plt.subplots(len(mets), len(types), figsize=(3.4 * len(types), 2.9 * len(mets)), squeeze=False)
    groups = [("exp2", "U1", "#7fb3d5"), ("exp2", "S", "#1f618d"), ("mit", "S", "#e59866"), ("mit", "U2", "#ba4a00")]
    for j, t in enumerate(types):
        for i, k in enumerate(mets):
            ax = axes[i, j]
            for b, g, col in groups:
                m = (Q.batch == b) & (Q.group == g) & (Q.type == t)
                s = pd.DataFrame({"B": Q.Braak[m], "v": metrics[k][m]}).dropna().groupby("B").v.median()
                ax.plot(s.index, s.values, "-o", ms=3, color=col, label=f"{b} {g}")
            ax.set_title(f"{t}: {k}", fontsize=9)
            ax.set_xlabel("Braak")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("median per Braak stage, by file and donor group (U2 = only in mit, U1 = only in exp2)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "D1_qc_vs_braak.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- B
def metadata_scan(D):
    for b, path in C.H5AD.items():
        dn = T.read_obs(path, C.DONOR_COL).astype(str)
        u, inv = np.unique(dn, return_inverse=True)
        dn = np.array([T.norm_id(x) for x in u], dtype=object)[inv]
        res = []
        for col in T.obs_columns(path):
            if col == C.DONOR_COL:
                continue
            v = T.read_obs(path, col)
            if v is None:
                continue
            nun = pd.Series(v).nunique()
            if nun < 2 or nun > 3000:
                continue
            df = pd.DataFrame({"d": dn, "v": pd.Series(v).astype(str).to_numpy()})
            per = df.groupby("d").v.agg(["nunique", "first"])
            if (per["nunique"] == 1).mean() < 0.95:                  # not a donor-level variable
                continue
            val = per["first"].replace({"nan": np.nan, "None": np.nan})
            val = val[val.index.isin(D.index)]
            grp = D.loc[val.index, "group"]
            uonly = "U2" if b == "mit" else "U1"
            num = pd.to_numeric(val, errors="coerce")
            row = {"column": col, "levels": int(val.nunique()), "non_missing": int(val.notna().sum())}
            br = D.loc[val.index, "Braak"].where(lambda x: x >= 0)
            if num.notna().mean() > 0.9 and num.nunique() > 8:
                row["type"] = "numeric"
                a, s = num[grp == uonly].dropna(), num[grp == "S"].dropna()
                row["p_group"] = T.stats.mannwhitneyu(a, s).pvalue if len(a) > 5 and len(s) > 5 else np.nan
                row["rho_Braak_all"], row["p_Braak_all"], _ = T.spearman(num, br)
                m = grp == uonly
                row[f"rho_Braak_{uonly}"], row[f"p_Braak_{uonly}"], _ = T.spearman(num[m], br[m])
            elif val.nunique() <= 60:
                row["type"] = "categorical"
                tab = pd.crosstab(val.fillna("NA"), grp.isin([uonly]))
                row["p_group"] = T.stats.chi2_contingency(tab)[1] if tab.shape[0] > 1 and tab.shape[1] > 1 else np.nan
                ok = br.notna()
                lv = [br[ok & (val == x)] for x in val[ok].dropna().unique()]
                lv = [x for x in lv if len(x) >= 3]
                row["p_Braak_all"] = T.stats.kruskal(*lv).pvalue if len(lv) > 1 else np.nan
                m = ok & (grp == uonly)
                lv = [br[m & (val == x)] for x in val[m].dropna().unique()]
                lv = [x for x in lv if len(x) >= 3]
                row[f"p_Braak_{uonly}"] = T.stats.kruskal(*lv).pvalue if len(lv) > 1 else np.nan
                row["top_levels"] = str(val.value_counts().head(5).to_dict())
            else:
                continue
            res.append(row)
        R = pd.DataFrame(res)
        if len(R):
            R = R.sort_values("p_group")
        R.to_csv(os.path.join(OUT, f"metadata_scan_{b}.csv"), index=False)
        log(f"B. {b}: {len(R)} donor-level columns scanned")
        MD.extend([f"## B. Donor-level metadata in {b}: association with donor group and with Braak\n",
                   R.head(25).round(5).to_string(index=False) if len(R) else "(none)", ""])


# ---------------------------------------------------------------------------------------------- C
def summarise(R, label, sset):
    out = []
    for ct, g in R.groupby("celltype"):
        e = g[g.cpm >= 1.0]
        h = e[e.q_prog <= 0.1]
        lc = np.log10(e.cpm)
        out.append({"set": sset, "analysis": label, "celltype": ct, "n_donors": int(g.n_donors.iloc[0]),
                    "tested": len(e), "hits_q10": len(h), "hits_down_frac": float((h.lm_beta_prog < 0).mean()) if len(h) else np.nan,
                    "median_effect_hits": float(h.lm_beta_prog.median()) if len(h) else np.nan,
                    "global_shift": float(e.lm_beta_prog.median()),
                    "shift_low_cpm(<10)": float(e.lm_beta_prog[e.cpm < 10].median()),
                    "shift_high_cpm(>=100)": float(e.lm_beta_prog[e.cpm >= 100].median()),
                    "rho_effect_vs_logcpm": float(T.stats.spearmanr(e.lm_beta_prog, lc)[0]) if len(e) > 10 else np.nan})
    return out


def run_tests(data, tau, D):
    grp = D.group
    S, U1, U2 = (set(grp.index[grp == g]) for g in ("S", "U1", "U2"))
    # Vasc split labels (End / Per / Fib / SMC) from the original files
    split = data.obs["subclass"].astype(str).to_numpy().copy()
    for b, path in C.H5AD.items():
        m, r = T.prepared_rows(data.cell_ids, b)
        raw = T.read_obs(path, C.CELLTYPE_SOURCE[b]).astype(str)[r]
        lab = pd.Series(raw).str.strip().str.lower().map(VASC_SPLIT).fillna("Vasc").to_numpy()
        isv = split[m] == "Vasc"
        tmp = split[m]
        tmp[isv] = lab[isv]
        split[m] = tmp
    data.obs = data.obs.assign(split=split)
    log("Vasc split: " + str(pd.Series(split).value_counts().to_dict()))
    sets = {"U2_mit": batch_subset(data, "mit", U2), "U1_exp2": batch_subset(data, "exp2", U1),
            "S_mit": batch_subset(data, "mit", S), "S_exp2": batch_subset(data, "exp2", S)}
    summ, keep = [], {}
    orig_sf = glm.size_factors
    for sname, d in sets.items():
        log(f"C. {sname}: {d.n_cells:,} cells, {len(d.donor_names)} donors")
        R = calibrate.donor_tests(d, tau)
        summ += summarise(R, "default", sname)
        keep[(sname, "default")] = R
        glm.size_factors = lambda Y, method="mor": orig_sf(Y, "lib")
        try:
            R = calibrate.donor_tests(d, tau)
        finally:
            glm.size_factors = orig_sf
        summ += summarise(R, "lib", sname)
        keep[(sname, "lib")] = R
        parts = []
        for k, ct in enumerate(d.celltype_names):              # per type: its own depth covariates
            rows = np.where(d.celltype == k)[0]
            if len(rows) < 50:
                continue
            sub = d.subset(rows)
            o = sub.obs.assign(donor=sub.obs.donor.astype(str))
            g = o.groupby("donor").agg(n=("n_umi", "size"), umi=("n_umi", "median"))
            sub.donors = d.donors.copy()
            sub.donors["log_ncells"] = np.log(g.n.reindex(sub.donors.index))
            sub.donors["log_umi"] = np.log(g.umi.reindex(sub.donors.index))
            parts.append(calibrate.donor_tests(sub, tau, covariates=("age", "sex", "quality", "log_ncells", "log_umi")))
        R = pd.concat(parts, ignore_index=True)
        summ += summarise(R, "depth_cov", sname)
        keep[(sname, "depth_cov")] = R
        ds = relabel(d, d.obs["split"].to_numpy())
        R = calibrate.donor_tests(ds, tau)
        R = R[R.celltype.isin(["End", "Per", "Fib", "SMC"])]
        summ += summarise(R, "vasc_split", sname)
        keep[(sname, "vasc_split")] = R
    for (s, a), R in keep.items():
        R.to_csv(os.path.join(OUT, f"tests_{s}_{a}.csv.gz"), index=False)
    S_ = pd.DataFrame(summ)
    S_.to_csv(os.path.join(OUT, "shift_summary.csv"), index=False)
    MD.extend(["## C. Donor tests per donor set and analysis\n",
               "global_shift = median effect over all expressed genes (0 expected); "
               "rho_effect_vs_logcpm > 0 = low-expressed genes fall more (depth / detection artefact)\n",
               S_.round(3).to_string(index=False), ""])
    fig_effect(keep)
    fig_shift(S_)
    return S_


def fig_effect(keep):
    sets = ["U2_mit", "S_mit", "S_exp2", "U1_exp2"]
    types = sorted(keep[("U2_mit", "default")].celltype.unique())
    fig, axes = plt.subplots(len(sets), len(types), figsize=(3.3 * len(types), 2.9 * len(sets)), squeeze=False)
    for i, s in enumerate(sets):
        R = keep[(s, "default")]
        for j, t in enumerate(types):
            ax = axes[i, j]
            e = R[(R.celltype == t) & (R.cpm >= 1)]
            if not len(e):
                continue
            x, y = np.log10(e.cpm), e.lm_beta_prog
            ax.scatter(x, y, s=2, color="lightgrey")
            h = e.q_prog <= 0.1
            ax.scatter(x[h], y[h], s=3, color="#c0392b")
            bins = pd.qcut(x, 10, duplicates="drop")
            med = pd.DataFrame({"x": x, "y": y, "b": bins}).groupby("b", observed=True).median()
            ax.plot(med.x, med.y, color="k", lw=1.2)
            ax.axhline(0, color="grey", lw=0.6)
            ax.set_title(f"{s} / {t}: shift {y.median():.2f}", fontsize=9)
            ax.set_xlabel("log10 CPM")
            ax.set_ylabel("progression effect")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "D2_effect_vs_expression.png"), dpi=130)
    plt.close(fig)


def fig_shift(S_):
    s = S_[S_.analysis.isin(["default", "lib", "depth_cov"])]
    piv = s.pivot_table(index=["celltype", "set"], columns="analysis", values="global_shift")
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(piv)), 4.5))
    w = 0.27
    x = np.arange(len(piv))
    for k, a in enumerate([c for c in ("default", "lib", "depth_cov") if c in piv]):
        ax.bar(x + (k - 1) * w, piv[a], w, label=a)
    ax.set_xticks(x, [f"{c} | {s}" for c, s in piv.index], rotation=60, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("median effect over all expressed genes")
    ax.legend()
    ax.set_title("global shift per cell type and donor set (should be ~0)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "D3_global_shift.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    tau, t = stage_tau()
    D = pd.read_csv(C.DONOR_TABLE, index_col=0)
    D.index = D.index.astype(str)
    D["prog_stage"] = (tau.tau_A + tau.tau_T).reindex(D.index) / 2
    data = from_prepared(os.path.join(C.PREP_DIR, f"{CLS}.h5ad"), C.DONOR_TABLE, max_cells=None)
    log(f"{CLS}: {data.n_cells:,} cells, {len(data.donor_names)} donors, types {data.celltype_names}")
    MD.append(f"# Non-neuronal diagnostics\n\n{data.n_cells:,} prepared cells, {len(data.donor_names)} donors\n")
    try:
        qc_tables(data, D)
    except Exception as e:  # noqa: BLE001
        log("A failed:", repr(e))
    try:
        metadata_scan(D)
    except Exception as e:  # noqa: BLE001
        log("B failed:", repr(e))
    S_ = run_tests(data, tau, D)
    with open(os.path.join(OUT, "report.md"), "w") as fh:
        fh.write("\n".join(MD))
    log("key numbers (global shift, default vs lib vs depth_cov):\n" +
        S_[S_.analysis != "vasc_split"].pivot_table(index=["set", "celltype"], columns="analysis",
                                                    values="global_shift").round(3).to_string())
    log("Vasc split (default offsets):\n" + S_[S_.analysis == "vasc_split"].round(3).to_string(index=False))
    log(f"done -> {OUT}")


if __name__ == "__main__":
    main()

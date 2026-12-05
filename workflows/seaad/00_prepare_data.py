#!/usr/bin/env python
"""
Step 0: prepare per-class count matrices and the donor table.

Reads the SEA-AD MTG snRNA-seq h5ad WITHOUT loading the 36,601-gene matrix into memory:
  pass 1  read a random subsample of cells per class -> select HVGs per class (seurat_v3,
          batch = method_pcr), excluding mitochondrial genes, plus curated AD genes
  pass 2  read all cells chunk by chunk and keep only each class's genes
Outputs (config.PREP_DIR):
  <class>.h5ad            raw UMI counts, obs: donor, class, subclass, supertype, method_pcr,
                          sex, age, n_umis, frac_mito
  <class>_genes.txt       genes used for that class (one per line)
  donor_metadata_cps.csv  one row per donor: demographics, pathology (numeric codes),
                          cognition, co-pathology, quality, MTG CPS
Usage:
  python 00_prepare_data.py            # full data  (CPU node, ~200 GB RAM, < 1-2 h)
  python 00_prepare_data.py --quick    # ~120k cells, for testing
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
import anndata as ad

import prepare_config as C

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# --------------------------------------------------------------------------- helpers
def class_short(v):
    for short, key in C.CLASSES.items():
        if key.lower() in str(v).lower():
            return short
    return None


def method_pcr(method, pcr):
    m = str(method)
    if "multi" in m.lower():
        return "Multiome"
    try:
        return f"v3.1_pcr{int(float(pcr))}"
    except ValueError:
        return f"{m}_pcrNA"


def read_rows(path, layer, rows, gene_sets, chunk=100_000):
    """Read the given (sorted) rows of a CSR matrix in chunks.

    gene_sets: dict name -> (row_mask over `rows`, column indices). For each name returns a CSR
    with the rows selected by its mask and only its columns.
    """
    rows = np.asarray(rows)
    out = {k: [] for k in gene_sets}
    with h5py.File(path, "r") as f:
        node = f[f"layers/{layer}"] if layer else f["X"]
        if node.attrs.get("encoding-type", "") != "csr_matrix":
            raise ValueError("expected a CSR count matrix")
        n, g = (int(x) for x in node.attrs["shape"])
        indptr = node["indptr"][:]
        starts = np.arange(0, n, chunk)
        pos = 0
        for i, s in enumerate(starts):
            e = min(n, s + chunk)
            hi = np.searchsorted(rows, e, side="left")
            if hi == pos:
                continue
            sel = rows[pos:hi] - s
            a, b = int(indptr[s]), int(indptr[e])
            m = sp.csr_matrix((node["data"][a:b], node["indices"][a:b], (indptr[s:e + 1] - a).astype(np.int64)),
                              shape=(e - s, g))[sel]
            for k, (mask, cols) in gene_sets.items():
                mk = mask[pos:hi]
                if mk.any():
                    out[k].append(m[mk][:, cols].astype(np.float32))
            pos = hi
            if i % 3 == 0:
                log(f"   read {e:,}/{n:,} rows")
    return {k: (sp.vstack(v).tocsr() if v else None) for k, v in out.items()}


def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace("+", "", regex=False), errors="coerce")


def ordinal(s, mapping):
    s = s.astype(str).str.strip()
    return s.map({k: v for k, v in mapping.items()}).astype(float)


# --------------------------------------------------------------------------- donor table
def donor_table(obs):
    D = C.OBS_COLS["donor"]
    g = obs.groupby(D, observed=True)
    don = pd.DataFrame(index=g.size().index)
    don.index.name = "donor"
    don["n_cells"] = g.size()
    first = lambda c: g[c].first().astype(str) if c in obs else np.nan  # noqa: E731
    for c in ["Sex", "APOE Genotype", "Braak", "Thal", "CERAD score", "Overall AD neuropathological Change",
              "Cognitive Status", "LATE", "Highest Lewy Body Disease", "Severely Affected Donor",
              "Primary Study Name"]:
        don[c] = first(c)
    for c in ["Age at Death", "PMI", "RIN", "Brain pH", "Fresh Brain Weight", "Years of education",
              "Last MMSE Score", "Interval from last MMSE in months", "Last CASI Score",
              "Interval from last CASI in months"]:
        if c in obs:
            don[c] = to_num(obs[c]).groupby(obs[D], observed=True).median()
    roman = {"Braak 0": 0, "Braak I": 1, "Braak II": 2, "Braak III": 3, "Braak IV": 4, "Braak V": 5, "Braak VI": 6}
    don["Braak_num"] = ordinal(don["Braak"], roman)
    don["Thal_num"] = ordinal(don["Thal"], {f"Thal {i}": i for i in range(6)})
    don["CERAD_num"] = ordinal(don["CERAD score"], {"Absent": 0, "Sparse": 1, "Moderate": 2, "Frequent": 3})
    don["ADNC_num"] = ordinal(don["Overall AD neuropathological Change"],
                              {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3})
    don["Dementia"] = ordinal(don["Cognitive Status"], {"No dementia": 0, "Dementia": 1})
    don["Male"] = ordinal(don["Sex"], {"Male": 1, "Female": 0})
    don["APOE4_carrier"] = don["APOE Genotype"].str.contains("4").astype(float)
    don["LATE_num"] = ordinal(don["LATE"], {"Not Identified": 0, "LATE Stage 1": 1, "LATE Stage 2": 2,
                                            "LATE Stage 3": 3})
    lewy = don["Highest Lewy Body Disease"].str.lower()
    don["Lewy_num"] = np.select(
        [lewy.str.startswith("not identified"), lewy.str.contains("olfactory"),
         lewy.str.contains("amygdala") | lewy.str.contains("brainstem"), lewy.str.contains("limbic"),
         lewy.str.contains("neocortical")], [0, 1, 2, 3, 4], default=np.nan)
    don["Severe"] = (don["Severely Affected Donor"] == "Y").astype(int)
    mmse = don.get("Last MMSE Score")
    if mmse is not None:
        bad = mmse > 30
        if bad.any():
            log(f"MMSE > 30 set to NaN for donors: {list(don.index[bad])}")
        don.loc[bad, "Last MMSE Score"] = np.nan
    don["median_UMIs"] = to_num(obs[C.OBS_COLS["n_umis"]]).groupby(obs[D], observed=True).median()
    don["median_frac_mito"] = to_num(obs[C.OBS_COLS["frac_mito"]]).groupby(obs[D], observed=True).median()
    don["Resilient"] = ((don["ADNC_num"] == 3) & (don["Dementia"] == 0)).astype(int)
    don["Vulnerable"] = ((don["ADNC_num"] <= 1) & (don["Dementia"] == 1)).astype(int)
    don["PART_like"] = ((don["Braak_num"] >= 4) & (don["Thal_num"] == 0)).astype(int)

    cps = pd.read_csv(C.CPS_CSV, index_col=0)
    reg = cps[cps["Brain Region"] == C.CPS_REGION].set_index("Donor ID")
    cols = ["CPS_Global", "CPS_Global_ABeta", "CPS_Global_pTau", "CPS_Local", "CPS_Local_ABeta", "CPS_Local_pTau"]
    don = don.join(reg[cols], how="left")
    miss = don["CPS_Local"].isna().sum()
    log(f"donor table: {len(don)} donors, CPS missing for {miss}")
    return don


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="use ~120k cells only (testing)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(C.PREP_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    log(f"reading obs from {C.SC_H5AD}")
    with h5py.File(C.SC_H5AD, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
    genes = pd.Index(var.index.astype(str))
    log(f"{obs.shape[0]:,} cells x {len(genes):,} genes")

    O = C.OBS_COLS
    cls = obs[O["class"]].map(class_short)
    if cls.isna().any():
        log("WARNING: unmatched Class values:", obs.loc[cls.isna(), O["class"]].unique()[:10])
    tidy = pd.DataFrame({
        "donor": obs[O["donor"]].astype(str).values,
        "class": cls.values,
        "subclass": obs[O["subclass"]].astype(str).values,
        "supertype": obs[O["supertype"]].astype(str).values,
        "method_pcr": [method_pcr(m, p) for m, p in zip(obs[O["method"]], obs[O["pcr"]])],
        "sex": obs[O["sex"]].astype(str).values,
        "age": to_num(obs[O["age"]]).values,
        "n_umis": to_num(obs[O["n_umis"]]).values,
        "frac_mito": to_num(obs[O["frac_mito"]]).values,
    }, index=obs.index.astype(str))
    tidy["age"] = tidy["age"].fillna(np.nanmedian(tidy["age"]))
    log("method_pcr levels:", tidy["method_pcr"].value_counts().to_dict())
    log("class sizes:", tidy["class"].value_counts().to_dict())

    don = donor_table(obs)
    don.to_csv(os.path.join(C.PREP_DIR, "donor_metadata_cps.csv"))

    universe = np.arange(len(tidy))
    if args.quick:
        # 40 random blocks of 3,000 consecutive cells -> ~120k cells spread over many donors
        starts = rng.choice(np.arange(0, len(tidy) - 3_000, 3_000), size=40, replace=False)
        universe = np.sort(np.concatenate([np.arange(s, s + 3_000) for s in starts]))
        log(f"QUICK mode: {len(universe):,} cells")

    # ---------------- pass 1: HVG per class on a subsample
    import scanpy as sc
    mito = genes.str.upper().str.startswith("MT-")
    sample_rows, sample_cls = [], []
    for c in C.CLASSES:
        idx = universe[tidy["class"].values[universe] == c]
        k = min(len(idx), C.HVG_SAMPLE_PER_CLASS if not args.quick else 20_000)
        take = np.sort(rng.choice(idx, size=k, replace=False))
        sample_rows.append(take)
        sample_cls += [c] * len(take)
    order = np.argsort(np.concatenate(sample_rows))
    srows = np.concatenate(sample_rows)[order]
    scls = np.array(sample_cls)[order]
    log(f"pass 1: reading {len(srows):,} sampled cells for HVG selection")
    keep_cols = np.where(~mito)[0]
    sub = read_rows(C.SC_H5AD, C.COUNT_LAYER, srows, {"all": (np.ones(len(srows), bool), keep_cols)})["all"]

    class_cols = {}
    first_idx = {}
    for i, g in enumerate(genes):
        first_idx.setdefault(g, i)
    for c in C.CLASSES:
        m = scls == c
        a = ad.AnnData(sub[m], obs=tidy.iloc[srows[m]][["method_pcr"]].copy(),
                       var=pd.DataFrame({"col": keep_cols}, index=genes[keep_cols]))
        a.var_names_make_unique()
        n_top = min(C.N_HVG, a.n_vars - 1)
        try:
            sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=n_top, batch_key="method_pcr")
        except Exception as e:  # noqa: BLE001  (tiny batches can break seurat_v3)
            log(f"{c}: seurat_v3 with batch failed ({e!r}); retrying without batch_key")
            sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=n_top)
        cols = list(a.var.loc[a.var["highly_variable"], "col"].astype(int))
        have = set(cols)
        extra = [first_idx[x] for x in C.AD_GENES
                 if x in first_idx and first_idx[x] not in have and not mito[first_idx[x]]]
        class_cols[c] = np.array(cols + extra)
        log(f"{c}: {len(cols)} HVGs + {len(extra)} AD genes = {len(class_cols[c])}")
        names = pd.Index(genes[class_cols[c]])
        with open(os.path.join(C.PREP_DIR, f"{c}_genes.txt"), "w") as fh:
            fh.write("\n".join(names) + "\n")
    del sub

    # ---------------- pass 2: all cells, class-specific genes
    sets = {c: (tidy["class"].values[universe] == c, class_cols[c]) for c in C.CLASSES}
    log(f"pass 2: reading {len(universe):,} cells")
    mats = read_rows(C.SC_H5AD, C.COUNT_LAYER, universe, sets)
    summary = {}
    for c in C.CLASSES:
        rows = universe[sets[c][0]]
        a = ad.AnnData(mats[c], obs=tidy.iloc[rows].copy(), var=pd.DataFrame(index=genes[class_cols[c]]))
        a.var_names_make_unique()
        for col in ["donor", "class", "subclass", "supertype", "method_pcr", "sex"]:
            a.obs[col] = a.obs[col].astype("category")
        out = os.path.join(C.PREP_DIR, f"{c}.h5ad")
        a.write_h5ad(out)
        summary[c] = {"cells": int(a.n_obs), "genes": int(a.n_vars), "donors": int(a.obs.donor.nunique()),
                      "subclasses": sorted(a.obs.subclass.unique().tolist())}
        log(f"wrote {out}: {a.n_obs:,} cells x {a.n_vars} genes")
    with open(os.path.join(C.PREP_DIR, "summary.json"), "w") as fh:
        json.dump({"quick": args.quick, "classes": summary}, fh, indent=2)
    log("done")


if __name__ == "__main__":
    sys.exit(main())

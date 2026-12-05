#!/usr/bin/env python
"""
Step 1 (CPU, large memory): merge the two ROSMAP batches into model-ready files.

  - donor ids harmonised across files (numeric ids compared as integers, e.g. '00012345' == '12345')
  - donor groups:  S = in both batches, U1 = only in the first, U2 = only in the second (config.H5AD order)
  - donor table (prepared/donors.csv), ONE row per donor: Braak 0-6, CERAD 0-3 (reversed from ceradsc),
    sqrt amyloid / tangles, cogdx, Dementia, MMSE, age, sex, pmi, APOE4 carrier, quality, group, cells per batch
  - checks written to reports/:
        shared_donor_mismatch.csv   pathology values that differ between the two files for the same donor
        batch_vs_pathology.csv      are the donors of one batch further along than the other? (confounding)
        celltypes_per_batch.csv     cell types per batch and the class each is assigned to
  - genes: symbols, intersection of both files; per class N_HVG highly variable genes + EXTRA_GENES
  - prepared/<class>.h5ad: raw UMIs (cells x genes), obs: donor, subclass, major, batch, frac_mito, n_umi

  python 01_prepare.py                 # all classes
  python 01_prepare.py --classes gaba  # one class (donors.csv is always rewritten)
  python 01_prepare.py --dry_run       # detection + donor table + reports only, no expression written
"""
import argparse
import os
import re
import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------------------------------- helpers
PREFIXES = ("clinical_", "clin_", "meta_", "donor_")


def find_col(cols, wanted, candidates):
    if wanted:
        if wanted not in cols:
            raise KeyError(f"column {wanted!r} not found; available: {list(cols)}")
        return wanted
    low = {c.lower(): c for c in cols}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    for c in candidates:                       # e.g. MIT obs: clinical_braaksc, clinical_cts_mmse30_lv
        for pre in PREFIXES:
            if (pre + c).lower() in low:
                return low[(pre + c).lower()]
    return None


def norm_id(v):
    s = str(v).strip()
    if re.fullmatch(r"\d+(\.0+)?", s):
        return str(int(float(s)))
    return s


def sparse_reader(path, source):
    """Return (h5py file, row reader) for the matrix holding raw counts."""
    f = h5py.File(path, "r")
    node = f[source]
    if isinstance(node, h5py.Dataset):                       # dense
        return f, lambda idx: sp.csr_matrix(node[np.sort(idx)])
    try:
        from anndata.io import sparse_dataset
    except ImportError:
        from anndata.experimental import sparse_dataset
    ds = sparse_dataset(node)
    return f, lambda idx: sp.csr_matrix(ds[np.sort(idx)])


def counts_source(path):
    if C.COUNTS != "auto":
        return C.COUNTS
    with h5py.File(path, "r") as f:
        cands = [s for s in ("layers/counts", "layers/raw_counts", "layers/umi", "raw/X", "X") if s in f]
    for s in cands:
        f, read = sparse_reader(path, s)
        n = f[s].attrs.get("shape", f[s].shape if isinstance(f[s], h5py.Dataset) else None)
        idx = np.arange(min(500, int(n[0]) if n is not None else 500))
        X = read(idx)
        f.close()
        v = X.data if sp.issparse(X) else np.asarray(X).ravel()
        if v.size and np.allclose(v, np.round(v)) and v.min() >= 0:
            return s
    raise RuntimeError(f"no integer-valued count matrix found in {path} (looked at {cands}); set config.COUNTS")


def gene_symbols(a, source):
    var = a.raw.var if (source == "raw/X" and a.raw is not None) else a.var
    names = pd.Index(var.index.astype(str))
    if names.str.startswith("ENSG").mean() > 0.5:
        for c in C.GENE_SYMBOL_COLS:
            if c in var:
                names = pd.Index(var[c].astype(str))
                break
    return names


def classify(label):
    s = str(label).strip().lower()
    for cls, pat in C.CLASS_RULES:
        if re.search(pat, s):
            return None if cls == "drop" else cls
    return None


def harmonise_donors(raw):
    """raw: one row per donor with the original pathology columns -> harmonised table."""
    out = pd.DataFrame(index=raw.index)
    num = lambda c: pd.to_numeric(raw[c], errors="coerce") if c in raw else pd.Series(np.nan, index=raw.index)
    out["Braak"] = num("Braak").round().clip(0, 6)
    ce = num("CERAD")
    if C.CERAD_REVERSED and ce.dropna().isin([1, 2, 3, 4]).all():
        ce = 4 - ce
    out["CERAD"] = ce.clip(0, 3)
    for c in ("amyloid", "tangles"):
        v = num(c)
        out[c] = np.sqrt(v.clip(lower=0)) if (v.dropna() > 0).any() and v.max() > 10 else v   # sqrt of burden
    out["gpath"] = num("gpath")
    nia = num("niareagan")
    out["niareagan_AD"] = (nia <= 2).astype(float).where(nia.notna())         # 1-2 = high / intermediate likelihood
    cog = num("cogdx")
    out["cogdx"] = cog
    out["Dementia"] = cog.isin([4, 5, 6]).astype(float).where(cog.notna())
    out["AD_dementia"] = cog.isin([4, 5]).astype(float).where(cog.notna())
    out["MMSE"] = num("MMSE")
    if "age" in raw:
        out["age"] = pd.to_numeric(raw["age"].astype(str).str.replace("+", "", regex=False), errors="coerce")
    sx = raw["sex"].astype(str).str.lower() if "sex" in raw else pd.Series("", index=raw.index)
    out["sex"] = np.where(sx.isin(["1", "1.0", "male", "m"]), 1.0, np.where(sx.isin(["0", "0.0", "2", "female", "f"]), 0.0, np.nan))
    out["pmi"] = num("pmi")
    if "APOE" in raw:
        g = raw["APOE"].astype(str)
        out["APOE4_carrier"] = g.str.contains("4").astype(float).where(~g.isin(["nan", "", "None"]))
    for c in ("Braak", "CERAD"):
        out[c] = out[c].fillna(-1).astype(int)
    return out


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=C.CLASSES, choices=C.CLASSES)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--chunk", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(C.PREP_DIR, exist_ok=True)
    os.makedirs(C.REPORT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    batches = list(C.H5AD)

    info, donor_raw, types = {}, {}, []
    for b in batches:
        path = C.H5AD[b]
        log(f"[{b}] {path}")
        a = ad.read_h5ad(path, backed="r")
        obs = a.obs
        dc = find_col(obs.columns, C.DONOR_COL, C.DONOR_CANDIDATES)
        mc = find_col(obs.columns, C.MAJOR_COL, C.MAJOR_CANDIDATES)
        fc = find_col(obs.columns, C.FINE_COL, C.FINE_CANDIDATES)
        if dc is None or mc is None:
            raise KeyError(f"[{b}] donor column {dc} / cell-type column {mc} not found: set DONOR_COL / MAJOR_COL "
                           f"in config.py. obs columns: {list(obs.columns)}")
        src = counts_source(path)
        with h5py.File(path, "r") as fh:
            enc = fh[src].attrs.get("encoding-type", "dense" if isinstance(fh[src], h5py.Dataset) else "?")
        if str(enc).startswith("csc"):
            log(f"[{b}] WARNING: {src} is stored column-wise (csc): reading cells will be slow; "
                f"consider re-saving the file as csr")
        genes = gene_symbols(a, src)
        mito = np.asarray(genes.str.upper().str.startswith("MT-"))
        donors = obs[dc].map(norm_id).astype(str).to_numpy()
        cmap = getattr(C, "CELLTYPE_MAP", None)
        if cmap:                                   # explicit common labels across the two files
            lc = C.CELLTYPE_SOURCE.get(b, mc)
            if lc not in obs.columns:
                raise KeyError(f"[{b}] CELLTYPE_SOURCE column {lc!r} not in obs: {list(obs.columns)}")
            raw = obs[lc].astype(str).str.strip().to_numpy()
            major = pd.Series(raw).str.lower().map(cmap).fillna("dropped").to_numpy(dtype=object)
            fine = major
            cls = pd.Series(major).map(C.SUBCLASS_CLASS).fillna("drop").to_numpy(dtype=object)
            mc = fc = lc
        else:
            raw = obs[mc].astype(str).to_numpy()
            major = raw
            fine = obs[fc].astype(str).to_numpy() if fc else major
            cls = np.array([classify(x) for x in major], dtype=object)
        bad = pd.Series(donors).str.lower().isin(["nan", "none", "", "na"]).to_numpy()
        if bad.any():                              # cells without a donor id
            log(f"[{b}] {int(bad.sum()):,} cells have no donor id -> dropped")
            cls = np.where(bad, "drop", cls).astype(object)
            donors = np.where(bad, "nan", donors)
        log(f"[{b}] {a.n_obs:,} cells x {len(genes):,} genes | donor={dc} major={mc} fine={fc} counts={src} | "
            f"{len(set(donors))} donors | mito genes {int(mito.sum())} | matrix {enc}")
        tab = pd.DataFrame({"batch": b, "raw_label": raw, "major": major, "class": cls}).value_counts() \
            .rename("cells").reset_index()
        types.append(tab)
        # donor-level pathology from obs (first value per donor)
        pcols = {k: find_col(obs.columns, None, v) for k, v in C.PATHOLOGY.items()}
        pcols = {k: v for k, v in pcols.items() if v}
        log(f"[{b}] pathology / clinical columns found: {pcols}")
        per = pd.DataFrame({k: obs[v].astype(str).to_numpy() for k, v in pcols.items()}, index=donors)
        per = per[~per.index.duplicated() & (per.index != "nan")]
        donor_raw[b] = per
        info[b] = dict(path=path, src=src, genes=genes, mito=mito, donors=donors, major=major, fine=fine, cls=cls,
                       donor_set=set(donors[~bad]) if bad.any() else set(donors))
        a.file.close()

    if C.CLINICAL_CSV:
        clin = pd.read_csv(C.CLINICAL_CSV)
        idc = find_col(clin.columns, None, C.DONOR_CANDIDATES)
        clin.index = clin[idc].map(norm_id).astype(str)
        clin = clin[~clin.index.duplicated()]
        ren = {find_col(clin.columns, None, v): k for k, v in C.PATHOLOGY.items() if find_col(clin.columns, None, v)}
        donor_raw["clinical_csv"] = clin.rename(columns=ren)[list(ren.values())].astype(str)
        log(f"clinical csv: {len(clin)} donors, columns {ren}")

    # ------------------------------------------------------------------ donor groups + consistency
    d1, d2 = (info[b]["donor_set"] for b in batches[:2])
    group = {d: "S" for d in d1 & d2} | {d: "U1" for d in d1 - d2} | {d: "U2" for d in d2 - d1}
    log(f"donors: {batches[0]} {len(d1)}, {batches[1]} {len(d2)}, shared S {len(d1 & d2)}, "
        f"only-{batches[0]} U1 {len(d1 - d2)}, only-{batches[1]} U2 {len(d2 - d1)}")
    mism = []
    shared = sorted(d1 & d2)
    r1, r2 = donor_raw[batches[0]], donor_raw[batches[1]]
    for c in sorted(set(r1.columns) & set(r2.columns)):
        x = pd.to_numeric(r1.loc[shared, c], errors="coerce")
        y = pd.to_numeric(r2.loc[shared, c], errors="coerce")
        diff = (x.notna() & y.notna() & ~np.isclose(x.fillna(0), y.fillna(0))) | (
            x.isna() & y.isna() & (r1.loc[shared, c].str.strip() != r2.loc[shared, c].str.strip()))
        for d in np.array(shared)[diff.to_numpy()]:
            mism.append({"donor": d, "column": c, batches[0]: r1.loc[d, c], batches[1]: r2.loc[d, c]})
    M = pd.DataFrame(mism)
    M.to_csv(os.path.join(C.REPORT_DIR, "shared_donor_mismatch.csv"), index=False)
    log(f"shared donors with differing pathology / clinical values: {M.donor.nunique() if len(M) else 0} "
        f"({len(M)} values) -> reports/shared_donor_mismatch.csv")

    raw = pd.concat([donor_raw[k] for k in donor_raw])          # first file wins, later fill gaps
    raw = raw.replace({"nan": np.nan, "None": np.nan, "": np.nan})
    raw = raw.groupby(level=0).first()
    D = harmonise_donors(raw.loc[sorted(group)])
    D["group"] = pd.Series(group)
    for b in batches:
        n = pd.Series(info[b]["donors"]).value_counts()
        D[f"cells_{b}"] = n.reindex(D.index).fillna(0).astype(int)

    # batch vs pathology (confounding)
    from scipy import stats
    rows = []
    for c in ("Braak", "CERAD", "amyloid", "tangles", "Dementia", "MMSE", "age", "sex", "APOE4_carrier"):
        if c not in D:
            continue
        v = pd.to_numeric(D[c], errors="coerce").replace(-1, np.nan)
        a_, b_ = v[D.group == "U1"].dropna(), v[D.group == "U2"].dropna()
        p = stats.mannwhitneyu(a_, b_).pvalue if len(a_) > 2 and len(b_) > 2 else np.nan
        rows.append({"variable": c, "U1_mean": a_.mean(), "U2_mean": b_.mean(), "S_mean": v[D.group == "S"].mean(),
                     "U1_n": len(a_), "U2_n": len(b_), "mannwhitney_p_U1_vs_U2": p})
    BP = pd.DataFrame(rows).round(4)
    BP.to_csv(os.path.join(C.REPORT_DIR, "batch_vs_pathology.csv"), index=False)
    log("batch vs pathology (U1 = only first batch, U2 = only second batch):\n" + BP.to_string(index=False))
    pd.concat(types).to_csv(os.path.join(C.REPORT_DIR, "celltypes_per_batch.csv"), index=False)
    log("stage availability: " + ", ".join(f"{c}: {int((D[c] >= 0).sum())}" for c in ("Braak", "CERAD")) +
        ", " + ", ".join(f"{c}: {int(D[c].notna().sum())}" for c in ("amyloid", "tangles", "cogdx", "MMSE") if c in D))

    # ------------------------------------------------------------------ genes + subclass level
    common = None
    for b in batches:
        g = pd.Index(info[b]["genes"])
        info[b]["gidx"] = {}
        keep = ~g.duplicated()
        s = set(g[keep])
        common = s if common is None else common & s
    common = sorted(common)
    for b in batches:
        g = pd.Index(info[b]["genes"])
        first = pd.Series(np.arange(len(g)), index=g)
        first = first[~first.index.duplicated()]
        info[b]["col"] = first.loc[common].to_numpy()
    log(f"genes shared by both batches: {len(common):,}")
    fine_sets = [set(pd.Series(info[b]["fine"]).value_counts().loc[lambda v: v >= 100].index) for b in batches]
    jac = len(fine_sets[0] & fine_sets[1]) / max(1, len(fine_sets[0] | fine_sets[1]))
    use_fine = jac >= 0.7 and not getattr(C, "CELLTYPE_MAP", None)
    if getattr(C, "CELLTYPE_MAP", None):
        log("subclass = common labels from config.CELLTYPE_MAP (see reports/celltypes_per_batch.csv)")
    else:
        log(f"fine cell-type labels shared between batches: Jaccard {jac:.2f} -> subclass = "
            f"{'fine labels' if use_fine else 'broad labels (fine labels differ between batches)'}")

    # quality per donor (median mito fraction, filled per class below)
    D["quality"] = np.nan
    if args.dry_run:
        D.to_csv(C.DONOR_TABLE)
        log(f"dry run: donor table -> {C.DONOR_TABLE}")
        return

    mito_med = {}
    for cls in args.classes:
        # ----- choose cells (donor-balanced cap) per batch
        sel = {}
        for b in batches:
            I = info[b]
            idx = np.where(I["cls"] == cls)[0]
            sel[b] = idx
        n_tot = sum(len(v) for v in sel.values())
        donors_all = np.concatenate([info[b]["donors"][sel[b]] for b in batches])
        n_don = len(set(donors_all))
        cap = int(np.ceil(C.MAX_CELLS_PER_CLASS_PREP / max(1, n_don)))
        for b in batches:
            I, idx = info[b], sel[b]
            keep = []
            dons = I["donors"][idx]
            for d in np.unique(dons):
                r = idx[dons == d]
                keep.append(r if len(r) <= cap else rng.choice(r, cap, replace=False))
            sel[b] = np.sort(np.concatenate(keep)) if keep else np.array([], int)
        log(f"== {cls}: {n_tot:,} cells in {n_don} donors -> keeping {sum(len(v) for v in sel.values()):,} "
            f"(cap {cap} per donor and batch)")
        # ----- read counts
        mats, obs_parts = [], []
        for b in batches:
            I, idx = info[b], sel[b]
            if not len(idx):
                continue
            f, read = sparse_reader(I["path"], I["src"])
            parts, tot, mt = [], [], []
            for s in range(0, len(idx), args.chunk):
                X = read(idx[s:s + args.chunk]).tocsr()
                tot.append(np.asarray(X.sum(1)).ravel())
                mt.append(np.asarray(X[:, np.where(I["mito"])[0]].sum(1)).ravel() if I["mito"].any() else np.zeros(X.shape[0]))
                parts.append(X[:, I["col"]].astype(np.float32))
                log(f"   [{b}] read {min(s + args.chunk, len(idx)):,}/{len(idx):,}")
            f.close()
            mats.append(sp.vstack(parts).tocsr())
            tot, mt = np.concatenate(tot), np.concatenate(mt)
            sub = (I["fine"] if use_fine else I["major"])[idx]
            obs_parts.append(pd.DataFrame({
                "donor": I["donors"][idx], "subclass": sub, "major": I["major"][idx], "batch": b,
                "frac_mito": mt / np.maximum(tot, 1), "n_umi": tot},
                index=[f"{b}:{i}" for i in idx]))
        X = sp.vstack(mats).tocsr()
        obs = pd.concat(obs_parts)
        # ----- drop donors with too few cells, tiny subclasses
        n = obs.donor.value_counts()
        ok = obs.donor.map(n).to_numpy() >= C.MIN_CELLS_DONOR_CLASS
        nsub = obs.subclass.value_counts()
        ok &= obs.subclass.map(nsub).to_numpy() >= 200
        X, obs = X[np.where(ok)[0]], obs[ok]
        # ----- highly variable genes (log1p CP10k dispersion on up to 30k cells) + extra genes
        r = rng.choice(X.shape[0], min(30_000, X.shape[0]), replace=False)
        Y = X[r].astype(np.float64)
        lib = np.asarray(Y.sum(1)).ravel()
        Y = sp.diags(1e4 / np.maximum(lib, 1)) @ Y
        Y.data = np.log1p(Y.data)
        mean = np.asarray(Y.mean(0)).ravel()
        var = np.asarray(Y.multiply(Y).mean(0)).ravel() - mean ** 2
        disp = np.where(mean > 0.01, var / np.maximum(mean, 1e-9), 0)
        hv = set(np.argsort(-disp)[:C.N_HVG])
        gidx = {g: i for i, g in enumerate(common)}
        extra = [gidx[g] for g in C.EXTRA_GENES if g in gidx]
        cols = np.array(sorted(hv | set(extra)))
        X = X[:, cols]
        genes = [common[i] for i in cols]
        log(f"   {cls}: {X.shape[0]:,} cells x {len(genes):,} genes ({len(extra)} extra genes present), "
            f"{obs.donor.nunique()} donors, {obs.subclass.nunique()} subclasses: {sorted(obs.subclass.unique())}")
        a = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(genes, name="gene")))
        out = os.path.join(C.PREP_DIR, f"{cls}.h5ad")
        a.write_h5ad(out, compression="gzip")
        log(f"   -> {out}")
        mito_med[cls] = obs.groupby("donor").frac_mito.median()

    if mito_med:
        D["quality"] = pd.concat(mito_med.values(), axis=1).median(1).reindex(D.index)
    D.to_csv(C.DONOR_TABLE)
    log(f"donor table -> {C.DONOR_TABLE}  ({len(D)} donors; groups {D.group.value_counts().to_dict()})")


if __name__ == "__main__":
    main()

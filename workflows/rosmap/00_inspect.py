#!/usr/bin/env python
"""
Step 0 (CPU, read only): summary of the two ROSMAP h5ad batches (backed mode, no training).

  python 00_inspect.py                       # the two files in config.H5AD
  python 00_inspect.py /path/a.h5ad /path/b.h5ad
Optional: --donor_col <obs column>  --celltype_col <obs column>  (otherwise guessed)

Prints for each file: cells, genes, obs columns (with example values), raw-count check;
then the overlap of donors, genes and cell barcodes, cell types, and the pathology / clinical columns.
"""
import argparse
import re

import anndata as ad
import numpy as np
import pandas as pd

DONOR_PAT = r"(projid|individualid|individual_id|subject|donor|patient|sample_id|^sample$|^id$)"
TYPE_PAT = r"(cell.?type|celltype|subclass|cluster|major|broad|annotation|^class$|state)"
BATCH_PAT = r"(batch|library|lib|chemistry|channel|run|pool|seq)"
PATH_PAT = (r"(braak|cerad|thal|amyloid|abeta|plaq|tangl|nft|ptau|gpath|niareagan|reagan|cogdx|mmse|apoe|"
            r"dement|ad_reagan|age|msex|sex|pmi|educ|lewy|tdp|late|caa|arteriol|cvda)")


def guess(cols, pat):
    return [c for c in cols if re.search(pat, c, re.I)]


SHOW = []


def norm_id(v):
    s = str(v).strip()
    return str(int(float(s))) if re.fullmatch(r"\d+(\.0+)?", s) else s


def summarize(path, donor_col, type_col):
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs
    print(f"\n================ {path}\n{a.n_obs:,} cells x {a.n_vars:,} genes")
    print(f"var columns: {list(a.var.columns)[:15]}  | var_names e.g. {list(a.var_names[:5])}")
    print(f"layers: {list(a.layers.keys()) if a.layers is not None else []} | raw: {a.raw is not None}")
    try:
        X = a.X[:2000]
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        print(f"X sample: min {X.min():.3g}, max {X.max():.3g}, integer-valued {np.allclose(X, np.round(X))}, "
              f"mean UMIs/cell {X.sum(1).mean():.0f}")
    except Exception as e:  # noqa: BLE001
        print("X sample failed:", e)
    print("\nobs columns (n unique | example values):")
    for c in obs.columns:
        v = obs[c]
        ex = list(pd.unique(v.astype(str))[:4])
        print(f"  {c:32s} {v.nunique():>8,} | {ex}")
    dc = donor_col if donor_col in obs.columns else (guess(obs.columns, DONOR_PAT) or [None])[0]
    tc = type_col if type_col in obs.columns else (guess(obs.columns, TYPE_PAT) or [None])[0]
    bc = guess(obs.columns, BATCH_PAT)
    print(f"\nguessed donor column: {dc} | cell-type column: {tc} | batch-like columns: {bc}")
    if tc:
        print(f"cell types ({obs[tc].nunique()}):\n{obs[tc].value_counts().to_string()}")
    for c in SHOW:
        if c in obs.columns and c != tc:
            print(f"\n{c} ({obs[c].nunique()}):\n{obs[c].value_counts().to_string()}")
    donors = {norm_id(v) for v in pd.unique(obs[dc].astype(str))} if dc else set()
    if dc:
        n = obs[dc].astype(str).value_counts()
        print(f"donors: {len(donors)} | cells per donor: median {int(n.median())}, min {int(n.min())}, max {int(n.max())}")
        pc = [c for c in guess(obs.columns, PATH_PAT) if c != dc]
        if pc:
            per = obs[[dc] + pc].astype(str).drop_duplicates(dc).set_index(dc)
            print(f"\ndonor-level pathology / clinical columns ({len(pc)}):")
            for c in pc:
                vals = per[c].value_counts()
                print(f"  {c:28s} {len(vals):>4} levels | {vals.head(8).to_dict()}")
    a.file.close()
    return donors, set(a.var_names.astype(str)), set(obs.index.astype(str)), dc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5ad", nargs="*")
    ap.add_argument("--donor_col")
    ap.add_argument("--celltype_col")
    ap.add_argument("--show", nargs="*", default=[], help="extra obs columns to print in full (value counts)")
    args = ap.parse_args()
    SHOW.extend(args.show)
    if not args.h5ad:
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import config as C
        args.h5ad = list(C.H5AD.values())
    (d1, g1, c1, k1), (d2, g2, c2, k2) = [summarize(p, args.donor_col, args.celltype_col) for p in args.h5ad]
    print("\n================ overlap between the two batches")
    print(f"donors: batch1 {len(d1)}, batch2 {len(d2)}, shared {len(d1 & d2)}, only1 {len(d1 - d2)}, only2 {len(d2 - d1)}"
          f"  (donor columns: {k1} / {k2})")
    print(f"genes : batch1 {len(g1):,}, batch2 {len(g2):,}, shared {len(g1 & g2):,}")
    print(f"cell barcodes: shared {len(c1 & c2):,}  (non-zero = the same cells appear in both files)")
    if d1 & d2:
        print(f"examples of shared donors: {sorted(d1 & d2)[:10]}")


if __name__ == "__main__":
    main()

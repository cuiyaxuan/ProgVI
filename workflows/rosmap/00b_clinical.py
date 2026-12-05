"""Step 0c (read only, light): check a ROSMAP clinical table against the two h5ad files.

Reads only the donor-id columns of each h5ad (h5py, a few seconds) - fine on the login node.
Prints the table's columns, which pathology / clinical variables it has, and how many donors of each
h5ad it covers (by projid, and by individualID when the table has it).

    python 00b_clinical.py                                    # uses config.CLINICAL_CSV + config.H5AD
    python 00b_clinical.py /path/to/ROSMAP_clinical.csv
"""
import argparse
import os
import re
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

ID_COLS = ["projid", "individualID"]


def norm_id(v):
    s = str(v).strip()
    if re.fullmatch(r"\d+(\.0+)?", s):
        return str(int(float(s)))     # 00121740 / 121740.0 -> 121740
    return s


def _dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in np.asarray(a).ravel()], dtype=object)


def obs_unique(path, col):
    """Unique values of one obs column, read straight from the h5ad (no full obs load)."""
    with h5py.File(path, "r") as f:
        g = f["obs"]
        if col not in g:
            return None
        x = g[col]
        if isinstance(x, h5py.Group):                         # anndata >= 0.8 categorical
            cats, codes = _dec(x["categories"][()]), x["codes"][()]
            used = np.unique(codes[codes >= 0])
            return {norm_id(v) for v in cats[used]}
        if "__categories" in g and col in g["__categories"]:  # old anndata categorical
            cats, codes = _dec(g["__categories"][col][()]), x[()]
            used = np.unique(codes[codes >= 0])
            return {norm_id(v) for v in cats[used]}
        return {norm_id(v) for v in pd.unique(_dec(x[()]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=C.CLINICAL_CSV)
    args = ap.parse_args()
    if not args.csv:
        sys.exit("give a csv path or set config.CLINICAL_CSV")

    T = pd.read_csv(args.csv)
    print(f"================ {args.csv}\n{T.shape[0]} rows x {T.shape[1]} columns")
    print("columns:", list(T.columns))
    print(T.head(3).to_string())

    low = {c.lower(): c for c in T.columns}
    print("\npathology / clinical variables (config.PATHOLOGY):")
    for k, cands in C.PATHOLOGY.items():
        hit = next((low[c.lower()] for c in cands if c.lower() in low), None)
        if hit is None:
            print(f"  {k:12s} -- missing")
            continue
        v = T[hit]
        num = pd.to_numeric(v, errors="coerce")
        desc = (f"numeric, range {num.min():g}-{num.max():g}" if num.notna().mean() > 0.8
                else f"values {v.astype(str).value_counts().head(6).to_dict()}")
        print(f"  {k:12s} <- {hit:20s} non-missing {v.notna().sum():>5} | {desc}")

    ids = {c: set(T[c].map(norm_id)) for c in ID_COLS if c in T.columns}
    if "projid" in T.columns and T["projid"].duplicated().any():
        print(f"\nWARNING: {T['projid'].duplicated().sum()} duplicated projid rows (first one is used)")

    print("\n================ coverage of the h5ad donors")
    sets = {}
    for name, path in C.H5AD.items():
        for c in ID_COLS:
            h = obs_unique(path, c)
            if h is None:
                continue
            sets[(name, c)] = h
            cov = f"{len(h & ids[c])}/{len(h)} in table" if c in ids else "table has no such column"
            print(f"  {name:5s} {c:13s} {len(h):>4} donors | e.g. {sorted(h)[:3]} | {cov}")
    p = [sets[(n, "projid")] for n in C.H5AD if (n, "projid") in sets]
    if len(p) == 2:
        s = p[0] & p[1]
        print(f"\nprojid shared between the two h5ad files: {len(s)} "
              f"(only {list(C.H5AD)[0]} {len(p[0] - p[1])}, only {list(C.H5AD)[1]} {len(p[1] - p[0])})")
        if s:
            print(f"  e.g. {sorted(s)[:8]}")


if __name__ == "__main__":
    main()

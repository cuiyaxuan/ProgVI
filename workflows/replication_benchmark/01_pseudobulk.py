#!/usr/bin/env python
"""
Step 1 (CPU): stream a prepared <class>.h5ad and sum it per donor x cell type.

Reads only obs (donor, cell type) and X (raw UMI counts, CSR) with h5py, in blocks of rows, so memory stays low.
For every donor x cell type it stores
  counts     summed raw counts (pseudobulk)                                    -> pseudobulk tests
  n_cells    number of nuclei
  log_umi    mean log total UMI per nucleus                                     -> depth covariate
  ln_sum     sum over nuclei of log1p(counts / total * 1e4)                     -> cell-level test
  ln_sumsq   sum of squares of the same                                         -> cell-level test

Output: pseudobulk/<dataset>_<class>.npz

Usage:
  python 01_pseudobulk.py --dataset seaad --cls glut
  python 01_pseudobulk.py --dataset rosmap --cls nonneuronal
"""
import argparse
import os
import time

import h5py
import numpy as np
import scipy.sparse as sp

import config as C

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def _dec(a):
    a = np.asarray(a)
    if a.dtype.kind in "SO":
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a.astype(str).astype(object)


def obs_col(f, name):
    g = f["obs"]
    if name not in g:
        raise KeyError(f"obs column '{name}' not found; available: {list(g.keys())}")
    node = g[name]
    if isinstance(node, h5py.Group) and "codes" in node:
        cats = _dec(node["categories"][:])
        codes = node["codes"][:]
        out = np.empty(len(codes), dtype=object)
        out[codes >= 0] = cats[codes[codes >= 0]]
        out[codes < 0] = "nan"
        return out
    return _dec(node[:])


def var_names(f):
    g = f["var"]
    key = g.attrs.get("_index", "_index")
    key = key.decode() if isinstance(key, bytes) else key
    return _dec(g[key][:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["seaad", "rosmap"], required=True)
    ap.add_argument("--cls", choices=C.CLASSES, required=True)
    ap.add_argument("--h5ad", default=None, help="override the input file")
    a = ap.parse_args()
    prep = C.SEAAD_PREP if a.dataset == "seaad" else C.ROSMAP_PREP
    cols = C.SEAAD_OBS if a.dataset == "seaad" else C.ROSMAP_OBS
    path = a.h5ad or os.path.join(prep, f"{a.cls}.h5ad")
    os.makedirs(C.PB_DIR, exist_ok=True)
    log(f"reading {path}")
    with h5py.File(path, "r") as f:
        donor = obs_col(f, cols["donor"])
        ctype = obs_col(f, cols["celltype"])
        genes = var_names(f)
        X = f["X"]
        if not isinstance(X, h5py.Group):
            raise SystemExit("X is dense: not supported (expected a CSR sparse matrix)")
        enc = X.attrs.get("encoding-type", b"csr_matrix")
        enc = enc.decode() if isinstance(enc, bytes) else enc
        if "csr" not in enc:
            raise SystemExit(f"X is {enc}; this script needs CSR (rows = cells)")
        indptr = X["indptr"][:]
        n_cells, n_genes = len(indptr) - 1, len(genes)
        dn = np.array(sorted(set(donor) - {"nan"}), dtype=object)
        cn = np.array(sorted(set(ctype) - {"nan"}), dtype=object)
        di = {d: i for i, d in enumerate(dn)}
        ci = {c: i for i, c in enumerate(cn)}
        dcode = np.array([di.get(d, -1) for d in donor])
        ccode = np.array([ci.get(c, -1) for c in ctype])
        G = len(dn) * len(cn)
        grp = np.where((dcode >= 0) & (ccode >= 0), dcode * len(cn) + ccode, -1)
        log(f"{n_cells:,} cells x {n_genes:,} genes | {len(dn)} donors | cell types: {list(cn)}")
        counts = np.zeros((G, n_genes))
        ln_sum = np.zeros((G, n_genes))
        ln_sumsq = np.zeros((G, n_genes))
        n = np.zeros(G)
        lumi = np.zeros(G)
        for r0 in range(0, n_cells, C.BLOCK_ROWS):
            r1 = min(n_cells, r0 + C.BLOCK_ROWS)
            p0, p1 = indptr[r0], indptr[r1]
            blk = sp.csr_matrix((X["data"][p0:p1].astype(np.float64), X["indices"][p0:p1], indptr[r0:r1 + 1] - p0),
                                shape=(r1 - r0, n_genes))
            g = grp[r0:r1]
            ok = g >= 0
            if not ok.any():
                continue
            blk, g = blk[np.where(ok)[0]], g[ok]
            tot = np.asarray(blk.sum(1)).ravel()
            M = sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))), shape=(G, len(g)))
            counts += (M @ blk).toarray()
            nb = blk.copy()
            nb.data = np.log1p(nb.data / np.repeat(np.maximum(tot, 1), np.diff(nb.indptr)) * 1e4)
            ln_sum += (M @ nb).toarray()
            nb.data **= 2
            ln_sumsq += (M @ nb).toarray()
            n += np.bincount(g, minlength=G)
            lumi += np.bincount(g, weights=np.log(np.maximum(tot, 1)), minlength=G)
            log(f"  rows {r1:,}/{n_cells:,}")
    shp = (len(dn), len(cn))
    out = os.path.join(C.PB_DIR, f"{a.dataset}_{a.cls}.npz")
    np.savez_compressed(out, counts=counts.reshape(*shp, n_genes).astype(np.float32),
                        ln_sum=ln_sum.reshape(*shp, n_genes).astype(np.float32),
                        ln_sumsq=ln_sumsq.reshape(*shp, n_genes).astype(np.float32),
                        n_cells=n.reshape(shp), log_umi=(lumi / np.maximum(n, 1)).reshape(shp),
                        donors=dn.astype(str), celltypes=cn.astype(str), genes=genes.astype(str))
    log(f"written {out}  (donor x cell type pairs with >= {C.MIN_CELLS} cells: {int((n >= C.MIN_CELLS).sum())})")


if __name__ == "__main__":
    main()

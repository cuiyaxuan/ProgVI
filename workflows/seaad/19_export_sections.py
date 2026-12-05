#!/usr/bin/env python
"""
Step 19 (CPU, ~2-5 min): export the cell positions of a few MERFISH sections for the illustration figures
(R6 supplementary layer figure and the Fig. 1 / graphical-abstract "trajectories on tissue" panel).

Reads only obs + obsm['spatial'] of the MERFISH h5ad (no expression). One small csv.gz per section:
  x, y, donor, section, braak, thal, cps, cls, subclass, supertype, layer, depth
plus sections.csv (one row per exported section: cells, cells with depth, layers present).

Default sections: a Braak 0 donor and the Braak IV section used in v2 (both cover pia -> white matter).
  python 19_export_sections.py
  python 19_export_sections.py --sections H21.33.019.Cx30.MTG.02.007.5.1 H20.33.001.CX28.MTG.02.007.1.02.03
  python 19_export_sections.py --auto 4          # add the 4 full-cortex sections with the most cells
Outputs: figures/fig_spatial_illus/
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T0 = time.time()
COLS = {"donor": ["Donor ID", "donor_id"], "section": ["Section", "section"], "braak": ["Braak"],
        "thal": ["Thal"], "cps": ["Continuous Pseudo-progression Score"], "cls": ["Class"],
        "subclass": ["Subclass"], "supertype": ["Supertype"], "layer": ["Layer annotation"],
        "depth": ["Normalized depth from pia"]}
DEFAULT = ["H21.33.019.Cx30.MTG.02.007.5.1", "H20.33.001.CX28.MTG.02.007.1.02.03"]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def _dec(a):
    a = np.asarray(a)
    if a.dtype.kind in "SO":
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a


def _obs_col(g, name):
    import h5py
    node = g[name]
    if isinstance(node, h5py.Group) and "codes" in node:
        cats = _dec(node["categories"][:])
        codes = node["codes"][:]
        out = np.empty(len(codes), dtype=object)
        out[codes >= 0] = cats[codes[codes >= 0]]
        return out
    return _dec(node[:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", nargs="*", default=DEFAULT)
    ap.add_argument("--auto", type=int, default=0, help="also export the N full-cortex sections with most cells")
    ap.add_argument("--spatial_key", default="spatial")
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig_spatial_illus"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import h5py
    log(f"reading obs of {C.MERFISH_H5AD}")
    with h5py.File(C.MERFISH_H5AD, "r") as f:
        obs = f["obs"]
        cols = list(obs.keys())
        xy = f["obsm"][args.spatial_key][:]
        D = {}
        for k, cands in COLS.items():
            c = next((c for c in cands if c in cols), None)
            if c is None:
                log(f"WARNING: no obs column for {k} (tried {cands})")
                D[k] = np.full(len(xy), np.nan, object)
            else:
                D[k] = _obs_col(obs, c)
    D = pd.DataFrame(D)
    D["x"], D["y"] = xy[:, 0], xy[:, 1]
    for c in ("cps", "depth"):
        D[c] = pd.to_numeric(D[c], errors="coerce")
    log(f"{len(D):,} cells, {D.section.nunique()} sections")

    secs = list(args.sections)
    if args.auto:
        a = os.path.join(C.FIG_DIR, "merfish_audit", "audit_sections.csv")
        if os.path.exists(a):
            S = pd.read_csv(a)
            S = S[S.full_cortex].sort_values("n_cells", ascending=False)
            secs += [s for s in S.section if s not in secs][:args.auto]
        else:
            log(f"--auto ignored: {a} missing (run 15 first)")
    rows = []
    for s in secs:
        d = D[D.section.astype(str) == s]
        if d.empty:
            log(f"WARNING: section {s} not found")
            continue
        fn = os.path.join(args.out, f"section_{s}.csv.gz")
        d.to_csv(fn, index=False)
        rows.append({"section": s, "donor": d.donor.iloc[0], "braak": d.braak.iloc[0], "thal": d.thal.iloc[0],
                     "cps": d.cps.iloc[0], "n_cells": len(d), "n_depth": int(d.depth.notna().sum()),
                     "layers": ",".join(sorted(d.layer.dropna().astype(str).unique()))})
        log(f"{s}: {len(d):,} cells ({d.depth.notna().mean():.0%} with depth) -> {fn}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "sections.csv"), index=False)
    log("done")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Step 15 (CPU, ~5-15 min): audit of the SEA-AD MTG MERFISH data for the spatiotemporal analysis (gate for R4 / R6).

Questions answered
  1. Which cells / sections / donors have a cortical depth ('Normalized depth from pia')?
  2. Braak / Thal / CPS of the donors with depth; overlap with the 84 snRNA donors and their ProgVI tau
  3. Does each section cover the whole cortex (pia -> white matter)?
  4. Is the depth right? layer annotation and glutamatergic subclasses vs depth; layer marker genes vs depth
  5. Power: per subclass, how many donors have enough cells across the depth range?

Outputs: figures/merfish_audit/
  audit_donors.csv     per donor: stages, CPS, sections, cells, cells with depth, depth range, in snRNA, tau
  audit_sections.csv   per section: donor, cells, share with depth, depth range, layers present
  audit_power.csv      per subclass: donors with >= --min_cells cells with depth; with cells in both the
                       superficial (< 0.33) and deep (> 0.66) third of the cortex (cross-layer types); with cells
                       in both halves of the subclass's own depth range (layer-restricted types, e.g. L2/3 IT)
  audit_layers.png     depth by layer annotation and by glutamatergic subclass
  audit_markers.png    layer marker genes (if in the panel) vs normalised depth, per Braak group
  audit_donors.png     donors with depth by Braak / Thal / CPS, and depth coverage per section
Cache (reused by the next MERFISH steps): cache/merfish_depth_obs.csv.gz (+ cache/merfish_depth_X.npz: all panel
genes for the cells with depth, float16)

Usage:
  python 15_merfish_audit.py                     # login node is fine, or: bash submit.sh run_15_audit.sbatch
  python 15_merfish_audit.py --refresh           # re-read the h5ad (ignore the cache)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T0 = time.time()
OBS_COLS = {"donor": "Donor ID", "section": "Section", "braak": "Braak", "thal": "Thal",
            "cps": "Continuous Pseudo-progression Score", "cls": "Class", "subclass": "Subclass",
            "supertype": "Supertype", "depth_um": "Depth from pia", "depth": "Normalized depth from pia",
            "layer": "Layer annotation", "merscope": "Merscope", "age": "Age at Death", "sex": "Sex",
            "genes_detected": "Genes detected", "volume": "Cell volume"}
MARKERS = ["CUX2", "LAMP5", "RORB", "RXFP1", "FEZF2", "THEMIS", "NXPH4", "PCP4", "TLE4", "FOXP2", "CTGF", "CCN2",
           "MBP", "MOBP", "PLP1", "GFAP", "AQP4", "RELN", "SST", "PVALB", "VIP", "CALB1"]
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def stage_num(s, prefix):
    s = str(s).replace(prefix, "").strip()
    if s in ROMAN:
        return ROMAN[s]
    try:
        return int(float(s))
    except ValueError:
        return np.nan


# ----------------------------------------------------------------------------- loading (h5ad -> cache)
def load(args):
    ob = os.path.join(C.CACHE_DIR, "merfish_depth_obs.csv.gz")
    xb = os.path.join(C.CACHE_DIR, "merfish_depth_X.npz")
    allp = os.path.join(C.CACHE_DIR, "merfish_all_obs.csv.gz")
    if not args.refresh and all(os.path.exists(p) for p in (ob, xb, allp)):
        log(f"from cache: {C.CACHE_DIR}")
        z = np.load(xb, allow_pickle=False)
        return pd.read_csv(allp), pd.read_csv(ob), z["X"], list(z["genes"].astype(str)), str(z["x_note"])
    import anndata as ad
    log(f"reading {C.MERFISH_H5AD} (backed)")
    a = ad.read_h5ad(C.MERFISH_H5AD, backed="r")
    miss = [v for v in OBS_COLS.values() if v not in a.obs.columns]
    if miss:
        log(f"WARNING missing obs columns: {miss}")
    obs = pd.DataFrame({k: a.obs[v].to_numpy() if v in a.obs.columns else np.nan for k, v in OBS_COLS.items()})
    for c in ("donor", "section", "braak", "thal", "cls", "subclass", "supertype", "layer", "merscope", "sex", "age"):
        obs[c] = obs[c].astype(str).replace({"nan": np.nan, "": np.nan})
    for c in ("depth_um", "depth", "cps", "genes_detected", "volume"):
        obs[c] = pd.to_numeric(obs[c], errors="coerce")
    obs["row"] = np.arange(len(obs))
    note = str(a.uns.get("X_normalization", "unknown")) if hasattr(a, "uns") else "unknown"
    os.makedirs(C.CACHE_DIR, exist_ok=True)
    obs.to_csv(allp, index=False)
    rows = np.where(obs.depth.notna().to_numpy())[0]
    log(f"{len(obs):,} cells; {len(rows):,} with normalised depth -> loading their expression ({a.n_vars} genes)")
    genes = list(a.var_names.astype(str))
    X = np.zeros((len(rows), len(genes)), np.float16)
    step = 200_000
    for s in range(0, len(rows), step):
        r = rows[s:s + step]
        blk = a.X[r[0]:r[-1] + 1]                      # contiguous slab, then pick the rows
        blk = blk[r - r[0]]
        blk = blk.toarray() if hasattr(blk, "toarray") else np.asarray(blk)
        X[s:s + len(r)] = blk.astype(np.float16)
    a.file.close()
    D = obs.iloc[rows].reset_index(drop=True)
    D.to_csv(ob, index=False)
    np.savez_compressed(xb, X=X, genes=np.array(genes), x_note=np.array(note))
    log(f"cache written: {ob}, {xb}")
    return obs, D, X, genes, note


def tau_table():
    """Seed-0 posterior tau per donor, averaged over the classes that have replicate runs."""
    fs = glob.glob(os.path.join(C.OUT_BASE, "replicates", "*", "seed0", "donor_tau.csv"))
    if not fs:
        return None
    T = pd.concat([pd.read_csv(f, index_col=0)[["tau_A", "tau_T"]] for f in fs]).groupby(level=0).mean()
    T.index = T.index.astype(str)
    return T


# ----------------------------------------------------------------------------- audit
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--min_cells", type=int, default=30, help="cells with depth per donor x subclass to count a donor")
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "merfish_audit"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    obs, D, X, genes, note = load(args)
    obs["has_depth"] = obs.depth.notna()
    for o in (obs, D):
        o["braak_num"] = [stage_num(s, "Braak") for s in o.braak]
        o["thal_num"] = [stage_num(s, "Thal") for s in o.thal]
    log(f"X normalisation note: {note}")

    # ---------------------------------------------------------------- 1-2 donors
    sn = pd.read_csv(C.DONOR_TABLE, index_col=0)
    sn.index = sn.index.astype(str)
    tau = tau_table()
    g = obs.groupby("donor")
    dons = pd.DataFrame({
        "braak": g.braak_num.first(), "thal": g.thal_num.first(), "cps": g.cps.first(),
        "n_sections": g.section.nunique(), "n_cells": g.size(), "n_cells_depth": g.has_depth.sum(),
        "n_sections_depth": obs[obs.has_depth].groupby("donor").section.nunique(),
        "depth_min": obs[obs.has_depth].groupby("donor").depth.min(),
        "depth_max": obs[obs.has_depth].groupby("donor").depth.max()}).fillna({"n_sections_depth": 0})
    dons["frac_depth"] = dons.n_cells_depth / dons.n_cells
    dons["in_snRNA"] = dons.index.isin(sn.index)
    if tau is not None:
        dons = dons.join(tau, how="left")
    dons = dons.sort_values(["braak", "cps"])
    dons.to_csv(os.path.join(args.out, "audit_donors.csv"))
    wd = dons[dons.n_cells_depth > 0]
    log(f"donors: {len(dons)} in MERFISH, {int(dons.in_snRNA.sum())} also in the snRNA donor table, "
        f"{len(wd)} with depth ({int(wd.in_snRNA.sum())} of them in snRNA"
        + (f", {int(wd.tau_T.notna().sum())} with ProgVI tau)" if "tau_T" in wd else ")"))
    log(f"cells: {len(obs):,}; with depth {int(obs.has_depth.sum()):,} ({obs.has_depth.mean():.1%})")
    log(f"Braak of donors with depth: {wd.braak.value_counts().sort_index().to_dict()}  "
        f"(all donors: {dons.braak.value_counts().sort_index().to_dict()})")
    log(f"Thal  of donors with depth: {wd.thal.value_counts().sort_index().to_dict()}")

    # ---------------------------------------------------------------- 3 sections
    gs = obs.groupby("section")
    secs = pd.DataFrame({"donor": gs.donor.first(), "braak": gs.braak_num.first(), "n_cells": gs.size(),
                         "frac_depth": gs.has_depth.mean(), "merscope": gs.merscope.agg(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)})
    gd = obs[obs.has_depth].groupby("section")
    secs["depth_q01"] = gd.depth.quantile(0.01)
    secs["depth_q99"] = gd.depth.quantile(0.99)
    secs["layers"] = obs.dropna(subset=["layer"]).groupby("section").layer.agg(lambda s: ",".join(sorted(s.unique())))
    secs["full_cortex"] = (secs.depth_q01 < 0.1) & (secs.depth_q99 > 0.9)
    secs = secs.sort_values(["braak", "donor"])
    secs.to_csv(os.path.join(args.out, "audit_sections.csv"))
    log(f"sections: {len(secs)}; with depth {int((secs.frac_depth > 0).sum())}; covering 0.1-0.9 of the cortex "
        f"{int(secs.full_cortex.sum())}; donors with >= 1 full-cortex section "
        f"{secs[secs.full_cortex].donor.nunique()}")
    log(f"depth share by Merscope run: {obs.groupby(obs.merscope.fillna('NA')).has_depth.mean().round(2).to_dict()}")

    # ---------------------------------------------------------------- 5 power
    D["third"] = pd.cut(D.depth, [-np.inf, 1 / 3, 2 / 3, np.inf], labels=["sup", "mid", "deep"])
    cnt = D.groupby(["subclass", "donor"]).size()
    sup = D[D.third == "sup"].groupby(["subclass", "donor"]).size()
    deep = D[D.third == "deep"].groupby(["subclass", "donor"]).size()
    # within-subclass split at the subclass's own median depth (for layer-restricted types such as L2/3 IT)
    med = D.groupby("subclass").depth.transform("median")
    upper = D[D.depth < med].groupby(["subclass", "donor"]).size()
    lower = D[D.depth >= med].groupby(["subclass", "donor"]).size()
    P = pd.DataFrame({"cells": cnt, "sup": sup, "deep": deep, "upper": upper, "lower": lower}).fillna(0)
    P["ok"] = P.cells >= args.min_cells
    P["ok_both"] = (P.sup >= args.min_cells / 3) & (P.deep >= args.min_cells / 3)
    P["ok_own"] = (P.upper >= args.min_cells / 2) & (P.lower >= args.min_cells / 2)
    pw = P.groupby(level=0).agg(donors_ok=("ok", "sum"), donors_sup_and_deep=("ok_both", "sum"),
                                donors_own_halves=("ok_own", "sum"), median_cells=("cells", "median"))
    pw["median_depth"] = D.groupby("subclass").depth.median()
    pw = pw.sort_values("median_depth")
    pw.to_csv(os.path.join(args.out, "audit_power.csv"))
    log("power per subclass (donors with >= %d cells with depth | with cells in both superficial and deep thirds):\n%s"
        % (args.min_cells, pw.to_string(float_format=lambda v: f"{v:.2f}")))

    # ---------------------------------------------------------------- 4 figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    lay = [l for l in ["L1", "L2/3", "L4", "L5", "L6", "WM"] if l in set(D.layer.dropna())] + \
        sorted(set(D.layer.dropna()) - {"L1", "L2/3", "L4", "L5", "L6", "WM"})
    ax[0].boxplot([D.loc[D.layer == l, "depth"] for l in lay], showfliers=False)
    ax[0].set_xticks(range(1, len(lay) + 1), lay)
    ax[0].set_ylabel("normalised depth from pia")
    ax[0].invert_yaxis()
    ax[0].set_title("depth by layer annotation")
    glut = D[D.cls.astype(str).str.contains("Glutamatergic", na=False)]
    order = glut.groupby("subclass").depth.median().sort_values().index.tolist()
    ax[1].boxplot([glut.loc[glut.subclass == s, "depth"] for s in order], showfliers=False)
    ax[1].set_xticks(range(1, len(order) + 1), order, rotation=60, fontsize=7)
    ax[1].invert_yaxis()
    ax[1].set_title("depth of glutamatergic subclasses (should follow L2/3 -> L6)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "audit_layers.png"), dpi=170)
    plt.close(fig)

    mk = [m for m in MARKERS if m in genes]
    log(f"layer markers in the panel: {mk}")
    if mk:
        bins = np.linspace(0, 1, 21)
        mid = (bins[:-1] + bins[1:]) / 2
        D["bin"] = np.clip(np.digitize(D.depth, bins) - 1, 0, 19)
        grp = pd.cut(D.braak_num, [-1, 2, 4, 6], labels=["Braak 0-II", "Braak III-IV", "Braak V-VI"])
        nc = min(4, len(mk))
        nr = int(np.ceil(len(mk) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 2.8 * nr), squeeze=False)
        for a_ in axes.ravel()[len(mk):]:
            a_.axis("off")
        for a_, m in zip(axes.ravel(), mk):
            v = X[:, genes.index(m)].astype(np.float32)
            for lab in grp.cat.categories:
                sel = (grp == lab).to_numpy()
                if sel.sum() < 100:
                    continue
                # donor-level profile: mean per donor x bin, then mean over donors (donors weigh equally)
                prof = pd.DataFrame({"d": D.donor[sel].to_numpy(), "b": D.bin[sel].to_numpy(), "v": v[sel]}) \
                    .groupby(["d", "b"]).v.mean().groupby(level=1).mean().reindex(range(20))
                a_.plot(mid, prof.to_numpy(), label=f"{lab} (n={D.donor[sel].nunique()})")
            a_.set_title(m, fontsize=9)
            a_.set_xlabel("normalised depth (pia -> WM)", fontsize=7)
        axes.ravel()[0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"layer markers vs depth, donor-level mean (X as stored: {note[:60]})", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "audit_markers.png"), dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for a_, col, lab in ((ax[0], "braak", "Braak"), (ax[1], "thal", "Thal")):
        allc = dons[col].value_counts().sort_index()
        dep = wd[col].value_counts().reindex(allc.index).fillna(0)
        x = np.arange(len(allc))
        a_.bar(x - 0.2, allc.to_numpy(), 0.4, label="all MERFISH donors", color="#bfc9ca")
        a_.bar(x + 0.2, dep.to_numpy(), 0.4, label="donors with depth", color="#1f618d")
        a_.set_xticks(x, [str(int(i)) if np.isfinite(i) else "NA" for i in allc.index])
        a_.set_xlabel(lab)
        a_.set_ylabel("donors")
        a_.legend(frameon=False, fontsize=8)
    s2 = secs[secs.frac_depth > 0].reset_index()
    for i, r in s2.iterrows():
        ax[2].plot([r.depth_q01, r.depth_q99], [i, i], color="#c0392b" if r.full_cortex else "grey", lw=2)
    ax[2].set_yticks(range(len(s2)), [f"{d} (B{int(b) if np.isfinite(b) else '?'})" for d, b in zip(s2.donor, s2.braak)],
                     fontsize=5)
    ax[2].set_xlabel("normalised depth covered (1st-99th percentile; red = 0.1-0.9 covered)")
    ax[2].set_title("depth coverage per section")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "audit_donors.png"), dpi=170)
    plt.close(fig)

    summ = {"cells": int(len(obs)), "cells_with_depth": int(obs.has_depth.sum()), "donors": int(len(dons)),
            "donors_with_depth": int(len(wd)), "donors_with_depth_in_snRNA": int(wd.in_snRNA.sum()),
            "braak_donors_with_depth": {str(k): int(v) for k, v in wd.braak.value_counts().sort_index().items()},
            "sections": int(len(secs)), "sections_full_cortex": int(secs.full_cortex.sum()),
            "markers": mk, "x_normalisation": note}
    with open(os.path.join(args.out, "audit_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    log(f"done -> {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Step 17 (CPU, ~5-15 min): genome-wide spatiotemporal maps from snRNA trajectories + MERFISH tissue structure,
decomposition into cell loss vs expression change, and validation on the MERFISH panel (paper R6 / Fig. 6).

Model (tissue level; numpy only, no torch):
    E_g(depth j, time t) = sum_k  share_k(j, t)  x  mu_kg  x  exp(f_kg(t))
      share_k(j, t)  share of subclass k among the cells at cortical depth bin j     MERFISH (measured cell loss)
      mu_kg          baseline level of gene g in subclass k (snRNA cpm, seed 0)        snRNA
      f_kg(t)        ProgVI change of g in k along the cohort progression path        snRNA, replicates/<cls>/<run>/
    ProgVI's trajectories are per subclass (uniform across depth inside a subclass), so in this model a depth
    pattern changes with disease when the cell types that carry a gene sit at different depths and change
    differently, or are lost at some depths. Changes inside a subclass that differ by depth are the residual that
    R5 (16_merfish_interaction.py) tests directly.

1  Validation on the panel (the decisive test of R6). For every MERFISH donor d (27, all with ProgVI tau):
     measured  b_dg   within-donor tissue gradient of gene g: ln(mean expression per depth bin) ~ depth, section
                      intercepts (all cell types together; a donor's overall level drops out)
     predicted b^_dg  the same gradient of E_g computed with the donor's OWN measured composition and its time:
                        comp     f = 0                            (cell loss only)
                        full     f = ProgVI at the donor's tau    (cell loss + ProgVI expression change)
                        linear   f = snRNA donor-level linear slope x the donor's stage-derived tau (baseline)
     beta_g (measured) and beta^_g (each model) = slope of b on disease time T (CPS by default), same covariates.
     Agreement = Spearman(beta, beta^) across panel genes. Null: T permuted across donors for the measured side
     (--n_perm). Added value of ProgVI = rho(full) - rho(comp), with a bootstrap over genes.
2  Genome-wide maps. Early (q = 0.1) vs late (q = 0.9) of the progression path; composition at the matching
   quantiles of T (linear fit of each share across donors). For every snRNA gene: depth profile early / late,
   change in the superficial (depth < 0.4) vs deep (> 0.6) cortex, gradient change, and its decomposition:
     comp-only (composition changes, expression fixed) | expr-only (expression changes, composition fixed).
   v2 safeguards (after the first real run, 2026-11-28):
     - expression gate: f_kg enters only for (subclass, gene) pairs significant in the snRNA donor-level test
       (q_prog <= --f_gate, seed 0); other pairs keep f = 0, so the maps are built from calibrated changes only
     - rare cell types: the share of subclass k in depth bin j may change with disease only if k has
       >= --min_comp_cells cells in that bin over all donors; otherwise it is held at its mean (a rare type such
       as Sst Chodl otherwise turns counting noise into large log changes of its marker genes)
     - intervals: joint bootstrap = MERFISH donors resampled for the composition fit (--n_map_boot) x the
       ProgVI donor-bootstrap runs (boot*, cycled); a gene is called layer-specific if its deep-vs-superficial
       change excludes 0, and its driver is reported with its bootstrap stability
     - carrier subclass = largest contribution to the tissue signal (share x level), not the largest cpm
   Validation adds the gated model (full_gated).
     - white matter (layer == WM, depth >= 1) is removed: those cells are all put at depth 1 and sections differ in
       how much white matter they include (--keep_wm to keep them)

Outputs: figures/fig6_spatial/
  validation.csv  validation_summary.csv  genome_maps.csv (+ cache/genome_maps.npz with the profiles)
  fig6a_validation.png  fig6b_null.png  fig6c_genome.png  fig6d_decomposition.png  fig6e_top_profiles.png

Usage:
  python 17_spatiotemporal_maps.py
  python 17_spatiotemporal_maps.py --axis tauT --n_perm 1000 --run seed0
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import re  # noqa: E402

T0 = time.time()
warnings.filterwarnings("ignore", category=RuntimeWarning)
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
NB = 10                                                          # depth bins over [0, 1]
CENTRES = (np.arange(NB) + 0.5) / NB
SUP, DEEP = CENTRES < 0.4, CENTRES > 0.6
UNANNOTATED = re.compile(r"^([A-Z]{1,2}\d{5,6}\.\d+|LINC\d+|LOC\d+|.+-AS\d*|.+-DT|.+-IT\d*|.+-OT\d*)$")


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def zs(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 0 else 1.0)


def stage_num(s, prefix):
    s = str(s).replace(prefix, "").strip()
    if s in ROMAN:
        return ROMAN[s]
    try:
        return float(s)
    except ValueError:
        return np.nan


def meta_reg(b, se, Xc):
    """Random-effects meta-regression, Knapp-Hartung: coef, se, p."""
    n, p = Xc.shape
    if n <= p + 1:
        return None
    c0 = np.linalg.lstsq(Xc, b, rcond=None)[0]
    r0 = b - Xc @ c0
    tau2 = max(0.0, r0 @ r0 / (n - p) - np.mean(se ** 2))
    w = 1.0 / (se ** 2 + tau2)
    XtW = Xc.T * w
    A = np.linalg.pinv(XtW @ Xc)
    coef = A @ (XtW @ b)
    r = b - Xc @ coef
    s2 = max((w * r ** 2).sum() / (n - p), 1e-12)
    cse = np.sqrt(np.diag(A) * s2)
    return coef, cse, 2 * stats.t.sf(np.abs(coef / np.where(cse > 0, cse, np.nan)), n - p)


def slope_on_depth(L, valid):
    """L: (..., NB) log profiles, valid: (..., NB) bool -> slope of L on depth (per unit depth)."""
    x = np.broadcast_to(CENTRES, L.shape)
    w = valid & np.isfinite(L)
    n = w.sum(-1)
    xm = np.where(w, x, 0).sum(-1) / np.maximum(n, 1)
    ym = np.where(w, L, 0).sum(-1) / np.maximum(n, 1)
    sxy = np.where(w, (x - xm[..., None]) * (L - ym[..., None]), 0).sum(-1)
    sxx = np.where(w, (x - xm[..., None]) ** 2, 0).sum(-1)
    return np.where((n >= 4) & (sxx > 0), sxy / np.where(sxx > 0, sxx, 1), np.nan)


# ----------------------------------------------------------------------------- inputs
def load_merfish(keep_wm=False):
    ob, xb = (os.path.join(C.CACHE_DIR, f) for f in ("merfish_depth_obs.csv.gz", "merfish_depth_X.npz"))
    if not (os.path.exists(ob) and os.path.exists(xb)):
        sys.exit("MERFISH cache missing: run 15_merfish_audit.py first")
    D = pd.read_csv(ob, low_memory=False)
    z = np.load(xb, allow_pickle=False)
    X = z["X"]
    if not keep_wm:
        # white-matter cells sit at normalised depth 1 and would all land in the deepest bin; sections differ in
        # how much white matter they include, so they are removed (the maps are about the cortical layers)
        wm = (D.layer.astype(str) == "WM").to_numpy() | (D.depth >= 1).to_numpy()
        log(f"white matter removed: {int(wm.sum()):,} cells ({wm.mean():.1%}; layer == WM or depth >= 1); "
            f"by subclass (top): {D.subclass[wm].value_counts().head(4).to_dict()}")
        D, X = D[~wm].reset_index(drop=True), X[~wm]
    D["bin"] = np.clip((D.depth.clip(0, 1 - 1e-9) * NB).astype(int), 0, NB - 1)
    return D, X, list(z["genes"].astype(str))


def donor_table(D):
    g = D.groupby("donor")
    T = pd.DataFrame({"cps": g.cps.first(), "braak": g.braak.first().map(lambda s: stage_num(s, "Braak")),
                      "age": g.age.first().astype(str).str.replace("+", "", regex=False).map(
                          lambda s: pd.to_numeric(s, errors="coerce")),
                      "male": (g.sex.first().astype(str) == "Male").astype(float)})
    return T


class Runs:
    """ProgVI path curves + donor tau + snRNA tables of one replicate tag, for every class."""

    def __init__(self, root, tag):
        self.cls, self.ok = {}, True
        for cls in C.CLASSES:
            d = os.path.join(root, cls, tag)
            fc = os.path.join(d, "path_curves.npz")
            if not os.path.exists(fc):
                self.ok = False
                continue
            z = np.load(fc, allow_pickle=False)
            e = {"curves": z["curves"].astype(np.float32), "q": z["q"], "path": z["path"],
                 "celltypes": list(z["celltypes"].astype(str)), "genes": list(z["genes"].astype(str))}
            tp = os.path.join(d, "donor_tau.csv")
            e["tau"] = pd.read_csv(tp, index_col=0) if os.path.exists(tp) else None
            gt = os.path.join(d, "gene_table.csv.gz")
            e["table"] = pd.read_csv(gt) if os.path.exists(gt) else None
            self.cls[cls] = e

    def subclass_index(self):
        return {ct: (cls, i) for cls, e in self.cls.items() for i, ct in enumerate(e["celltypes"])}


def build_f(run, subclasses, genes, qidx):
    """f[k, g] at path index qidx (int, or dict cls -> array over donors -> returns (D, K, G)); nan where absent."""
    sidx = run.subclass_index()
    per_donor = isinstance(qidx, dict)
    nd = len(next(iter(qidx.values()))) if per_donor else None
    F = np.full(((nd,) if per_donor else ()) + (len(subclasses), len(genes)), np.nan, np.float32)
    for kk, k in enumerate(subclasses):
        if k not in sidx:
            continue
        cls, i = sidx[k]
        e = run.cls[cls]
        gi = {g: j for j, g in enumerate(e["genes"])}
        cols = np.array([gi.get(g, -1) for g in genes])
        has = cols >= 0
        if per_donor:
            qi = qidx[cls]
            okd = qi >= 0
            vals = e["curves"][i][np.where(okd, qi, 0)][:, np.where(has, cols, 0)]      # D x G
            vals[~okd] = np.nan
            F[:, kk, has] = vals[:, has]
        else:
            F[kk, has] = e["curves"][i, qidx, cols[has]]
    return F


def mu_table(run, subclasses, genes):
    """snRNA cpm per (subclass, gene) from the seed-0 gene tables (nan where absent)."""
    M = np.full((len(subclasses), len(genes)), np.nan, np.float32)
    gi = {g: j for j, g in enumerate(genes)}
    ki = {k: i for i, k in enumerate(subclasses)}
    for e in run.cls.values():
        t = e["table"]
        if t is None or "cpm" not in t:
            continue
        t = t[t.celltype.isin(ki) & t.gene.isin(gi)]
        M[t.celltype.map(ki).to_numpy(), t.gene.map(gi).to_numpy()] = t.cpm.to_numpy(float)
    return M


def lin_slope_table(run, subclasses, genes):
    M = np.full((len(subclasses), len(genes)), np.nan, np.float32)
    gi = {g: j for j, g in enumerate(genes)}
    ki = {k: i for i, k in enumerate(subclasses)}
    for e in run.cls.values():
        t = e["table"]
        if t is None or "lm_beta_prog" not in t:
            continue
        t = t[t.celltype.isin(ki) & t.gene.isin(gi)]
        M[t.celltype.map(ki).to_numpy(), t.gene.map(gi).to_numpy()] = t.lm_beta_prog.to_numpy(float)
    return M


def gate_table(run, subclasses, genes, qmax):
    """bool[k, g]: (subclass, gene) significant in the snRNA donor-level test (q_prog <= qmax); all True if qmax >= 1."""
    if qmax >= 1:
        return np.ones((len(subclasses), len(genes)), bool), True
    M = np.zeros((len(subclasses), len(genes)), bool)
    gi = {g: j for j, g in enumerate(genes)}
    ki = {k: i for i, k in enumerate(subclasses)}
    found = False
    for e in run.cls.values():
        t = e["table"]
        if t is None or "q_prog" not in t:
            continue
        found = True
        t = t[t.celltype.isin(ki) & t.gene.isin(gi) & (t.q_prog <= qmax)]
        M[t.celltype.map(ki).to_numpy(), t.gene.map(gi).to_numpy()] = True
    return (M, True) if found else (np.ones_like(M), False)


# ----------------------------------------------------------------------------- measured side
def composition(D, donors, subclasses, min_bin_cells):
    """share[d, j, k], valid[d, j], pooled[j, k] (cells over all donors)"""
    ki = {k: i for i, k in enumerate(subclasses)}
    di = {d: i for i, d in enumerate(donors)}
    cnt = np.zeros((len(donors), NB, len(subclasses)))
    sub = D[D.subclass.isin(ki)]
    np.add.at(cnt, (sub.donor.map(di).to_numpy(), sub.bin.to_numpy(), sub.subclass.map(ki).to_numpy()), 1)
    tot = cnt.sum(-1)
    return cnt / np.maximum(tot, 1)[..., None], tot >= min_bin_cells, cnt.sum(0)


def comp_fit(share, valid, pooled, T, tq, idx, min_donors, min_comp_cells):
    """Composition of every depth bin at the two values tq of T (linear fit across the donors idx); the share of
    a rare (bin, subclass) is held at its mean."""
    NBk, K = share.shape[1], share.shape[2]
    S = np.zeros((2, NBk, K))
    for j in range(NBk):
        m = valid[idx, j] & np.isfinite(T[idx])
        if m.sum() < min_donors:
            continue
        Y, t = share[idx][m, j, :], T[idx][m]
        tm = t.mean()
        Xc = np.column_stack([np.ones(m.sum()), t - tm])
        coef = np.linalg.lstsq(Xc, Y, rcond=None)[0]
        slope = np.where(pooled[j] >= min_comp_cells, coef[1], 0.0)
        for i, tv in enumerate(tq):
            S[i, j] = np.clip(coef[0] + slope * (tv - tm), 0, None)
    S /= np.maximum(S.sum(-1, keepdims=True), 1e-9)
    return S[0], S[1]


def measured_gradients(D, X, genes_idx, donors, min_bin_cells):
    """b[d, g], se[d, g]: ln(mean expm1(y)) per section x bin ~ section + depth, all cell types together."""
    b = np.full((len(donors), len(genes_idx)), np.nan)
    se = np.full_like(b, np.nan)
    Y = np.expm1(X[:, genes_idx].astype(np.float32))
    for i, d in enumerate(donors):
        m = (D.donor == d).to_numpy()
        if not m.any():
            continue
        frame = pd.DataFrame(Y[m], columns=range(len(genes_idx)))
        frame["sec"], frame["bin"] = D.section.to_numpy()[m], D.bin.to_numpy()[m]
        g = frame.groupby(["sec", "bin"])
        n = g.size()
        mean = g.mean()[n >= min_bin_cells]
        if len(mean) < 5:
            continue
        secs = mean.index.get_level_values(0).to_numpy()
        x = CENTRES[mean.index.get_level_values(1).to_numpy()]
        Xd = np.column_stack([(secs == s).astype(float) for s in pd.unique(secs)] + [x])
        Lg = np.log(mean.to_numpy() + 1e-3)
        coef, _, rank, _ = np.linalg.lstsq(Xd, Lg, rcond=None)
        dfree = len(Lg) - Xd.shape[1]
        if rank < Xd.shape[1] or dfree < 2:
            continue
        r = Lg - Xd @ coef
        s2 = (r ** 2).sum(0) / dfree
        b[i] = coef[-1]
        se[i] = np.sqrt(s2 * np.linalg.pinv(Xd.T @ Xd)[-1, -1])
    return b, se


def betas_measured(b, se, T, Z, min_donors):
    out = np.full((b.shape[1], 2), np.nan)
    for j in range(b.shape[1]):
        m = np.isfinite(b[:, j]) & np.isfinite(se[:, j]) & (se[:, j] > 0) & np.isfinite(T)
        if m.sum() < min_donors:
            continue
        f = meta_reg(b[m, j], se[m, j], np.column_stack([np.ones(m.sum()), T[m], Z[m]]))
        if f:
            out[j] = [f[0][1], f[2][1]]
    return out


def betas_predicted(bh, T, Z):
    m = np.isfinite(T)
    Xc = np.column_stack([np.ones(m.sum()), T[m], Z[m]])
    inv = np.linalg.pinv(Xc)
    out = np.full(bh.shape[1], np.nan)
    for j in range(bh.shape[1]):
        y = bh[m, j]
        ok = np.isfinite(y)
        if ok.sum() >= Xc.shape[1] + 3:
            out[j] = np.linalg.lstsq(Xc[ok], y[ok], rcond=None)[0][1] if not ok.all() else (inv @ y)[1]
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="cps", choices=["cps", "tauA", "tauT", "braak"])
    ap.add_argument("--covs", nargs="*", default=["age", "male"])
    ap.add_argument("--root", default=os.path.join(C.OUT_BASE, "replicates"))
    ap.add_argument("--run", default="seed0", help="replicate tag used for the point estimates")
    ap.add_argument("--min_bin_cells", type=int, default=20)
    ap.add_argument("--min_donors", type=int, default=12)
    ap.add_argument("--min_cpm", type=float, default=10.0, help="genome maps: max snRNA cpm over subclasses")
    ap.add_argument("--min_coverage", type=float, default=0.8)
    ap.add_argument("--n_perm", type=int, default=500)
    ap.add_argument("--n_boot", type=int, default=1000, help="bootstrap over genes for rho differences")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--f_gate", type=float, default=0.1, help="q_prog cut for (subclass, gene) changes; 1 = no gate")
    ap.add_argument("--min_comp_cells", type=int, default=300,
                    help="cells of a subclass in a depth bin (all donors) for its share to change with disease")
    ap.add_argument("--keep_wm", action="store_true", help="keep white-matter cells (default: removed)")
    ap.add_argument("--n_map_boot", type=int, default=200, help="joint bootstrap replicates for the genome maps")
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig6_spatial"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D, X, mgenes = load_merfish(args.keep_wm)
    run = Runs(args.root, args.run)
    if not run.cls:
        sys.exit(f"no {args.root}/<class>/{args.run}/path_curves.npz: run 10_replicates.py first")
    subclasses = sorted(set(D.subclass.dropna()) & set(run.subclass_index()))
    missing = sorted(set(D.subclass.dropna()) - set(subclasses))
    log(f"MERFISH: {len(D):,} cells with depth, {D.donor.nunique()} donors; subclasses with ProgVI curves "
        f"{len(subclasses)} (not in snRNA: {missing}); classes in run {args.run}: {list(run.cls)}")
    donors = sorted(D.donor.unique())
    Td = donor_table(D).reindex(donors)
    T = Td[args.axis].to_numpy(float) if args.axis in Td else None
    # tau per donor and class, for the donor's own position on each class's path
    qidx = {}
    for cls, e in run.cls.items():
        tau = e["tau"]
        qi = np.full(len(donors), -1)
        if tau is not None:
            tau.index = tau.index.astype(str)
            tt = tau.reindex(donors)[["tau_A", "tau_T"]].to_numpy(float)
            ok = np.isfinite(tt).all(1)
            d2 = ((tt[ok, None, :] - e["path"][None]) ** 2).sum(-1)
            qi[ok] = d2.argmin(1)
            if args.axis in ("tauA", "tauT") and T is None:
                pass
        qidx[cls] = qi
        log(f"  {cls}: {int((qi >= 0).sum())} MERFISH donors placed on the ProgVI path (median q "
            f"{np.median(e['q'][qi[qi >= 0]]) if (qi >= 0).any() else float('nan'):.2f})")
    if args.axis in ("tauA", "tauT"):
        col = "tau_A" if args.axis == "tauA" else "tau_T"
        T = np.nanmean(np.column_stack([e["tau"].reindex(donors)[col].to_numpy(float) for e in run.cls.values()
                                        if e["tau"] is not None]), 1)
    tst = np.nanmean(np.column_stack([e["tau"].reindex(donors)[["tau_A_stage", "tau_T_stage"]].to_numpy(float).mean(1)
                                      for e in run.cls.values() if e["tau"] is not None
                                      and {"tau_A_stage", "tau_T_stage"} <= set(e["tau"].columns)]), 1) \
        if any(e["tau"] is not None and "tau_A_stage" in e["tau"] for e in run.cls.values()) else np.full(len(donors), np.nan)
    Z = np.column_stack([zs(Td[c]) for c in args.covs]) if args.covs else np.zeros((len(donors), 0))

    share, valid, pooled = composition(D, donors, subclasses, args.min_bin_cells)
    rare = pooled < args.min_comp_cells
    log(f"composition: (depth bin, subclass) pairs held fixed as rare (< {args.min_comp_cells} cells over all donors): "
        f"{int(rare.sum())} of {rare.size}; subclasses rare in every bin: "
        f"{[k for k, r in zip(subclasses, rare.all(0)) if r]}")

    # ================================================================== 1  validation on the panel
    pg = [g for g in mgenes if not g.startswith("Blank")]
    snr_genes = set().union(*[set(e["genes"]) for e in run.cls.values()])
    pg = [g for g in pg if g in snr_genes]
    MU = mu_table(run, subclasses, pg)
    # coverage: share of the gene's MERFISH signal carried by subclasses that have a ProgVI curve for it
    Fq = build_f(run, subclasses, pg, qidx)                                         # D x K x G
    have = np.isfinite(Fq).any(0) & np.isfinite(MU)                                 # K x G
    gidx = [mgenes.index(g) for g in pg]
    Ylin = np.expm1(X[:, gidx].astype(np.float32))
    ki = {k: i for i, k in enumerate(subclasses)}
    kk = D.subclass.map(ki)
    tot = Ylin.sum(0)
    carried = np.zeros(len(pg))
    for k, i in ki.items():
        m = (kk == i).to_numpy()
        carried += np.where(have[i], Ylin[m].sum(0), 0)
    cover = carried / np.maximum(tot, 1e-9)
    keep = cover >= args.min_coverage
    log(f"panel genes in snRNA: {len(pg)}; with >= {args.min_coverage:.0%} of their MERFISH signal in subclasses "
        f"with a ProgVI curve: {int(keep.sum())}")
    pg = [g for g, k_ in zip(pg, keep) if k_]
    MU, Fq, gidx, cover = MU[:, keep], Fq[:, :, keep], [i for i, k_ in zip(gidx, keep) if k_], cover[keep]
    MU0 = np.nan_to_num(MU)
    F0 = np.nan_to_num(Fq)
    Fc = F0 - np.nanmean(F0, 0, keepdims=True)
    GATEv, gfound = gate_table(run, subclasses, pg, args.f_gate)
    if not gfound:
        log("WARNING: no q_prog in the gene tables: expression gate off")
    log(f"expression gate (q_prog <= {args.f_gate:g}): {int((GATEv & have[:, keep]).sum())} of "
        f"{int(have[:, keep].sum())} (subclass, panel gene) pairs keep their ProgVI change")
    LIN = np.nan_to_num(lin_slope_table(run, subclasses, pg))
    Flin = LIN[None] * (np.nan_to_num(tst) - np.nanmean(tst))[:, None, None]

    def predicted(Fd):
        E = np.einsum("djk,dkg->djg", share, MU0[None] * np.exp(Fd))
        L = np.log(E + 1e-3 * np.nanmean(E))
        return slope_on_depth(np.moveaxis(L, 1, -1), np.repeat(valid[:, None, :], len(pg), 1))      # D x G

    preds = {"comp": predicted(np.zeros_like(Fc)), "full": predicted(Fc), "full_gated": predicted(Fc * GATEv[None]),
             "linear": predicted(Flin)}
    b, se = measured_gradients(D, X, gidx, donors, args.min_bin_cells)
    BM = betas_measured(b, se, T, Z, args.min_donors)
    V = pd.DataFrame({"gene": pg, "coverage": cover, "beta_measured": BM[:, 0], "p_measured": BM[:, 1],
                      "n_donors": np.isfinite(b).sum(0)})
    for name, bh_ in preds.items():
        V[f"beta_{name}"] = betas_predicted(bh_, T, Z)
        V[f"gradient_{name}_mean"] = np.nanmean(bh_, 0)
    V["gradient_measured_mean"] = np.nanmean(b, 0)
    V = V[np.isfinite(V.beta_measured)].reset_index(drop=True)
    V.to_csv(os.path.join(args.out, "validation.csv"), index=False)
    log(f"validation genes with a measured beta: {len(V)}; measured beta p < 0.05: {int((V.p_measured < 0.05).sum())}")

    # baseline agreement of the static depth pattern (sanity: composition x mu must reproduce MERFISH gradients)
    rs_static = stats.spearmanr(V.gradient_measured_mean, V.gradient_comp_mean)[0]
    log(f"sanity: static depth gradients, measured vs composition x snRNA level: Spearman {rs_static:.2f}")

    # permutation null: T shuffled across donors on the measured side
    keepi = np.array([pg.index(g) for g in V.gene])
    rng = np.random.default_rng(1)
    names = list(preds)
    rho = {n: stats.spearmanr(V.beta_measured, V[f"beta_{n}"], nan_policy="omit")[0] for n in names}
    null = {n: np.zeros(args.n_perm) for n in names}
    for i in range(args.n_perm):
        Tp = T[rng.permutation(len(T))]
        bm = betas_measured(b[:, keepi], se[:, keepi], Tp, Z, args.min_donors)[:, 0]
        for n in names:
            null[n][i] = stats.spearmanr(bm, V[f"beta_{n}"], nan_policy="omit")[0]
        if (i + 1) % 100 == 0:
            log(f"  permutation {i + 1}/{args.n_perm}")
    bt = {n: np.zeros(args.n_boot) for n in names}
    for i in range(args.n_boot):
        ix = rng.integers(0, len(V), len(V))
        for n in names:
            bt[n][i] = stats.spearmanr(V.beta_measured.to_numpy()[ix], V[f"beta_{n}"].to_numpy()[ix], nan_policy="omit")[0]
    rows = []
    for n in names:
        sig = V.p_measured < 0.05
        rows.append({"model": n, "spearman_beta": rho[n], "p_perm": (1 + (null[n] >= rho[n]).sum()) / (1 + args.n_perm),
                     "ci_lo": np.nanpercentile(bt[n], 2.5), "ci_hi": np.nanpercentile(bt[n], 97.5),
                     "sign_agree_measured_p<0.05": float((np.sign(V.beta_measured[sig]) == np.sign(V[f"beta_{n}"][sig])).mean())
                     if sig.any() else np.nan, "n_sig": int(sig.sum())})
    for a_, b_ in (("full", "comp"), ("full_gated", "comp"), ("full", "linear")):
        d = bt[a_] - bt[b_]
        rows.append({"model": f"{a_} - {b_}", "spearman_beta": rho[a_] - rho[b_], "p_perm": np.nan,
                     "ci_lo": np.nanpercentile(d, 2.5), "ci_hi": np.nanpercentile(d, 97.5),
                     "P(diff > 0)": float((d > 0).mean())})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(args.out, "validation_summary.csv"), index=False)
    log("validation: Spearman(measured beta, predicted beta) across panel genes; null = T permuted across donors\n" +
        S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ================================================================== 2  genome-wide maps
    ggenes = sorted(snr_genes)
    MUg = mu_table(run, subclasses, ggenes)
    okg = np.nanmax(np.nan_to_num(MUg), 0) >= args.min_cpm
    ggenes = [g for g, o in zip(ggenes, okg) if o]
    MUg = np.nan_to_num(MUg[:, okg])
    q = next(iter(run.cls.values()))["q"]
    i_early, i_late = int(np.argmin(np.abs(q - 0.1))), int(np.argmin(np.abs(q - 0.9)))
    # composition at the matching quantiles of T: per (bin, subclass) linear fit across donors, rare pairs fixed
    tq = np.nanpercentile(T, [10, 90])
    nd = len(donors)
    S_e, S_l = comp_fit(share, valid, pooled, T, tq, np.arange(nd), args.min_donors, args.min_comp_cells)
    GATEg, _ = gate_table(run, subclasses, ggenes, args.f_gate)

    def fpair(runx):
        Fe = np.nan_to_num(build_f(runx, subclasses, ggenes, i_early)) * GATEg
        Fl = np.nan_to_num(build_f(runx, subclasses, ggenes, i_late)) * GATEg
        return Fe, Fl

    def maps(Fe, Fl, Se, Sl):
        prof = lambda S_, F_: np.log(S_ @ (MUg * np.exp(F_)) + 1e-3)        # NB x G
        return {"early": prof(Se, Fe), "late": prof(Sl, Fl), "comp": prof(Sl, Fe), "expr": prof(Se, Fl)}

    allv = np.ones((len(ggenes), NB), bool)

    def summary(P_):
        grad = {k: slope_on_depth(v.T, allv) for k, v in P_.items()}
        dsup = (P_["late"] - P_["early"])[SUP].mean(0)
        ddeep = (P_["late"] - P_["early"])[DEEP].mean(0)
        dc, de = grad["comp"] - grad["early"], grad["expr"] - grad["early"]
        tot_ = np.abs(dc) + np.abs(de)
        return dsup, ddeep, grad, dc, de, np.abs(dc) / np.where(tot_ > 0, tot_, np.nan)

    Fe0, Fl0 = fpair(run)
    P = maps(Fe0, Fl0, S_e, S_l)
    dsup, ddeep, grad, dc, de, shc = summary(P)
    contrib = S_e.mean(0)[:, None] * MUg                                        # K x G tissue contribution
    G = pd.DataFrame({"gene": ggenes, "annotated": [not UNANNOTATED.match(g) for g in ggenes], "max_cpm": MUg.max(0),
                      "d_superficial": dsup, "d_deep": ddeep, "d_deep_minus_sup": ddeep - dsup,
                      "gradient_early": grad["early"], "d_gradient_full": grad["late"] - grad["early"],
                      "d_gradient_comp_only": dc, "d_gradient_expr_only": de, "share_composition": shc,
                      "carrier_subclass": [subclasses[i] for i in contrib.argmax(0)],
                      "carrier_share": contrib.max(0) / np.maximum(contrib.sum(0), 1e-12),
                      "max_cpm_subclass": [subclasses[i] for i in MUg.argmax(0)],
                      "n_gated_pairs": GATEg.sum(0)})

    def pat(r):
        if abs(r.d_deep_minus_sup) < 0.05:
            return "uniform"
        mean = (r.d_superficial + r.d_deep) / 2
        if mean < 0:
            return "superficial-dominant decline" if r.d_superficial < r.d_deep else "deep-dominant decline"
        return "superficial-dominant increase" if r.d_superficial > r.d_deep else "deep-dominant increase"
    G["pattern"] = [pat(r) for r in G.itertuples()]
    G["driver"] = np.where(G.pattern == "uniform", "", np.where(G.share_composition >= 0.5, "cell loss", "expression"))

    # joint bootstrap: MERFISH donors (composition fit) x ProgVI donor-bootstrap runs
    boots = sorted({os.path.basename(p) for p in glob.glob(os.path.join(args.root, "*", "boot*"))},
                   key=lambda t: int("".join(ch for ch in t if ch.isdigit()) or 0))
    FF = []
    for tag in boots:
        rb = Runs(args.root, tag)
        if rb.ok:
            FF.append(fpair(rb))
    if len(FF) < 10:
        log(f"only {len(FF)} complete ProgVI bootstrap runs (< 10): intervals cover the MERFISH composition only")
        FF_use = [(Fe0, Fl0)]
    else:
        FF_use = FF
    rngm = np.random.default_rng(7)
    Bd, Bshc = np.zeros((args.n_map_boot, len(ggenes))), np.zeros((args.n_map_boot, len(ggenes)))
    CB = np.zeros((args.n_map_boot, NB, len(subclasses)))
    for i in range(args.n_map_boot):
        idx = rngm.integers(0, nd, nd)
        Se_b, Sl_b = comp_fit(share, valid, pooled, T, tq, idx, args.min_donors, args.min_comp_cells)
        Fe_b, Fl_b = FF_use[i % len(FF_use)]
        ds_b, dd_b, _, _, _, sh_b = summary(maps(Fe_b, Fl_b, Se_b, Sl_b))
        Bd[i], Bshc[i] = dd_b - ds_b, sh_b
        CB[i] = Sl_b - Se_b
    G["ci_lo"], G["ci_hi"] = np.nanpercentile(Bd, 2.5, 0), np.nanpercentile(Bd, 97.5, 0)
    G["layer_specific"] = ((G.ci_lo > 0) | (G.ci_hi < 0)) & (G.pattern != "uniform")
    pt_cl = (G.driver == "cell loss").to_numpy()
    G["driver_stability"] = np.where(pt_cl, (Bshc >= 0.5).mean(0), (Bshc < 0.5).mean(0))
    G.loc[G.driver == "", "driver_stability"] = np.nan
    log(f"intervals: {args.n_map_boot} joint resamples (MERFISH donors x {len(FF_use)} ProgVI run(s)); "
        f"layer-specific genes (non-uniform, deep-vs-superficial interval excludes 0): {int(G.layer_specific.sum())} of {len(G)}")
    # composition change by depth (the tissue-level driver): late - early share, joint-bootstrap intervals
    Cd = S_l - S_e
    CC = pd.DataFrame([{"subclass": k, "bin": j, "depth_centre": CENTRES[j], "share_early": S_e[j, i],
                        "share_late": S_l[j, i], "diff": Cd[j, i], "ci_lo": np.percentile(CB[:, j, i], 2.5),
                        "ci_hi": np.percentile(CB[:, j, i], 97.5), "cells_all_donors": int(pooled[j, i]),
                        "held_fixed_rare": bool(rare[j, i])} for i, k in enumerate(subclasses) for j in range(NB)])
    CC["excludes_0"] = (CC.ci_lo > 0) | (CC.ci_hi < 0)
    CC.to_csv(os.path.join(args.out, "composition_change.csv"), index=False)
    agg = CC.assign(sup=CC.depth_centre < 0.4, deep=CC.depth_centre > 0.6)
    tab = pd.DataFrame({"superficial_pp": agg[agg.sup].groupby("subclass")["diff"].sum() * 100 / SUP.sum(),
                        "deep_pp": agg[agg.deep].groupby("subclass")["diff"].sum() * 100 / DEEP.sum(),
                        "bins_excluding_0": CC.groupby("subclass").excludes_0.sum()})
    tab = tab.reindex(tab[["superficial_pp", "deep_pp"]].abs().max(1).sort_values(ascending=False).index)
    log(f"composition change early -> late (T P10 -> P90), mean share change in percentage points; "
        f"{int(CC.excludes_0.sum())} of {len(CC)} (bin, subclass) intervals exclude 0:\n" +
        tab.head(14).to_string(float_format=lambda v: f"{v:+.2f}"))
    G = G.reindex(G.d_deep_minus_sup.abs().sort_values(ascending=False).index)
    G.to_csv(os.path.join(args.out, "genome_maps.csv"), index=False)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "genome_maps.npz"), genes=np.array(ggenes), centres=CENTRES,
                        **{k: v.astype(np.float32) for k, v in P.items()})
    L = G[G.layer_specific]
    log(f"genome-wide maps: {len(G):,} genes (max snRNA cpm >= {args.min_cpm:g}; expression gate q_prog <= "
        f"{args.f_gate:g}: {int((G.n_gated_pairs > 0).sum())} genes with >= 1 significant subclass)\n"
        f"  all genes, patterns {G.pattern.value_counts().to_dict()}\n"
        f"  layer-specific ({len(L)}), patterns {L.pattern.value_counts().to_dict()}\n"
        f"  layer-specific, drivers {L.driver.value_counts().to_dict()}; stable driver (>= 80% of resamples): "
        f"{L[L.driver_stability >= 0.8].driver.value_counts().to_dict()}")
    log("NOTE: 'cell loss' genes change at tissue level because the cell types around them are lost or gained "
        "(a superficial increase can simply mean the superficial neurons are gone); 'expression' genes change "
        "because their own cell types change expression (significant snRNA changes only).")
    cols_ = ["gene", "carrier_subclass", "carrier_share", "d_superficial", "d_deep", "d_gradient_comp_only",
             "d_gradient_expr_only", "ci_lo", "ci_hi", "driver_stability", "pattern"]
    for drv in ("expression", "cell loss"):
        sub = L[(L.driver == drv) & L.annotated & (L.driver_stability >= 0.8)]
        log(f"\ntop {drv}-driven layer-specific annotated genes, stable driver (n = {len(sub)}):\n" +
            sub.head(args.top)[cols_].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    plots(V, S, null, rho, G, P, ggenes, args)
    plot_composition(CC, subclasses, args)
    log(f"done -> {args.out}")


# ----------------------------------------------------------------------------- figures
def plots(V, S, null, rho, G, P, ggenes, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["comp", "full", "full_gated", "linear"]
    lab = {"comp": "cell loss only", "full": "cell loss + ProgVI", "full_gated": "cell loss + ProgVI (q_prog gated)",
           "linear": "cell loss + linear snRNA slope"}
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4), sharey=True)
    for a, n in zip(axs, names):
        sig = V.p_measured < 0.05
        a.scatter(V[f"beta_{n}"], V.beta_measured, s=10, color="#bfc9ca")
        a.scatter(V.loc[sig, f"beta_{n}"], V.loc[sig, "beta_measured"], s=14, color="#c0392b", label="measured p < 0.05")
        a.axhline(0, color="grey", lw=0.5)
        a.axvline(0, color="grey", lw=0.5)
        r = S[S.model == n].iloc[0]
        a.set_title(f"{lab[n]}\nSpearman {r.spearman_beta:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}], perm p {r.p_perm:.3g}", fontsize=9)
        a.set_xlabel("predicted change of depth gradient per unit T")
    axs[0].set_ylabel("measured change of depth gradient (MERFISH)")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Fig. 6a  do snRNA trajectories predict MERFISH depth-gradient changes? ({len(V)} panel genes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6a_validation.png"), dpi=180)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 3.6))
    for n, c in zip(names, ["#7f8c8d", "#c0392b", "#8e44ad", "#d68910"]):
        a.hist(null[n], bins=30, alpha=0.4, color=c, label=f"{lab[n]} (null)")
        a.axvline(rho[n], color=c, lw=2)
    a.set_xlabel("Spearman(measured, predicted)")
    a.legend(frameon=False, fontsize=7)
    a.set_title("Fig. 6b  permutation null (T shuffled across donors) vs observed", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6b_null.png"), dpi=180)
    plt.close(fig)

    pats = ["superficial-dominant decline", "deep-dominant decline", "superficial-dominant increase",
            "deep-dominant increase", "uniform"]
    cols = dict(zip(pats, ["#2471a3", "#85c1e9", "#c0392b", "#f1948a", "#d5d8dc"]))
    fig, a = plt.subplots(figsize=(6.2, 5.4))
    for p_ in pats:
        m = G.pattern == p_
        a.scatter(G.loc[m, "d_superficial"], G.loc[m, "d_deep"], s=5, color=cols[p_], label=f"{p_} ({int(m.sum())})")
    if G.layer_specific.any():
        m = G.layer_specific
        a.scatter(G.loc[m, "d_superficial"], G.loc[m, "d_deep"], s=14, facecolor="none", edgecolor="k", lw=0.6,
                  label="interval excludes 0")
    lim = np.nanpercentile(np.abs(G[["d_superficial", "d_deep"]].to_numpy()), 99.5)
    a.plot([-lim, lim], [-lim, lim], color="grey", lw=0.8)
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_xlabel("change in the superficial cortex (depth < 0.4), log")
    a.set_ylabel("change in the deep cortex (depth > 0.6), log")
    a.legend(frameon=False, fontsize=6.5)
    a.set_title("Fig. 6c  genome-wide: early -> late change by cortical depth", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6c_genome.png"), dpi=180)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 3.6))
    top = G[G.layer_specific]
    a.hist(top.share_composition.dropna(), bins=20, color="#5d6d7e")
    a.set_xlabel("share of the gradient change explained by cell loss (vs expression change)")
    a.set_ylabel("genes")
    a.set_title(f"Fig. 6d  decomposition, layer-specific genes (n={len(top)})", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6d_decomposition.png"), dpi=180)
    plt.close(fig)

    half = max(1, args.top // 2)
    Ls = G[G.layer_specific & G.annotated & (G.driver_stability >= 0.8)]
    show = pd.concat([Ls[Ls.driver == "expression"].head(half), Ls[Ls.driver == "cell loss"].head(half)])
    if not len(show):
        return
    nc = 4
    nr = int(np.ceil(len(show) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.4 * nc, 2.7 * nr), squeeze=False)
    for a in axs.ravel()[len(show):]:
        a.axis("off")
    gi = {g: i for i, g in enumerate(ggenes)}
    for a, r in zip(axs.ravel(), show.itertuples()):
        j = gi[r.gene]
        a.plot(CENTRES, P["early"][:, j] - P["early"][:, j].mean(), color="#1f618d", label="early")
        a.plot(CENTRES, P["late"][:, j] - P["early"][:, j].mean(), color="#c0392b", label="late")
        a.plot(CENTRES, P["comp"][:, j] - P["early"][:, j].mean(), color="#c0392b", ls="--", lw=0.8, label="late, cell loss only")
        a.set_title(f"{r.gene} ({r.carrier_subclass}) | {r.driver}\n{r.pattern}", fontsize=8)
        a.set_xlabel("normalised depth (pia -> WM)", fontsize=7)
    axs.ravel()[0].legend(fontsize=6, frameon=False)
    axs.ravel()[0].set_ylabel("log expression (tissue), centred", fontsize=7)
    fig.suptitle("Fig. 6e  predicted tissue depth profiles, early vs late disease: expression-driven (top rows) "
                 "and cell-loss-driven (bottom rows) genes", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6e_top_profiles.png"), dpi=180)
    plt.close(fig)


def plot_composition(CC, subclasses, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = CC.pivot(index="subclass", columns="bin", values="diff").reindex(subclasses) * 100
    E = CC.pivot(index="subclass", columns="bin", values="excludes_0").reindex(subclasses)
    H = CC.pivot(index="subclass", columns="bin", values="held_fixed_rare").reindex(subclasses)
    order = M.abs().max(1).sort_values(ascending=False).index
    M, E, H = M.loc[order], E.loc[order], H.loc[order]
    v = np.nanpercentile(np.abs(M.to_numpy()), 99) or 1.0
    fig, a = plt.subplots(figsize=(7.5, 0.32 * len(M) + 1.6))
    im = a.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    for (r, c), e in np.ndenumerate(E.to_numpy()):
        if e:
            a.text(c, r, "*", ha="center", va="center", fontsize=8)
        elif H.to_numpy()[r, c]:
            a.text(c, r, ".", ha="center", va="center", fontsize=8, color="grey")
    a.set_yticks(range(len(M)))
    a.set_yticklabels(M.index, fontsize=7)
    a.set_xticks(range(NB))
    a.set_xticklabels([f"{c:.2f}" for c in CENTRES], fontsize=7)
    a.set_xlabel("normalised depth (pia -> white matter)")
    fig.colorbar(im, ax=a, label="share change, late - early (percentage points)")
    a.set_title("Fig. 6f  cell composition change by cortical depth (* interval excludes 0; . rare, held fixed)",
                fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6f_composition.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

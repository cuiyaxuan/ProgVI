#!/usr/bin/env python
"""
Step 16 v2 (CPU, ~5-15 min): measured spatiotemporal interaction genes in MERFISH (paper R5 / Fig. 5).
Reads the cache of 15_merfish_audit.py and the seed-0 snRNA gene tables of 10_replicates.py; no model needed.

Two-stage, donor-level test (cells are never replicates):
  stage 1  within each donor d, subclass k, every panel gene g:
               y_cell = section intercept + b_dkg * u_cell + c1 log(genes detected) + c2 log(cell volume) + e
           y = ln(spots per 10k + 1); u = depth rescaled to the subclass's OWN range (10th -> 90th percentile = 0 -> 1),
           so b = deep minus superficial across the subclass's span. A donor's overall level (MERSCOPE run, section
           quality) drops out of b; the two cell covariates absorb segmentation / detection changing with depth.
  stage 2  across donors, per (k, g): random-effects meta-regression (Knapp-Hartung)
               b_dkg = a + beta * T_d + age + sex,  weights 1 / (se^2 + tau^2)
           T = disease time: CPS (primary; same tissue), tau_A, tau_T (ProgVI seed 0), Braak (sensitivity).

What v2 changes (after the v1 run on 2026-11-27: 0 pairs at q <= 0.1, blank probes and neuronal genes in glia
among the top hits, one permutation with 91 "discoveries"):
  1  Blank probes are never tested as genes; they are the NEGATIVE CONTROL (their p-values should be uniform).
  2  Only (subclass, gene) pairs EXPRESSED in that subclass in snRNA (seed-0 cpm >= --min_cpm) are tested:
     a neuronal gene in glia is segmentation spill-over, not biology.
  3  Cell covariates (genes detected, volume) in stage 1.
  4  Pre-specified hypothesis sets, each with its own multiple testing:
       primary   genes that change with disease in snRNA (q_prog <= 0.1): is their change depth-dependent?
       explore   snRNA p_prog < 0.001
       panel     every expressed pair (exploratory screen)
     The filter comes from snRNA, independent of the MERFISH noise, so the test inside a set stays valid.
  5  Empirical FDR from permutations: T is permuted across donors (the same permutation for every pair, so the
     correlation between genes is kept) --n_perm times; q_emp = permuted / real discoveries at each threshold.
     Pairs are called at q_emp <= --q. Parametric BH (q_set) is reported next to it.
  6  Positive control: the share of each subclass (overall and per layer) vs T. SEA-AD reported losses of SST
     interneurons and superficial IT neurons; if those are not found, a "no interaction" result means low power.

Patterns (called pairs): gradient at early (P10 of T) vs late (P90) donors + the direction of the gene's overall
change from snRNA (MERFISH levels are not comparable between donors):
  sign flips -> reversal; snRNA down + gradient rises -> superficial-dominant decline; down + falls -> deep-dominant
  decline; up + rises -> deep-dominant increase; up + falls -> superficial-dominant increase.
  "superficial" / "deep" = upper / lower part of THAT subclass's depth range.

Outputs: figures/fig5_merfish/
  interaction.csv     per tested (subclass, gene): sets, gradients, beta / p per axis, q_set, q_emp, p_perm,
                      attribution (stage-derived tau), pattern
  blank_control.csv   the same test on blank probes
  composition.csv     subclass shares (overall + per layer) vs T: positive control
  fdr_curve.csv       real vs permuted discoveries by p threshold, per set
  fig5a_counts.png  fig5b_profiles.png  fig5c_gradients.png  fig5d_composition.png  fig5e_calibration.png
cache/merfish_gradients.npz   stage-1 gradients + per-donor depth profiles (reused by R6 validation)

Usage:
  python 16_merfish_interaction.py
  python 16_merfish_interaction.py --axis tauT --n_perm 500 --min_cpm 20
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

T0 = time.time()
warnings.filterwarnings("ignore", category=RuntimeWarning)          # all-nan bins / donors without cells
AXES = {"cps": "CPS (MTG, same tissue)", "tauA": "tau_A (ProgVI)", "tauT": "tau_T (ProgVI)", "braak": "Braak stage"}
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
SETS = ["primary", "explore", "panel"]
N_BINS = 6
LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    m = np.isfinite(p)
    if m.sum():
        o = np.argsort(p[m])
        r = p[m][o] * m.sum() / np.arange(1, m.sum() + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(m.sum())
        qq[o] = np.minimum(r, 1)
        q[m] = qq
    return q


def stage_num(s, prefix):
    s = str(s).replace(prefix, "").strip()
    if s in ROMAN:
        return ROMAN[s]
    try:
        return float(s)
    except ValueError:
        return np.nan


def zs(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 0 else 1.0)


# ----------------------------------------------------------------------------- inputs
def load_cache():
    ob = os.path.join(C.CACHE_DIR, "merfish_depth_obs.csv.gz")
    xb = os.path.join(C.CACHE_DIR, "merfish_depth_X.npz")
    if not (os.path.exists(ob) and os.path.exists(xb)):
        sys.exit("MERFISH cache missing: run 15_merfish_audit.py first")
    D = pd.read_csv(ob, low_memory=False)
    z = np.load(xb, allow_pickle=False)
    return D, z["X"], list(z["genes"].astype(str))


def donor_table(D):
    g = D.groupby("donor")
    T = pd.DataFrame({"cps": g.cps.first(), "braak": g.braak.first().map(lambda s: stage_num(s, "Braak")),
                      "thal": g.thal.first().map(lambda s: stage_num(s, "Thal")),
                      "age": g.age.first().astype(str).str.replace("+", "", regex=False).map(
                          lambda s: pd.to_numeric(s, errors="coerce")),
                      "male": (g.sex.first().astype(str) == "Male").astype(float)})
    fs = glob.glob(os.path.join(C.OUT_BASE, "replicates", "*", "seed0", "donor_tau.csv"))
    if fs:
        tau = pd.concat([pd.read_csv(f, index_col=0) for f in fs]).groupby(level=0).mean(numeric_only=True)
        tau.index = tau.index.astype(str)
        for src, dst in (("tau_A", "tauA"), ("tau_T", "tauT"), ("tau_A_stage", "tauA_stage"), ("tau_T_stage", "tauT_stage")):
            if src in tau:
                T[dst] = tau[src].reindex(T.index)
    return T


def snrna_table():
    """(celltype, gene) -> slope, p, q, cpm of the seed-0 donor-level tests (all classes)."""
    fs = glob.glob(os.path.join(C.OUT_BASE, "replicates", "*", "seed0", "gene_table.csv.gz"))
    if not fs:
        sys.exit("no replicates/*/seed0/gene_table.csv.gz: v2 needs the snRNA seed-0 runs (10_replicates.py)")
    keep = {"celltype", "gene", "lm_beta_prog", "p_prog", "q_prog", "cpm"}
    S = pd.concat([pd.read_csv(f, usecols=lambda c: c in keep) for f in fs], ignore_index=True)
    return S.drop_duplicates(["celltype", "gene"]).set_index(["celltype", "gene"])


# ----------------------------------------------------------------------------- stage 1
def stage1(D, X, genes, min_cells, min_detect, cell_covs=True):
    out = {}
    lg = np.log1p(pd.to_numeric(D.genes_detected, errors="coerce").to_numpy(float))
    lv = np.log(pd.to_numeric(D.volume, errors="coerce").to_numpy(float))
    for k in sorted(D.subclass.dropna().unique()):
        rows = np.where((D.subclass == k).to_numpy())[0]
        if len(rows) < 3 * min_cells:
            continue
        dep = D.depth.to_numpy(float)[rows]
        lo, hi = np.nanpercentile(dep, [10, 90])
        if hi - lo < 0.05:
            continue
        u = (dep - lo) / (hi - lo)
        Y = X[rows].astype(np.float32)
        detect = (Y > 0).mean(0)
        don, sec = D.donor.to_numpy()[rows], D.section.to_numpy()[rows]
        cg, cv = lg[rows], lv[rows]
        cg = np.where(np.isfinite(cg), cg, np.nanmedian(cg))
        cv = np.where(np.isfinite(cv), cv, np.nanmedian(cv))
        edges = np.linspace(np.nanpercentile(dep, 5), np.nanpercentile(dep, 95), N_BINS + 1)
        dons = sorted(pd.unique(don))
        B = np.full((len(dons), len(genes)), np.nan, np.float32)
        SE = np.full_like(B, np.nan)
        PROF = np.full((len(dons), N_BINS, len(genes)), np.nan, np.float32)
        for i, d in enumerate(dons):
            m = don == d
            n = int(m.sum())
            if n < min_cells or np.nanstd(u[m]) < 0.08:
                continue
            ud, yd, sd = u[m], Y[m], sec[m]
            cols = [(sd == s).astype(float) for s in pd.unique(sd)]
            if cell_covs:
                for c in (cg[m], cv[m]):
                    if np.std(c) > 0:
                        cols.append(zs(c))
            Xd = np.column_stack(cols + [ud])
            coef, _, rank, _ = np.linalg.lstsq(Xd, yd, rcond=None)
            if rank < Xd.shape[1] or n - Xd.shape[1] < 5:
                continue
            res = yd - Xd @ coef
            s2 = (res ** 2).sum(0) / (n - Xd.shape[1])
            se = np.sqrt(s2 * np.linalg.pinv(Xd.T @ Xd)[-1, -1])
            B[i] = coef[-1]
            SE[i] = np.where(se > 0, se, np.nan)
            bi = np.clip(np.digitize(dep[m], edges) - 1, 0, N_BINS - 1)
            prof = np.stack([yd[bi == j].mean(0) if (bi == j).sum() >= 3 else np.full(len(genes), np.nan)
                             for j in range(N_BINS)])
            PROF[i] = prof - np.nanmean(prof, 0, keepdims=True)              # donor's own level removed
        out[k] = {"donors": dons, "B": B, "SE": SE, "PROF": PROF, "detect": detect, "edges": edges,
                  "median_depth": float(np.nanmedian(dep))}
        log(f"  stage 1 {k:18s} cells {len(rows):7,}  donors with a gradient {int(np.isfinite(B[:, 0]).sum()):2d}")
    return out


# ----------------------------------------------------------------------------- stage 2
def meta_reg(b, se, Xc):
    """Random-effects meta-regression, Knapp-Hartung: coef, se, p (t, df n - p)."""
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


class Pairs:
    """The tested (subclass, gene-index) pairs, with their stage-1 data aligned to the donor table."""

    def __init__(self, S1, keys, Td, covs, min_donors):
        self.keys, self.items = [], []
        for k, j in keys:
            s = S1[k]
            tt = Td.reindex(s["donors"])
            Z = np.column_stack([zs(tt[c]) for c in covs]) if covs else np.zeros((len(tt), 0))
            b, se = s["B"][:, j].astype(float), s["SE"][:, j].astype(float)
            m = np.isfinite(b) & np.isfinite(se) & np.isfinite(Z).all(1)
            if m.sum() < min_donors:
                continue
            dons = np.array(s["donors"])[m]
            self.keys.append((k, j))
            self.items.append((dons, b[m], se[m], Z[m], Td.index.get_indexer(dons)))

    def fit(self, Td, axis, perm=None):
        """beta, se, p, b_early, b_late per pair for disease time `axis` (optionally permuted across donors)."""
        Tarr = Td[axis].to_numpy(float)
        if perm is not None:
            Tarr = Tarr[perm]
        Tarr = np.append(Tarr, np.nan)                                    # position -1 (donor not in table) -> nan
        out = np.full((len(self.items), 6), np.nan)
        for i, (dons, b, se, Z, pos) in enumerate(self.items):
            T = Tarr[pos]
            m = np.isfinite(T)
            if m.sum() < Z.shape[1] + 4:
                continue
            f = meta_reg(b[m], se[m], np.column_stack([np.ones(m.sum()), T[m], Z[m]]))
            if f is None:
                continue
            p10, p90 = np.percentile(T[m], [10, 90])
            out[i] = [f[0][1], f[1][1], f[2][1], f[0][0] + f[0][1] * p10, f[0][0] + f[0][1] * p90, m.sum()]
        return pd.DataFrame(out, columns=["beta", "beta_se", "p", "b_early", "b_late", "n_donors"])

    def dvg_attribution(self, Td):
        rows = []
        for dons, b, se, Z, _ in self.items:
            f = meta_reg(b, se, np.ones((len(b), 1)))
            r = {"mean_gradient": f[0][0] if f else np.nan, "p_dvg": f[2][0] if f else np.nan}
            if {"tauA_stage", "tauT_stage"} <= set(Td.columns):
                A2 = Td.reindex(dons)[["tauA_stage", "tauT_stage"]].to_numpy(float)
                m = np.isfinite(A2).all(1)
                fa = meta_reg(b[m], se[m], np.column_stack([np.ones(m.sum()), A2[m], Z[m]])) if m.sum() >= Z.shape[1] + 6 else None
                if fa:
                    r.update({"beta_A": fa[0][1], "p_A": fa[2][1], "beta_T": fa[0][2], "p_T": fa[2][2]})
            rows.append(r)
        return pd.DataFrame(rows)


def empirical_q(p_real, P_perm):
    """q_emp(i) = min over thresholds t >= p_i of mean_perm #(p <= t) / #(p_real <= t); p_perm per pair."""
    p_real = np.asarray(p_real, float)
    ok = np.isfinite(p_real)
    q = np.full(len(p_real), np.nan)
    pp = np.full(len(p_real), np.nan)
    if not ok.any():
        return q, pp, pd.DataFrame()
    pr = p_real[ok]
    Pp = P_perm[ok]
    nperm = Pp.shape[1]
    allp = np.sort(Pp[np.isfinite(Pp)])
    o = np.argsort(pr)
    ts = pr[o]
    R = np.arange(1, len(ts) + 1)
    V = np.searchsorted(allp, ts, side="right") / nperm
    fdr = np.minimum(1.0, V / R)
    qq = np.minimum.accumulate(fdr[::-1])[::-1]
    tmp = np.empty(len(pr))
    tmp[o] = qq
    q[ok] = tmp
    pp[ok] = (1 + (Pp <= pr[:, None]).sum(1)) / (1 + nperm)
    curve = pd.DataFrame({"threshold": [1e-4, 1e-3, 0.01, 0.05],
                          "real": [(pr <= t).sum() for t in (1e-4, 1e-3, 0.01, 0.05)],
                          "permuted_mean": [(Pp <= t).sum() / nperm for t in (1e-4, 1e-3, 0.01, 0.05)],
                          "expected_null": [t * len(pr) for t in (1e-4, 1e-3, 0.01, 0.05)]})
    return q, pp, curve


def pattern(be, bl, snd):
    if np.sign(be) != np.sign(bl) and min(abs(be), abs(bl)) >= 0.05:
        return "reversal"
    rise = bl > be
    if snd is None or not np.isfinite(snd):
        return "deep relatively up" if rise else "superficial relatively up"
    if snd < 0:
        return "superficial-dominant decline" if rise else "deep-dominant decline"
    return "deep-dominant increase" if rise else "superficial-dominant increase"


# ----------------------------------------------------------------------------- positive control: composition
def composition(D, Td, axis, covs, min_donors):
    rows = []
    groups = [("all layers", D)] + [(l, D[D.layer == l]) for l in LAYERS if (D.layer == l).any()]
    for lab, sub in groups:
        cnt = sub.groupby(["donor", "subclass"]).size().unstack(fill_value=0)
        share = cnt.div(cnt.sum(1), axis=0)
        tt = Td.reindex(share.index)
        T = tt[axis].to_numpy(float)
        Z = np.column_stack([zs(tt[c]) for c in covs]) if covs else np.zeros((len(T), 0))
        m = np.isfinite(T) & np.isfinite(Z).all(1)
        if m.sum() < min_donors:
            continue
        Xc = np.column_stack([np.ones(m.sum()), T[m], Z[m]])
        inv = np.linalg.pinv(Xc.T @ Xc)
        for k in share.columns:
            y = share[k].to_numpy(float)[m]
            if y.mean() < 0.002:
                continue
            coef = inv @ Xc.T @ y
            r = y - Xc @ coef
            dfree = m.sum() - Xc.shape[1]
            se = np.sqrt(r @ r / dfree * inv[1, 1])
            rows.append({"layer": lab, "subclass": k, "mean_share": y.mean(), "beta": coef[1],
                         "relative_change": coef[1] * (np.percentile(T[m], 90) - np.percentile(T[m], 10)) / y.mean(),
                         "p": 2 * stats.t.sf(abs(coef[1] / se), dfree) if se > 0 else np.nan})
    R = pd.DataFrame(rows)
    R["q"] = np.nan
    for lab in R.layer.unique():
        m = R.layer == lab
        R.loc[m, "q"] = bh(R.loc[m, "p"].to_numpy())
    return R


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="cps", choices=list(AXES), help="primary disease-time axis")
    ap.add_argument("--covs", nargs="*", default=["age", "male"])
    ap.add_argument("--min_cells", type=int, default=30)
    ap.add_argument("--min_donors", type=int, default=12)
    ap.add_argument("--min_detect", type=float, default=0.05)
    ap.add_argument("--min_cpm", type=float, default=10.0, help="snRNA cpm of the gene in that subclass")
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--no_cell_covs", action="store_true")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig5_merfish"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ax = args.axis
    D, X, genes = load_cache()
    Td = donor_table(D)
    SN = snrna_table()
    log(f"{len(D):,} cells with depth, {len(genes)} genes ({sum(g.startswith('Blank') for g in genes)} blank probes), "
        f"{len(Td)} donors; snRNA pairs {len(SN):,}")

    log("stage 1: within-donor depth gradients" + ("" if args.no_cell_covs else " (+ genes detected, cell volume)"))
    S1 = stage1(D, X, genes, args.min_cells, args.min_detect, not args.no_cell_covs)
    np.savez_compressed(os.path.join(C.CACHE_DIR, "merfish_gradients.npz"),
                        **{f"{k}|{f}": np.asarray(v) for k, s in S1.items() for f, v in s.items()
                           if f in ("donors", "B", "SE", "PROF", "edges", "detect")}, genes=np.array(genes))

    # ---------------------------------------------------------------- tested pairs and sets
    rows = []
    for k, s in S1.items():
        for j, g in enumerate(genes):
            if s["detect"][j] < args.min_detect:
                continue
            sn = SN.loc[(k, g)] if (k, g) in SN.index else None
            rows.append({"subclass": k, "gene": g, "gene_idx": j, "blank": g.startswith("Blank"),
                         "snRNA_cpm": sn["cpm"] if sn is not None and "cpm" in sn else np.nan,
                         "snRNA_slope": sn["lm_beta_prog"] if sn is not None else np.nan,
                         "snRNA_p": sn["p_prog"] if sn is not None else np.nan,
                         "snRNA_q": sn["q_prog"] if sn is not None else np.nan})
    U = pd.DataFrame(rows)
    U["expressed"] = U.snRNA_cpm >= args.min_cpm
    U["in_panel"] = ~U.blank & U.expressed
    U["in_primary"] = U.in_panel & (U.snRNA_q <= 0.1)
    U["in_explore"] = U.in_panel & (U.snRNA_p < 1e-3)
    log(f"pairs detected in MERFISH: {len(U):,}; blank {int(U.blank.sum())}; not expressed in snRNA (cpm < "
        f"{args.min_cpm:g}, likely spill-over) {int((~U.blank & ~U.expressed).sum()):,}; tested: panel "
        f"{int(U.in_panel.sum()):,}, primary (snRNA q_prog <= 0.1) {int(U.in_primary.sum())}, "
        f"explore (snRNA p_prog < 0.001) {int(U.in_explore.sum())}")

    test = U[U.in_panel | U.blank].reset_index(drop=True)
    PR = Pairs(S1, list(zip(test.subclass, test.gene_idx)), Td, args.covs, args.min_donors)
    keyset = {kj: i for i, kj in enumerate(PR.keys)}
    test = test[[(k, j) in keyset for k, j in zip(test.subclass, test.gene_idx)]].reset_index(drop=True)
    idx = np.array([keyset[(k, j)] for k, j in zip(test.subclass, test.gene_idx)])

    log("stage 2: across-donor meta-regression")
    base = PR.dvg_attribution(Td).iloc[idx].reset_index(drop=True)
    R = pd.concat([test, base], axis=1)
    for a in AXES:
        if a not in Td or Td[a].notna().sum() < args.min_donors:
            continue
        F = PR.fit(Td, a).iloc[idx].reset_index(drop=True)
        R = pd.concat([R, F.add_suffix(f"_{a}")], axis=1)

    log(f"permutations: {args.n_perm} x {AXES[ax]} shuffled across donors (same shuffle for all pairs)")
    rng = np.random.default_rng(1)
    Pm = np.full((len(PR.items), args.n_perm), np.nan)
    for b in range(args.n_perm):
        Pm[:, b] = PR.fit(Td, ax, perm=rng.permutation(len(Td))).p.to_numpy()
        if (b + 1) % 50 == 0:
            log(f"  {b + 1}/{args.n_perm}")
    Pm = Pm[idx]

    R["q_dvg"] = np.nan
    R.loc[R.in_panel, "q_dvg"] = bh(R.loc[R.in_panel, "p_dvg"].to_numpy())
    curves = []
    for st in SETS + ["blank"]:
        m = (R[f"in_{st}"] if st != "blank" else R.blank).to_numpy()
        R.loc[m, f"q_set_{st}"] = bh(R.loc[m, f"p_{ax}"].to_numpy())
        qe, pp, cv = empirical_q(R.loc[m, f"p_{ax}"].to_numpy(), Pm[m])
        R.loc[m, f"q_emp_{st}"] = qe
        R.loc[m, f"p_perm_{st}"] = pp
        if len(cv):
            curves.append(cv.assign(set=st, n_pairs=int(m.sum())))
    FC = pd.concat(curves, ignore_index=True)
    FC.to_csv(os.path.join(args.out, "fdr_curve.csv"), index=False)

    R["called_in"] = ""
    for st in SETS:
        c = R[f"q_emp_{st}"] <= args.q
        R.loc[c & (R.called_in == ""), "called_in"] = st
    called = R.called_in != ""
    sd = np.where(R.snRNA_p < 0.05, R.snRNA_slope, np.nan)
    R["pattern"] = ""
    R.loc[called, "pattern"] = [pattern(be, bl, s) for be, bl, s in
                                zip(R.loc[called, f"b_early_{ax}"], R.loc[called, f"b_late_{ax}"], sd[called.to_numpy()])]
    if {"p_A", "p_T"} <= set(R.columns):
        R["lead_axis"] = np.where(R.p_A.isna() | R.p_T.isna(), "", np.where(R.p_A < R.p_T, "A", "T"))
    R["median_depth"] = R.subclass.map({k: s["median_depth"] for k, s in S1.items()})
    blank = R[R.blank].copy()
    R = R[~R.blank].sort_values(f"p_{ax}")
    blank.drop(columns=["gene_idx"]).to_csv(os.path.join(args.out, "blank_control.csv"), index=False)
    R.drop(columns=["gene_idx", "blank"]).to_csv(os.path.join(args.out, "interaction.csv"), index=False)

    # ---------------------------------------------------------------- log
    log(f"DVG among tested panel pairs (q <= {args.q}): {int((R.q_dvg <= args.q).sum()):,} of {int(R.in_panel.sum()):,}")
    log(f"interaction with {AXES[ax]} -- empirical FDR from {args.n_perm} permutations:")
    for st in SETS + ["blank"]:
        c = FC[FC.set == st]
        if not len(c):
            continue
        n = int(c.n_pairs.iloc[0])
        sub = R[R[f"in_{st}"]] if st != "blank" else blank
        r01 = c[c.threshold == 0.01].iloc[0]
        log(f"  {st:8s} {n:5d} pairs | p<0.01 real {int(r01.real):4d} vs permuted {r01.permuted_mean:6.1f} "
            f"(null {r01.expected_null:5.1f}) | q_emp<={args.q}: {int((sub[f'q_emp_{st}'] <= args.q).sum()):3d} | "
            f"BH q<={args.q}: {int((sub[f'q_set_{st}'] <= args.q).sum()):3d}")
    if len(blank):
        ks = stats.kstest(blank[f"p_{ax}"].dropna(), "uniform")
        log(f"blank probes (negative control): {len(blank)} pairs, p<0.05 share {np.mean(blank[f'p_{ax}'] < 0.05):.3f} "
            f"(expected 0.05), KS vs uniform D={ks.statistic:.3f} p={ks.pvalue:.2g}")
    for a in AXES:
        if f"p_{a}" in R:
            prim = R[R.in_primary]
            log(f"  sensitivity, primary set, {AXES[a]:24s}: p<0.01 {int((prim[f'p_{a}'] < 0.01).sum()):3d}, "
                f"BH q<={args.q} {int((bh(prim[f'p_{a}'].to_numpy()) <= args.q).sum()):3d}")
    if called.any():
        cl = R[R.called_in != ""]
        log(f"called pairs: {len(cl)} ({cl.called_in.value_counts().to_dict()}); patterns {cl.pattern.value_counts().to_dict()}")
        if "lead_axis" in cl:
            log(f"attribution of called pairs (stage-derived tau): {cl.lead_axis.value_counts().to_dict()}")
    show = R[R.in_primary].head(15) if R.in_primary.any() else R.head(15)
    log(f"\ntop pairs of the {'primary' if R.in_primary.any() else 'panel'} set:\n" +
        show[["subclass", "gene", f"n_donors_{ax}", "mean_gradient", f"beta_{ax}", f"p_{ax}", f"p_perm_primary",
              f"q_emp_primary", f"b_early_{ax}", f"b_late_{ax}", "snRNA_slope", "pattern"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    Cp = composition(D, Td, ax, args.covs, args.min_donors)
    Cp.to_csv(os.path.join(args.out, "composition.csv"), index=False)
    allc = Cp[Cp.layer == "all layers"].sort_values("p")
    log("positive control, subclass share vs " + AXES[ax] + " (all layers; relative change P10 -> P90):\n" +
        allc.head(8)[["subclass", "mean_share", "relative_change", "p", "q"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for k in ("Sst", "L2/3 IT"):
        r = Cp[(Cp.subclass == k)].sort_values("p").head(3)
        if len(r):
            log(f"  {k}: " + "; ".join(f"{x.layer} rel {x.relative_change:+.2f} p {x.p:.2g}" for x in r.itertuples()))

    plots(R, blank, S1, Td, Cp, FC, genes, args)
    log(f"done -> {args.out}")


# ----------------------------------------------------------------------------- figures
def plots(R, blank, S1, Td, Cp, FC, genes, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax_name, q = args.axis, args.q
    order = sorted(S1, key=lambda k: S1[k]["median_depth"])
    pats = ["superficial-dominant decline", "deep-dominant decline", "superficial-dominant increase",
            "deep-dominant increase", "reversal", "deep relatively up", "superficial relatively up"]
    cols = dict(zip(pats, ["#2471a3", "#85c1e9", "#c0392b", "#f1948a", "#7d3c98", "#bfc9ca", "#7f8c8d"]))
    # a
    fig, axs = plt.subplots(1, 2, figsize=(13, 0.3 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))
    tested = R[R.in_panel].groupby("subclass").size().reindex(order).fillna(0)
    dv = R[R.q_dvg <= q].groupby("subclass").size().reindex(order).fillna(0)
    prim = R[R.in_primary].groupby("subclass").size().reindex(order).fillna(0)
    axs[0].barh(y, tested, color="#e5e8e8", label="tested (expressed, no blanks)")
    axs[0].barh(y, dv, color="#5d6d7e", label=f"DVG (q <= {q})")
    axs[0].scatter(prim, y, color="#c0392b", s=12, zorder=3, label="primary set (snRNA TVG)")
    axs[0].set_yticks(y, order, fontsize=8)
    axs[0].invert_yaxis()
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("depth-variable genes per subclass (ordered by depth)", fontsize=9)
    left = np.zeros(len(order))
    S = R[R.called_in != ""]
    for p_ in pats:
        v = S[S.pattern == p_].groupby("subclass").size().reindex(order).fillna(0).to_numpy()
        if v.sum():
            axs[1].barh(y, v, left=left, color=cols[p_], label=p_)
            left += v
    if len(S):
        axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_title(f"interaction genes, empirical FDR <= {q} ({AXES[ax_name]}); n = {len(S)}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig5a_counts.png"), dpi=180)
    plt.close(fig)

    top = (R[R.in_primary] if R.in_primary.any() else R).head(args.top)
    if len(top):
        nc = 4
        nr = int(np.ceil(len(top) / nc))
        for kind in ("profiles", "gradients"):
            fig, axs = plt.subplots(nr, nc, figsize=(3.5 * nc, 2.8 * nr), squeeze=False)
            for a in axs.ravel()[len(top):]:
                a.axis("off")
            for a, r in zip(axs.ravel(), top.itertuples()):
                s = S1[r.subclass]
                j = genes.index(r.gene)
                T = Td.reindex(s["donors"])[ax_name].to_numpy(float)
                qe = getattr(r, "q_emp_primary") if np.isfinite(getattr(r, "q_emp_primary")) else getattr(r, "q_emp_panel")
                if kind == "profiles":
                    cuts = np.nanpercentile(T, [100 / 3, 200 / 3])
                    mid = (s["edges"][:-1] + s["edges"][1:]) / 2
                    for lab, m, c in (("early", T <= cuts[0], "#1f618d"), ("middle", (T > cuts[0]) & (T <= cuts[1]), "#a6acaf"),
                                      ("late", T > cuts[1], "#c0392b")):
                        a.plot(mid, np.nanmean(s["PROF"][m, :, j], 0), color=c, marker="o", ms=3, label=f"{lab} (n={int(m.sum())})")
                    a.set_xlabel("normalised depth (pia -> WM)", fontsize=7)
                else:
                    b, se = s["B"][:, j], s["SE"][:, j]
                    m = np.isfinite(b) & np.isfinite(T)
                    a.errorbar(T[m], b[m], yerr=se[m], fmt="o", ms=3, color="k", ecolor="#bfc9ca", lw=0.8)
                    be, bl = getattr(r, f"b_early_{ax_name}"), getattr(r, f"b_late_{ax_name}")
                    p10, p90 = np.percentile(T[m], [10, 90])
                    xs = np.array([T[m].min(), T[m].max()])
                    a.plot(xs, be + (bl - be) / max(p90 - p10, 1e-9) * (xs - p10), color="#c0392b")
                    a.set_xlabel(AXES[ax_name], fontsize=7)
                a.axhline(0, color="grey", lw=0.5)
                a.set_title(f"{r.gene} | {r.subclass}\n{r.pattern or ''} p={getattr(r, f'p_{ax_name}'):.2g} q_emp={qe:.2g}", fontsize=8)
            if kind == "profiles":
                axs.ravel()[0].legend(fontsize=6, frameon=False)
                axs.ravel()[0].set_ylabel("expression, donor level removed", fontsize=7)
                title, fn = f"Fig. 5b  measured depth profiles by {AXES[ax_name]} tertile", "fig5b_profiles.png"
            else:
                axs.ravel()[0].set_ylabel("gradient b (deep - superficial)", fontsize=7)
                title, fn = "Fig. 5c  within-donor depth gradient vs disease time (line: meta-regression)", "fig5c_gradients.png"
            fig.suptitle(title + ("  [primary set: snRNA TVGs]" if R.in_primary.any() else ""), fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, fn), dpi=180)
            plt.close(fig)

    # d: composition (positive control)
    if len(Cp):
        M = Cp.pivot(index="subclass", columns="layer", values="relative_change").reindex(order)
        Q = Cp.pivot(index="subclass", columns="layer", values="q").reindex(order)
        colsL = [c for c in ["all layers"] + LAYERS if c in M.columns]
        M, Q = M[colsL], Q[colsL]
        fig, a = plt.subplots(figsize=(7, 0.3 * len(order) + 1.8))
        im = a.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for jj in range(M.shape[1]):
                if np.isfinite(Q.iat[i, jj]) and Q.iat[i, jj] <= q:
                    a.text(jj, i, "*", ha="center", va="center", fontsize=10)
        a.set_xticks(range(len(colsL)), colsL, fontsize=8)
        a.set_yticks(range(len(order)), order, fontsize=7)
        plt.colorbar(im, ax=a, label="relative change of share, P10 -> P90 of disease time")
        a.set_title(f"Fig. 5d  cell-type share vs {AXES[ax_name]} (* q <= {q}); positive control", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig5d_composition.png"), dpi=180)
        plt.close(fig)

    # e: calibration -- QQ of the sets and the blank probes, plus real vs permuted discoveries
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for st, c in (("panel", "#5d6d7e"), ("primary", "#c0392b"), ("explore", "#d68910")):
        p = R.loc[R[f"in_{st}"], f"p_{ax_name}"].dropna().sort_values().to_numpy()
        if len(p):
            e = (np.arange(1, len(p) + 1) - 0.5) / len(p)
            axs[0].plot(-np.log10(e), -np.log10(p), ".", ms=3, color=c, label=f"{st} (n={len(p)})")
    pb = blank[f"p_{ax_name}"].dropna().sort_values().to_numpy()
    if len(pb):
        e = (np.arange(1, len(pb) + 1) - 0.5) / len(pb)
        axs[0].plot(-np.log10(e), -np.log10(pb), "x", ms=4, color="k", label=f"blank probes (n={len(pb)})")
    lim = axs[0].get_xlim()[1]
    axs[0].plot([0, lim], [0, lim], color="grey", lw=0.8)
    axs[0].set_xlabel("expected -log10 p")
    axs[0].set_ylabel("observed -log10 p")
    axs[0].legend(frameon=False, fontsize=7)
    axs[0].set_title("QQ: tested sets and blank probes", fontsize=9)
    F = FC[FC.set.isin(SETS)]
    w = 0.25
    for i, st in enumerate(SETS):
        f = F[F.set == st]
        x = np.arange(len(f)) + (i - 1) * w
        axs[1].bar(x, f.real, w, label=f"{st} real", color={"panel": "#5d6d7e", "primary": "#c0392b", "explore": "#d68910"}[st])
        axs[1].scatter(x, f.permuted_mean, color="k", s=10, zorder=3)
    axs[1].set_xticks(range(4), [f"p<{t:g}" for t in (1e-4, 1e-3, 0.01, 0.05)])
    axs[1].set_yscale("symlog")
    axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_title("discoveries: real (bars) vs permuted mean (dots)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig5e_calibration.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

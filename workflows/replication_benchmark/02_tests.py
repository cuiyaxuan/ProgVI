#!/usr/bin/env python
"""
Step 2 (CPU, minutes): progression tests in SEA-AD with every method, and a neutral reference test in ROSMAP.

All pseudobulk methods use the SAME test and differ only in the donor variable x:
    log2 CPM ~ 1 + age + sex + quality + x          (donors with >= MIN_CELLS nuclei of the cell type)
    OLS per gene, limma empirical-Bayes variance moderation, moderated t, BH within class and method

SEA-AD methods (x)
  cell_casecontrol   cell-level Welch t-test, AD vs control nuclei (common practice; ignores donor structure)
  pb_casecontrol     pseudobulk, AD (1) vs control (0)
  pb_braak           Braak stage (0-6)
  pb_thal            Thal phase (0-5)
  pb_stagescore      mean of standardised Braak and Thal
  pb_cps             SEA-AD continuous pseudo-progression score (from quantitative neuropathology)
  progvi_tau         ProgVI disease time derived from the stages only, (tau_A + tau_T) / 2  (= the paper)
  progvi_tau_post    ProgVI posterior disease time (also uses expression; exploratory, reuses the data)
  progvi_tau_stagemean  progvi_tau with each donor set to the mean of its Braak stage (tau_T) and Thal phase (tau_A):
                     same learned spacing, CPS information within a stage removed
  progvi_tau_noCPS   stage-derived disease time of the models trained WITHOUT CPS (validation runs, seed 0):
                     a function of Braak and Thal only
  progvi_paper       the published ProgVI gene tables of seed 0 (read as they are; consistency check)
AD vs control: 'Overall AD neuropathological Change' High/Intermediate vs Not AD/Low if that column exists,
otherwise Braak >= 4 and Thal >= 3 vs the rest (logged).

ROSMAP reference (neutral; uses none of ProgVI's outputs)
  ref_stagescore     x = mean of standardised Braak and CERAD; covariates age, sex, quality, log number of
                     nuclei and mean log UMI of the cell type (sequencing depth)
  ref_braak          x = Braak only, same covariates

Outputs: tests/seaad_<method>.csv.gz, tests/rosmap_<ref>.csv.gz, tests/seaad_donors_used.csv
"""
import os
import re
import time

import numpy as np
import pandas as pd
from scipy import special, stats

import config as C

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ----------------------------------------------------------------------------- statistics
def trigamma_inverse(x, iters=50):
    y = 0.5 + 1.0 / x
    for _ in range(iters):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(np.abs(dif / y) < 1e-8):
            break
    return y


def squeeze_var(s2, df):
    """limma fitFDist + squeezeVar (Smyth 2004): returns posterior variances and prior df d0."""
    ok = np.isfinite(s2) & (s2 > 0)
    z = np.log(s2[ok])
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean, evar = e.mean(), e.var(ddof=1) - special.polygamma(1, df / 2)
    if evar > 0:
        d0 = 2 * trigamma_inverse(evar)
        s0 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s0 = np.inf, np.exp(emean)
    post = s2.copy()
    if np.isfinite(d0):
        post[ok] = (d0 * s0 + df * s2[ok]) / (d0 + df)
    else:
        post[ok] = s0
    return post, d0


def bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    q = p[ok]
    o = np.argsort(q)
    r = q[o] * len(q) / np.arange(1, len(q) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    res = np.empty_like(q)
    res[o] = np.minimum(r, 1)
    out[ok] = res
    return out


def zs(v):
    v = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)
    m = np.isfinite(v)
    v = np.where(m, v, np.nanmedian(v) if m.any() else 0.0)
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def pb_test(Y, lib, x, covs):
    """Y: donors x genes counts, lib: totals, x: variable of interest, covs: list of arrays.
    Returns beta (log2 per unit x), t, p, mean cpm."""
    L = np.log2((Y + 0.5) / (lib[:, None] + 1.0) * 1e6)
    X = np.column_stack([np.ones(len(x))] + list(covs) + [x])
    XtXi = np.linalg.pinv(X.T @ X)
    B = XtXi @ X.T @ L
    R = L - X @ B
    df = len(x) - np.linalg.matrix_rank(X)
    s2 = (R ** 2).sum(0) / df
    cpm = (Y / lib[:, None] * 1e6).mean(0)
    expressed = cpm >= C.MIN_CPM
    post = s2.copy()
    d0 = 0.0
    if expressed.sum() > 10:
        post_e, d0 = squeeze_var(s2[expressed], df)
        post[expressed] = post_e
    se = np.sqrt(post * XtXi[-1, -1])
    t = B[-1] / se
    dft = df + (d0 if np.isfinite(d0) else 1e6)
    p = 2 * stats.t.sf(np.abs(t), dft)
    return B[-1], t, p, cpm


# ----------------------------------------------------------------------------- inputs
def load_pb(name):
    z = np.load(os.path.join(C.PB_DIR, f"{name}.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def rosmap_type(cls, ct):
    return C.ROSMAP_TYPE.get(cls) or C.NONNEURONAL_MAP.get(ct)


def seaad_donor_table():
    d = pd.read_csv(C.SEAAD_DONORS, index_col=0)
    d.index = d.index.astype(str)
    c = C.SEAAD_COLS
    out = pd.DataFrame({k: pd.to_numeric(d[v], errors="coerce") if v in d else np.nan for k, v in c.items()},
                       index=d.index)
    adnc = [col for col in d.columns if re.search(r"ADNC|AD neuropathologic", str(col), re.I)]
    if adnc:
        v = d[adnc[0]].astype(str).str.lower()
        case = v.str.contains("high|intermediate")
        ctrl = v.str.contains("not|low")
        out["ad"] = np.where(case, 1.0, np.where(ctrl, 0.0, np.nan))
        log(f"AD vs control from column '{adnc[0]}': {int(case.sum())} AD, {int(ctrl.sum())} control")
    else:
        out["ad"] = ((out.braak >= 4) & (out.thal >= 3)).astype(float)
        log(f"no ADNC column: AD = Braak >= 4 and Thal >= 3 ({int(out.ad.sum())} AD, {int((out.ad == 0).sum())} control)")
    out["stagescore"] = (zs(out.braak) + zs(out.thal)) / 2
    out.loc[out.braak.isna() | out.thal.isna(), "stagescore"] = np.nan
    return out


def progvi_tau(cls):
    p = os.path.join(C.PROGVI_RUNS, cls, "seed0", "donor_tau.csv")
    t = pd.read_csv(p, index_col=0)
    t.index = t.index.astype(str)
    out = pd.DataFrame({"progvi_tau": (t.tau_A_stage + t.tau_T_stage) / 2,
                        "progvi_tau_post": (t.tau_A + t.tau_T) / 2}, index=t.index)
    # same spacing without the within-stage CPS information
    out["progvi_tau_stagemean"] = (t.groupby("Thal").tau_A_stage.transform("mean")
                                   + t.groupby("Braak").tau_T_stage.transform("mean")) / 2
    pn = os.path.join(C.PROGVI_NOCPS, cls, "donor_tau_noCPS_seed0.csv")
    if os.path.exists(pn):
        n = pd.read_csv(pn, index_col=0)
        n.index = n.index.astype(str)
        out["progvi_tau_noCPS"] = ((n.tau_A_stage + n.tau_T_stage) / 2).reindex(out.index)
    else:
        log(f"missing {pn}: progvi_tau_noCPS skipped")
        out["progvi_tau_noCPS"] = np.nan
    return out


# ----------------------------------------------------------------------------- SEA-AD
def run_seaad():
    D = seaad_donor_table()
    methods = ["pb_casecontrol", "pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "progvi_tau", "progvi_tau_post",
               "progvi_tau_stagemean", "progvi_tau_noCPS"]
    xcol = {"pb_casecontrol": "ad", "pb_braak": "braak", "pb_thal": "thal", "pb_stagescore": "stagescore",
            "pb_cps": "cps", "progvi_tau": "progvi_tau", "progvi_tau_post": "progvi_tau_post",
            "progvi_tau_stagemean": "progvi_tau_stagemean", "progvi_tau_noCPS": "progvi_tau_noCPS"}
    res = {m: [] for m in methods + ["cell_casecontrol", "progvi_paper"]}
    used = []
    for cls in C.CLASSES:
        pb = load_pb(f"seaad_{cls}")
        dn, cn, genes = pb["donors"].astype(str), pb["celltypes"].astype(str), pb["genes"].astype(str)
        T = progvi_tau(cls)
        Dc = D.reindex(dn).join(T, how="left")
        log(f"SEA-AD {cls}: {len(dn)} donors in counts, {int(Dc.braak.notna().sum())} in the donor table, "
            f"{int(Dc.progvi_tau.notna().sum())} with ProgVI disease time")
        part = {m: [] for m in res}
        for j, ct in enumerate(cn):
            rt = rosmap_type(cls, ct)
            if rt is None:
                log(f"  {ct}: no ROSMAP type, skipped")
                continue
            ncell = pb["n_cells"][:, j]
            for m in methods:
                x = Dc[xcol[m]].to_numpy(float)
                keep = (ncell >= C.MIN_CELLS) & np.isfinite(x) & Dc.age.notna().to_numpy()
                if keep.sum() < C.MIN_DONORS or np.nanstd(x[keep]) == 0:
                    continue
                Y = pb["counts"][keep, j].astype(float)
                lib = Y.sum(1)
                covs = [zs(Dc.age.to_numpy()[keep]), zs(Dc.sex.to_numpy()[keep]), zs(Dc.quality.to_numpy()[keep])]
                b, t, p, cpm = pb_test(Y, lib, x[keep], covs)
                part[m].append(pd.DataFrame({"class": cls, "celltype": ct, "rtype": rt, "gene": genes,
                                             "beta": b, "t": t, "p": p, "cpm": cpm, "n_donors": int(keep.sum())}))
                if m == "progvi_tau":
                    used.append({"class": cls, "celltype": ct, "n_donors": int(keep.sum())})
            # cell-level Welch t-test, AD vs control nuclei
            ad = Dc.ad.to_numpy(float)
            grp = {}
            for lab, sel in (("case", ad == 1), ("ctrl", ad == 0)):
                nn = ncell[sel].sum()
                s1 = pb["ln_sum"][sel, j].astype(float).sum(0)
                s2 = pb["ln_sumsq"][sel, j].astype(float).sum(0)
                mu = s1 / max(nn, 1)
                var = np.maximum(s2 / max(nn, 1) - mu ** 2, 1e-12) * nn / max(nn - 1, 1)
                grp[lab] = (nn, mu, var)
            (n1, m1, v1), (n0, m0, v0) = grp["case"], grp["ctrl"]
            if n1 > 10 and n0 > 10:
                se = np.sqrt(v1 / n1 + v0 / n0)
                t = (m1 - m0) / se
                p = 2 * stats.norm.sf(np.abs(t))
                Yall = pb["counts"][:, j].astype(float)
                cpm = Yall.sum(0) / max(Yall.sum(), 1) * 1e6
                part["cell_casecontrol"].append(pd.DataFrame({"class": cls, "celltype": ct, "rtype": rt, "gene": genes,
                                                              "beta": m1 - m0, "t": t, "p": p, "cpm": cpm,
                                                              "n_donors": int(((ncell > 0) & np.isfinite(ad)).sum())}))
        # published ProgVI tables (seed 0), as they are
        gp = os.path.join(C.PROGVI_RUNS, cls, "seed0", "gene_table.csv.gz")
        if os.path.exists(gp):
            g = pd.read_csv(gp, usecols=["celltype", "gene", "lm_beta_prog", "p_prog", "q_prog", "cpm", "n_donors"])
            g["rtype"] = [rosmap_type(cls, ct) for ct in g.celltype]
            g = g.dropna(subset=["rtype"])
            part["progvi_paper"].append(pd.DataFrame({"class": cls, "celltype": g.celltype, "rtype": g.rtype,
                                                      "gene": g.gene, "beta": g.lm_beta_prog, "t": np.nan,
                                                      "p": g.p_prog, "q_paper": g.q_prog, "cpm": g.cpm,
                                                      "n_donors": g.n_donors}))
        for m, parts in part.items():
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            ok = df.cpm >= C.MIN_CPM
            df["q"] = np.nan
            df.loc[ok, "q"] = bh(df.loc[ok, "p"].to_numpy())
            if m == "progvi_paper":                       # keep the published q values
                df["q"] = df["q_paper"]
            res[m].append(df)
    os.makedirs(C.TEST_DIR, exist_ok=True)
    rows = []
    for m, parts in res.items():
        if not parts:
            log(f"{m}: no results")
            continue
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(os.path.join(C.TEST_DIR, f"seaad_{m}.csv.gz"), index=False)
        rows.append({"method": m, "pairs_tested": int((df.cpm >= C.MIN_CPM).sum()), "discoveries": int((df.q <= C.Q_CUT).sum())})
    pd.DataFrame(used).to_csv(os.path.join(C.TEST_DIR, "seaad_donors_used.csv"), index=False)
    log("SEA-AD discoveries (q <= %.2f):\n%s" % (C.Q_CUT, pd.DataFrame(rows).to_string(index=False)))


# ----------------------------------------------------------------------------- ROSMAP reference
def run_rosmap():
    d = pd.read_csv(os.path.join(C.ROSMAP_PREP, "donors.csv"), index_col=0)
    d.index = d.index.astype(str)
    c = C.ROSMAP_COLS
    D = pd.DataFrame({k: pd.to_numeric(d[v], errors="coerce") if v in d else np.nan for k, v in c.items()}, index=d.index)
    D["stagescore"] = (zs(D.braak) + zs(D.cerad)) / 2
    D.loc[D.braak.isna() | D.cerad.isna(), "stagescore"] = np.nan
    out = {"ref_stagescore": [], "ref_braak": []}
    for cls in C.CLASSES:
        pb = load_pb(f"rosmap_{cls}")
        dn, cn, genes = pb["donors"].astype(str), pb["celltypes"].astype(str), pb["genes"].astype(str)
        Dc = D.reindex(dn)
        log(f"ROSMAP {cls}: {len(dn)} donors in counts, {int(Dc.stagescore.notna().sum())} with Braak and CERAD; types {list(cn)}")
        part = {k: [] for k in out}
        for j, ct in enumerate(cn):
            ncell = pb["n_cells"][:, j]
            for ref, col in (("ref_stagescore", "stagescore"), ("ref_braak", "braak")):
                x = Dc[col].to_numpy(float)
                keep = (ncell >= C.MIN_CELLS) & np.isfinite(x) & Dc.age.notna().to_numpy()
                if keep.sum() < C.MIN_DONORS:
                    continue
                Y = pb["counts"][keep, j].astype(float)
                lib = Y.sum(1)
                covs = [zs(Dc.age.to_numpy()[keep]), zs(Dc.sex.to_numpy()[keep]), zs(Dc.quality.to_numpy()[keep]),
                        zs(np.log(ncell[keep])), zs(pb["log_umi"][keep, j])]
                b, t, p, cpm = pb_test(Y, lib, x[keep], covs)
                part[ref].append(pd.DataFrame({"rtype": ct, "gene": genes, "beta": b, "t": t, "p": p, "cpm": cpm,
                                               "n_donors": int(keep.sum())}))
        for k, parts in part.items():
            if parts:
                df = pd.concat(parts, ignore_index=True)
                ok = df.cpm >= C.MIN_CPM
                df["q"] = np.nan
                df.loc[ok, "q"] = bh(df.loc[ok, "p"].to_numpy())
                out[k].append(df)
    for k, parts in out.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(os.path.join(C.TEST_DIR, f"rosmap_{k}.csv.gz"), index=False)
        ok = df.cpm >= C.MIN_CPM
        log(f"{k}: {int(ok.sum()):,} expressed type x gene pairs; q <= {C.Q_CUT}: {int((df.q <= C.Q_CUT).sum()):,}; "
            f"median effect {np.nanmedian(df.loc[ok, 'beta']):.3f}")


if __name__ == "__main__":
    run_seaad()
    run_rosmap()
    log("done")

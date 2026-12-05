#!/usr/bin/env python
"""
Step 8 (GPU, ~15 min per class): is the inferred disease time real?  (paper Fig. 3, experiments #4 and #8)

  1. Train ProgVI WITHOUT CPS (CPS removed from the stage likelihood and the donor features), so the
     quantitative pathology scores are truly held out. Model settings = v2 (paper version; --v21 for v2.1).
  2. Validate tau against data the model never saw, ALWAYS next to the raw stages as reference
     (does tau keep what Thal / Braak know, and does it add anything?):
       MTG CPS_Local_ABeta / CPS_Local_pTau  axis-specific: tau_A <-> amyloid, tau_T <-> tau; partial correlations
                                             controlling the other axis (same for Thal | Braak, Braak | Thal) and
                                             controlling the raw stage (tau_A | Thal, tau_T | Braak)
       MMSE, CASI, dementia, APOE4, CERAD    clinical (MMSE / CASI / dementia also controlling age at death)
       Lewy body disease, LATE (any)         co-pathology controls
     Spearman (partial: on ranks); mean +- sd over seeds, and a donor-bootstrap 95% interval on the
     seed-averaged tau. Contrasts (tau vs stage, specific vs cross axis, ...) with bootstrap intervals.
  3. Negative control for the donor-level test: permute tau across donors -> discoveries should vanish.

  python 08_validate_tau.py --cls gaba
  python 08_validate_tau.py --cls gaba --seeds 0 1 2 --perm 5
  python 08_validate_tau.py --cls gaba --plot_only       # no training: re-analyse the saved donor_tau_noCPS_seed*.csv
Outputs: validation/<cls>/
  donor_tau_noCPS_seed*.csv  permutation.csv (training run only)
  tau_validation.csv         every correlation: mean, sd over seeds, estimate + 95% interval on the averaged tau
  tau_contrasts.csv          differences with bootstrap intervals (the claims of Fig. 3)
  tau_validation.png         Fig. 3a-d
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T0 = time.time()
AB, PT = None, None
AGE = "Age at Death"
V2 = dict(use_centre=False, use_donor_cov=False, shape_lr_mult=1.0, slope_init=6.0, hyper_freeze=0.0)
V21 = dict(use_centre=True, use_donor_cov=True, shape_lr_mult=10.0, slope_init=10.0, hyper_freeze=0.3)
CLIN = ["Last MMSE Score", "Last CASI Score", "Dementia", "APOE4_carrier", "CERAD_num"]
COPATH = ["Lewy_any", "LATE_any"]
TAU_COLS = ["tau_A", "tau_T", "tau_A_stage", "tau_T_stage"]


def pick(meta, *names):
    for n in names:
        if n in meta:
            return n
    raise KeyError(f"none of {names} in the donor table")


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def spearman(d, a, b, adj=()):
    """Spearman correlation of a and b; with adj: partial correlation on ranks (residuals of a linear model on
    the ranks of adj). nan when a residual has no variance left (e.g. a stage-only tau given its own stage)."""
    cols = [a, b, *adj]
    if any(c not in d for c in cols):
        return np.nan, 0
    x = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(x) < 10:
        return np.nan, len(x)
    if not adj:
        return stats.spearmanr(x[a], x[b])[0], len(x)
    r = x.rank()
    X = np.c_[np.ones(len(r)), r[list(adj)].to_numpy()]
    ra = r[a] - X @ np.linalg.lstsq(X, r[a], rcond=None)[0]
    rb = r[b] - X @ np.linalg.lstsq(X, r[b], rcond=None)[0]
    if ra.std() < 1e-6 * max(r[a].std(), 1e-12) or rb.std() < 1e-6 * max(r[b].std(), 1e-12):
        return np.nan, len(x)
    return stats.pearsonr(ra, rb)[0], len(x)


def any_flag(s):
    s = s.astype(str)
    return (~s.str.contains("Not Identified|None|^nan$|^$", case=False, regex=True)).astype(int)


def checks(J):
    """(variable 1, variable 2, controlling) for every correlation reported."""
    c = [("tau_A", AB, ()), ("tau_A", PT, ()), ("tau_T", PT, ()), ("tau_T", AB, ()),
         ("Thal_num", AB, ()), ("Thal_num", PT, ()), ("Braak_num", PT, ()), ("Braak_num", AB, ()),
         ("tau_A", AB, ("tau_T",)), ("tau_A", PT, ("tau_T",)), ("tau_T", PT, ("tau_A",)), ("tau_T", AB, ("tau_A",)),
         ("Thal_num", AB, ("Braak_num",)), ("Thal_num", PT, ("Braak_num",)),
         ("Braak_num", PT, ("Thal_num",)), ("Braak_num", AB, ("Thal_num",)),
         ("tau_A", AB, ("Thal_num",)), ("tau_T", PT, ("Braak_num",)),
         ("tau_A_stage", AB, ("Thal_num",)), ("tau_T_stage", PT, ("Braak_num",))]
    for t in ("tau_A", "tau_T", "Thal_num", "Braak_num"):
        c += [(t, v, ()) for v in CLIN + COPATH if v in J]
        if AGE in J:
            c += [(t, v, (AGE,)) for v in CLIN[:3] if v in J]
    return c


def corr_rows(J, label):
    rows = []
    for a, b, adj in checks(J):
        r, n = spearman(J, a, b, adj)
        rows.append({"run": label, "tau": a, "variable": b, "controlling": "+".join(adj) or "-", "rho": r, "n": n})
    return rows


CONTRASTS = [  # (name, (a, b, adj), minus (a, b, adj), expected sign of the difference)
    ("tau_A vs Thal for ABeta", ("tau_A", "AB", ()), ("Thal_num", "AB", ()), ">= 0 (tau keeps the stage information)"),
    ("tau_T vs Braak for pTau", ("tau_T", "PT", ()), ("Braak_num", "PT", ()), ">= 0"),
    ("tau_A specificity | tau_T: ABeta - pTau", ("tau_A", "AB", ("tau_T",)), ("tau_A", "PT", ("tau_T",)), "> 0"),
    ("tau_T specificity | tau_A: pTau - ABeta", ("tau_T", "PT", ("tau_A",)), ("tau_T", "AB", ("tau_A",)), "> 0"),
    ("Thal specificity | Braak: ABeta - pTau", ("Thal_num", "AB", ("Braak_num",)), ("Thal_num", "PT", ("Braak_num",)), "> 0 (reference)"),
    ("Braak specificity | Thal: pTau - ABeta", ("Braak_num", "PT", ("Thal_num",)), ("Braak_num", "AB", ("Thal_num",)), "> 0 (reference)"),
    ("tau_A beyond Thal (ABeta | Thal)", ("tau_A", "AB", ("Thal_num",)), None, "> 0 if expression adds information"),
    ("tau_T beyond Braak (pTau | Braak)", ("tau_T", "PT", ("Braak_num",)), None, "> 0 if expression adds information"),
    ("MMSE: tau_T - tau_A", ("tau_T", "Last MMSE Score", ()), ("tau_A", "Last MMSE Score", ()), "< 0 (tau tracks cognition)"),
    ("CASI: tau_T - tau_A", ("tau_T", "Last CASI Score", ()), ("tau_A", "Last CASI Score", ()), "< 0"),
    ("APOE4: tau_A - tau_T", ("tau_A", "APOE4_carrier", ()), ("tau_T", "APOE4_carrier", ()), "> 0 (APOE4 drives amyloid)"),
    ("tau_A: ABeta - Lewy", ("tau_A", "AB", ()), ("tau_A", "Lewy_any", ()), "> 0"),
    ("tau_T: pTau - Lewy", ("tau_T", "PT", ()), ("tau_T", "Lewy_any", ()), "> 0"),
]


def _resolve(spec):
    a, b, adj = spec
    return a, {"AB": AB, "PT": PT}.get(b, b), adj


def analyse(taus, meta, od, n_boot=1000, seed=1):
    """taus: list of per-seed donor tau tables (index = donor). Writes tau_validation.csv, tau_contrasts.csv, png."""
    R = []
    for i, t in enumerate(taus):
        J = t[[c for c in TAU_COLS if c in t]].join(meta, how="inner")
        R += corr_rows(J, f"seed{i}")
    R = pd.DataFrame(R)
    S = R.groupby(["tau", "variable", "controlling"], sort=False).agg(mean=("rho", "mean"), sd=("rho", "std"),
                                                                      n=("n", "max")).reset_index()
    avg = pd.concat([t[[c for c in TAU_COLS if c in t]] for t in taus]).groupby(level=0).mean()
    J = avg.join(meta, how="inner")
    ck = checks(J)
    est = {(a, b, adj): spearman(J, a, b, adj)[0] for a, b, adj in ck}
    rng = np.random.default_rng(seed)
    B = {k: np.full(n_boot, np.nan) for k in est}
    for i in range(n_boot):
        Jb = J.iloc[rng.integers(0, len(J), len(J))]
        for k in est:
            B[k][i] = spearman(Jb, *k)[0]
    key = lambda r: (r.tau, r.variable, tuple(r.controlling.split("+")) if r.controlling != "-" else ())
    S["estimate_avg_tau"] = [est.get(key(r), np.nan) for r in S.itertuples()]
    S["ci_lo"] = [np.nanpercentile(B[key(r)], 2.5) if np.isfinite(B[key(r)]).sum() > 20 else np.nan for r in S.itertuples()]
    S["ci_hi"] = [np.nanpercentile(B[key(r)], 97.5) if np.isfinite(B[key(r)]).sum() > 20 else np.nan for r in S.itertuples()]
    S.round(3).to_csv(os.path.join(od, "tau_validation.csv"), index=False)
    rows = []
    for name, x, y, exp in CONTRASTS:
        kx = _resolve(x)
        if kx not in B:
            continue
        if y is None:
            d, db = est[kx], B[kx]
        else:
            ky = _resolve(y)
            if ky not in B:
                continue
            d, db = est[kx] - est[ky], B[kx] - B[ky]
        ok = np.isfinite(db)
        rows.append({"contrast": name, "difference": d, "ci_lo": np.percentile(db[ok], 2.5) if ok.sum() > 20 else np.nan,
                     "ci_hi": np.percentile(db[ok], 97.5) if ok.sum() > 20 else np.nan,
                     "P(diff > 0)": float((db[ok] > 0).mean()) if ok.sum() else np.nan, "expected": exp})
    Ct = pd.DataFrame(rows)
    Ct.round(3).to_csv(os.path.join(od, "tau_contrasts.csv"), index=False)
    log("\n==== tau validation (seed-averaged tau; 95% donor-bootstrap interval; mean +- sd over seeds) ====\n"
        + S[["tau", "variable", "controlling", "estimate_avg_tau", "ci_lo", "ci_hi", "mean", "sd", "n"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    log("\n==== contrasts (claims of Fig. 3) ====\n" + Ct.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    plot(J, S, Ct, od)
    return S, Ct


def plot(J, S, Ct, od):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    look = S.set_index(["tau", "variable", "controlling"])

    def val(a, b, adj="-"):
        try:
            r = look.loc[(a, b, adj)]
            return r.estimate_avg_tau, r.ci_lo, r.ci_hi
        except KeyError:
            return np.nan, np.nan, np.nan

    def bars(ax, items, title):
        y = np.arange(len(items))
        for i, (lab, a, b, adj) in enumerate(items):
            e, lo, hi = val(a, b, adj)
            col = "#1f618d" if a.startswith("tau") else "#aab7b8"
            ax.barh(i, e, color=col)
            if np.isfinite(lo):
                ax.plot([lo, hi], [i, i], color="k", lw=1)
        ax.set_yticks(y, [it[0] for it in items], fontsize=7)
        ax.axvline(0, color="grey", lw=0.6)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Spearman rho (95% donor bootstrap)", fontsize=8)

    fig, axes = plt.subplots(1, 4, figsize=(22, 6.2), gridspec_kw={"width_ratios": [1.1, 1.2, 1.2, 0.9]})
    # a: donors in the (tau_A, tau_T) plane
    ax = axes[0]
    thal = pd.to_numeric(J.get("Thal_num"), errors="coerce")
    braak = pd.to_numeric(J.get("Braak_num"), errors="coerce")
    cps = pd.to_numeric(J.get("CPS_Local", pd.Series(np.nan, index=J.index)), errors="coerce")
    sc = ax.scatter(J.tau_A, J.tau_T, c=cps if cps.notna().any() else thal, cmap="viridis", s=26, edgecolor="none")
    plt.colorbar(sc, ax=ax, fraction=0.046, label="CPS_Local (held out)" if cps.notna().any() else "Thal")
    disc = (thal >= 4) & (braak <= 3)
    ax.scatter(J.tau_A[disc], J.tau_T[disc], s=70, facecolor="none", edgecolor="#c0392b", lw=1.4,
               label=f"Thal >= 4 and Braak <= III (n={int(disc.sum())})")
    ax.set_xlabel("tau_A (amyloid; trained without CPS)")
    ax.set_ylabel("tau_T (tau)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("a  donors in the progression plane", fontsize=9)
    # b: held-out pathology, tau next to the raw stage
    b_items = [("tau_A ~ ABeta", "tau_A", AB, "-"), ("Thal ~ ABeta", "Thal_num", AB, "-"),
               ("tau_T ~ pTau", "tau_T", PT, "-"), ("Braak ~ pTau", "Braak_num", PT, "-"),
               ("tau_A ~ ABeta | tau_T", "tau_A", AB, "tau_T"), ("tau_A ~ pTau | tau_T", "tau_A", PT, "tau_T"),
               ("Thal ~ ABeta | Braak", "Thal_num", AB, "Braak_num"), ("Thal ~ pTau | Braak", "Thal_num", PT, "Braak_num"),
               ("tau_T ~ pTau | tau_A", "tau_T", PT, "tau_A"), ("tau_T ~ ABeta | tau_A", "tau_T", AB, "tau_A"),
               ("Braak ~ pTau | Thal", "Braak_num", PT, "Thal_num"), ("Braak ~ ABeta | Thal", "Braak_num", AB, "Thal_num"),
               ("tau_A ~ ABeta | Thal", "tau_A", AB, "Thal_num"), ("tau_T ~ pTau | Braak", "tau_T", PT, "Braak_num")]
    bars(axes[1], b_items, "b  held-out pathology (blue: tau, grey: raw stage)")
    # c: clinical
    c_items = []
    for v, lab in [("Last MMSE Score", "MMSE"), ("Last CASI Score", "CASI"), ("Dementia", "dementia"),
                   ("APOE4_carrier", "APOE4"), ("CERAD_num", "CERAD")]:
        for a, al in [("tau_A", "tau_A"), ("tau_T", "tau_T"), ("Thal_num", "Thal"), ("Braak_num", "Braak")]:
            c_items.append((f"{al} ~ {lab}", a, v, "-"))
    bars(axes[2], c_items, "c  clinical")
    # d: co-pathology controls
    d_items = [("tau_A ~ ABeta", "tau_A", AB, "-"), ("tau_A ~ Lewy", "tau_A", "Lewy_any", "-"), ("tau_A ~ LATE", "tau_A", "LATE_any", "-"),
               ("tau_T ~ pTau", "tau_T", PT, "-"), ("tau_T ~ Lewy", "tau_T", "Lewy_any", "-"), ("tau_T ~ LATE", "tau_T", "LATE_any", "-"),
               ("Thal ~ Lewy", "Thal_num", "Lewy_any", "-"), ("Braak ~ LATE", "Braak_num", "LATE_any", "-")]
    bars(axes[3], d_items, "d  co-pathology controls")
    fig.suptitle("Fig. 3  disease time trained without CPS vs held-out pathology / clinical data", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(od, "tau_validation.png"), dpi=200)
    plt.close(fig)
    log(f"figure -> {os.path.join(od, 'tau_validation.png')}")


def load_meta():
    global AB, PT
    meta = pd.read_csv(C.DONOR_TABLE, index_col=0)
    meta.index = meta.index.astype(str)
    AB = pick(meta, "CPS_Local_ABeta", "MTG_CPS_Local_ABeta")
    PT = pick(meta, "CPS_Local_pTau", "MTG_CPS_Local_pTau")
    meta["Lewy_any"] = (pd.to_numeric(meta["Lewy_num"], errors="coerce") > 0).astype(int) if "Lewy_num" in meta \
        else any_flag(meta["Highest Lewy Body Disease"])
    meta["LATE_any"] = (pd.to_numeric(meta["LATE_num"], errors="coerce") > 0).astype(int) if "LATE_num" in meta \
        else any_flag(meta["LATE"])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", default="gaba", choices=C.CLASSES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max_cells", type=int, default=150_000)
    ap.add_argument("--perm", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--v21", action="store_true", help="use the v2.1 settings instead of v2 (paper version)")
    ap.add_argument("--plot_only", action="store_true", help="no training: analyse the saved donor_tau_noCPS_seed*.csv")
    args = ap.parse_args()
    od = os.path.join(C.OUT_BASE, "validation", args.cls)
    os.makedirs(od, exist_ok=True)
    meta = load_meta()

    if args.plot_only:
        files = sorted(glob.glob(os.path.join(od, "donor_tau_noCPS_seed*.csv")))
        if not files:
            sys.exit(f"no donor_tau_noCPS_seed*.csv in {od}: run without --plot_only first")
        taus = [pd.read_csv(f, index_col=0) for f in files]
        for t in taus:
            t.index = t.index.astype(str)
        log(f"{args.cls}: re-analysing {len(files)} saved runs ({[os.path.basename(f) for f in files]})")
        analyse(taus, meta, od, args.n_boot)
        log(f"done -> {od}")
        return

    from progvi import calibrate, train
    from progvi.data import from_h5ad
    from progvi.model import ProgVIConfig
    data = from_h5ad(os.path.join(C.PREP_DIR, f"{args.cls}.h5ad"), C.DONOR_TABLE, max_cells=args.max_cells, seed=0)
    data.donors["CPS"] = np.nan                       # hold out every CPS score
    log(f"{args.cls}: {data.n_cells:,} cells, {len(data.donor_names)} donors; CPS held out")
    taus = []
    for seed in args.seeds:
        cfg = ProgVIConfig(epochs=args.epochs, seed=seed, **(V21 if args.v21 else V2))
        model, _ = train.fit(data, cfg, log=log, log_every=10)
        tau = train.donor_tau(model, data).join(calibrate.tau_from_stages(model, data), rsuffix="_stage")
        tau.to_csv(os.path.join(od, f"donor_tau_noCPS_seed{seed}.csv"))
        taus.append(tau)
        J = tau[TAU_COLS].join(meta, how="inner")
        log(f"seed {seed}: tau_A~ABeta {spearman(J, 'tau_A', AB)[0]:.3f}, tau_T~pTau {spearman(J, 'tau_T', PT)[0]:.3f}, "
            f"tau_A~ABeta|Thal {spearman(J, 'tau_A', AB, ('Thal_num',))[0]:.3f}, tau_T~pTau|Braak {spearman(J, 'tau_T', PT, ('Braak_num',))[0]:.3f}")

    # negative control: donor-level test with permuted tau
    tau_s = taus[0][["tau_A_stage", "tau_T_stage"]].rename(columns=lambda c: c.replace("_stage", ""))
    P = []
    real = calibrate.donor_tests(data, tau_s)
    P.append({"run": "real", "q_prog<=0.1": int((real.q_prog <= 0.1).sum()), "q<=0.1": int((real.q <= 0.1).sum())})
    rng = np.random.default_rng(1)
    for i in range(args.perm):
        perm = tau_s.copy()
        perm[:] = tau_s.to_numpy()[rng.permutation(len(tau_s))]
        t = calibrate.donor_tests(data, perm)
        P.append({"run": f"permuted_{i}", "q_prog<=0.1": int((t.q_prog <= 0.1).sum()), "q<=0.1": int((t.q <= 0.1).sum())})
    P = pd.DataFrame(P)
    P.to_csv(os.path.join(od, "permutation.csv"), index=False)
    log("\n==== negative control: discoveries with real vs permuted disease time ====\n" + P.to_string(index=False))

    analyse(taus, meta, od, args.n_boot)
    log(f"done -> {od}")


if __name__ == "__main__":
    main()

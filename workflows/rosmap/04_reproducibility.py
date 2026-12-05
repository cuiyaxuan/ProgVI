#!/usr/bin/env python
"""
Step 4 (GPU): reproducibility, using the donor structure of the two batches.

  A. technical reproducibility (shared donors, group S)
     train ProgVI separately on the cells of each batch; for the donors measured in both batches compare
     their disease time (Spearman, ICC) and, for the genes, the donor-level progression effects computed in
     each batch on the shared donors only (sign agreement + correlation among genes significant in either)
  B. independent replication (U1 vs U2, no donor in common)
     donor-level progression tests on U1 donors and on U2 donors separately (tau from the stages of the merged
     model of step 3); replication rate of U1 discoveries in U2 and vice versa, effect correlation

  python 04_reproducibility.py --cls gaba
Outputs in reproducibility/<class>/: tau_shared_donors.csv, genes_batchwise.csv, replication_U1_U2.csv,
summary.json, reproducibility.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from progvi.flex import calibrate, train  # noqa: E402
from progvi.flex.data import from_prepared, restrict_donors  # noqa: E402
from progvi.flex.model import ProgVIConfig  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def icc31(x, y):
    """ICC(3,1), consistency, two raters."""
    m = np.c_[x, y]
    n = len(m)
    gm = m.mean()
    ssr = 2 * ((m.mean(1) - gm) ** 2).sum()
    ssc = n * ((m.mean(0) - gm) ** 2).sum()
    sse = ((m - gm) ** 2).sum() - ssr - ssc
    msr, mse = ssr / (n - 1), sse / ((n - 1) * 1)
    return (msr - mse) / (msr + mse)


def batch_cells(data, b):
    rows = np.where(np.array(data.batch_names)[data.batch] == b)[0]
    sub = data.subset(rows)
    return restrict_donors(sub, {data.donor_names[d] for d in data.donor[rows]})


def compare_tests(ta, tb, la, lb, q=0.1):
    J = ta.set_index(["celltype", "gene"])[["lm_beta_prog", "p_prog", "q_prog"]].join(
        tb.set_index(["celltype", "gene"])[["lm_beta_prog", "p_prog", "q_prog"]], lsuffix=f"_{la}", rsuffix=f"_{lb}",
        how="inner").dropna()
    out = {}
    for x, y in ((la, lb), (lb, la)):
        s = J[J[f"q_prog_{x}"] <= q]
        out[f"discoveries_{x}"] = int(len(s))
        if len(s):
            same = np.sign(s[f"lm_beta_prog_{x}"]) == np.sign(s[f"lm_beta_prog_{y}"])
            out[f"{x}_to_{y}_same_sign"] = float(same.mean())
            out[f"{x}_to_{y}_replicated_p05"] = float((same & (s[f"p_prog_{y}"] < 0.05)).mean())
    s = J[(J[f"q_prog_{la}"] <= q) | (J[f"q_prog_{lb}"] <= q)]
    out["effect_spearman_union"] = float(stats.spearmanr(s[f"lm_beta_prog_{la}"], s[f"lm_beta_prog_{lb}"])[0]) if len(s) > 5 else np.nan
    out["effect_spearman_all"] = float(stats.spearmanr(J[f"lm_beta_prog_{la}"], J[f"lm_beta_prog_{lb}"])[0])
    return J, out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int)
    g.add_argument("--cls", choices=C.CLASSES)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--max_cells", type=int, default=C.MAX_CELLS)
    args = ap.parse_args()
    cls = C.CLASSES[args.task] if args.task is not None else args.cls
    od = os.path.join(C.REPRO_DIR, cls)
    os.makedirs(od, exist_ok=True)
    data = from_prepared(os.path.join(C.PREP_DIR, f"{cls}.h5ad"), C.DONOR_TABLE, max_cells=args.max_cells)
    grp = data.donors.group
    S, U1, U2 = (set(grp.index[grp == g_]) for g_ in ("S", "U1", "U2"))
    log(f"{cls}: {data.n_cells:,} cells, donors S {len(S)}, U1 {len(U1)}, U2 {len(U2)}, batches {data.batch_names}")
    summary = {"class": cls, "n_S": len(S), "n_U1": len(U1), "n_U2": len(U2)}

    # ------------------------------------------------------------------ A. technical reproducibility
    if len(S) >= 10 and len(data.batch_names) == 2:
        taus, tests = {}, {}
        for b in data.batch_names:
            d = batch_cells(data, b)
            cfg = ProgVIConfig(epochs=args.epochs, seed=0, ordinal=C.ORDINAL, continuous=C.CONTINUOUS, **C.MODEL_OVERRIDES)
            log(f"A. training on batch {b} only: {d.n_cells:,} cells, {len(d.donor_names)} donors")
            m, _ = train.fit(d, cfg, log=log, log_every=10)
            taus[b] = train.donor_tau(m, d)
            dS = restrict_donors(d, S & set(d.donor_names))
            tests[b] = calibrate.donor_tests(dS, calibrate.tau_from_stages(m, dS))
        b1, b2 = data.batch_names
        TS = taus[b1][["tau_A", "tau_T"]].join(taus[b2][["tau_A", "tau_T"]], lsuffix=f"_{b1}", rsuffix=f"_{b2}",
                                                how="inner").loc[lambda x: x.index.isin(S)]
        TS.to_csv(os.path.join(od, "tau_shared_donors.csv"))
        for ax in ("A", "T"):
            x, y = TS[f"tau_{ax}_{b1}"].to_numpy(), TS[f"tau_{ax}_{b2}"].to_numpy()
            summary[f"tau_{ax}_spearman_shared"] = float(stats.spearmanr(x, y)[0])
            summary[f"tau_{ax}_icc_shared"] = float(icc31(x, y))
        J, out = compare_tests(tests[b1], tests[b2], b1, b2)
        J.to_csv(os.path.join(od, "genes_batchwise.csv"))
        summary.update({f"A_{k}": v for k, v in out.items()})
        log(f"A. shared donors (n={len(TS)}): tau_A Spearman {summary['tau_A_spearman_shared']:.3f} "
            f"(ICC {summary['tau_A_icc_shared']:.3f}), tau_T Spearman {summary['tau_T_spearman_shared']:.3f} "
            f"(ICC {summary['tau_T_icc_shared']:.3f}); genes: {out}")
    else:
        log("A. skipped (fewer than 10 shared donors or not two batches)")

    # ------------------------------------------------------------------ B. independent replication U1 vs U2
    mp = os.path.join(C.MODEL_DIR, cls, "model.pt")
    if len(U1) >= 15 and len(U2) >= 15:
        if os.path.exists(mp):
            m, ck = train.load_model(mp)
            assert ck["genes"] == data.genes and ck["celltype_names"] == data.celltype_names, \
                "prepared data differ from the step-3 model: run 04 with the same --max_cells as step 3"
            log("B. using tau from the stages of the merged model (step 3)")
        else:
            cfg = ProgVIConfig(epochs=args.epochs, seed=0, ordinal=C.ORDINAL, continuous=C.CONTINUOUS, **C.MODEL_OVERRIDES)
            log("B. no step-3 model found: training a merged model first")
            m, _ = train.fit(data, cfg, log=log, log_every=10)
        tb = {}
        for lab, ds in (("U1", U1), ("U2", U2)):
            d = restrict_donors(data, ds)
            tb[lab] = calibrate.donor_tests(d, calibrate.tau_from_stages(m, d))
            log(f"B. {lab}: {len(d.donor_names)} donors, {int((tb[lab].q_prog <= 0.1).sum())} pairs with q_prog <= 0.1")
        J, out = compare_tests(tb["U1"], tb["U2"], "U1", "U2")
        J.to_csv(os.path.join(od, "replication_U1_U2.csv"))
        summary.update({f"B_{k}": v for k, v in out.items()})
        log(f"B. replication U1 vs U2: {out}")
    else:
        log("B. skipped (fewer than 15 donors in U1 or U2)")

    with open(os.path.join(od, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
        p = os.path.join(od, "tau_shared_donors.csv")
        if os.path.exists(p):
            TS = pd.read_csv(p, index_col=0)
            b1, b2 = data.batch_names
            for a, axn in zip(ax[:2], ("A", "T")):
                a.scatter(TS[f"tau_{axn}_{b1}"], TS[f"tau_{axn}_{b2}"], s=14)
                a.plot([0, 1], [0, 1], color="grey", lw=0.8)
                a.set_xlabel(f"tau_{axn}, trained on {b1}")
                a.set_ylabel(f"tau_{axn}, trained on {b2}")
                a.set_title(f"shared donors: ICC {summary.get(f'tau_{axn}_icc_shared', float('nan')):.2f}")
        p = os.path.join(od, "replication_U1_U2.csv")
        if os.path.exists(p):
            J = pd.read_csv(p)
            s = J[(J.q_prog_U1 <= 0.1) | (J.q_prog_U2 <= 0.1)]
            ax[2].scatter(J.lm_beta_prog_U1, J.lm_beta_prog_U2, s=2, color="lightgrey")
            ax[2].scatter(s.lm_beta_prog_U1, s.lm_beta_prog_U2, s=6)
            ax[2].axhline(0, color="grey", lw=0.6)
            ax[2].axvline(0, color="grey", lw=0.6)
            ax[2].set_xlabel("progression effect, U1 donors")
            ax[2].set_ylabel("progression effect, U2 donors")
            ax[2].set_title(f"independent donors: rho {summary.get('B_effect_spearman_union', float('nan')):.2f} (discoveries)")
        fig.tight_layout()
        fig.savefig(os.path.join(od, "reproducibility.png"), dpi=150)
    except Exception as e:  # noqa: BLE001
        log("figure failed:", e)
    log(f"done: {od}\n{json.dumps(summary, indent=2, default=float)}")


if __name__ == "__main__":
    main()

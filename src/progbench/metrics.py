"""Scores a MethodResult against the simulation truth.

Detection        AUROC / AUPRC (affected vs not), power and realised FDR at BH q <= alpha
Calibration      KS distance of null p-values from Uniform(0,1); realised FDR vs nominal
Confounding      share of quality-only genes called (q <= alpha; score-only methods: top-N)
Direction        sign accuracy among called true genes
Trajectory       per affected gene: Pearson r between the fitted change at every donor and the
                 true change f(tau) at that donor; median over genes
Size             Pearson r between estimated and true total change (affected genes)
                 effect_sign_all: sign agreement of the estimated change for ALL affected genes
                 null_effect: median |estimated change| of genes without change (overfitting of noise)
Timing           Spearman rho between estimated and true onset (affected genes with a clear change)
Axis             accuracy of attributing a called single-axis gene to amyloid vs tau (methods with p_A/p_T)
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from .glm import bh
from .simulate import truth_effect


def evaluate(res, ds, alpha=0.1):
    truth = ds["truth"].rename(columns={"onset": "true_onset", "width": "true_width"}).set_index(["celltype", "gene"])
    T = res.table.set_index(["celltype", "gene"]).join(truth, how="inner")
    y = T["affected"].astype(bool).to_numpy()
    out = {"n_pairs": len(T), "n_affected": int(y.sum())}
    s = T["score"].to_numpy(float)
    ok = np.isfinite(s)
    if ok.sum() and 0 < y[ok].sum() < ok.sum():
        out["AUROC"] = roc_auc_score(y[ok], s[ok])
        out["AUPRC"] = average_precision_score(y[ok], s[ok])
    has_p = T["pvalue"].notna().any()
    if has_p:
        q = bh(T["pvalue"].to_numpy(float))
        called = np.nan_to_num(q, nan=1) <= alpha
        null = (~y) & (~T["is_quality_gene"].to_numpy(bool))
        pn = T.loc[null, "pvalue"].dropna().to_numpy()
        out["null_KS"] = stats.kstest(pn, "uniform").statistic if len(pn) > 10 else np.nan
    else:                                                        # score-only: call the top N (N = #affected)
        order = np.argsort(-np.nan_to_num(s, nan=-np.inf))
        called = np.zeros(len(T), bool)
        called[order[:y.sum()]] = True
    out["calls"] = int(called.sum())
    out["power"] = float((called & y).sum() / max(y.sum(), 1))
    out["FDR"] = float((called & ~y).sum() / max(called.sum(), 1))
    qg = T["is_quality_gene"].to_numpy(bool)
    out["quality_FP"] = float((called & qg).sum() / max(qg.sum(), 1))
    tp = called & y
    if tp.sum():
        out["sign_acc"] = float((np.sign(T.loc[tp, "effect"]) == np.sign(T.loc[tp, "logfc"])).mean())
    aff = T[y]
    if len(aff) > 5 and aff["effect"].std() > 0:
        out["effect_r"] = float(np.corrcoef(aff["effect"], aff["logfc"])[0, 1])
        out["effect_sign_all"] = float((np.sign(aff["effect"]) == np.sign(aff["logfc"])).mean())
    nul = T[(~y) & (~T["is_quality_gene"].to_numpy(bool))]
    if len(nul) and nul["effect"].notna().any():
        out["null_effect"] = float(np.nanmedian(np.abs(nul["effect"])))
    if "onset" in T.columns:
        est = T["onset"].to_numpy(float)
        m = y & np.isfinite(est) & (np.abs(T["logfc"]) > 0.6).to_numpy() & called
        if m.sum() > 5:
            out["onset_rho"] = float(stats.spearmanr(est[m], T["true_onset"].to_numpy(float)[m])[0])
    if {"p_A", "p_T"} <= set(T.columns):
        m = tp & T["p_A"].notna().to_numpy() & T["axis"].isin(["A", "T"]).to_numpy()   # single-axis genes only
        if m.sum():
            pred = np.where(T.loc[m, "p_A"] < T.loc[m, "p_T"], "A", "T")
            out["axis_acc"] = float((pred == T.loc[m, "axis"].to_numpy()).mean())
    # trajectories at donor level
    rs = []
    donors = ds["donors"]
    tr = ds["truth"].set_index(["celltype", "gene"])
    gi = {g: i for i, g in enumerate(ds["genes"])}
    for ct, (ud, F) in res.donor_fit.items():
        dd = donors.loc[ud]
        sub = tr.loc[ct]
        for g in sub.index[sub["affected"].to_numpy(bool)]:
            f_true = truth_effect(sub.loc[g], dd)
            f_hat = F[gi[g]]
            if np.std(f_true) > 1e-6 and np.std(f_hat) > 1e-9:
                rs.append(np.corrcoef(f_hat, f_true)[0, 1])
    if rs:
        out["traj_r"] = float(np.median(rs))
    return out

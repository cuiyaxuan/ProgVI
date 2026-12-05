"""Calibrated donor-level tests on top of ProgVI.

The VAE gives effect sizes, onsets and trajectory shapes, but its posterior is not a valid test
(cells of one donor are not independent, variational posteriors are over-confident). Significance is
therefore tested at the donor level, where the replicate is the donor (84 in SEA-AD):

  pseudobulk per (cell type, donor)  ->  log-CPM linear model (limma-style)
      log2 CPM ~ 1 + age + sex + quality + tau_A + tau_T
  p_A, p_T  Wald tests of tau_A, tau_T        p_joint  F test of both
  q         Benjamini-Hochberg per run
  p_prog    1-df test of one common slope on (tau_A + tau_T) / 2 ("overall progression"), q_prog its BH
  variances are moderated across genes (limma empirical Bayes, moderate=True): more power with 84 donors

tau used in the test (tau_source):
  "stage"      neuropathology-derived disease time: MAP of tau from the stage links only (Braak, Thal and,
               when it is in the link, CPS, with the learned cut-points). It does not look at expression, so
               expression is not used twice and the p-values are valid (default; used in the paper).
  "posterior"  posterior mean from the donor encoder, which also uses expression -> more precise
               ordering of donors, mildly anti-conservative. Use for ranking / exploration.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy import special, stats

from progbench import glm


def _trigamma_inverse(x, iters=50):
    """Solve polygamma(1, y) = x (Newton, as in limma::trigammaInverse)."""
    y = 0.5 + 1.0 / x
    for _ in range(iters):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.all(np.abs(dif / y) < 1e-8):
            break
    return y


def squeeze_var(s2, df, use=None):
    """limma empirical Bayes: prior (d0, s0^2) fitted to the gene-wise variances (on genes `use`),
    returns posterior variances and d0. d0 = inf means all genes share one variance."""
    use = np.ones(len(s2), bool) if use is None else use
    v = np.maximum(s2[use], 1e-12)
    z = np.log(v)
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = ((e - emean) ** 2).sum() / max(len(e) - 1, 1) - special.polygamma(1, df / 2)
    if evar > 0:
        d0 = float(2 * _trigamma_inverse(evar))
        s0 = float(np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2)))
        post = (d0 * s0 + df * s2) / (d0 + df)
    else:
        d0, s0 = np.inf, float(np.exp(emean))
        post = np.full_like(s2, s0)
    return post, d0, s0


def tau_from_stages(model, data, steps=400, lr=0.05):
    """MAP of (tau_A, tau_T) per donor under the learned stage link and the logit-normal prior."""
    dev = next(model.parameters()).device
    d = data.donors
    braak = torch.as_tensor(d["Braak"].to_numpy().astype(int), device=dev)
    thal = torch.as_tensor(d["Thal"].to_numpy().astype(int), device=dev)
    cps = torch.as_tensor(d["CPS"].to_numpy(float), dtype=torch.float32, device=dev)
    u = torch.zeros(len(d), 2, device=dev, requires_grad=True)
    opt = torch.optim.Adam([u], lr=lr)
    sd = model.cfg.tau_prior_sd
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        for _ in range(steps):
            ll = model.stage_loglik(torch.sigmoid(u), braak, thal, cps)
            loss = -(ll - 0.5 * (u ** 2).sum(1) / sd ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        for p in model.parameters():
            p.requires_grad_(True)
    t = torch.sigmoid(u).detach().cpu().numpy()
    return pd.DataFrame({"tau_A": t[:, 0], "tau_T": t[:, 1]}, index=data.donor_names)


def pseudobulk(data, k, min_cells=10):
    m = data.celltype == k
    don = data.donor[m]
    X = data.X[np.where(m)[0]]
    ud, code = np.unique(don, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(len(ud), len(code)))
    Y = np.asarray((M @ X).todense(), dtype=float)
    nc = np.bincount(code, minlength=len(ud))
    keep = nc >= min_cells
    return ud[keep], Y[keep], nc[keep]


def _z(v):
    v = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)
    v = np.where(np.isfinite(v), v, np.nanmedian(v) if np.isfinite(v).any() else 0.0)
    return (v - v.mean()) / (v.std() + 1e-9)


def donor_tests(data, tau, covariates=("age", "sex", "quality"), min_cells=10, min_donors=8, moderate=True):
    """tau: DataFrame indexed by donor name with tau_A, tau_T. Returns one row per (cell type, gene).
    moderate: limma empirical-Bayes variance moderation (per cell type, prior fitted on expressed genes)."""
    rows = []
    for k, name in enumerate(data.celltype_names):
        ud, Y, nc = pseudobulk(data, k, min_cells)
        if len(ud) < min_donors:
            continue
        dn = [data.donor_names[i] for i in ud]
        dd = data.donors.loc[dn]
        Zc = [np.ones(len(dn))] + [_z(dd[c]) for c in covariates if c in dd and dd[c].notna().sum() > 2
                                     and pd.to_numeric(dd[c], errors="coerce").std() > 0]
        tA, tT = tau.loc[dn, "tau_A"].to_numpy(float), tau.loc[dn, "tau_T"].to_numpy(float)
        X0 = np.column_stack(Zc)
        X = np.column_stack([X0, tA, tT])
        df = len(dn) - X.shape[1]
        if df < 3:
            continue
        offset = glm.size_factors(Y, "mor")
        B, cov, s2, rss = glm.ols_logcpm(Y.T, X, offset)
        _, _, _, rss0 = glm.ols_logcpm(Y.T, X0, offset)
        expressed = (Y.sum(0) / Y.sum()) * 1e6
        d0 = 0.0
        if moderate:
            s2_post, d0, _ = squeeze_var(s2, df, use=(expressed >= 1.0) & (s2 > 0))
            cov = cov * (s2_post / np.maximum(s2, 1e-12))[:, None, None]
            s2 = s2_post
        df_t = df + (d0 if np.isfinite(d0) else 1e6)
        _, pA = glm.wald(B, cov, X.shape[1] - 2, df_t)
        _, pT = glm.wald(B, cov, X.shape[1] - 1, df_t)
        F = np.maximum(rss0 - rss, 0) / 2 / np.maximum(s2, 1e-12)
        p = stats.f.sf(F, 2, df_t)
        # 1-df "overall progression" test: one slope on (tau_A + tau_T) / 2 (more power when both axes move
        # together, as in SEA-AD where Braak and Thal are strongly correlated)
        Xp = np.column_stack([X0, (tA + tT) / 2])
        Bp, covp, s2p, _ = glm.ols_logcpm(Y.T, Xp, offset)
        if moderate:
            s2p_post, d0p, _ = squeeze_var(s2p, len(dn) - Xp.shape[1], use=(expressed >= 1.0) & (s2p > 0))
            covp = covp * (s2p_post / np.maximum(s2p, 1e-12))[:, None, None]
        else:
            d0p = 0.0
        _, pP = glm.wald(Bp, covp, Xp.shape[1] - 1, len(dn) - Xp.shape[1] + (d0p if np.isfinite(d0p) else 1e6))
        rows.append(pd.DataFrame({"celltype": name, "gene": data.genes, "lm_beta_A": B[:, -2] * np.log(2),
                                  "lm_beta_T": B[:, -1] * np.log(2), "p_A": pA, "p_T": pT, "pvalue": p, "lm_beta_prog": Bp[:, -1] * np.log(2), "p_prog": pP,
                                  "n_donors": len(dn), "cpm": expressed, "prior_df": d0}))
    out = pd.concat(rows, ignore_index=True)
    ok = out["cpm"] >= 1.0                                      # BH among expressed genes only
    out["q"] = np.nan
    out.loc[ok, "q"] = glm.bh(out.loc[ok, "pvalue"].to_numpy())
    out["q_prog"] = np.nan
    out.loc[ok, "q_prog"] = glm.bh(out.loc[ok, "p_prog"].to_numpy())
    return out

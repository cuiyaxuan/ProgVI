"""Outputs of a trained ProgVI model.

gene_table            one row per (cell type, gene): amplitudes along tau_A / tau_T, posterior sd, onset,
                      + calibrated donor-level p-values (calibrate.donor_tests)
donor_fit             fitted change of every gene at every donor (for progbench trajectory scoring)
curves                trajectories on a tau grid (per cell type, per axis)
export_counterfactual expression generated at every Braak / Thal stage (npz; not used in the paper)

Stage -> tau mapping (export_counterfactual):
  tau_axis(stage s)  = median posterior tau of the donors observed at stage s; stages without donors are
                       interpolated / linearly extrapolated; forced non-decreasing; clipped to [0, 1]
  other axis         "median"   fixed at the cohort median           -> effect of this axis alone
                                                                        (= thal_given_braak / braak_given_thal)
                     "coupled"  median of the other axis among donors at stage s
                                                                     -> natural joint progression
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .train import _Tensors, encode_cells, gene_parameters, trajectories, type_mean_z

AXIS_COL = {"A": "Thal", "T": "Braak"}


def gene_table(model, data, z=None, tests=None):
    z = encode_cells(model, data) if z is None else z
    zb = type_mean_z(model, data, z)
    rows = []
    for k, name in enumerate(data.celltype_names):
        if not (data.celltype == k).any():
            continue
        A, sd, onset, _ = gene_parameters(model, k, zb[k])
        c, slope = (t.detach().cpu().numpy() for t in model.traj.onset_slope(k))
        dsd = model.re.sigma()[k].detach().cpu().numpy()
        main = np.where(np.abs(A[:, 0]) >= np.abs(A[:, 1]), "A", "T")
        rows.append(pd.DataFrame({
            "celltype": name, "gene": data.genes, "amp_A": A[:, 0], "amp_T": A[:, 1], "sd_A": sd[:, 0],
            "sd_T": sd[:, 1], "z_A": A[:, 0] / sd[:, 0], "z_T": A[:, 1] / sd[:, 1], "onset_A": onset[:, 0],
            "onset_T": onset[:, 1], "effect": A[:, 0] + A[:, 1], "main_axis": main,
            "onset": np.where(main == "A", onset[:, 0], onset[:, 1]), "slope_A": slope[:, 0],
            "slope_T": slope[:, 1], "donor_sd": dsd,
            "onset_reliable": np.abs(np.where(main == "A", A[:, 0], A[:, 1])) >= 0.1}))
    T = pd.concat(rows, ignore_index=True)
    if tests is not None:
        T = T.merge(tests, on=["celltype", "gene"], how="left")
    return T


def donor_fit(model, data, tau, z=None):
    """{cell type: (donor names, genes x donors)} change at each donor vs the earliest donor."""
    zb = type_mean_z(model, data, z)
    out = {}
    for k, name in enumerate(data.celltype_names):
        ud = np.unique(data.donor[data.celltype == k])
        if len(ud) == 0:
            continue
        dn = np.array([data.donor_names[i] for i in ud])
        t = tau.loc[dn, ["tau_A", "tau_T"]].to_numpy(np.float32)
        Fk = trajectories(model, t, k, zb[k]).T                         # G x D
        out[name] = (dn, Fk - Fk[:, [np.argmin(t.sum(1))]])
    return out


def curves(model, data, tau, z=None, n=51):
    """Per cell type: f along tau_A (tau_T at median) and along tau_T (tau_A at median); float16."""
    zb = type_mean_z(model, data, z)
    g = np.linspace(0, 1, n, dtype=np.float32)
    mA, mT = float(tau["tau_A"].median()), float(tau["tau_T"].median())
    CA = np.stack([trajectories(model, np.c_[g, np.full(n, mT)], k, zb[k]) for k in range(len(zb))])
    CT = np.stack([trajectories(model, np.c_[np.full(n, mA), g], k, zb[k]) for k in range(len(zb))])
    return {"grid": g, "along_A": CA.astype(np.float16), "along_T": CT.astype(np.float16),
            "celltypes": np.array(data.celltype_names), "genes": np.array(data.genes)}


# ------------------------------------------------------------------------------- counterfactual export
def _fill(states, xs, ys):
    """Values at `states` from observed (xs, ys): interpolate inside, linear extrapolation outside."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    s = np.asarray(states, float)
    if len(xs) == 0:
        return np.full(len(s), 0.5)
    if len(xs) == 1:
        return np.full(len(s), ys[0])
    out = np.interp(s, xs, ys)
    lo, hi = s < xs[0], s > xs[-1]
    out[lo] = ys[0] + (s[lo] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    out[hi] = ys[-1] + (s[hi] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return np.clip(out, 0.0, 1.0)


def stage_tau_map(data, tau, axis, states, other="median"):
    """states x 2 matrix (tau_A, tau_T) used to generate each stage."""
    col = AXIS_COL[axis]
    own, oth = ("tau_A", "tau_T") if axis == "A" else ("tau_T", "tau_A")
    st = data.donors[col].reindex(tau.index)
    ok = st >= 0
    g = pd.DataFrame({"s": st[ok], "own": tau.loc[ok, own], "oth": tau.loc[ok, oth]}).groupby("s").median()
    t_own = np.maximum.accumulate(_fill(states, g.index, g["own"]))
    t_oth = (_fill(states, g.index, g["oth"]) if other == "coupled"
             else np.full(len(states), float(tau[oth].median())))
    M = np.zeros((len(states), 2), np.float32)
    M[:, 0 if axis == "A" else 1] = t_own
    M[:, 1 if axis == "A" else 0] = t_oth
    return M, g.reset_index()


def pick_cells(data, n_per_type, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(len(data.celltype_names)):
        ii = np.where(data.celltype == k)[0]
        if len(ii) == 0:
            continue
        don = data.donor[ii]
        ud = np.unique(don)
        cap = int(np.ceil(n_per_type / len(ud)))
        for d in ud:
            jj = ii[don == d]
            rows.append(jj if len(jj) <= cap else rng.choice(jj, cap, replace=False))
    return np.sort(np.concatenate(rows))


def _log1p_cp10k_counts(X):
    X = np.asarray(X, np.float32)
    return np.log1p(X / np.maximum(X.sum(1, keepdims=True), 1e-12) * 1e4)


@torch.no_grad()
def export_counterfactual(model, data, tau, out_npz, axis, states, labels, stage_name, other="median",
                          genes=None, n_per_type=6000, seed=0, chunk=4096, use_donor_effect=False, extra=None):
    """Write braak_spatial-compatible npz: L[state, cell, gene] float16 = log1p CP10k generated at each stage.

    tau        posterior donor tau (train.donor_tau) used for the stage -> tau mapping
    axis       "T" (Braak) or "A" (Thal);  stage_name: donor-table column for the measured check
               (Braak_num / Thal_num)
    other      "median" | "coupled" (see module doc)
    Every generated cell keeps its own cell state z (encoder mean) and cell type; the technical batch is
    averaged, cell quality is set to the median, donor covariates (age, sex, quality) to the cohort mean,
    donor random effects are left out (population level)."""
    dev = next(model.parameters()).device
    rows = pick_cells(data, n_per_type, seed)
    gidx = np.arange(data.n_genes) if genes is None else np.array([data.genes.index(g) for g in genes
                                                                  if g in data.genes])
    gnames = [data.genes[i] for i in gidx]
    M, table = stage_tau_map(data, tau, axis, states, other)
    T = _Tensors(data, dev)
    qc_med = float(np.median(data.qc))
    L = np.zeros((len(states), len(rows), len(gidx)), np.float16)
    gsel = torch.as_tensor(gidx, device=dev)
    for st in range(0, len(rows), chunk):
        r = rows[st:st + chunk]
        x = T.x(r)
        ct, bt, dn = T.ct[r], T.bt[r], T.donor[r]
        mu, _ = model.encode(x, ct, bt)
        qc = torch.full((len(r),), qc_med, device=dev)
        for s in range(len(states)):
            tau_s = torch.as_tensor(np.repeat(M[s][None], len(r), 0), device=dev)
            eta = model.decode_eta(mu, ct, bt, qc, dn, tau_s, sample=False, batch_mean=True,
                                   use_re=use_donor_effect, use_cov=False)
            p = F.softmax(eta, 1)[:, gsel]
            L[s, st:st + len(r)] = torch.log1p(p * 1e4).cpu().numpy().astype(np.float16)
    observed = _log1p_cp10k_counts(data.X[rows].toarray())[:, gidx].astype(np.float16)
    obs = data.obs.iloc[rows]
    sub = np.array([data.celltype_names[k] for k in data.celltype[rows]])
    sup = obs["supertype"].astype(str).to_numpy() if "supertype" in obs else sub
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez_compressed(out_npz, L=L, observed=observed, genes=np.array(gnames),
                        states=np.array(states, float), labels=np.array(labels), stage=np.array(stage_name),
                        cell_id=data.cell_ids[rows].astype(str),
                        donor=np.array([data.donor_names[i] for i in data.donor[rows]]),
                        subclass=sub, supertype=sup, tau=M)
    meta = {"axis": axis, "other": other, "stage": stage_name, "states": list(map(float, states)),
            "tau_per_state": M.tolist(), "stage_tau_medians": table.to_dict(orient="list"),
            "n_cells": int(len(rows)), "n_genes": int(len(gidx)), "use_donor_effect": use_donor_effect,
            **(extra or {})}
    with open(out_npz.replace(".npz", ".json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    return out_npz, M

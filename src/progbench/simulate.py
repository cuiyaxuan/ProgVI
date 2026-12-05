"""
Simulator of post-mortem single-nucleus data along latent disease progression, with known truth.

Generative story (one dataset = one cohort of donors):

  donors     two latent progression times per donor, tau_A (amyloid) and tau_T (tau), in [0, 1],
             correlated (axis_corr) and skewed towards late disease (like SEA-AD)
  observed   Thal  = ordinal cut of tau_A + noise (0-5)
             Braak = ordinal cut of tau_T + noise (0-6)
             CPS   = continuous mix of both + noise (0-1)
             age, sex, quality (RNA-quality / agonal state, e.g. mito fraction); quality can be
             correlated with progression (confound) -> classic false-positive trap
  cells      cell types with baseline profiles, a continuous within-type state z per cell,
             cell-type proportions that change with tau_T (vulnerable types are lost)
  genes      per cell type, a fraction of genes is AFFECTED: a sigmoid change along the amyloid
             axis (A), the tau axis (T) or the shared process (AT) with known sign, size, onset, width; some effects depend on the cell
             state z (state-specific); a separate QUALITY program responds only to quality
  donors x   random effect per donor x cell type x gene (biological + technical donor noise):
  genes      the reason why cells are not independent replicates
  counts     negative binomial (gamma-Poisson)

Truth that a method can be scored against:
  truth.csv  one row per (celltype, gene): affected, axis, sign, logfc, onset, width, alpha
             (state dependence), is_quality_gene
  donors.csv true tau_A, tau_T next to the observed Braak / Thal / CPS
  f(tau)     the true log-scale change of every gene for every donor (truth_effect())
"""
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm


@dataclass
class SimConfig:
    n_donors: int = 84
    n_celltypes: int = 6
    n_genes: int = 500
    cells_per_donor_type: int = 120        # average; varies with donor and composition change
    axis_corr: float = 0.65                # correlation of the latent amyloid and tau times
    late_skew: float = 1.6                 # >1 pushes donors to late stages (SEA-AD-like)
    stage_noise: float = 0.06              # noise on tau before cutting into Braak / Thal stages
    cps_noise: float = 0.05
    confound: float = 0.5                  # corr(quality, mean progression time)
    frac_affected: float = 0.15            # affected genes per cell type
    frac_state_dependent: float = 0.3      # of affected genes, effect depends on cell state z
    frac_shared_axis: float = 0.4          # of affected genes, respond to the shared process (tau_A + tau_T) / 2
    logfc_range: tuple = (0.3, 1.2)        # natural-log fold change from tau=0 to tau=1
    onset_range: tuple = (0.15, 0.85)
    width_range: tuple = (0.03, 0.15)
    frac_quality_genes: float = 0.05       # genes driven by quality only (not by disease)
    quality_effect: float = 0.5
    donor_sd: float = 0.2                  # donor x celltype x gene random effect (log scale)
    composition_effect: float = 0.8        # loss of vulnerable cell types along tau_T
    n_vulnerable: int = 1
    nb_theta: float = 8.0                  # NB dispersion (larger = closer to Poisson)
    mean_library: float = 2500.0
    seed: int = 0
    name: str = "scenario"
    extra: dict = field(default_factory=dict)


def _stage_cut(t, n_levels, noise, rng):
    """Ordinal staging of a latent time: equal-width bins on tau + noise -> 0..n_levels-1."""
    x = np.clip(t + rng.normal(0, noise, len(t)), 0, 1 - 1e-9)
    return np.floor(x * n_levels).astype(int)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def trajectory(tau, onset, width, logfc):
    """Sigmoid change normalised to 0 at tau=0 and logfc at tau=1. Broadcasts."""
    s = _sigmoid((tau - onset) / width)
    s0 = _sigmoid((0 - onset) / width)
    s1 = _sigmoid((1 - onset) / width)
    return logfc * (s - s0) / (s1 - s0)


def simulate(cfg: SimConfig):
    rng = np.random.default_rng(cfg.seed)
    D, K, G = cfg.n_donors, cfg.n_celltypes, cfg.n_genes

    # ---------------------------------------------------------------- donors
    cov = np.array([[1, cfg.axis_corr], [cfg.axis_corr, 1]])
    u = rng.multivariate_normal([0, 0], cov, size=D)
    tau = norm.cdf(u) ** (1.0 / cfg.late_skew)              # skewed towards late disease
    tauA, tauT = tau[:, 0], tau[:, 1]
    donors = pd.DataFrame({
        "donor": [f"D{d:03d}" for d in range(D)],
        "tau_A": tauA, "tau_T": tauT,
        "Thal": _stage_cut(tauA, 6, cfg.stage_noise, rng),
        "Braak": _stage_cut(tauT, 7, cfg.stage_noise, rng),
        "CPS": np.clip(0.4 * tauA + 0.6 * tauT + rng.normal(0, cfg.cps_noise, D), 0, 1),
        "age": rng.normal(86, 6, D).round(1),
        "sex": rng.integers(0, 2, D),
    })
    zt = (tau.mean(1) - tau.mean()) / tau.mean(1).std()
    donors["quality"] = cfg.confound * zt + np.sqrt(1 - cfg.confound ** 2) * rng.normal(0, 1, D)
    donors = donors.set_index("donor")

    # ---------------------------------------------------------------- genes & cell types
    base = rng.normal(-0.5, 1.4, G)                          # shared log-scale expression
    ct_base = base[None, :] + rng.normal(0, 0.4, (K, G))
    markers = rng.random((K, G)) < 0.08
    ct_base += markers * rng.normal(2.0, 0.5, (K, G))
    state_load = rng.normal(0, 0.35, (K, G)) * (rng.random((K, G)) < 0.3)
    q_genes = rng.random(G) < cfg.frac_quality_genes
    q_load = np.where(q_genes, rng.choice([-1, 1], G) * cfg.quality_effect * rng.uniform(0.6, 1.4, G), 0)
    vulnerable = rng.choice(K, cfg.n_vulnerable, replace=False)

    truth = []
    eff = {}
    for k in range(K):
        aff = (rng.random(G) < cfg.frac_affected) & ~q_genes
        r = rng.random(G)
        axis = np.where(r < cfg.frac_shared_axis, "AT",
                        np.where(r < cfg.frac_shared_axis + (1 - cfg.frac_shared_axis) / 2, "A", "T"))
        sign = rng.choice([-1, 1], G)
        lfc = sign * rng.uniform(*cfg.logfc_range, G)
        onset = rng.uniform(*cfg.onset_range, G)
        width = rng.uniform(*cfg.width_range, G)
        alpha = np.where(rng.random(G) < cfg.frac_state_dependent, rng.normal(0, 0.8, G), 0.0)
        for g in range(G):
            truth.append({"celltype": f"CT{k}", "gene": f"G{g:04d}", "affected": bool(aff[g]),
                          "axis": axis[g] if aff[g] else "none", "sign": int(sign[g]) if aff[g] else 0,
                          "logfc": float(lfc[g]) if aff[g] else 0.0, "onset": float(onset[g]) if aff[g] else np.nan,
                          "width": float(width[g]) if aff[g] else np.nan,
                          "alpha": float(alpha[g]) if aff[g] else 0.0, "is_quality_gene": bool(q_genes[g]),
                          "vulnerable_celltype": bool(k in vulnerable)})
        eff[k] = dict(aff=aff, axis=axis, lfc=lfc, onset=onset, width=width, alpha=alpha)
    truth = pd.DataFrame(truth)

    # ---------------------------------------------------------------- cells
    donor_re = rng.normal(0, cfg.donor_sd, (D, K, G))
    rows, cols, vals, obs = [], [], [], []
    n0 = 0
    for d in range(D):
        props = np.ones(K)
        props[vulnerable] *= np.exp(-cfg.composition_effect * 2 * tauT[d])
        props /= props.sum()
        n_d = rng.poisson(cfg.cells_per_donor_type * K * rng.uniform(0.7, 1.3))
        ct = rng.choice(K, n_d, p=props)
        for k in range(K):
            idx = np.where(ct == k)[0]
            n = len(idx)
            if n == 0:
                continue
            e = eff[k]
            z = rng.normal(0, 1, n)
            t_axis = np.where(e["axis"] == "A", tauA[d],
                              np.where(e["axis"] == "T", tauT[d], 0.5 * (tauA[d] + tauT[d])))   # per gene
            f = np.where(e["aff"], trajectory(t_axis, e["onset"], e["width"], e["lfc"]), 0.0)
            logmu = (ct_base[k][None, :] + z[:, None] * state_load[k][None, :]
                     + f[None, :] * (1 + e["alpha"][None, :] * z[:, None])
                     + q_load[None, :] * donors["quality"].iloc[d] + donor_re[d, k][None, :])
            lib = cfg.mean_library * np.exp(rng.normal(0, 0.35, n) - 0.15 * donors["quality"].iloc[d])
            p = np.exp(logmu - logmu.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            mu = p * lib[:, None]
            lam = rng.gamma(cfg.nb_theta, mu / cfg.nb_theta)
            X = rng.poisson(lam)
            r, c = np.nonzero(X)
            rows.append(r + n0)
            cols.append(c)
            vals.append(X[r, c])
            for i in range(n):
                obs.append((f"c{n0 + i}", donors.index[d], f"CT{k}", z[i]))
            n0 += n
    counts = sp.csr_matrix((np.concatenate(vals).astype(np.float32), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(n0, G))
    obs = pd.DataFrame(obs, columns=["cell", "donor", "celltype", "state_z"]).set_index("cell")
    obs["n_counts"] = np.asarray(counts.sum(1)).ravel()
    genes = [f"G{g:04d}" for g in range(G)]
    return {"counts": counts, "obs": obs, "donors": donors, "genes": genes, "truth": truth, "config": asdict(cfg)}


def truth_effect(truth_row, donors):
    """True log-scale change of one (celltype, gene) at every donor (cell-state average)."""
    if not truth_row["affected"]:
        return np.zeros(len(donors))
    a, b = donors["tau_A"].to_numpy(), donors["tau_T"].to_numpy()
    t = a if truth_row["axis"] == "A" else (b if truth_row["axis"] == "T" else 0.5 * (a + b))
    return trajectory(t, truth_row["onset"], truth_row["width"], truth_row["logfc"])


def save(ds, outdir):
    os.makedirs(outdir, exist_ok=True)
    sp.save_npz(os.path.join(outdir, "counts.npz"), ds["counts"])
    ds["obs"].to_csv(os.path.join(outdir, "obs.csv.gz"))
    ds["donors"].to_csv(os.path.join(outdir, "donors.csv"))
    ds["truth"].to_csv(os.path.join(outdir, "truth.csv.gz"), index=False)
    with open(os.path.join(outdir, "genes.txt"), "w") as fh:
        fh.write("\n".join(ds["genes"]) + "\n")
    with open(os.path.join(outdir, "config.json"), "w") as fh:
        json.dump(ds["config"], fh, indent=2)


def load(indir):
    return {"counts": sp.load_npz(os.path.join(indir, "counts.npz")).tocsr(),
            "obs": pd.read_csv(os.path.join(indir, "obs.csv.gz"), index_col=0),
            "donors": pd.read_csv(os.path.join(indir, "donors.csv"), index_col=0),
            "truth": pd.read_csv(os.path.join(indir, "truth.csv.gz")),
            "genes": open(os.path.join(indir, "genes.txt")).read().split(),
            "config": json.load(open(os.path.join(indir, "config.json"))),
            "path": indir}


def to_anndata(ds):
    """Optional: AnnData view for methods that need it (PIANO, scvi-tools, LEMUR via zellkonverter)."""
    import anndata as ad
    obs = ds["obs"].join(ds["donors"], on="donor")
    a = ad.AnnData(ds["counts"].astype(np.float32), obs=obs, var=pd.DataFrame(index=ds["genes"]))
    for c in ["donor", "celltype"]:
        a.obs[c] = a.obs[c].astype("category")
    a.obs["sex"] = a.obs["sex"].map({0: "F", 1: "M"}).astype("category")
    return a

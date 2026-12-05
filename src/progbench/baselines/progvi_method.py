"""ProgVI v2.1 in the benchmark (progvi/ package of this project).

Variants scored from ONE training run:
  progvi         effects / onsets / trajectories from the model; p-values from the donor-level 1-df
                  progression test (one slope on (tau_A + tau_T) / 2, tau from the stages only); axis from p_A / p_T
  progvi21_joint   same model, p-values from the 2-df joint test (tau_A and tau_T separately)
  progvi21_postp   1-df progression test with the posterior tau (expression-informed; exploratory)
  progvi21_amp     ranking by the model's posterior amplitude z-score (no p-values)
"""
import numpy as np
from scipy import stats

from .base import Method, MethodResult

COLS = ["celltype", "gene", "effect", "score", "pvalue", "onset", "p_A", "p_T", "amp_A", "amp_T",
        "onset_A", "onset_T", "z_A", "z_T", "q", "p_prog", "q_prog", "donor_sd"]


def _table(T, p_col="p_prog", score="p"):
    T = T.copy()
    if score == "p":
        T["pvalue"] = T[p_col]
        T["score"] = -np.log10(np.clip(T[p_col].to_numpy(float), 1e-300, 1))
    else:
        T["score"] = np.maximum(np.abs(T["z_A"]), np.abs(T["z_T"]))
        for c in ("pvalue", "p_A", "p_T"):
            T[c] = np.nan
    return T[[c for c in COLS if c in T.columns]]


class ProgVIMethod(Method):
    name = "progvi"
    requires = ["torch"]
    uses_gpu = True

    def fit(self, ds):
        from progvi import calibrate, export, train
        from progvi.data import from_sim
        from progvi.model import ProgVIConfig
        data = from_sim(ds)
        cfg = ProgVIConfig(epochs=int(self.kw.get("progvi_epochs", 40)), seed=int(self.kw.get("seed", 0)),
                           **(self.kw.get("cfg_overrides") or {}))
        model, hist = train.fit(data, cfg, log=print, log_every=10)
        z = train.encode_cells(model, data)
        tau_post = train.donor_tau(model, data)
        tau_stage = calibrate.tau_from_stages(model, data)
        T = export.gene_table(model, data, z, calibrate.donor_tests(data, tau_stage))
        T2 = export.gene_table(model, data, z, calibrate.donor_tests(data, tau_post))
        fits = export.donor_fit(model, data, tau_post, z)
        info = {"history": hist.to_dict(orient="list"), "cfg": cfg.__dict__, **train.hyperparameters(model)}
        if {"tau_A", "tau_T"} <= set(ds["donors"].columns):          # simulation truth available
            tr = ds["donors"].loc[tau_post.index]
            for a in ("A", "T"):
                info[f"tau{a}_spearman_post"] = float(stats.spearmanr(tau_post[f"tau_{a}"], tr[f"tau_{a}"])[0])
                info[f"tau{a}_spearman_stage"] = float(stats.spearmanr(tau_stage[f"tau_{a}"], tr[f"tau_{a}"])[0])
            print("tau recovery (Spearman with true tau):",
                  {k: round(v, 3) for k, v in info.items() if k.startswith("tau")}, flush=True)
        print("learned priors:", {k: info[k] for k in ("amp_prior_pi_null", "amp_prior_slab_sd")}, flush=True)
        info["variants"] = {"progvi21_joint": MethodResult(_table(T, "pvalue"), fits),
                            "progvi21_postp": MethodResult(_table(T2), fits),
                            "progvi21_amp": MethodResult(_table(T, score="amp"), fits)}
        info["donor_tau"] = tau_post.join(tau_stage, rsuffix="_stage")
        return MethodResult(_table(T), fits, info)

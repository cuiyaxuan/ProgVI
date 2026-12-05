"""Donor-level (pseudobulk) baselines: the statistically standard way to test donor covariates.

  pb_linear       log mu ~ stage (linear) + age + sex                  quasi-Poisson, Wald test
  pb_spline       log mu ~ B-spline(stage) + age + sex                 quasi-Poisson, F test, onset
  pb_ordinal      log mu ~ stage as categories (sparse levels merged)  F test
  pb_joint        log mu ~ Braak + Thal + age + sex                    axis attribution (p_A, p_T)
  cell_naive      = pb_linear with Poisson variance (phi = 1): what a cell-level model that treats
                    cells as independent replicates effectively does -> anti-conservative
  *_q             same, adjusted for the quality covariate (mito-like)
  *_truetau       same, but on the TRUE latent time (oracle: what perfect staging would give)
"""
import numpy as np
import pandas as pd

from .. import glm
from .base import Method, MethodResult


def _design(dd, cols):
    Z = [np.ones(len(dd))]
    for c in cols:
        v = dd[c].to_numpy(float)
        Z.append((v - v.mean()) / (v.std() + 1e-9))
    return np.column_stack(Z)


class _PB(Method):
    stage = "CPS"           # donor covariate used as the disease axis
    joint_cols = ("Braak", "Thal")   # (tau-like, amyloid-like) columns for kind == "joint"
    kind = "linear"         # linear | spline | ordinal | joint
    adjust_quality = False
    phi_fixed = None
    n_internal = 2
    min_cells = 10
    norm = "mor"            # mor (median-of-ratios) | lib
    engine = "qp"           # qp (quasi-Poisson GLM) | lm (limma-style linear model on log2-CPM)

    def fit(self, ds):
        donors = ds["donors"]
        rows, fits = [], {}
        covs = ["age", "sex"] + (["quality"] if self.adjust_quality else [])
        for ct in sorted(ds["obs"]["celltype"].unique()):
            ud, Y, ncell = glm.pseudobulk(ds, ct, self.min_cells)
            dd = donors.loc[ud]
            offset = glm.size_factors(Y, self.norm)
            Yg = Y.T                                                     # genes x donors
            Zc = _design(dd, covs)
            out = {"celltype": ct, "gene": ds["genes"]}
            if self.kind == "joint":
                xB = dd[self.joint_cols[0]].to_numpy(float)
                xT = dd[self.joint_cols[1]].to_numpy(float)
                X = np.column_stack([Zc, xB, xT])
                B, cov, phi, mu, dev = glm.irls(Yg, X, offset, phi_fixed=self.phi_fixed)
                df = len(ud) - X.shape[1]
                _, pT = glm.wald(B, cov, X.shape[1] - 2, df)
                _, pA = glm.wald(B, cov, X.shape[1] - 1, df)
                fit = B[:, -2:-1] * (xB - xB.min())[None] + B[:, -1:] * (xT - xT.min())[None]
                p = np.minimum(1, 2 * np.minimum(pA, pT))
                eff = B[:, -2] * (xB.max() - xB.min()) + B[:, -1] * (xT.max() - xT.min())
                out.update(effect=eff, pvalue=p, p_A=pA, p_T=pT, onset=np.nan)
            else:
                x = dd[self.stage].to_numpy(float)
                if self.kind == "linear":
                    S = ((x - x.min()) / (x.max() - x.min() + 1e-9))[:, None]
                elif self.kind == "spline":
                    S = glm.bspline_basis(x, self.n_internal)
                else:                                                    # ordinal: merge levels with < 3 donors
                    lv = np.sort(np.unique(x))
                    cnt = {v: (x == v).sum() for v in lv}
                    groups, cur = [], []
                    for v in lv:
                        cur.append(v)
                        if sum(cnt[c] for c in cur) >= 3:
                            groups.append(cur)
                            cur = []
                    if cur:
                        if groups:
                            groups[-1] += cur
                        else:
                            groups.append(cur)
                    gid = np.array([next(i for i, g in enumerate(groups) if v in g) for v in x])
                    S = np.column_stack([(gid == i).astype(float) for i in range(1, len(groups))])
                X = np.column_stack([Zc, S])
                df = len(ud) - X.shape[1]
                k = S.shape[1]
                if self.engine == "lm":
                    B, cov, s2, rss = glm.ols_logcpm(Yg, X, offset)
                    B = B * np.log(2)                                     # log2 -> natural log scale
                    if k == 1:
                        _, p = glm.wald(B / np.log(2), cov, X.shape[1] - 1, df)
                    else:
                        _, _, _, rss0 = glm.ols_logcpm(Yg, Zc, offset)
                        F = (rss0 - rss) / k / (rss / df)
                        from scipy import stats as _st
                        p = _st.f.sf(F, k, df)
                else:
                    B, cov, phi, mu, dev = glm.irls(Yg, X, offset, phi_fixed=self.phi_fixed)
                    if k == 1:
                        _, p = glm.wald(B, cov, X.shape[1] - 1, df)
                    else:
                        _, _, _, _, dev0 = glm.irls(Yg, Zc, offset, phi_fixed=self.phi_fixed)
                        _, p = glm.f_test(dev0, dev, phi, k, df)
                Bs = B[:, -k:]
                fit = Bs @ S.T
                fit = fit - fit[:, [np.argmin(x)]]                           # change vs earliest donor
                # trajectory on a grid -> effect (late - early) and onset
                if self.kind == "ordinal":
                    grid_vals = fit[:, np.argsort(x)]
                    gx = np.sort(x)
                else:
                    gx = np.linspace(x.min(), x.max(), 101)
                    Sg = ((gx - x.min()) / (x.max() - x.min() + 1e-9))[:, None] if self.kind == "linear" \
                        else glm.bspline_basis(gx, self.n_internal, knots_from=x)
                    grid_vals = Bs @ Sg.T
                    grid_vals = grid_vals - grid_vals[:, [0]]
                eff = grid_vals[:, -1]
                half = np.abs(grid_vals) >= 0.5 * np.abs(eff)[:, None]
                first = half.argmax(1)
                gxs = (gx - gx.min()) / (gx.max() - gx.min() + 1e-9)
                out.update(effect=eff, pvalue=p, onset=gxs[first] if self.kind == "spline" else np.nan)
            t = pd.DataFrame(out)
            t["score"] = -np.log10(np.clip(t["pvalue"], 1e-300, 1))
            rows.append(t)
            fits[ct] = (np.asarray(ud), fit)
        return MethodResult(pd.concat(rows, ignore_index=True), fits,
                            {"stage": self.stage, "kind": self.kind, "adjust_quality": self.adjust_quality})


def make(name, stage, kind, adjust_quality=False, phi_fixed=None, joint_cols=("Braak", "Thal"), norm="mor",
         engine="qp"):
    return type(name, (_PB,), {"name": name, "stage": stage, "kind": kind, "joint_cols": joint_cols,
                               "adjust_quality": adjust_quality, "phi_fixed": phi_fixed, "norm": norm,
                               "engine": engine})


PB_METHODS = {
    "pb_linear_cps": make("pb_linear_cps", "CPS", "linear"),
    "pb_spline_cps": make("pb_spline_cps", "CPS", "spline"),
    "pb_spline_cps_q": make("pb_spline_cps_q", "CPS", "spline", adjust_quality=True),
    "pb_ordinal_braak": make("pb_ordinal_braak", "Braak", "ordinal"),
    "pb_ordinal_thal": make("pb_ordinal_thal", "Thal", "ordinal"),
    "pb_joint_braak_thal": make("pb_joint_braak_thal", None, "joint"),
    "pb_joint_braak_thal_q": make("pb_joint_braak_thal_q", None, "joint", adjust_quality=True),
    "cell_naive_cps": make("cell_naive_cps", "CPS", "linear", phi_fixed=1.0, norm="lib"),
    "pb_lm_spline_cps_q": make("pb_lm_spline_cps_q", "CPS", "spline", adjust_quality=True, engine="lm"),
    "pb_spline_cps_q_libnorm": make("pb_spline_cps_q_libnorm", "CPS", "spline", adjust_quality=True, norm="lib"),
    "pb_spline_truetauT": make("pb_spline_truetauT", "tau_T", "spline"),
    "pb_spline_truetauA": make("pb_spline_truetauA", "tau_A", "spline"),
    "oracle_joint_truetau": make("oracle_joint_truetau", None, "joint", adjust_quality=True,
                                 joint_cols=("tau_T", "tau_A")),
}

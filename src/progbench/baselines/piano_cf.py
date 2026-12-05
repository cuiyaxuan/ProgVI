"""PIANO counterfactual baseline (the method used in braak_spatial / thal_spatial).

Train one PIANO model on all cells (cell type as a categorical covariate is NOT used: the latent
keeps cell identity), continuous covariates = stage + age + quality, categorical = sex.
Counterfactual expression at stage values on a grid -> per cell type mean log1p CP10k ->
change vs the earliest grid point. PIANO has no donor-level test: score = |change|.
"""
import inspect

import numpy as np
import pandas as pd

from .base import Method, MethodResult


def _dense(x):
    if hasattr(x, "X") and hasattr(x, "obs"):
        x = x.X
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, np.float32)


class PianoCF(Method):
    name = "piano_cf_cps"
    requires = ["piano", "anndata", "torch"]
    uses_gpu = True
    stage = "CPS"

    def fit(self, ds):
        from piano import Composer
        from ..simulate import to_anndata
        a = to_anndata(ds)
        cont = [self.stage, "age", "quality"]
        for c in cont:
            a.obs[c] = a.obs[c].astype(np.float32)
        import tempfile, os
        tmp = tempfile.mkdtemp(prefix="piano_bench_")
        gs = os.path.join(tmp, "genes.txt")
        pd.Series(a.var_names).to_csv(gs, index=False, header=False)
        kw = dict(categorical_covariate_keys=["sex"], continuous_covariate_keys=cont, geneset_path=gs,
                  outdir=tmp, run_name="bench", random_seed=self.kw.get("seed", 0),
                  max_epochs=self.kw.get("max_epochs", 100), compile_model=False, memory_mode="GPU")
        ok = set(inspect.signature(Composer.__init__).parameters)
        kw = {k: v for k, v in kw.items() if k in ok}
        pianist = Composer(a, **kw)
        pianist.run_pipeline()
        x = ds["donors"][self.stage].to_numpy(float)
        grid = np.linspace(x.min(), x.max(), self.kw.get("n_grid", 11))
        fixed = {"age": float(np.median(a.obs["age"])), "quality": float(np.median(a.obs["quality"]))}
        cts = sorted(a.obs["celltype"].unique())
        rng = np.random.default_rng(0)
        idx = {ct: rng.choice(np.where(a.obs["celltype"] == ct)[0],
                              min(self.kw.get("cells_per_type", 2000), int((a.obs["celltype"] == ct).sum())),
                              replace=False) for ct in cts}
        fn = pianist.get_counterfactual
        params = inspect.signature(fn).parameters
        means = {ct: [] for ct in cts}
        for gval in grid:
            cov = {self.stage: float(gval), **fixed}
            for ct in cts:
                sub = a[np.sort(idx[ct])].copy()
                kw2 = {"covariates": cov} if "covariates" in params else {}
                M = _dense(fn(adata=sub, **kw2) if "adata" in params else fn(sub, **kw2))
                L = np.log1p(M / np.maximum(M.sum(1, keepdims=True), 1e-12) * 1e4)
                means[ct].append(L.mean(0))
        rows, fits = [], {}
        for ct in cts:
            T = np.vstack(means[ct]).T                       # genes x grid
            T = T - T[:, [0]]
            eff = T[:, -1]
            half = np.abs(T) >= 0.5 * np.abs(eff)[:, None]
            onset = (np.linspace(0, 1, len(grid)))[half.argmax(1)]
            rows.append(pd.DataFrame({"celltype": ct, "gene": ds["genes"], "effect": eff, "pvalue": np.nan,
                                      "score": np.abs(eff), "onset": onset}))
            don = ds["donors"].index.to_numpy()
            fits[ct] = (don, np.vstack([np.interp(x, grid, T[g]) for g in range(T.shape[0])]))
        return MethodResult(pd.concat(rows, ignore_index=True), fits, {"stage": self.stage})

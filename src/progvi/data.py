"""CellData: the one input format of ProgVI (built from a progbench simulation or a SEA-AD h5ad)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class CellData:
    X: sp.csr_matrix              # raw counts, cells x genes (float32)
    genes: list
    cell_ids: np.ndarray
    celltype: np.ndarray          # int codes (model cell type = subclass for SEA-AD)
    celltype_names: list
    batch: np.ndarray             # int codes (technical batch, e.g. method_pcr; 0 if none)
    batch_names: list
    donor: np.ndarray             # int codes
    donor_names: list
    qc: np.ndarray                # standardised cell-level quality (e.g. log mito fraction)
    donors: pd.DataFrame          # index = donor_names; Braak (int, -1 missing), Thal, CPS (nan), age, sex, quality
    obs: pd.DataFrame             # per cell extra columns kept for export (subclass, supertype, ...)

    @property
    def n_cells(self):
        return self.X.shape[0]

    @property
    def n_genes(self):
        return self.X.shape[1]

    def lib(self):
        return np.asarray(self.X.sum(1)).ravel().astype(np.float32)

    def donor_cells(self):
        return [np.where(self.donor == d)[0] for d in range(len(self.donor_names))]

    def subset(self, rows):
        rows = np.asarray(rows)
        return CellData(self.X[rows], self.genes, self.cell_ids[rows], self.celltype[rows], self.celltype_names,
                        self.batch[rows], self.batch_names, self.donor[rows], self.donor_names, self.qc[rows],
                        self.donors, self.obs.iloc[rows])


def _codes(values):
    names = sorted(pd.unique(pd.Series(values).astype(str)))
    m = {n: i for i, n in enumerate(names)}
    return np.array([m[v] for v in pd.Series(values).astype(str)]), names


def _std(x):
    x = np.asarray(x, np.float32)
    s = np.nanstd(x)
    return np.nan_to_num((x - np.nanmean(x)) / (s if s > 0 else 1.0)).astype(np.float32)


def from_sim(ds):
    """progbench simulation -> CellData (cell quality = the donor's quality)."""
    obs = ds["obs"]
    ct, ctn = _codes(obs["celltype"])
    dn = list(ds["donors"].index.astype(str))
    dmap = {d: i for i, d in enumerate(dn)}
    don = np.array([dmap[d] for d in obs["donor"].astype(str)])
    donors = ds["donors"].copy()
    donors.index = donors.index.astype(str)
    qc = _std(donors["quality"].to_numpy()[don])
    o = obs.copy()
    o["subclass"] = o["celltype"]
    o["supertype"] = o["celltype"]
    return CellData(ds["counts"].astype(np.float32).tocsr(), list(ds["genes"]), obs.index.to_numpy().astype(str),
                    ct, ctn, np.zeros(len(obs), int), ["none"], don, dn, qc, donors, o)


def from_h5ad(path, donor_table, celltype_col="subclass", batch_col="method_pcr", qc_col="frac_mito",
              max_cells=None, seed=0):
    """SEA-AD prepared/<class>.h5ad (raw UMIs) + donor_metadata_cps.csv -> CellData."""
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")                       # only the selected rows are loaded
    obs = a.obs.copy()
    obs["donor"] = obs["donor"].astype(str)
    dt = pd.read_csv(donor_table, index_col=0)
    dt.index = dt.index.astype(str)
    keep = obs["donor"].isin(dt.index).to_numpy()
    rows = np.where(keep)[0]
    if max_cells and len(rows) > max_cells:                  # donor-balanced subsample
        rng = np.random.default_rng(seed)
        dons = obs["donor"].to_numpy()[rows]
        cap = int(np.ceil(max_cells / len(np.unique(dons))))
        rows = np.sort(np.concatenate([rng.choice(r, min(len(r), cap), replace=False)
                                       for r in (rows[dons == d] for d in np.unique(dons))]))
    X = a[rows].to_memory().X
    X = sp.csr_matrix(X, dtype=np.float32)
    genes = list(a.var_names.astype(str))
    a.file.close()
    obs = obs.iloc[rows]
    ct, ctn = _codes(obs[celltype_col])
    if batch_col in obs:
        bt, btn = _codes(obs[batch_col])
    else:
        bt, btn = np.zeros(len(obs), int), ["none"]
    dn = sorted(obs["donor"].unique())
    dmap = {d: i for i, d in enumerate(dn)}
    don = np.array([dmap[d] for d in obs["donor"]])
    sub = dt.loc[dn]

    def col(c, default=np.nan):
        return pd.to_numeric(sub[c], errors="coerce") if c in sub else pd.Series(default, index=sub.index)
    donors = pd.DataFrame({
        "Braak": col("Braak_num").fillna(-1).astype(int), "Thal": col("Thal_num").fillna(-1).astype(int),
        "CPS": col("CPS_Local"), "age": col("Age at Death"), "sex": col("Male"),
        "quality": col("median_frac_mito")}, index=sub.index)
    donors = donors.join(sub, rsuffix="_orig")
    qcv = pd.to_numeric(obs[qc_col], errors="coerce").to_numpy(float) if qc_col in obs else np.zeros(len(obs))
    qc = _std(np.log(np.nan_to_num(qcv, nan=np.nanmedian(qcv)) + 1e-4))
    return CellData(X, genes, obs.index.to_numpy().astype(str), ct, ctn, bt, btn, don, dn, qc,
                    donors, obs)

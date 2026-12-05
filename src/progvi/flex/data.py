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
    donors: pd.DataFrame          # index = donor_names; stage columns named in cfg.ordinal / cfg.continuous,
                                  # age, sex, quality (+ any clinical columns, kept for validation)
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


def from_prepared(path, donor_table, max_cells=None, seed=0, celltype_col="subclass", batch_col="batch",
                  qc_col="frac_mito"):
    """prepared/<class>.h5ad written by 01_prepare.py (raw UMIs; obs: donor, subclass, batch, frac_mito)
    + donors.csv (index donor; Braak, CERAD, amyloid, tangles, age, sex, quality, clinical columns)."""
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs.copy()
    obs["donor"] = obs["donor"].astype(str)
    dt = pd.read_csv(donor_table, index_col=0)
    dt.index = dt.index.astype(str)
    rows = np.where(obs["donor"].isin(dt.index).to_numpy())[0]
    if max_cells and len(rows) > max_cells:                  # donor-balanced subsample
        rng = np.random.default_rng(seed)
        dons = obs["donor"].to_numpy()[rows]
        cap = int(np.ceil(max_cells / len(np.unique(dons))))
        rows = np.sort(np.concatenate([rng.choice(r, min(len(r), cap), replace=False)
                                       for r in (rows[dons == d] for d in np.unique(dons))]))
    X = sp.csr_matrix(a[rows].to_memory().X, dtype=np.float32)
    genes = list(a.var_names.astype(str))
    a.file.close()
    obs = obs.iloc[rows]
    ct, ctn = _codes(obs[celltype_col])
    bt, btn = _codes(obs[batch_col]) if batch_col in obs else (np.zeros(len(obs), int), ["none"])
    dn = sorted(obs["donor"].unique())
    dmap = {d: i for i, d in enumerate(dn)}
    don = np.array([dmap[d] for d in obs["donor"]])
    qcv = pd.to_numeric(obs[qc_col], errors="coerce").to_numpy(float) if qc_col in obs else np.zeros(len(obs))
    qc = _std(np.log(np.nan_to_num(qcv, nan=np.nanmedian(qcv) if np.isfinite(qcv).any() else 0) + 1e-4))
    return CellData(X, genes, obs.index.to_numpy().astype(str), ct, ctn, bt, btn, don, dn, qc, dt.loc[dn].copy(), obs)


def from_anndata(adata, donors, donor_col="donor", celltype_col="cell_type", batch_col=None, qc_col=None,
                 layer=None, max_cells=None, seed=0):
    """In-memory AnnData + donor table -> CellData (the entry point for a new cohort).

    adata    cells x genes with RAW counts in adata.X or adata.layers[layer]; obs must contain donor_col and
             celltype_col; batch_col (technical batch) and qc_col (a positive per-cell quality value such as the
             mitochondrial fraction, log-transformed and standardised here) are optional.
    donors   DataFrame indexed by donor id with the stage columns named in ProgVIConfig.ordinal / .continuous
             (e.g. "Braak", "Thal" or "CERAD") and, when available, "age", "sex" (1 = male) and "quality"; these
             three are covariates of the donor-level test. Missing values: NaN.
    Cells of donors that are not in `donors` are dropped; max_cells gives a donor-balanced subsample."""
    obs = adata.obs.copy()
    obs["donor"] = obs[donor_col].astype(str)
    dt = donors.copy()
    dt.index = dt.index.astype(str)
    rows = np.where(obs["donor"].isin(dt.index).to_numpy())[0]
    if len(rows) == 0:
        raise ValueError("no cell belongs to a donor of the donor table (check donor ids)")
    if max_cells and len(rows) > max_cells:                  # donor-balanced subsample
        rng = np.random.default_rng(seed)
        dons = obs["donor"].to_numpy()[rows]
        cap = int(np.ceil(max_cells / len(np.unique(dons))))
        rows = np.sort(np.concatenate([rng.choice(r, min(len(r), cap), replace=False)
                                       for r in (rows[dons == d] for d in np.unique(dons))]))
    M = adata.layers[layer] if layer else adata.X
    X = sp.csr_matrix(M[rows], dtype=np.float32)
    if X.nnz and (X.data.min() < 0 or not np.allclose(X.data[:10000], np.round(X.data[:10000]))):
        raise ValueError("ProgVI needs raw counts (non-negative integers); pass the count layer with layer=...")
    genes = list(adata.var_names.astype(str))
    obs = obs.iloc[rows]
    ct, ctn = _codes(obs[celltype_col])
    bt, btn = _codes(obs[batch_col]) if batch_col and batch_col in obs else (np.zeros(len(obs), int), ["none"])
    dn = sorted(obs["donor"].unique())
    dmap = {d: i for i, d in enumerate(dn)}
    don = np.array([dmap[d] for d in obs["donor"]])
    if qc_col and qc_col in obs:
        qcv = pd.to_numeric(obs[qc_col], errors="coerce").to_numpy(float)
        qc = _std(np.log(np.nan_to_num(qcv, nan=np.nanmedian(qcv) if np.isfinite(qcv).any() else 0) + 1e-4))
    else:
        qc = np.zeros(len(obs), np.float32)
    return CellData(X, genes, obs.index.to_numpy().astype(str), ct, ctn, bt, btn, don, dn, qc, dt.loc[dn].copy(), obs)


def restrict_donors(data, keep):
    """CellData with only the donors in `keep` (codes re-numbered; used for per-batch / split analyses)."""
    keep = set(map(str, keep))
    rows = np.where([data.donor_names[d] in keep for d in data.donor])[0]
    sub = data.subset(rows)
    dn = sorted({data.donor_names[d] for d in sub.donor})
    dmap = {d: i for i, d in enumerate(dn)}
    sub.donor = np.array([dmap[data.donor_names[d]] for d in data.donor[rows]])
    sub.donor_names = dn
    sub.donors = data.donors.loc[dn].copy()
    return sub

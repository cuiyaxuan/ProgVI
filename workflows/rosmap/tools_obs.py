"""Small helpers shared by the diagnostic scripts (06, 07): read obs columns of the original h5ad files
with h5py (no full AnnData load), map prepared cells back to their original rows, simple OLS."""
import re

import h5py
import numpy as np
import pandas as pd
from scipy import stats


def norm_id(v):
    s = str(v).strip()
    return str(int(float(s))) if re.fullmatch(r"\d+(\.0+)?", s) else s


def _dec(a):
    a = np.asarray(a).ravel()
    if a.dtype.kind in "SO":
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)
    return a


def obs_columns(path):
    with h5py.File(path, "r") as f:
        g = f["obs"]
        order = g.attrs.get("column-order", None)
        cols = [c.decode() if isinstance(c, bytes) else str(c) for c in order] if order is not None else \
            [k for k in g.keys() if not k.startswith("_")]
    return cols


def read_obs(path, col):
    """Full obs column as a numpy array (strings for categoricals / strings, numbers otherwise); None if absent."""
    with h5py.File(path, "r") as f:
        g = f["obs"]
        if col not in g:
            return None
        x = g[col]
        if isinstance(x, h5py.Group):                                 # anndata >= 0.8 categorical
            cats, codes = _dec(x["categories"][()]), x["codes"][()]
            out = np.asarray(cats, dtype=object)[np.clip(codes, 0, None)]
            out[codes < 0] = "nan"
            return out
        if "__categories" in g and col in g["__categories"]:          # old anndata categorical
            cats, codes = _dec(g["__categories"][col][()]), x[()]
            out = np.asarray(cats, dtype=object)[np.clip(codes, 0, None)]
            out[codes < 0] = "nan"
            return out
        return _dec(x[()])


def prepared_rows(index, batch):
    """prepared obs index 'batch:row' -> boolean mask for this batch and the original row numbers."""
    idx = pd.Series(np.asarray(index, dtype=str))
    b = idx.str.split(":", n=1).str[0].to_numpy()
    r = pd.to_numeric(idx.str.split(":", n=1).str[1], errors="coerce").to_numpy()
    m = b == batch
    return m, r[m].astype(np.int64)


def ols(y, X):
    """OLS with intercept already in X: beta, se, p (two-sided t)."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    n, p = X.shape
    if n <= p + 2:
        return np.full(p, np.nan), np.full(p, np.nan), np.full(p, np.nan), n
    XtX = np.linalg.pinv(X.T @ X)
    b = XtX @ X.T @ y
    r = y - X @ b
    s2 = r @ r / (n - p)
    se = np.sqrt(np.diag(XtX) * s2)
    pv = 2 * stats.t.sf(np.abs(b / se), n - p)
    return b, se, pv, n


def zcol(v):
    v = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)
    m = np.nanmedian(v) if np.isfinite(v).any() else 0.0
    v = np.where(np.isfinite(v), v, m)
    return (v - v.mean()) / (v.std() + 1e-9)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    m = np.isfinite(p)
    if m.sum():
        ps = p[m]
        o = np.argsort(ps)
        r = ps[o] * m.sum() / (np.arange(m.sum()) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty_like(ps)
        out[o] = np.minimum(r, 1)
        q[m] = out
    return q


def spearman(x, y):
    x, y = pd.to_numeric(pd.Series(x), errors="coerce"), pd.to_numeric(pd.Series(y), errors="coerce")
    ok = x.notna().to_numpy() & y.notna().to_numpy()
    if ok.sum() < 8 or x[ok].std() == 0 or y[ok].std() == 0:
        return np.nan, np.nan, int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def read_var_names(path):
    """var index (gene names) of an h5ad, read with h5py."""
    with h5py.File(path, "r") as f:
        v = f["var"]
        key = v.attrs.get("_index", "_index")
        key = key.decode() if isinstance(key, bytes) else key
        return [str(x) for x in _dec(v[key][()])]


# ---------------------------------------------------------------------------- laminar helpers (08, 09)
STAGE_BINS = [("0-I", (0, 1), 0.5), ("II", (2,), 2.0), ("III", (3,), 3.0), ("IV", (4,), 4.0), ("V-VI", (5, 6), 5.5)]
LAYER_RANK = {"L1": 1, "L2/3": 2, "L4": 3, "L5": 4, "L6": 5, "upper": 1, "deep": 2}


def stage_bin(braak):
    """Braak 0-6 (number) -> bin name; NaN / -1 -> None."""
    try:
        b = int(round(float(braak)))
    except (TypeError, ValueError):
        return None
    for name, members, _ in STAGE_BINS:
        if b in members:
            return name
    return None


def layer_of_label(label):
    """Layer group of a neuron subtype label from its layer tokens (e.g. 'Exc L2-3 CBLN2' -> 'L2/3',
    'Exc L4-5 RORB' -> 'L5', 'Exc L6b' -> 'L6', 'Inh L1 PAX6' -> 'L1'); spans of > 3 layers -> None."""
    m = re.search(r"\bL(\d)(?:\s*[-/]\s*(\d))?(b)?\b", str(label))
    if not m:
        return None
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) else lo
    if hi - lo > 2:
        return None
    mid = (lo + hi) / 2 + (0.5 if m.group(3) else 0)
    if mid < 2:
        return "L1"
    if mid < 3.25:
        return "L2/3"
    if mid < 4.25:
        return "L4"
    if mid < 5.6:
        return "L5"
    return "L6"


def pava(y):
    """non-decreasing isotonic fit (pool adjacent violators), equal weights."""
    y = [float(v) for v in y]
    blocks = [[v, 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0] + 1e-12:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for v, n in blocks:
        out += [v] * n
    return np.array(out)


def half_change_stage(profile, centers):
    """profile: change vs the first stage bin (first entry 0). Stage at which a monotone fit of the profile
    reaches half of its total change (linear interpolation); NaN if there is no net change."""
    p = np.asarray(profile, float)
    if not np.isfinite(p).all() or abs(p[-1]) < 1e-9:
        return np.nan
    s = np.sign(p[-1])
    f = pava(s * p)
    lo, hi = f[0], f[-1]
    if hi - lo <= 1e-9:
        return np.nan
    target = lo + 0.5 * (hi - lo)
    c = np.asarray(centers, float)
    for i in range(1, len(f)):
        if f[i] >= target:
            if f[i] == f[i - 1]:
                return float(c[i])
            return float(c[i - 1] + (target - f[i - 1]) / (f[i] - f[i - 1]) * (c[i] - c[i - 1]))
    return float(c[-1])

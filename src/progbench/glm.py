"""Vectorised count GLMs for pseudobulk data (one model per gene, all genes at once)."""
import numpy as np
from scipy import stats
from scipy.interpolate import BSpline


def pseudobulk(ds, celltype, min_cells=10):
    """donors x genes summed counts + library sizes for one cell type (donors with >= min_cells)."""
    obs = ds["obs"]
    m = (obs["celltype"] == celltype).to_numpy()
    don = obs.loc[m, "donor"].to_numpy()
    X = ds["counts"][np.where(m)[0]]
    ud, code = np.unique(don, return_inverse=True)
    import scipy.sparse as sp
    M = sp.csr_matrix((np.ones(len(code)), (code, np.arange(len(code)))), shape=(len(ud), len(code)))
    Y = np.asarray((M @ X).todense(), dtype=float)
    ncell = np.bincount(code, minlength=len(ud))
    keep = ncell >= min_cells
    return ud[keep], Y[keep], ncell[keep]


def size_factors(Y, method="mor"):
    """Per-donor normalisation offsets (log scale) for a donors x genes pseudobulk matrix.
    mor: DESeq2 median-of-ratios (robust to a minority of changing genes); lib: total counts."""
    lib = Y.sum(1)
    if method == "lib":
        return np.log(np.maximum(lib, 1))
    keep = (Y > 0).all(0) & (Y.mean(0) >= 5)
    if keep.sum() < 20:
        return np.log(np.maximum(lib, 1))
    L = np.log(Y[:, keep])
    sf = np.median(L - L.mean(0, keepdims=True), axis=1)
    return sf - sf.mean() + np.log(np.mean(lib))


def bspline_basis(x, n_internal=2, degree=3, knots_from=None):
    """Cubic B-spline basis without intercept column. Knots at quantiles of knots_from (default x)."""
    ref = np.asarray(knots_from if knots_from is not None else x, float)
    lo, hi = ref.min(), ref.max()
    inner = np.quantile(ref, np.linspace(0, 1, n_internal + 2)[1:-1]) if n_internal > 0 else np.array([])
    t = np.r_[[lo] * (degree + 1), inner, [hi] * (degree + 1)]
    B = BSpline.design_matrix(np.clip(np.asarray(x, float), lo, hi), t, degree).toarray()
    return B[:, 1:]                                           # drop first column (collinear with intercept)


def irls(Y, X, offset, n_iter=60, phi_fixed=None):
    """Quasi-Poisson GLM per gene. Y: genes x donors, X: donors x p, offset: donors.
    Returns beta (genes x p), cov (genes x p x p, scaled by phi), phi, mu, deviance."""
    G, D = Y.shape
    p = X.shape[1]
    B = np.zeros((G, p))
    B[:, 0] = np.log((Y.sum(1) + 0.5) / np.exp(offset).sum())
    eye = np.eye(p) * 1e-8
    for _ in range(n_iter):
        eta = np.clip(B @ X.T + offset, -30, 30)
        mu = np.exp(eta)
        z = eta - offset + (Y - mu) / mu
        XtWX = np.einsum("dp,gd,dq->gpq", X, mu, X) + eye
        XtWz = np.einsum("dp,gd,gd->gp", X, mu, z)
        Bn = np.linalg.solve(XtWX, XtWz[..., None])[..., 0]
        done = np.nanmax(np.abs(Bn - B)) < 1e-7
        B = Bn
        if done:
            break
    mu = np.exp(np.clip(B @ X.T + offset, -30, 30))
    XtWX = np.einsum("dp,gd,dq->gpq", X, mu, X) + eye
    with np.errstate(divide="ignore", invalid="ignore"):
        dev_terms = np.where(Y > 0, Y * np.log(Y / mu), 0.0) - (Y - mu)
    dev = 2 * dev_terms.sum(1)
    if phi_fixed is None:
        phi = np.maximum(((Y - mu) ** 2 / mu).sum(1) / max(D - p, 1), 1e-8)
    else:
        phi = np.full(G, float(phi_fixed))
    cov = np.linalg.inv(XtWX) * phi[:, None, None]
    return B, cov, phi, mu, dev


def wald(B, cov, j, df):
    se = np.sqrt(cov[:, j, j])
    t = B[:, j] / se
    return t, 2 * stats.t.sf(np.abs(t), df)


def f_test(dev_reduced, dev_full, phi_full, df1, df2):
    F = np.maximum(dev_reduced - dev_full, 0) / df1 / phi_full
    return F, stats.f.sf(F, df1, df2)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    m = np.isfinite(p)
    if m.sum():
        o = np.argsort(p[m])
        r = p[m][o] * m.sum() / np.arange(1, m.sum() + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty(m.sum())
        qq[o] = np.minimum(r, 1)
        q[m] = qq
    return q


def ols_logcpm(Y, X, offset, prior=0.5):
    """limma-style linear model on log2-CPM (no precision weights). Y: genes x donors.
    Returns beta (genes x p), cov (genes x p x p), sigma2, rss."""
    lib = np.exp(offset)
    L = np.log2((Y + prior) / (lib[None, :] + 1.0) * 1e6)
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = L @ X @ XtX_inv.T
    R = L - B @ X.T
    df = max(X.shape[0] - X.shape[1], 1)
    rss = (R ** 2).sum(1)
    s2 = rss / df
    cov = s2[:, None, None] * XtX_inv[None]
    return B, cov, s2, rss

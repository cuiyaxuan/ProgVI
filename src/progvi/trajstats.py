"""Trajectory statistics shared by the replicate runs (10_replicates.py) and the figure scripts (11-14).

numpy / pandas only (no torch), so the figure scripts run on any CPU node.

Progression path
  The two disease times are summarised by ONE path through the (tau_A, tau_T) plane:
      tau_a(q) = q-th quantile of the donors' tau_a,   q in [0, 1]
  q is "how far along the cohort's progression" (0 = least affected donor, 1 = most affected).
  Because it is defined by quantiles, it is comparable across cell classes and replicate runs (every
  model has its own tau scale, the quantile path removes it) and it never leaves the range of the data.

Curve statistics (per subclass x gene, on the path, change d(q) = f(q) - f(0))
  path_change   d(1): total change (natural log) from the least to the most affected donor
  path_maxabs   max |d(q)|
  path_t20/50/80  q where the change first reaches 20 / 50 / 80 % of the total (linear interpolation)
                  -> path_t50 is the onset used in Fig. 6
  path_width    t80 - t20 (small = switch-like, large = gradual)
  path_mono     1 = monotone; share of the curve's movement that goes in the direction of the total
"""
import glob
import os

import numpy as np
import pandas as pd

PATH_COLS = ["path_change", "path_maxabs", "path_t20", "path_t50", "path_t80", "path_width", "path_mono"]


def progression_path(tau, n=51):
    """tau: DataFrame with tau_A, tau_T (one row per donor). Returns q (n,), P (n x 2: tau_A, tau_T)."""
    q = np.linspace(0.0, 1.0, n)
    tA = np.quantile(tau["tau_A"].to_numpy(float), q)
    tT = np.quantile(tau["tau_T"].to_numpy(float), q)
    return q, np.c_[tA, tT].astype(np.float32)


def _first_crossing(s, q, level):
    """s: (..., n) normalised curves going 0 -> 1. First q where s >= level (interpolated); nan if never."""
    hit = s >= level
    any_hit = hit.any(-1)
    i = np.where(any_hit, hit.argmax(-1), 0)
    i0 = np.maximum(i - 1, 0)
    s1 = np.take_along_axis(s, i[..., None], -1)[..., 0]
    s0 = np.take_along_axis(s, i0[..., None], -1)[..., 0]
    q1, q0 = q[i], q[i0]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(s1 > s0, (level - s0) / (s1 - s0), 0.0)
    t = np.where(i == 0, q[0], q0 + np.clip(frac, 0, 1) * (q1 - q0))
    return np.where(any_hit, t, np.nan)


def curve_stats(curves, q):
    """curves: (..., n) change along the path (any offset; d = curves - curves[..., :1] is used)."""
    d = np.asarray(curves, np.float64)
    d = d - d[..., :1]
    total = d[..., -1]
    maxabs = np.abs(d).max(-1)
    sign = np.where(total >= 0, 1.0, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = d * sign[..., None] / np.abs(total)[..., None]
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    t20, t50, t80 = (_first_crossing(s, q, L) for L in (0.2, 0.5, 0.8))
    inc = np.diff(d, axis=-1) * sign[..., None]
    move = np.abs(inc).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mono = np.where(move > 0, np.clip(inc, 0, None).sum(-1) / move, 1.0)
    return {"path_change": total, "path_maxabs": maxabs, "path_t20": t20, "path_t50": t50, "path_t80": t80,
            "path_width": t80 - t20, "path_mono": mono}


def shape_vectors(curves):
    """Sign-aligned, scale-free shapes for clustering: d(q) * sign(total) / |total|, so every curve goes 0 -> 1
    (non-monotone curves may leave [0, 1]; clipped to [-0.5, 1.5]). Returns shapes (P x n), sign (P,)."""
    d = np.asarray(curves, np.float64)
    d = d - d[:, :1]
    total = d[:, -1]
    ref = np.where(np.abs(total) > 0.25 * np.abs(d).max(1), np.abs(total), np.abs(d).max(1))
    sign = np.where(total >= 0, 1.0, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = d * sign[:, None] / ref[:, None]
    return np.clip(np.nan_to_num(s), -0.5, 1.5), sign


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


# ----------------------------------------------------------------------------- replicate runs on disk
class Run:
    """One replicate run: replicates/<class>/<tag>/ (tag = seed<k> or boot<b>)."""

    def __init__(self, path):
        self.path = path
        self.tag = os.path.basename(path.rstrip("/"))
        self.kind = "boot" if self.tag.startswith("boot") else "seed"
        self.table = pd.read_csv(os.path.join(path, "gene_table.csv.gz"))
        self._curves = None
        tp = os.path.join(path, "donor_tau.csv")
        self.tau = pd.read_csv(tp, index_col=0) if os.path.exists(tp) else None

    def curves(self):
        """dict: curves (K x n x G float16), q, path, celltypes, genes."""
        if self._curves is None:
            z = np.load(os.path.join(self.path, "path_curves.npz"), allow_pickle=False)
            self._curves = {k: z[k] for k in z.files}
            self._ci = {c: i for i, c in enumerate(self._curves["celltypes"].astype(str))}
            self._gi = {g: i for i, g in enumerate(self._curves["genes"].astype(str))}
        return self._curves

    def pair_curves(self, celltypes, genes):
        """(P x n) curves for the given (celltype, gene) pairs; rows of missing pairs are nan."""
        c = self.curves()
        out = np.full((len(genes), len(c["q"])), np.nan)
        for j, (ct, g) in enumerate(zip(celltypes, genes)):
            if ct in self._ci and g in self._gi:
                out[j] = c["curves"][self._ci[ct], :, self._gi[g]].astype(np.float64)
        return out

    def surfaces(self):
        p = os.path.join(self.path, "surfaces.npz")
        if not os.path.exists(p):
            return None
        z = np.load(p, allow_pickle=False)
        return {k: z[k] for k in z.files}


def load_runs(root, cls):
    """All replicate runs of one class, seeds first (sorted by number), then bootstraps."""
    def num(p):
        t = os.path.basename(p)
        return int("".join(ch for ch in t if ch.isdigit()) or 0)
    d = os.path.join(root, cls)
    seeds = sorted(glob.glob(os.path.join(d, "seed*")), key=num)
    boots = sorted(glob.glob(os.path.join(d, "boot*")), key=num)
    ok = lambda p: os.path.exists(os.path.join(p, "gene_table.csv.gz")) and os.path.exists(
        os.path.join(p, "path_curves.npz"))
    return [Run(p) for p in seeds if ok(p)], [Run(p) for p in boots if ok(p)]


def primary_table(seeds, cls):
    """Gene table of the primary run (lowest seed; the pre-specified analysis) + the class name."""
    if not seeds:
        raise FileNotFoundError(f"no seed runs for {cls}: run 10_replicates.py first")
    T = seeds[0].table.copy()
    T.insert(0, "class", cls)
    return T


def read_gmt(paths, min_size=10, max_size=500):
    """GMT files -> {set name: set(genes)} (size filter applied later against the background)."""
    sets = {}
    for p in paths or []:
        lib = os.path.splitext(os.path.basename(p))[0]
        with open(p) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if len(f) < 3:
                    continue
                genes = {g.split(",")[0].strip().upper() for g in f[2:] if g.strip()}
                sets[f"{lib}:{f[0]}"] = genes
    return sets


def significant(T, q=0.1, p=None, min_cpm=1.0):
    """Mask of significant (subclass, gene) pairs: q_prog <= q (or p_prog < p if given), expressed."""
    ok = (T["cpm"] >= min_cpm) if "cpm" in T else np.ones(len(T), bool)
    if p is not None:
        return ok & (T["p_prog"] < p)
    return ok & (T["q_prog"] <= q)

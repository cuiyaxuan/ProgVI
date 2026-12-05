#!/usr/bin/env python
"""
Step 18 (CPU, ~2-5 min, numpy/scipy only): MERFISH cell composition by annotated cortical layer, and layer thickness,
along disease progression (paper Fig. 6, the tissue-level result).

Why: equal-width depth bins (17) blur the composition signal when layer boundaries move (a cell type then gains in
one bin and loses in the next). Here composition is counted inside the annotated layers (L1, L2/3, L4, L5, L6;
white matter excluded), and the layer boundaries themselves are measured per section.

A  Composition per layer. For donor d, layer l, subclass k: n_dlk cells of k among N_dl cells of the denominator
   (all cells of the layer, or the cells of k's own class: glut / gaba / nonneuronal, which is robust to glial
   changes; within a class shares are compositional: a loss of one type raises the others). Empirical logit y = log((n + 0.5) / (N - n + 0.5)), var = 1/(n + 0.5) + 1/(N - n + 0.5).
   Donor-level random-effects meta-regression (Knapp-Hartung) of y on T + covariates (age, sex).
   p_kh (model-based) and p_perm (T permuted across donors, --n_perm); BH q over all tested pairs.
   Effect: fitted share at T P10 and P90, and log2 ratio late / early.
B  Layer boundaries and thickness. Per section: boundary between consecutive layers = the normalised depth that
   best separates their cells (fewest misassigned cells); relative thickness = distance between boundaries
   (L1 starts at 0, L6 ends at 1); cortical thickness (um) = median(depth_um / depth). Donor means (weighted by
   cells) regressed on T + covariates (OLS), p from t and from permutation.

Outputs: figures/fig6_layers/
  layer_composition.csv  layer_boundaries_sections.csv  layer_thickness_tests.csv
  fig6g_layer_composition.png  fig6h_boundaries.png  fig6i_thickness.png

Usage:
  python 18_layer_composition.py
  python 18_layer_composition.py --axis braak --n_perm 5000
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

T0 = time.time()
warnings.filterwarnings("ignore", category=RuntimeWarning)
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
BOUNDS = ["L1|L2/3", "L2/3|L4", "L4|L5", "L5|L6"]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def zs(v):
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / (s if s > 0 else 1.0)


def stage_num(s, prefix):
    s = str(s).replace(prefix, "").strip()
    if s in ROMAN:
        return ROMAN[s]
    try:
        return float(s)
    except ValueError:
        return np.nan


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    n = ok.sum()
    if n:
        o = np.argsort(p[ok])
        r = p[ok][o] * n / np.arange(1, n + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        tmp = np.empty(n)
        tmp[o] = np.minimum(r, 1)
        q[ok] = tmp
    return q


def meta_reg(b, se, Xc):
    """Random-effects meta-regression, Knapp-Hartung: coef, se, p (or None)."""
    n, p = Xc.shape
    if n <= p + 1:
        return None
    c0 = np.linalg.lstsq(Xc, b, rcond=None)[0]
    r0 = b - Xc @ c0
    tau2 = max(0.0, r0 @ r0 / (n - p) - np.mean(se ** 2))
    w = 1.0 / (se ** 2 + tau2)
    XtW = Xc.T * w
    A = np.linalg.pinv(XtW @ Xc)
    coef = A @ (XtW @ b)
    r = b - Xc @ coef
    s2 = max((w * r ** 2).sum() / (n - p), 1e-12)
    cse = np.sqrt(np.diag(A) * s2)
    return coef, cse, 2 * stats.t.sf(np.abs(coef / np.where(cse > 0, cse, np.nan)), n - p)


def ols(y, Xc):
    n, p = Xc.shape
    if n <= p + 1:
        return None
    coef = np.linalg.lstsq(Xc, y, rcond=None)[0]
    r = y - Xc @ coef
    s2 = r @ r / (n - p)
    cse = np.sqrt(np.diag(np.linalg.pinv(Xc.T @ Xc)) * s2)
    return coef, cse, 2 * stats.t.sf(np.abs(coef / np.where(cse > 0, cse, np.nan)), n - p)


def expit(x):
    return 1 / (1 + np.exp(-x))


# ----------------------------------------------------------------------------- inputs
def load(args):
    ob = os.path.join(C.CACHE_DIR, "merfish_depth_obs.csv.gz")
    if not os.path.exists(ob):
        sys.exit("MERFISH cache missing: run 15_merfish_audit.py first")
    D = pd.read_csv(ob, low_memory=False, usecols=lambda c: c in {
        "donor", "section", "braak", "thal", "cps", "cls", "subclass", "depth_um", "depth", "layer", "age", "sex"})
    D["layer"] = D.layer.astype(str)
    log(f"MERFISH cells with depth: {len(D):,}; layer annotation {D.layer.value_counts().to_dict()}")
    D = D[D.layer.isin(LAYERS) & D.subclass.notna()].copy()
    log(f"cells in L1-L6 (white matter and unannotated removed): {len(D):,}; donors {D.donor.nunique()}, "
        f"sections {D.section.nunique()}")
    g = D.groupby("donor")
    Td = pd.DataFrame({"cps": g.cps.first(), "braak": g.braak.first().map(lambda s: stage_num(s, "Braak")),
                       "thal": g.thal.first().map(lambda s: stage_num(s, "Thal")),
                       "age": g.age.first().astype(str).str.replace("+", "", regex=False).map(
                           lambda s: pd.to_numeric(s, errors="coerce")),
                       "male": (g.sex.first().astype(str) == "Male").astype(float)})
    return D, Td


def design(Td, donors, axis, covs):
    T = Td.loc[donors, axis].to_numpy(float)
    Z = [zs(Td.loc[donors, c].to_numpy(float)) for c in covs]
    Z = [np.nan_to_num(z) for z in Z]
    return T, (np.column_stack(Z) if Z else np.zeros((len(donors), 0)))


# ----------------------------------------------------------------------------- A  composition
def composition_tests(D, Td, args):
    donors = sorted(D.donor.unique())
    T, Z = design(Td, donors, args.axis, args.covs)
    ok_d = np.isfinite(T)
    tq = np.nanpercentile(T, [10, 90])
    subclasses = sorted(D.subclass.unique())
    cls_of = D.groupby("subclass").cls.agg(lambda s: s.mode().iloc[0])
    cnt = D.groupby(["donor", "layer", "subclass"]).size().unstack(fill_value=0).reindex(
        pd.MultiIndex.from_product([donors, LAYERS]), fill_value=0).reindex(columns=subclasses, fill_value=0)
    n = cnt.to_numpy(float).reshape(len(donors), len(LAYERS), len(subclasses))
    cls_arr = np.array([cls_of[k] for k in subclasses])
    rng = np.random.default_rng(11)
    perms = [rng.permutation(np.where(ok_d)[0]) for _ in range(args.n_perm)]
    rows = []
    for denom in ("layer", "class"):
        for li, lay in enumerate(LAYERS):
            for ki, k in enumerate(subclasses):
                nk = n[:, li, ki]
                N = n[:, li, :].sum(1) if denom == "layer" else n[:, li, cls_arr == cls_arr[ki]].sum(1)
                m = ok_d & (N >= args.min_layer_cells)
                if m.sum() < args.min_donors or nk[m].sum() < args.min_pair_cells:
                    continue
                if nk[m].sum() / max(N[m].sum(), 1) > 0.95:          # (almost) the whole denominator: no test
                    continue
                y = np.log((nk + 0.5) / (N - nk + 0.5))
                se = np.sqrt(1 / (nk + 0.5) + 1 / (N - nk + 0.5))
                Xc = np.column_stack([np.ones(len(donors)), T, Z])
                f = meta_reg(y[m], se[m], Xc[m])
                if f is None:
                    continue
                coef, cse, p = f
                # permutation: T shuffled among donors with a finite T, covariates kept
                null = np.empty(args.n_perm)
                idx_ok = np.where(ok_d)[0]
                for i, pi in enumerate(perms):
                    Tp = T.copy()
                    Tp[idx_ok] = T[pi]
                    fp = meta_reg(y[m], se[m], np.column_stack([np.ones(len(donors)), Tp, Z])[m])
                    null[i] = fp[0][1] / fp[1][1] if fp is not None and fp[1][1] > 0 else 0.0
                tstat = coef[1] / cse[1] if cse[1] > 0 else 0.0
                zbar = (Z[m].mean(0) @ coef[2:]) if Z.shape[1] else 0.0
                s_e, s_l = expit(coef[0] + coef[1] * tq[0] + zbar), expit(coef[0] + coef[1] * tq[1] + zbar)
                rows.append({"denominator": denom, "layer": lay, "subclass": k, "class": cls_arr[ki],
                             "n_donors": int(m.sum()), "cells": int(nk[m].sum()),
                             "share_mean": nk[m].sum() / max(N[m].sum(), 1), "share_early": s_e, "share_late": s_l,
                             "log2_late_over_early": np.log2(s_l / s_e), "slope_logit": coef[1], "se": cse[1],
                             "p_kh": p[1], "p_perm": (1 + (np.abs(null) >= abs(tstat)).sum()) / (1 + args.n_perm)})
        log(f"  composition tests, denominator = {denom}: {sum(r['denominator'] == denom for r in rows)} pairs")
    R = pd.DataFrame(rows)
    for denom in ("layer", "class"):
        mm = R.denominator == denom
        R.loc[mm, "q_kh"] = bh(R.loc[mm, "p_kh"])
        R.loc[mm, "q_perm"] = bh(R.loc[mm, "p_perm"])
    return R


# ----------------------------------------------------------------------------- B  boundaries / thickness
def best_split(du, dl):
    """Normalised depth that best separates upper-layer cells (du) from lower-layer cells (dl)."""
    if len(du) < 10 or len(dl) < 10:
        return np.nan
    v = np.concatenate([du, dl])
    lab = np.concatenate([np.zeros(len(du)), np.ones(len(dl))])
    o = np.argsort(v)
    v, lab = v[o], lab[o]
    # threshold after position i: errors = lower cells above (<= i) + upper cells below (> i)
    err = np.cumsum(lab) + (len(du) - np.cumsum(1 - lab))
    i = int(np.argmin(err))
    return (v[i] + v[min(i + 1, len(v) - 1)]) / 2


def boundaries(D, args):
    rows = []
    for sec, s in D.groupby("section"):
        r = {"section": sec, "donor": s.donor.iloc[0], "cells": len(s)}
        for b, (u, l_) in zip(BOUNDS, zip(LAYERS[:-1], LAYERS[1:])):
            r[b] = best_split(s.depth[s.layer == u].to_numpy(), s.depth[s.layer == l_].to_numpy())
        dd = s[(s.depth > 0.3) & (s.depth < 1) & s.depth_um.notna()]
        r["cortex_um"] = float(np.median(dd.depth_um / dd.depth)) if len(dd) > 50 else np.nan
        edges = [0.0] + [r[b] for b in BOUNDS] + [1.0]
        for i, lay in enumerate(LAYERS):
            r[f"thick_{lay}"] = edges[i + 1] - edges[i]
        r["valid"] = bool(np.all(np.diff(edges) > 0) and np.isfinite(edges).all())
        rows.append(r)
    S = pd.DataFrame(rows)
    log(f"sections with all 4 boundaries in order: {int(S.valid.sum())} of {len(S)}")
    return S


def thickness_tests(S, Td, args):
    V = S[S.valid].copy()
    meas = BOUNDS + [f"thick_{l_}" for l_ in LAYERS] + ["cortex_um"]
    for lay in LAYERS:
        V[f"thick_um_{lay}"] = V[f"thick_{lay}"] * V.cortex_um
    meas += [f"thick_um_{l_}" for l_ in LAYERS]
    W = V.groupby("donor").apply(lambda g: pd.Series({c: np.average(g[c].dropna(), weights=g.cells[g[c].notna()])
                                                      if g[c].notna().any() else np.nan for c in meas}))
    W["n_sections"] = V.groupby("donor").size()
    donors = list(W.index)
    T, Z = design(Td, donors, args.axis, args.covs)
    tq = np.nanpercentile(T, [10, 90])
    rng = np.random.default_rng(5)
    rows = []
    for c in meas:
        y = W[c].to_numpy(float)
        m = np.isfinite(y) & np.isfinite(T)
        Xc = np.column_stack([np.ones(len(donors)), T, Z])[m]
        f = ols(y[m], Xc)
        if f is None:
            continue
        coef, cse, p = f
        t0 = coef[1] / cse[1]
        null = []
        for _ in range(args.n_perm):
            Xp = Xc.copy()
            Xp[:, 1] = rng.permutation(Xp[:, 1])
            fp = ols(y[m], Xp)
            null.append(fp[0][1] / fp[1][1] if fp is not None and fp[1][1] > 0 else 0.0)
        mean_ = np.nanmean(y[m])
        rows.append({"measure": c, "n_donors": int(m.sum()), "mean": mean_, "slope": coef[1], "se": cse[1],
                     "change_P10_to_P90": coef[1] * (tq[1] - tq[0]),
                     "relative_change": coef[1] * (tq[1] - tq[0]) / mean_ if mean_ else np.nan,
                     "p_t": p[1], "p_perm": (1 + (np.abs(null) >= abs(t0)).sum()) / (1 + args.n_perm)})
    R = pd.DataFrame(rows)
    R["q_perm"] = bh(R.p_perm)
    return R, W, T


# ----------------------------------------------------------------------------- figures
def plots(R, S, W, Tw, Rt, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for denom, tag in (("layer", "all cells of the layer"), ("class", "cells of the same class")):
        A = R[R.denominator == denom]
        if A.empty:
            continue
        M = A.pivot(index="subclass", columns="layer", values="log2_late_over_early").reindex(columns=LAYERS)
        Q = A.pivot(index="subclass", columns="layer", values="q_perm").reindex(columns=LAYERS)
        P = A.pivot(index="subclass", columns="layer", values="p_perm").reindex(columns=LAYERS)
        order = M.abs().max(1).sort_values(ascending=False).index
        M, Q, P = M.loc[order], Q.loc[order], P.loc[order]
        v = min(np.nanpercentile(np.abs(M.to_numpy()), 98), 2.0) or 1.0
        fig, a = plt.subplots(figsize=(5.6, 0.3 * len(M) + 1.6))
        im = a.imshow(M.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        for (r, c), q in np.ndenumerate(Q.to_numpy()):
            p_ = P.to_numpy()[r, c]
            if np.isfinite(q) and q < 0.1:
                a.text(c, r, "**", ha="center", va="center", fontsize=8)
            elif np.isfinite(p_) and p_ < 0.05:
                a.text(c, r, "*", ha="center", va="center", fontsize=8)
            elif not np.isfinite(M.to_numpy()[r, c]):
                a.text(c, r, "-", ha="center", va="center", fontsize=6, color="grey")
        a.set_yticks(range(len(M)))
        a.set_yticklabels(M.index, fontsize=7)
        a.set_xticks(range(len(LAYERS)))
        a.set_xticklabels(LAYERS)
        fig.colorbar(im, ax=a, label="log2 share, late / early")
        a.set_title(f"Fig. 6g  composition change by layer ({tag})\n** q_perm < 0.1, * p_perm < 0.05", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"fig6g_layer_composition_{denom}.png"), dpi=180)
        plt.close(fig)

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
    for a, b in zip(axs, BOUNDS):
        a.scatter(Tw, W[b], s=18, color="#34495e")
        r = Rt[Rt.measure == b]
        if len(r):
            r = r.iloc[0]
            xs = np.linspace(np.nanmin(Tw), np.nanmax(Tw), 10)
            a.plot(xs, np.nanmean(W[b]) + r.slope * (xs - np.nanmean(Tw)), color="#c0392b")
            a.set_title(f"{b}: slope {r.slope:+.3f}, p_perm {r.p_perm:.3g}", fontsize=8)
        a.set_xlabel(args.axis)
        a.invert_yaxis()
    axs[0].set_ylabel("boundary, normalised depth (pia at top)")
    fig.suptitle("Fig. 6h  layer boundaries per donor along disease progression", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6h_boundaries.png"), dpi=180)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(6.4, 3.8))
    rr = Rt.set_index("measure")
    vals = [rr.loc[f"thick_{l_}", "relative_change"] * 100 if f"thick_{l_}" in rr.index else np.nan for l_ in LAYERS]
    ps = [rr.loc[f"thick_{l_}", "p_perm"] if f"thick_{l_}" in rr.index else np.nan for l_ in LAYERS]
    a.bar(LAYERS, vals, color=["#c0392b" if p_ < 0.05 else "#95a5a6" for p_ in ps])
    for i, (v_, p_) in enumerate(zip(vals, ps)):
        a.text(i, v_, f"p={p_:.2g}", ha="center", va="bottom" if v_ >= 0 else "top", fontsize=7)
    a.axhline(0, color="k", lw=0.6)
    a.set_ylabel("relative thickness change, P10 -> P90 (%)")
    a.set_title("Fig. 6i  relative layer thickness along disease progression (red: p_perm < 0.05)", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig6i_thickness.png"), dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", default="cps", choices=["cps", "braak", "thal"])
    ap.add_argument("--covs", nargs="*", default=["age", "male"])
    ap.add_argument("--min_layer_cells", type=int, default=50, help="cells of the denominator per donor and layer")
    ap.add_argument("--min_pair_cells", type=int, default=100, help="cells of the subclass in the layer, all donors")
    ap.add_argument("--min_donors", type=int, default=12)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig6_layers"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    D, Td = load(args)
    log(f"disease time: {args.axis}; covariates {args.covs}; donors with T: {int(Td[args.axis].notna().sum())}")

    R = composition_tests(D, Td, args)
    R = R.sort_values(["denominator", "p_perm"])
    R.to_csv(os.path.join(args.out, "layer_composition.csv"), index=False)
    cols = ["layer", "subclass", "n_donors", "share_early", "share_late", "log2_late_over_early", "p_kh", "p_perm",
            "q_perm"]
    for denom in ("layer", "class"):
        A = R[R.denominator == denom]
        log(f"\nA  composition, denominator = {denom}: {len(A)} (layer, subclass) pairs; q_perm < 0.1: "
            f"{int((A.q_perm < 0.1).sum())}; p_perm < 0.05: {int((A.p_perm < 0.05).sum())} "
            f"(expected by chance {0.05 * len(A):.1f})\n" +
            A.head(15)[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    S = boundaries(D, args)
    S.to_csv(os.path.join(args.out, "layer_boundaries_sections.csv"), index=False)
    Rt, W, Tw = thickness_tests(S, Td, args)
    Rt.to_csv(os.path.join(args.out, "layer_thickness_tests.csv"), index=False)
    log("\nB  layer boundaries (normalised depth) and thickness: donor means ~ T + covariates (OLS)\n" +
        Rt[["measure", "n_donors", "mean", "change_P10_to_P90", "relative_change", "p_t", "p_perm", "q_perm"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    log("NOTE: boundaries are in normalised depth (0 = pia, 1 = white matter); a negative slope = the boundary moves "
        "towards the pia. Absolute thickness (um) depends on the cutting angle of each section; the relative "
        "thickness is the primary measure.")
    plots(R, S, W, Tw, Rt, args)
    log(f"done -> {args.out}")


if __name__ == "__main__":
    main()

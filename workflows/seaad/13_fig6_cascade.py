#!/usr/bin/env python
"""
Fig. 6a-b (CPU): temporal cascade of cell types / pathways, from the replicate runs of 10_replicates.py.

Onset = path_t50: where a gene's change first reaches half of its total change along the cohort progression
path (q = cohort quantile, comparable across classes because all class models share the same donors).
Only pairs that are significant in the primary run (seed 0) AND have a reliable curve (|path_change| >=
--min_change and path_mono >= --min_mono) are used; the pair set is fixed, its onsets are re-read in every
replicate run.

Uncertainty: donor-bootstrap runs (boot*) if there are >= --min_boot, otherwise seed runs (with a warning:
seeds only capture model randomness, not donor sampling).

  a  group onset = median t50 of the group's pairs, per replicate -> estimate (primary run) + 95% interval;
     groups = subclasses, and gene sets (--gmt) with >= --min_group pairs. "X precedes Y" only if the
     intervals do not overlap; also P(X earlier than Y) over replicates.
  b  hypothesis: glial up-regulation (classes --glia_classes, direction up; optionally amyloid-led) starts
     before neuronal synaptic down-regulation (classes glut / gaba, direction down, gene in a synaptic set).
     Delta = onset(neuronal synaptic) - onset(glial); one-sided bootstrap p = P(Delta <= 0).
     Glial pairs are few at q <= 0.1 in SEA-AD (nonneuronal: 2 in v2): --glia_p uses p_prog < glia_p for
     the glial group (state it as exploratory in the paper).

Outputs: figures/fig6/  fig6_pairs.csv  fig6a_groups.csv  fig6a_precedence.csv  fig6b_hypothesis.csv  *.png

Usage:
  python 13_fig6_cascade.py --gmt gmt/GO_Biological_Process_2023.txt
  python 13_fig6_cascade.py --glia_p 0.01 --glia_amyloid
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from progvi import trajstats as ts  # noqa: E402

SYNAPTIC_FALLBACK = ["SNAP25", "SYT1", "SYN1", "SYN2", "SYP", "STX1A", "VAMP2", "NRGN", "CAMK2A", "GRIN1", "GRIN2A",
                     "GRIN2B", "GRIA1", "GRIA2", "DLG4", "SHANK1", "SHANK2", "SHANK3", "HOMER1", "NPTX2", "NPTX1",
                     "RPH3A", "CPLX1", "CPLX2", "SV2A", "SYNPR", "BDNF", "VGF", "SCG2", "RAB3A", "NRXN1", "NLGN1",
                     "GABRA1", "GABRB2", "GAD1", "GAD2", "SLC17A7", "SLC32A1", "KCNN2", "PDE10A", "CALB1", "PVALB", "SST"]


def interval(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi))) if len(v) >= 3 else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(C.OUT_BASE, "replicates"))
    ap.add_argument("--classes", nargs="+", default=C.CLASSES)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--p", type=float, default=None)
    ap.add_argument("--min_change", type=float, default=0.1)
    ap.add_argument("--min_mono", type=float, default=0.9)
    ap.add_argument("--min_boot", type=int, default=10)
    ap.add_argument("--min_group", type=int, default=5)
    ap.add_argument("--gmt", nargs="*", default=[])
    ap.add_argument("--glia_classes", nargs="+", default=["nonneuronal"])
    ap.add_argument("--glia_p", type=float, default=None, help="glial group: p_prog < glia_p (exploratory)")
    ap.add_argument("--glia_amyloid", action="store_true", help="glial group: only amyloid-led pairs (p_A < p_T)")
    ap.add_argument("--synapse_regex", default=r"synap")
    ap.add_argument("--out", default=os.path.join(C.FIG_DIR, "fig6"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ------------------------------------------------------------------ pairs and their onsets per replicate
    P_all, ON_by_tag, kinds = [], [], set()
    for cls in args.classes:
        seeds, boots = ts.load_runs(args.root, cls)
        if not seeds:
            print(f"[skip] {cls}: no seed runs")
            continue
        T = ts.primary_table(seeds, cls)
        sig = ts.significant(T, args.q, args.p)
        if args.glia_p is not None and cls in args.glia_classes:
            sig = sig | ts.significant(T, p=args.glia_p)
        rel = (T.path_change.abs() >= args.min_change) & (T.path_mono >= args.min_mono)
        S = T[sig & rel].copy()
        S["direction"] = np.where(S.lm_beta_prog > 0, "up", "down")
        S["tier"] = np.where(ts.significant(S, args.q, args.p), "primary", "exploratory")
        reps = boots if len(boots) >= args.min_boot else seeds
        kind = "bootstrap" if reps is boots else "seed"
        kinds.add(kind)
        if kind == "seed":
            print(f"WARNING {cls}: only {len(boots)} bootstrap runs (< {args.min_boot}): intervals from "
                  f"{len(seeds)} seed runs (model randomness only, not donor sampling)")
        idx = pd.MultiIndex.from_frame(S[["celltype", "gene"]])
        cols = {r.tag: r.table.set_index(["celltype", "gene"])["path_t50"].reindex(idx).to_numpy(float) for r in reps}
        P_all.append(S)
        ON_by_tag.append(cols)
        print(f"{cls}: {len(S)} reliable significant pairs, {len(reps)} {kind} replicates")
    if not P_all:
        sys.exit("no runs found")
    P = pd.concat(P_all, ignore_index=True)
    # replicates matched by tag across classes: boot<b> uses the same donor resample in every class
    # (same donor list), so between-class comparisons are paired
    common = sorted(set.intersection(*[set(c) for c in ON_by_tag]), key=lambda t: int(re.sub(r"\D", "", t) or 0))
    if not common:
        sys.exit("no replicate tag shared by all classes (run the same seeds / bootstraps for every class)")
    ON = np.concatenate([np.stack([c[t] for t in common], 1) for c in ON_by_tag])   # pairs x replicates
    print(f"{len(common)} replicates shared by all classes: {common[:5]}{' ...' if len(common) > 5 else ''}")
    lo, hi = np.nanpercentile(ON, 2.5, axis=1), np.nanpercentile(ON, 97.5, axis=1)
    P["t50_lo"], P["t50_hi"] = lo, hi
    P.to_csv(os.path.join(args.out, "fig6_pairs.csv"), index=False)
    uq = "bootstrap" if kinds == {"bootstrap"} else "seed" if kinds == {"seed"} else "mixed"

    # ------------------------------------------------------------------ a: groups
    groups = {f"{c} ({k})": np.where((P.celltype == c) & (P["class"] == k) & (P.tier == "primary"))[0]
              for k, c in P[["class", "celltype"]].drop_duplicates().itertuples(index=False)}
    for k in P["class"].unique():
        for d in ("up", "down"):
            groups[f"[class] {k} {d}"] = np.where((P["class"] == k) & (P.direction == d) & (P.tier == "primary"))[0]
    sets = ts.read_gmt(args.gmt)
    gu = P.gene.str.upper().to_numpy()
    for sname, genes in sets.items():
        idx = np.where(np.isin(gu, list(genes)) & (P.tier == "primary").to_numpy())[0]
        if len(idx) >= args.min_group:
            groups[f"[set] {sname}"] = idx
    groups = {g: i for g, i in groups.items() if len(i) >= (args.min_group if g.startswith("[set]") else 3)}
    rows, dist = [], {}
    for g, idx in groups.items():
        d = np.nanmedian(ON[idx], axis=0)
        dist[g] = d
        a, b = interval(d)
        rows.append({"group": g, "n_pairs": len(idx), "onset": float(np.nanmedian(P.path_t50.to_numpy()[idx])),
                     "replicate_median": float(np.nanmedian(d)), "lo": a, "hi": b, "uncertainty": uq})
    G = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    G.to_csv(os.path.join(args.out, "fig6a_groups.csv"), index=False)
    prec = []
    names = list(G.group)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pxy = float(np.nanmean(dist[x] < dist[y]))
            gx, gy = G.set_index("group").loc[x], G.set_index("group").loc[y]
            prec.append({"earlier": x, "later": y, "P(earlier first)": pxy,
                         "non_overlapping": bool(gx.hi < gy.lo)})
    Pr = pd.DataFrame(prec)
    Pr.to_csv(os.path.join(args.out, "fig6a_precedence.csv"), index=False)
    print(f"groups: {len(G)}; non-overlapping 'precedes' pairs: {int(Pr.non_overlapping.sum()) if len(Pr) else 0}")
    show = G[~G.group.str.startswith("[set]")]
    show_sets = G[G.group.str.startswith("[set]")].head(25)
    for name, D in (("subclasses", show), ("gene_sets", show_sets)):
        if not len(D):
            continue
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(D) + 1.3))
        y = np.arange(len(D))
        ax.errorbar(D.onset, y, xerr=[(D.onset - D.lo).clip(lower=0), (D.hi - D.onset).clip(lower=0)], fmt="o", ms=4, color="k", ecolor="grey", capsize=2)
        ax.set_yticks(y, [f"{g[:70]} (n={n})" for g, n in zip(D.group, D.n_pairs)], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel(f"onset t50 (cohort progression quantile); 95% {uq} interval")
        ax.set_title(f"Fig. 6a  onset ordering: {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"fig6a_{name}.png"), dpi=200)
        plt.close(fig)

    # ------------------------------------------------------------------ b: hypothesis
    syn = set()
    for sname, genes in sets.items():
        if re.search(args.synapse_regex, sname, re.I):
            syn |= genes
    syn_src = f"{sum(bool(re.search(args.synapse_regex, s, re.I)) for s in sets)} GMT sets matching '{args.synapse_regex}'" \
        if syn else "built-in synaptic gene list"
    syn = syn or set(SYNAPTIC_FALLBACK)
    glia = P["class"].isin(args.glia_classes) & (P.direction == "up")
    if args.glia_amyloid:
        glia &= P.p_A < P.p_T
    neur = P["class"].isin(["glut", "gaba"]) & (P.direction == "down") & np.isin(gu, list(syn)) & (P.tier == "primary")
    gi, ni = np.where(glia)[0], np.where(neur)[0]
    res = {"glial_pairs": len(gi), "neuronal_synaptic_pairs": len(ni), "synaptic_genes_from": syn_src,
           "uncertainty": uq, "glial_tier": "q/p primary" + (f" + p_prog < {args.glia_p}" if args.glia_p else "")}
    if len(gi) >= 2 and len(ni) >= 2:
        dg, dn = np.nanmedian(ON[gi], 0), np.nanmedian(ON[ni], 0)
        delta = dn - dg
        est = float(np.nanmedian(P.path_t50.to_numpy()[ni]) - np.nanmedian(P.path_t50.to_numpy()[gi]))
        a, b = interval(delta)
        res.update({"onset_glial": float(np.nanmedian(P.path_t50.to_numpy()[gi])),
                    "onset_neuronal_synaptic": float(np.nanmedian(P.path_t50.to_numpy()[ni])),
                    "delta (neuronal - glial)": est, "delta_lo": a, "delta_hi": b,
                    "p_one_sided (delta <= 0)": float(np.nanmean(delta <= 0))})
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for idx, lab, col in ((gi, "glial up", "#d68910"), (ni, "neuronal synaptic down", "#1f618d")):
            ax[0].hist(P.path_t50.to_numpy()[idx], bins=np.linspace(0, 1, 21), alpha=0.6, color=col, label=f"{lab} (n={len(idx)})")
        ax[0].set_xlabel("onset t50 (primary run)")
        ax[0].legend(frameon=False)
        ax[0].set_title("Fig. 6b  onsets of the two groups")
        ax[1].hist(delta[np.isfinite(delta)], bins=25, color="grey")
        ax[1].axvline(0, color="k", lw=0.8)
        ax[1].set_xlabel("delta = onset(neuronal synaptic) - onset(glial)")
        ax[1].set_title(f"{uq} distribution: est {est:.3f} [{a:.3f}, {b:.3f}], "
                        f"P(delta<=0) = {res['p_one_sided (delta <= 0)']:.3f}", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig6b_hypothesis.png"), dpi=200)
        plt.close(fig)
    else:
        res["note"] = "too few pairs in one group (need >= 2 each): try --glia_p 0.01 and/or --gmt"
    pd.DataFrame([res]).to_csv(os.path.join(args.out, "fig6b_hypothesis.csv"), index=False)
    print("hypothesis (glial up before neuronal synaptic down):", {k: (round(v, 3) if isinstance(v, float) else v)
                                                                 for k, v in res.items()})
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

"""Step 11 (CPU, ~10-30 min): the step-3 / step-4 donor tests again, now with per cell type sequencing-depth
covariates (log cells per donor, log median UMIs per cell) - the fix found in step 6. No retraining:
tau = tau from the stages (models/<cls>/donor_tau.csv), as in steps 3-4.

For each class (glut, gaba, nonneuronal) and each analysis
   default  covariates age, sex, quality                       (= steps 3 / 4)
   depth    + log(cells of this type per donor) + log(median UMIs per cell of this type)
on three donor sets
   all  every donor once (cells of both files summed)          (= step 3, main result)
   U1   only-exp2 donors, U2 only-mit donors                  (= step 4 B, independent replication)
-> hits per cell type, SEA-AD core genes, U1 <-> U2 replication, default vs depth.

    python 11_retest_depth.py                     # all classes
    python 11_retest_depth.py --classes nonneuronal
outputs: diagnostics/retest_depth/<cls>/{tests_<set>_<analysis>.csv.gz, hits.csv, replication.csv,
         seaad_core.csv, R1_hits.png, R2_U1_vs_U2.png, report.md}; diagnostics/retest_depth/summary.md
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import tools_obs as T  # noqa: E402
from progvi.flex import calibrate  # noqa: E402
from progvi.flex.data import from_prepared, restrict_donors  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

Q = 0.1
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def finish(R):
    R = R.copy()
    R["q_prog"] = T.bh(R.p_prog.to_numpy())
    return R


def tests_default(d, tau):
    return finish(calibrate.donor_tests(d, tau))


def tests_depth(d, tau):
    parts = []
    for k, ct in enumerate(d.celltype_names):
        rows = np.where(d.celltype == k)[0]
        if len(rows) < 50:
            continue
        sub = d.subset(rows)
        o = sub.obs.assign(donor=sub.obs.donor.astype(str))
        g = o.groupby("donor").agg(n=("n_umi", "size"), umi=("n_umi", "median"))
        sub.donors = d.donors.copy()
        sub.donors["log_ncells"] = np.log(g.n.reindex(sub.donors.index))
        sub.donors["log_umi"] = np.log(g.umi.reindex(sub.donors.index))
        parts.append(calibrate.donor_tests(sub, tau, covariates=("age", "sex", "quality", "log_ncells", "log_umi")))
    return finish(pd.concat(parts, ignore_index=True))


def hits(R, label):
    e = R[R.cpm >= 1]
    h = e[e.q_prog <= Q]
    out = []
    for ct, g in e.groupby("celltype"):
        hh = h[h.celltype == ct]
        out.append({"set_analysis": label, "celltype": ct, "tested": len(g), "hits": len(hh),
                    "up": int((hh.lm_beta_prog > 0).sum()), "down": int((hh.lm_beta_prog < 0).sum()),
                    "global_shift": float(g.lm_beta_prog.median())})
    return out


def replication(a, b, la, lb):
    J = a[a.cpm >= 1].merge(b[b.cpm >= 1], on=["celltype", "gene"], suffixes=("_a", "_b"))
    out = []
    for ct, g in list(J.groupby("celltype")) + [("ALL", J)]:
        da, db = g[g.q_prog_a <= Q], g[g.q_prog_b <= Q]
        uni = g[(g.q_prog_a <= Q) | (g.q_prog_b <= Q)]
        out.append({"pair": f"{la} -> {lb}", "celltype": ct, "n_genes": len(g),
                    "disc_a": len(da), "a_same_sign_in_b": (np.sign(da.lm_beta_prog_a) == np.sign(da.lm_beta_prog_b)).mean() if len(da) else np.nan,
                    "a_replicated_p05_in_b": ((np.sign(da.lm_beta_prog_a) == np.sign(da.lm_beta_prog_b)) & (da.p_prog_b < 0.05)).mean() if len(da) else np.nan,
                    "disc_b": len(db), "b_same_sign_in_a": (np.sign(db.lm_beta_prog_a) == np.sign(db.lm_beta_prog_b)).mean() if len(db) else np.nan,
                    "spearman_union": T.spearman(uni.lm_beta_prog_a, uni.lm_beta_prog_b)[0] if len(uni) > 8 else np.nan,
                    "spearman_all": T.spearman(g.lm_beta_prog_a, g.lm_beta_prog_b)[0]})
    return out, J


def core(R, label):
    k = R[R.gene.isin(C.SEAAD_CORE)].copy()
    k["seaad_direction"] = k.gene.map(C.SEAAD_CORE)
    k["rosmap_direction"] = np.where(k.lm_beta_prog > 0, "up", "down")
    k["agrees"] = k.seaad_direction == k.rosmap_direction
    k["set_analysis"] = label
    return k[["set_analysis", "celltype", "gene", "seaad_direction", "rosmap_direction", "agrees", "lm_beta_prog",
              "p_prog", "q_prog"]]


def run_class(cls, D, out_root, summary):
    out = os.path.join(out_root, cls)
    os.makedirs(out, exist_ok=True)
    t = pd.read_csv(os.path.join(C.MODEL_DIR, cls, "donor_tau.csv"), index_col=0)
    t.index = t.index.astype(str)
    tau = t[["tau_A_stage", "tau_T_stage"]].rename(columns={"tau_A_stage": "tau_A", "tau_T_stage": "tau_T"})
    data = from_prepared(os.path.join(C.PREP_DIR, f"{cls}.h5ad"), C.DONOR_TABLE, max_cells=None)
    data = restrict_donors(data, set(tau.index))
    log(f"[{cls}] {data.n_cells:,} cells, {len(data.donor_names)} donors, types {data.celltype_names}")
    sets = {"all": data,
            "U1": restrict_donors(data, set(D.index[D.group == "U1"])),
            "U2": restrict_donors(data, set(D.index[D.group == "U2"]))}
    res, H, K = {}, [], []
    for sname, d in sets.items():
        for aname, fn in (("default", tests_default), ("depth", tests_depth)):
            R = fn(d, tau)
            res[(sname, aname)] = R
            R.to_csv(os.path.join(out, f"tests_{sname}_{aname}.csv.gz"), index=False)
            H += hits(R, f"{sname}/{aname}")
            K.append(core(R, f"{sname}/{aname}"))
            log(f"[{cls}] {sname}/{aname}: {int(((R.q_prog <= Q) & (R.cpm >= 1)).sum())} hits")
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(out, "hits.csv"), index=False)
    K = pd.concat(K, ignore_index=True)
    K.to_csv(os.path.join(out, "seaad_core.csv"), index=False)
    rep, Js = [], {}
    for aname in ("default", "depth"):
        r, J = replication(res[("U1", aname)], res[("U2", aname)], f"U1/{aname}", f"U2/{aname}")
        rep += r
        Js[aname] = J
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(out, "replication.csv"), index=False)

    piv = H.pivot_table(index="celltype", columns="set_analysis", values="hits")
    shift = H.pivot_table(index="celltype", columns="set_analysis", values="global_shift")
    ks = K[K.p_prog < 0.05].groupby("set_analysis").agg(pairs=("agrees", "size"), agree=("agrees", "sum"))
    md = [f"# {cls}: donor tests with sequencing-depth covariates\n",
          "## hits (q_prog <= 0.1) per cell type\n", piv.to_string(), "",
          "## global shift (median effect over expressed genes; ~0 expected)\n", shift.round(3).to_string(), "",
          "## SEA-AD core genes: pairs with p < 0.05 and how many agree in direction\n", ks.to_string(), "",
          "## U1 <-> U2 replication (independent donors)\n", rep.round(3).to_string(index=False), "",
          "## SEA-AD core genes, all donors, depth covariates\n",
          K[(K.set_analysis == "all/depth") & (K.p_prog < 0.05)].sort_values("p_prog").round(4).to_string(index=False), ""]
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    a = rep[rep.celltype == "ALL"].set_index("pair")
    summary.append(f"## {cls}\n")
    summary.append("hits, all donors: default " + str(int(piv.get("all/default", pd.Series(dtype=float)).sum()))
                   + " -> depth " + str(int(piv.get("all/depth", pd.Series(dtype=float)).sum())))
    summary.append(piv.to_string())
    summary.append("U1 -> U2 (ALL types): " + "; ".join(
        f"{p}: disc {int(r.disc_a)}, same sign {r.a_same_sign_in_b:.2f}, replicated p<0.05 {r.a_replicated_p05_in_b:.2f}, "
        f"U2 disc {int(r.disc_b)}, U2->U1 same sign {r.b_same_sign_in_a:.2f}, Spearman union {r.spearman_union:.2f}"
        for p, r in a.iterrows()))
    summary.append("SEA-AD core p<0.05 pairs (agree / total): " + "; ".join(
        f"{i}: {int(r.agree)}/{int(r.pairs)}" for i, r in ks.iterrows()))
    summary.append("")
    figures(cls, piv, Js, out)


def figures(cls, piv, Js, out):
    cols = [c for c in ("all/default", "all/depth", "U1/default", "U1/depth", "U2/default", "U2/depth") if c in piv]
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(piv)), 4))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(np.arange(len(piv)) + i * w, piv[c].fillna(0), w, label=c)
    ax.set_xticks(np.arange(len(piv)) + w * (len(cols) - 1) / 2, piv.index)
    ax.set_ylabel(f"genes with q_prog <= {Q}")
    ax.legend(fontsize=7)
    ax.set_title(f"{cls}: hits per cell type, without / with depth covariates", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "R1_hits.png"), dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (a, J) in zip(axes, Js.items()):
        da, db = J.q_prog_a <= Q, J.q_prog_b <= Q
        ax.scatter(J.lm_beta_prog_a, J.lm_beta_prog_b, s=3, color="lightgrey")
        ax.scatter(J.lm_beta_prog_a[da], J.lm_beta_prog_b[da], s=6, color="#2471a3", label=f"U1 hits ({da.sum()})")
        ax.scatter(J.lm_beta_prog_a[db], J.lm_beta_prog_b[db], s=6, color="#c0392b", label=f"U2 hits ({db.sum()})")
        lim = np.nanpercentile(np.abs(np.r_[J.lm_beta_prog_a, J.lm_beta_prog_b]), 99.5)
        ax.plot([-lim, lim], [-lim, lim], color="grey", lw=0.6)
        ax.axhline(0, color="grey", lw=0.4), ax.axvline(0, color="grey", lw=0.4)
        ax.set_xlim(-lim, lim), ax.set_ylim(-lim, lim)
        ax.set_xlabel("U1 (only exp2) progression effect")
        ax.set_ylabel("U2 (only mit) progression effect")
        ax.set_title(f"{cls}: {a}", fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "R2_U1_vs_U2.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["glut", "gaba", "nonneuronal"])
    args = ap.parse_args()
    D = pd.read_csv(C.DONOR_TABLE, index_col=0)
    D.index = D.index.astype(str)
    out_root = os.path.join(C.OUT_BASE, "diagnostics", "retest_depth")
    os.makedirs(out_root, exist_ok=True)
    summary = ["# Donor tests with sequencing-depth covariates: summary\n"]
    for cls in args.classes:
        try:
            run_class(cls, D, out_root, summary)
        except Exception as e:  # noqa: BLE001
            import traceback
            log(f"[{cls}] failed: {e!r}\n{traceback.format_exc()}")
    with open(os.path.join(out_root, "summary.md"), "w") as fh:
        fh.write("\n".join(summary))
    print("\n".join(summary))
    log("done")


if __name__ == "__main__":
    main()

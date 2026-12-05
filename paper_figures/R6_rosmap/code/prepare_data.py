#!/usr/bin/env python
"""
Builds every table in ../data for Fig. 6 and Supplementary Figs. 16-20 (ROSMAP replication) from the outputs of
workflows/rosmap and workflows/seaad. Run once with ROSMAP access; make_fig6.py reads only ../data.
Usage:  python prepare_data.py --rosmap ../../../workflows/rosmap --seaad ../../../workflows/seaad

Inputs
  --rosmap  workflows/rosmap/ (or $ROSMAP_OUT)                   (diagnostics/retest_depth/<class>/tests_<set>_<analysis>.csv.gz from
                                               11_retest_depth.py; models/<class>/donor_tau.csv; reproducibility/;
                                               prepared/donors.csv; diagnostics/neurons/; diagnostics/laminar/;
                                               figures/F2b_baseline_*.csv; reports/)
  --seaad   workflows/seaad/ (or $PROGVI_OUT)  (paper_figures/R3_atlas/data/fig4_pairs.csv = the 92 significant SEA-AD pairs;
                                               replicates/<class>/seed0/gene_table.csv.gz = all SEA-AD tests)
Main analysis (pre-specified): the 92 SEA-AD pairs (q_prog <= 0.1) are mapped to the ROSMAP cell type that contains
their subclass (glutamatergic -> Exc, GABAergic -> Inh, Astrocyte -> Ast, Immune -> Mic, ...), pairs that fall in
the same ROSMAP type and gene are merged (one unit), and the ROSMAP donor-level test (all donors, sequencing-depth
covariates) is read for each unit. Null: for every unit, random genes of the same ROSMAP cell type and the same
expression decile, keeping the SEA-AD direction (2,000 draws), so that the overall downward shift of ROSMAP effects
and their dependence on expression are matched.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

CLASSES = ["glut", "gaba", "nonneuronal"]
NN_MAP = {"Astrocyte": "Ast", "Immune": "Mic", "OPC": "OPC", "Oligodendrocyte": "Oli", "Endothelial": "Vasc",
          "VLMC & Perivascular": "Vasc"}


def rtype(cls, ct):
    return "Exc" if cls == "glut" else "Inh" if cls == "gaba" else NN_MAP.get(ct)


def load_tests(rm, s, a):
    T = pd.concat([pd.read_csv(os.path.join(rm, "diagnostics", "retest_depth", c, f"tests_{s}_{a}.csv.gz"))
                   for c in CLASSES])
    T = T[T.cpm >= 1].copy()
    T["dec"] = T.groupby("celltype").cpm.transform(lambda x: pd.qcut(np.log(x), 10, labels=False))
    return T


def null_counts(m, T, B, rng):
    """matched random genes: same cell type and expression decile, SEA-AD direction kept"""
    pools = {k: g for k, g in T.groupby(["celltype", "dec"])}
    ns, n05, nq = np.zeros(B), np.zeros(B), np.zeros(B)
    for (ct, dec, d), grp in m.groupby(["rtype", "dec", "sea_dir"]):
        g = pools[(ct, dec)]
        e, p, q = g.lm_beta_prog.to_numpy(), g.p_prog.to_numpy(), g.q_prog.to_numpy()
        idx = rng.integers(0, len(g), (B, len(grp)))
        same = np.sign(e[idx]) == d
        ns += same.sum(1)
        n05 += (same & (p[idx] < 0.05)).sum(1)
        nq += (same & (q[idx] <= 0.1)).sum(1)
    return ns, n05, nq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rosmap", required=True)
    ap.add_argument("--seaad", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    ap.add_argument("--n_null", type=int, default=2000)
    a = ap.parse_args()
    rm, sa, out = a.rosmap, a.seaad, a.out
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(1)

    # ------------------------------------------------------------ 1 pre-specified SEA-AD pairs in ROSMAP
    P = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "R3_atlas", "data", "fig4_pairs.csv"))
    P["rtype"] = [rtype(c, ct) for c, ct in zip(P["class"], P.celltype)]
    P["sea_dir"] = np.sign(P.lm_beta_prog)
    P["progvi_dir"] = np.sign(P.path_change_consensus)
    P["concordant"] = P.sea_dir == P.progvi_dir
    P["robust"] = P.sig_stability >= 0.6
    U = P.groupby(["rtype", "gene"]).agg(
        n_subclasses=("celltype", "size"), subclasses=("celltype", lambda s: "; ".join(s)),
        sea_dir=("sea_dir", "first"), sea_q_min=("q_prog", "min"), robust=("robust", "any"),
        concordant=("concordant", "all")).reset_index()
    assert P.groupby(["rtype", "gene"]).sea_dir.nunique().max() == 1
    summ = []
    for s in ["all", "U1", "U2"]:
        for an in ["depth", "default"]:
            T = load_tests(rm, s, an)
            m = U.merge(T, left_on=["rtype", "gene"], right_on=["celltype", "gene"], how="inner")
            m["same_dir"] = np.sign(m.lm_beta_prog) == m.sea_dir
            m["rep_p05"] = m.same_dir & (m.p_prog < 0.05)
            m["rep_q10"] = m.same_dir & (m.q_prog <= 0.1)
            ns, n05, nq = null_counts(m, T, a.n_null, rng)
            row = {"donors": s, "covariates": an, "units_tested": len(m), "units_total": len(U)}
            for k, obs, nul in [("same_dir", m.same_dir.sum(), ns), ("rep_p05", m.rep_p05.sum(), n05),
                                ("rep_q10", m.rep_q10.sum(), nq)]:
                row.update({k: int(obs), f"{k}_null_mean": nul.mean(), f"{k}_null_lo": np.percentile(nul, 2.5),
                            f"{k}_null_hi": np.percentile(nul, 97.5),
                            f"{k}_p": (1 + (nul >= obs).sum()) / (len(nul) + 1)})
            summ.append(row)
            if an == "depth":
                keep = ["rtype", "gene", "n_subclasses", "subclasses", "sea_dir", "sea_q_min", "robust", "concordant",
                        "lm_beta_prog", "p_prog", "q_prog", "cpm", "n_donors", "same_dir", "rep_p05", "rep_q10"]
                m[keep].rename(columns={"lm_beta_prog": "rosmap_beta", "p_prog": "rosmap_p", "q_prog": "rosmap_q",
                                        "cpm": "rosmap_cpm"}).sort_values("rosmap_p").to_csv(
                    os.path.join(out, f"seaad_pairs_in_rosmap_{s}.csv"), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(out, "replication_summary.csv"), index=False)
    U.to_csv(os.path.join(out, "seaad_units.csv"), index=False)

    # test direction vs ProgVI direction (pair level)
    R = pd.read_csv(os.path.join(out, "seaad_pairs_in_rosmap_all.csv"))
    x = P.merge(R[["rtype", "gene", "rosmap_beta", "rosmap_p"]], on=["rtype", "gene"])
    x["test_dir_replicates"] = x.sea_dir == np.sign(x.rosmap_beta)
    x["progvi_dir_replicates"] = x.progvi_dir == np.sign(x.rosmap_beta)
    x[["class", "celltype", "gene", "rtype", "lm_beta_prog", "q_prog", "path_change_consensus", "concordant",
       "rosmap_beta", "rosmap_p", "test_dir_replicates", "progvi_dir_replicates"]].to_csv(
        os.path.join(out, "direction_check_pairs.csv"), index=False)

    # evidence tiers (all SEA-AD tests, seed 0)
    S = []
    for c in CLASSES:
        t = pd.read_csv(os.path.join(sa, "replicates", c, "seed0", "gene_table.csv.gz"),
                        usecols=["celltype", "gene", "lm_beta_prog", "p_prog", "q_prog"])
        t["rtype"] = [rtype(c, ct) for ct in t.celltype]
        S.append(t)
    S = pd.concat(S).dropna(subset=["rtype", "p_prog"])
    T = load_tests(rm, "all", "depth")
    tiers = [("q ≤ 0.1", S.q_prog <= 0.1), ("p < 0.001", S.p_prog < 0.001),
             ("0.001–0.01", (S.p_prog >= 0.001) & (S.p_prog < 0.01)),
             ("0.01–0.05", (S.p_prog >= 0.01) & (S.p_prog < 0.05)),
             ("0.05–0.5", (S.p_prog >= 0.05) & (S.p_prog < 0.5)), ("≥ 0.5", S.p_prog >= 0.5)]
    rows = []
    for name, f in tiers:
        s = S[f].copy()
        s["d"] = np.sign(s.lm_beta_prog)
        u = s.groupby(["rtype", "gene"]).d.agg(lambda v: np.sign(v.sum())).reset_index()
        u = u[u.d != 0].rename(columns={"d": "sea_dir"})
        m = u.merge(T, left_on=["rtype", "gene"], right_on=["celltype", "gene"])
        same = np.sign(m.lm_beta_prog) == m.sea_dir
        ns, n05, _ = null_counts(m, T, 500, rng)
        n = len(m)
        lo, hi = stats.binomtest(int(same.sum()), n).proportion_ci() if n else (np.nan, np.nan)
        rows.append({"tier": name, "units": n, "units_down": int((m.sea_dir < 0).sum()), "same_dir": same.mean(),
                     "same_dir_lo": lo, "same_dir_hi": hi, "null_same_dir": ns.mean() / n,
                     "rep_p05": (same & (m.p_prog < 0.05)).mean(), "null_rep_p05": n05.mean() / n})
    pd.DataFrame(rows).to_csv(os.path.join(out, "evidence_tiers.csv"), index=False)

    # ------------------------------------------------------------ 2 independent donors: U1 vs U2
    rows = []
    a1, a2 = load_tests(rm, "U1", "depth"), load_tests(rm, "U2", "depth")
    for ct in ["Exc", "Inh", "Ast", "Mic", "OPC", "Oli", "Vasc"]:
        m = a1[a1.celltype == ct].merge(a2[a2.celltype == ct], on=["celltype", "gene"], suffixes=("_U1", "_U2"))
        m["sig_U1"], m["sig_U2"] = m.q_prog_U1 <= 0.1, m.q_prog_U2 <= 0.1
        rows.append(m[["celltype", "gene", "lm_beta_prog_U1", "p_prog_U1", "q_prog_U1", "lm_beta_prog_U2",
                       "p_prog_U2", "q_prog_U2", "sig_U1", "sig_U2"]])
    pd.concat(rows).to_csv(os.path.join(out, "u1_u2_effects.csv.gz"), index=False)
    U12 = pd.concat(rows)
    ch = []
    for ct, m in U12.groupby("celltype"):
        f1, f2 = (m.lm_beta_prog_U1 < 0).mean(), (m.lm_beta_prog_U2 < 0).mean()
        a1, a2 = m[m.sig_U1], m[m.sig_U2]
        ch.append({"celltype": ct, "genes": len(m), "U1_discoveries": len(a1), "U2_discoveries": len(a2),
                   "chance_U1_to_U2_same_sign": np.where(a1.lm_beta_prog_U1 < 0, f2, 1 - f2).mean() if len(a1) else np.nan,
                   "chance_U2_to_U1_same_sign": np.where(a2.lm_beta_prog_U2 < 0, f1, 1 - f1).mean() if len(a2) else np.nan,
                   "all_genes_same_sign": (np.sign(m.lm_beta_prog_U1) == np.sign(m.lm_beta_prog_U2)).mean()})
    pd.DataFrame(ch).to_csv(os.path.join(out, "u1_u2_chance.csv"), index=False)
    rep = pd.concat([pd.read_csv(os.path.join(rm, "diagnostics", "retest_depth", c, "replication.csv")) for c in CLASSES])
    rep[rep.pair.str.contains("depth")].to_csv(os.path.join(out, "u1_u2_replication.csv"), index=False)
    hits = []
    for c in CLASSES:
        h = pd.read_csv(os.path.join(rm, "diagnostics", "retest_depth", c, "hits.csv"))
        hits.append(h)
    pd.concat(hits).to_csv(os.path.join(out, "hits_by_celltype.csv"), index=False)

    # ------------------------------------------------------------ 3 within-subtype vs composition (step 7)
    for c in ["glut", "gaba"]:
        for f in ["exp2", "mit"]:
            g = pd.read_csv(os.path.join(rm, "diagnostics", "neurons", c, f"gene_classes_{f}.csv"))
            g.insert(0, "dataset", f)
            g.insert(0, "neuron_class", c)
            g.to_csv(os.path.join(out, f"subtype_gene_classes_{c}_{f}.csv"), index=False)
            k = pd.read_csv(os.path.join(rm, "diagnostics", "neurons", c, f"composition_{f}.csv"))
            k.insert(0, "dataset", f)
            k.insert(0, "neuron_class", c)
            k.to_csv(os.path.join(out, f"subtype_composition_{c}_{f}.csv"), index=False)
        pd.read_csv(os.path.join(rm, "diagnostics", "neurons", c, "gene_classes_both_files.csv")).to_csv(
            os.path.join(out, f"subtype_both_datasets_{c}.csv"), index=False)

    # ------------------------------------------------------------ 4 tau
    D = []
    for c in CLASSES:
        t = pd.read_csv(os.path.join(rm, "models", c, "donor_tau.csv"), index_col=0)
        j = json.load(open(os.path.join(rm, "reproducibility", c, "summary.json")))

        def prho(x, y, z):
            d = pd.concat([t[x], t[y], t[z]], axis=1).dropna().rank()
            ra = d[x] - np.polyval(np.polyfit(d[z], d[x], 1), d[z])
            rb = d[y] - np.polyval(np.polyfit(d[z], d[y], 1), d[z])
            return stats.pearsonr(ra, rb)

        sp = lambda x, y: stats.spearmanr(t[x], t[y], nan_policy="omit")[0]
        D.append({"class": c, "donors": len(t), "rho_tauA_CERAD": sp("tau_A", "CERAD"), "rho_tauT_Braak": sp("tau_T", "Braak"),
                  "rho_tauA_Braak": sp("tau_A", "Braak"), "rho_tauT_CERAD": sp("tau_T", "CERAD"),
                  "rho_tauA_tauT": sp("tau_A", "tau_T"),
                  "partial_tauA_CERAD_given_Braak": prho("tau_A", "CERAD", "Braak")[0],
                  "partial_tauT_Braak_given_CERAD": prho("tau_T", "Braak", "CERAD")[0],
                  "rho_tauA_APOE4": sp("tau_A", "APOE4_carrier"), "rho_tauT_APOE4": sp("tau_T", "APOE4_carrier"),
                  "n_APOE4": int(t[["tau_A", "APOE4_carrier"]].dropna().shape[0]),
                  "icc_tauA_shared": j["tau_A_icc_shared"], "icc_tauT_shared": j["tau_T_icc_shared"],
                  "spearman_tauA_shared": j["tau_A_spearman_shared"], "spearman_tauT_shared": j["tau_T_spearman_shared"],
                  "n_shared": j["n_S"]})
    pd.DataFrame(D).to_csv(os.path.join(out, "tau_summary.csv"), index=False)
    for c in CLASSES:
        s = pd.read_csv(os.path.join(rm, "reproducibility", c, "tau_shared_donors.csv"), index_col=0)
        s.insert(0, "class", c)
        s.to_csv(os.path.join(out, f"tau_shared_donors_{c}.csv"))
    for f in ["F2b_baseline_single.csv", "F2b_baseline_nested.csv"]:
        pd.read_csv(os.path.join(rm, "figures", f)).to_csv(os.path.join(out, f.replace("F2b_", "tau_")), index=False)
    pd.read_csv(os.path.join(rm, "reports", "batch_vs_pathology.csv")).to_csv(os.path.join(out, "cohort_groups.csv"), index=False)

    # ------------------------------------------------------------ 5 laminar onsets (step 8)
    for sub, tag in [("", "all"), ("unique", "unique")]:
        for f in ["mit", "exp2"]:
            p = os.path.join(rm, "diagnostics", "laminar", "glut", sub, f"patterns_{f}.csv")
            if os.path.exists(p) and os.path.getsize(p) > 5:
                pd.read_csv(p).to_csv(os.path.join(out, f"laminar_patterns_{f}_{tag}.csv"), index=False)
    print("written:", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()

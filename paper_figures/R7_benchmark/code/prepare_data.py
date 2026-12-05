#!/usr/bin/env python
"""
Collect the data tables of Fig. 7 (comparison with simple analyses) from the outputs of the stand-alone
project replication_benchmark (steps 01-03) and the ProgVI seed-0 donor tables.

Usage:
  python prepare_data.py --bench ../../../workflows/replication_benchmark --progvi ../../../workflows/seaad/replicates

Writes to ../data:
  pair_level_counts.csv          SEA-AD cell type x gene pairs tested and discovered per method (from logs/02.out)
  discoveries_<ref>.csv          discoveries (merged units) and their ROSMAP replication, per reference
  topk_<ref>.csv                 replication among the top-K units, per reference
  topk_fisher.csv                replicated units in the top K: ProgVI versus each baseline (Fisher exact test)
  global_<ref>.csv               genome-wide Spearman correlation
  by_group_<ref>.csv             discoveries in neurons and glia
  overlap_progvi_stagescore.csv  ProgVI discoveries and the evidence of the stage-score test for the same units
  binomial_vs_chance.csv         replication of discoveries versus the matched chance level
  stage_spacing.csv              mean stage-derived disease time per Braak stage and Thal phase (seed 0)
  units_<method>.csv.gz          unit-level results (reference Braak + CERAD)
"""
import argparse
import os
import re
import shutil

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")
METHODS = ["cell_casecontrol", "pb_casecontrol", "pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "progvi_tau",
           "progvi_tau_post", "progvi_paper"]
BASE = ["pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "pb_casecontrol", "cell_casecontrol"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--progvi", required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    R = os.path.join(a.bench, "results")
    # pair-level counts from the step-2 log
    rows = []
    for line in open(os.path.join(a.bench, "logs", "02.out")):
        m = re.match(r"\s*(\w+)\s+(\d+)\s+(\d+)\s*$", line)
        if m and m.group(1) in METHODS:
            rows.append({"method": m.group(1), "pairs_tested": int(m.group(2)), "pairs_discovered": int(m.group(3))})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pair_level_counts.csv"), index=False)
    for ref in ("ref_stagescore", "ref_braak"):
        shutil.copy(os.path.join(R, ref, "summary_discoveries.csv"), os.path.join(OUT, f"discoveries_{ref}.csv"))
        shutil.copy(os.path.join(R, ref, "topk.csv"), os.path.join(OUT, f"topk_{ref}.csv"))
        shutil.copy(os.path.join(R, ref, "global.csv"), os.path.join(OUT, f"global_{ref}.csv"))
        shutil.copy(os.path.join(R, ref, "by_type.csv"), os.path.join(OUT, f"by_group_{ref}.csv"))
    U = {m: pd.read_csv(os.path.join(R, "ref_stagescore", f"units_{m}.csv.gz")) for m in METHODS}
    for m, u in U.items():
        u.to_csv(os.path.join(OUT, f"units_{m}.csv.gz"), index=False)
    # top-K: ProgVI vs each baseline
    rows = []
    P = U["progvi_tau"].sort_values("p_min")
    for K in (50, 100, 200, 400, 800):
        x1 = int(P.head(K).rep_p05.sum())
        for b in BASE:
            x2 = int(U[b].sort_values("p_min").head(K).rep_p05.sum())
            rows.append({"K": K, "baseline": b, "progvi_replicated": x1, "baseline_replicated": x2,
                         "fisher_p": stats.fisher_exact([[x1, K - x1], [x2, K - x2]])[1]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "topk_fisher.csv"), index=False)
    # ProgVI discoveries versus the stage-score test
    d = U["progvi_tau"][U["progvi_tau"].discovered]
    s = U["pb_stagescore"][["rtype", "gene", "p_min", "dir", "discovered"]]
    m = d.merge(s, on=["rtype", "gene"], suffixes=("", "_stagescore"))
    m.to_csv(os.path.join(OUT, "overlap_progvi_stagescore.csv"), index=False)
    # binomial test against the matched chance level
    rows = []
    for meth, u in U.items():
        dd = u[u.discovered]
        if len(dd) == 0:
            continue
        k, n, p0 = int(dd.rep_p05.sum()), len(dd), dd.chance_rep.mean()
        rows.append({"method": meth, "n": n, "replicated": k, "chance": p0,
                     "p_binomial": stats.binomtest(k, n, p0, alternative="greater").pvalue})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "binomial_vs_chance.csv"), index=False)
    # learned stage spacing (seed 0)
    rows = []
    for cls in ("glut", "gaba", "nonneuronal"):
        t = pd.read_csv(os.path.join(a.progvi, cls, "seed0", "donor_tau.csv"), index_col=0)
        for st, g in t.groupby("Braak"):
            rows.append({"class": cls, "axis": "tau (Braak)", "stage": st, "n_donors": len(g), "tau_stage": g.tau_T_stage.mean()})
        for st, g in t.groupby("Thal"):
            rows.append({"class": cls, "axis": "amyloid (Thal)", "stage": st, "n_donors": len(g), "tau_stage": g.tau_A_stage.mean()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "stage_spacing.csv"), index=False)
    print("written to", os.path.abspath(OUT))


if __name__ == "__main__":
    main()

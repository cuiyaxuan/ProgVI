#!/usr/bin/env python
"""
Step 3 (CPU, < 1 min): how well do each method's SEA-AD findings replicate in ROSMAP?

Units. ROSMAP resolves 7 cell types, SEA-AD 24 subclasses, so SEA-AD results are merged per ROSMAP type and gene
(a "unit"): unit p = smallest p over the subclasses mapped to that type, direction = sign at that subclass,
discovered = q <= Q_CUT in at least one subclass. Every method is merged in exactly the same way.

Replication of a unit (against the neutral ROSMAP reference, default ref_stagescore)
  same_dir   ROSMAP effect has the SEA-AD direction
  rep_p05    same_dir and ROSMAP p < 0.05
Chance level. For every unit, the probability that a random ROSMAP gene of the same cell type and expression
decile has that direction (and p < 0.05); averaged over the units. This removes the advantage of methods that
favour one direction or highly expressed genes, because ROSMAP effects lean negative overall.

Metrics per method
  A  discoveries; their replication rates, chance level, enrichment (rate / chance), 95% Wilson interval
  B  top-K units ranked by SEA-AD p (K = 25 ... 1600): replication rate at equal numbers of findings
     (the fairest comparison: methods that find more are not rewarded or penalised for it)
  C  global concordance: Spearman correlation between signed SEA-AD -log10 p and the ROSMAP t over all units
Neurons (Exc, Inh) and glia are also reported separately.

Outputs (in results/<reference>/): summary_discoveries.csv, topk.csv, global.csv, by_type.csv, units_<method>.csv.gz,
         benchmark.png/.pdf, summary.md
Usage:  python 03_evaluate.py [--ref ref_stagescore|ref_braak]
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

import config as C

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["cell_casecontrol", "pb_casecontrol", "pb_braak", "pb_thal", "pb_stagescore", "pb_cps", "progvi_tau",
         "progvi_tau_stagemean", "progvi_tau_noCPS", "progvi_tau_post", "progvi_paper"]
LABEL = {"cell_casecontrol": "Cell-level t-test, AD vs control",
         "pb_casecontrol": "Pseudobulk, AD vs control",
         "pb_braak": "Pseudobulk, Braak",
         "pb_thal": "Pseudobulk, Thal",
         "pb_stagescore": "Pseudobulk, Braak + Thal score",
         "pb_cps": "Pseudobulk, CPS",
         "progvi_tau": "ProgVI disease time (stages + CPS)",
         "progvi_tau_stagemean": "ProgVI disease time, per-stage mean (no within-stage CPS)",
         "progvi_tau_noCPS": "ProgVI disease time, model without CPS (stages only)",
         "progvi_tau_post": "ProgVI disease time (posterior)*",
         "progvi_paper": "ProgVI published tables (seed 0)"}
COL = {"progvi_tau": "#257de0", "progvi_paper": "#84b9f3", "progvi_tau_post": "#b6d5f8",
       "cell_casecontrol": "#ec4647", "pb_casecontrol": "#f47230"}
GREY = "#9c9c9c"
KS = [25, 50, 100, 200, 400, 800, 1600]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def units(df):
    df = df[df.cpm >= C.MIN_CPM].dropna(subset=["p"]).copy()
    df = df.sort_values("p")
    g = df.groupby(["rtype", "gene"], sort=False)
    u = g.first()[["p", "beta"]].rename(columns={"p": "p_min", "beta": "beta_at_min"})
    u["discovered"] = g.q.min() <= C.Q_CUT
    u["n_subclasses"] = g.size()
    u["dir"] = np.sign(u.beta_at_min)
    return u.reset_index()


def reference(name):
    r = pd.read_csv(os.path.join(C.TEST_DIR, f"rosmap_{name}.csv.gz"))
    r = r[r.cpm >= C.MIN_CPM].dropna(subset=["p"]).copy()
    r["dec"] = r.groupby("rtype").cpm.transform(lambda x: pd.qcut(np.log(x), 10, labels=False, duplicates="drop"))
    pools = {}
    for (rt, dec), g in r.groupby(["rtype", "dec"]):
        s = np.sign(g.beta.to_numpy())
        p05 = g.p.to_numpy() < 0.05
        pools[(rt, dec)] = {1.0: ((s > 0).mean(), ((s > 0) & p05).mean()),
                            -1.0: ((s < 0).mean(), ((s < 0) & p05).mean())}
    return r, pools


def score(u, r, pools):
    m = u.merge(r[["rtype", "gene", "beta", "t", "p", "dec"]].rename(
        columns={"beta": "r_beta", "t": "r_t", "p": "r_p"}), on=["rtype", "gene"], how="inner")
    m = m[m.dir != 0].copy()
    m["same_dir"] = np.sign(m.r_beta) == m.dir
    m["rep_p05"] = m.same_dir & (m.r_p < 0.05)
    ch = np.array([pools[(rt, d)][s] for rt, d, s in zip(m.rtype, m.dec, m.dir)])
    m["chance_same"], m["chance_rep"] = ch[:, 0], ch[:, 1]
    return m


def rates(m):
    n = len(m)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for k, ch in (("same_dir", "chance_same"), ("rep_p05", "chance_rep")):
        x = int(m[k].sum())
        lo, hi = wilson(x, n)
        out.update({k: x / n, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_chance": m[ch].mean(),
                    f"{k}_enrichment": (x / n) / max(m[ch].mean(), 1e-9)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="ref_stagescore", choices=["ref_stagescore", "ref_braak"])
    a = ap.parse_args()
    C.RES_DIR = os.path.join(C.RES_DIR, a.ref)          # results/<reference>/...
    os.makedirs(C.RES_DIR, exist_ok=True)
    r, pools = reference(a.ref)
    methods = [m for m in ORDER if os.path.exists(os.path.join(C.TEST_DIR, f"seaad_{m}.csv.gz"))]
    S, K, G, BT = [], [], [], []
    for meth in methods:
        u = units(pd.read_csv(os.path.join(C.TEST_DIR, f"seaad_{meth}.csv.gz")))
        m = score(u, r, pools)
        d = m[m.discovered]
        row = {"method": meth, "label": LABEL[meth], "units_tested_both": len(m), "discoveries_units": int(u.discovered.sum()),
               "discoveries_in_rosmap": len(d)}
        row.update({f"disc_{k}": v for k, v in rates(d).items() if k != "n"})
        S.append(row)
        for grp, sel in (("neurons", d.rtype.isin(["Exc", "Inh"])), ("glia", ~d.rtype.isin(["Exc", "Inh"]))):
            rr = rates(d[sel])
            BT.append({"method": meth, "group": grp, **rr})
        ms = m.sort_values("p_min")
        for k in KS:
            if k > len(ms):
                break
            K.append({"method": meth, "K": k, **rates(ms.head(k))})
        sx = -np.log10(np.clip(m.p_min, 1e-300, 1)) * m.dir
        rho, p = stats.spearmanr(sx, m.r_t)
        G.append({"method": meth, "units": len(m), "spearman_signed": rho, "p": p})
        m.to_csv(os.path.join(C.RES_DIR, f"units_{meth}.csv.gz"), index=False)
    S, K, G, BT = map(pd.DataFrame, (S, K, G, BT))
    S.to_csv(os.path.join(C.RES_DIR, "summary_discoveries.csv"), index=False)
    K.to_csv(os.path.join(C.RES_DIR, "topk.csv"), index=False)
    G.to_csv(os.path.join(C.RES_DIR, "global.csv"), index=False)
    BT.to_csv(os.path.join(C.RES_DIR, "by_type.csv"), index=False)
    plot(S, K, G, a.ref)
    write_md(S, K, G, BT, a.ref)


def plot(S, K, G, ref):
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1.2, 1.3, 1]})
    S = S.set_index("method")
    ms = [m for m in ORDER if m in S.index]
    y = np.arange(len(ms))[::-1]
    c = [COL.get(m, GREY) for m in ms]
    ax[0].barh(y, [S.loc[m, "discoveries_units"] for m in ms], color=c)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([LABEL[m] for m in ms])
    ax[0].set_xlabel("discoveries (cell type x gene units)")
    ax[0].set_title("a  Findings in SEA-AD", loc="left")
    for i, m in enumerate(ms):
        v, lo, hi, ch = (S.loc[m, f"disc_rep_p05{s}"] for s in ("", "_lo", "_hi", "_chance"))
        ax[1].errorbar(v * 100, y[i], xerr=[[(v - lo) * 100], [(hi - v) * 100]], fmt="o", color=c[i], ms=4)
        ax[1].plot([ch * 100] * 2, [y[i] - 0.3, y[i] + 0.3], color="#666666", lw=1)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([])
    ax[1].set_xlabel("% replicated in ROSMAP (same direction, p < 0.05)")
    ax[1].set_title("b  Replication of discoveries (tick = chance)", loc="left")
    for m in ms:
        k = K[K.method == m]
        if len(k):
            ax[2].plot(k.K, k.rep_p05 * 100, "o-", ms=3, color=COL.get(m, GREY), lw=1.6 if m == "progvi_tau" else 0.9,
                       label=LABEL[m])
    kk = K.groupby("K").rep_p05_chance.mean()
    ax[2].plot(kk.index, kk.values * 100, color="#666666", ls="--", lw=0.8, label="chance")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("top K units by SEA-AD p")
    ax[2].set_ylabel("% replicated")
    ax[2].set_title("c  Equal numbers of findings", loc="left")
    ax[2].legend(fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    G = G.set_index("method")
    ax[3].barh(y, [G.loc[m, "spearman_signed"] for m in ms], color=c)
    ax[3].set_yticks(y)
    ax[3].set_yticklabels([])
    ax[3].set_xlabel("Spearman ρ, SEA-AD vs ROSMAP (all units)")
    ax[3].set_title("d  Genome-wide concordance", loc="left")
    fig.suptitle(f"SEA-AD → ROSMAP replication (reference: {ref}); * reuses expression to define disease time",
                 x=0.01, ha="left", fontsize=7, color="#666666")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(C.RES_DIR, f"benchmark.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_md(S, K, G, BT, ref):
    f = lambda v: "–" if pd.isna(v) else f"{v:.2f}"  # noqa: E731
    L = [f"# SEA-AD → ROSMAP replication benchmark (reference {ref})", "",
         "## A  Discoveries (q ≤ %.2f) and their replication" % C.Q_CUT, "",
         "| method | units found | in ROSMAP | same direction (chance) | replicated p<0.05 (chance) | enrichment |",
         "|---|---|---|---|---|---|"]
    for _, s in S.iterrows():
        L.append(f"| {s.label} | {s.discoveries_units} | {s.discoveries_in_rosmap} | "
                 f"{f(s.get('disc_same_dir'))} ({f(s.get('disc_same_dir_chance'))}) | "
                 f"{f(s.get('disc_rep_p05'))} [{f(s.get('disc_rep_p05_lo'))}–{f(s.get('disc_rep_p05_hi'))}] "
                 f"({f(s.get('disc_rep_p05_chance'))}) | {f(s.get('disc_rep_p05_enrichment'))} |")
    L += ["", "## B  Replicated share among the top-K units (same direction and p < 0.05)", ""]
    piv = K.pivot_table(index="method", columns="K", values="rep_p05")
    L.append("| method | " + " | ".join(str(k) for k in piv.columns) + " |")
    L.append("|---|" + "---|" * len(piv.columns))
    for m in [x for x in ORDER if x in piv.index]:
        L.append(f"| {LABEL[m]} | " + " | ".join(f(v) for v in piv.loc[m]) + " |")
    L += ["", "## C  Genome-wide concordance (Spearman, signed SEA-AD −log10 p vs ROSMAP t)", "",
          "| method | units | ρ |", "|---|---|---|"]
    for _, g in G.iterrows():
        L.append(f"| {LABEL[g.method]} | {g.units} | {f(g.spearman_signed)} |")
    L += ["", "## D  Discoveries by cell group", "", "| method | group | n | replicated p<0.05 | chance |", "|---|---|---|---|---|"]
    for _, b in BT.iterrows():
        L.append(f"| {LABEL[b.method]} | {b.group} | {int(b.n)} | {f(b.get('rep_p05'))} | {f(b.get('rep_p05_chance'))} |")
    L += ["", "* posterior disease time also uses expression; its p values reuse the data and are only exploratory."]
    open(os.path.join(C.RES_DIR, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

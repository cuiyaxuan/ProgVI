"""Step 5 (CPU, minutes): collect the results of steps 3 and 4 into figures/ and summary.md.

    python 05_summary.py                 # or: bash submit.sh run_05_summary.sbatch --debug

figures/
  F1_tau_overview.png        per class: donors in (tau_A, tau_T) by Braak; tau_T vs Braak; tau_A vs CERAD; MMSE
  F2_tau_validation.png      Spearman rho of tau_A / tau_T with held-out cognition, APOE4, age (per class)
  F2b_tau_vs_stages.png      cognition explained by the stages alone vs tau; added value of tau over the stages
  F3_tau_across_classes.png  the same donor's tau estimated from different cell classes (independent cells)
  F4_gene_hits.png           significant genes per cell type (q_prog <= 0.1), up / down, amyloid- / tau-led
  F5_trajectories_<cls>.png  fitted trajectories of the top genes along tau_A and tau_T, per cell type
  F6_reproducibility.png     shared-donor tau ICC (exp2 vs mit) and U1 vs U2 replication of gene effects
  F7_seaad_core.png          SEA-AD core genes: direction and significance in ROSMAP
  diagnostics_<cls>.png / reproducibility_<cls>.png   copies of the per-class figures of steps 3 and 4
summary.md                    the numbers behind the figures
"""
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = os.path.join(C.OUT_BASE, "figures")
Q = 0.1
VALID_VARS = ["MMSE", "Dementia", "AD_dementia", "APOE4_carrier", "age"]


def load(cls):
    d = os.path.join(C.MODEL_DIR, cls)
    r = {}
    if not os.path.exists(os.path.join(d, "donor_tau.csv")):
        return None
    r["tau"] = pd.read_csv(os.path.join(d, "donor_tau.csv"), index_col=0)
    r["tau"].index = r["tau"].index.astype(str)
    for k, f in (("val", "tau_validation.csv"), ("genes", "gene_table.csv.gz"), ("core", "seaad_core.csv")):
        p = os.path.join(d, f)
        r[k] = pd.read_csv(p) if os.path.exists(p) else None
    p = os.path.join(d, "curves.npz")
    r["curves"] = dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None
    p = os.path.join(C.REPRO_DIR, cls, "summary.json")
    r["repro"] = json.load(open(p)) if os.path.exists(p) else None
    return r


def box(ax, df, x, y):
    ok = pd.to_numeric(df[x], errors="coerce")
    ok = ok[(ok >= 0) & df[y].notna()]
    lv = sorted(ok.unique())
    ax.boxplot([df.loc[ok.index[ok == v], y] for v in lv], positions=lv, widths=0.5, showfliers=False)
    rho = stats.spearmanr(ok, df.loc[ok.index, y])[0] if len(lv) > 1 else np.nan
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs {x} (rho {rho:.2f})")


def f1_tau(R, md):
    cl = list(R)
    fig, axes = plt.subplots(len(cl), 4, figsize=(19, 4.2 * len(cl)), squeeze=False)
    md.append("## 1. Donor progression tau\n")
    for ax, cls in zip(axes, cl):
        t = R[cls]["tau"]
        b = pd.to_numeric(t.get("Braak"), errors="coerce").where(lambda v: v >= 0)
        sc = ax[0].scatter(t.tau_A, t.tau_T, c=b, cmap="viridis", s=10)
        plt.colorbar(sc, ax=ax[0], label="Braak")
        ax[0].set_xlabel("tau_A (amyloid)")
        ax[0].set_ylabel("tau_T (tau)")
        ax[0].set_title(f"{cls}: {len(t)} donors")
        box(ax[1], t, "Braak", "tau_T")
        box(ax[2], t, "CERAD", "tau_A")
        if "MMSE" in t and t.MMSE.notna().sum() > 10:
            s = (t.tau_A + t.tau_T) / 2
            dem = pd.to_numeric(t.get("Dementia"), errors="coerce")
            ax[3].scatter(s, t.MMSE, c=dem, cmap="coolwarm", s=10, vmin=0, vmax=1)
            ok = t.MMSE.notna()
            ax[3].set_title(f"MMSE vs mean tau (rho {stats.spearmanr(s[ok], t.MMSE[ok])[0]:.2f}; red = dementia)")
            ax[3].set_xlabel("(tau_A + tau_T) / 2")
            ax[3].set_ylabel("last MMSE")
        r = stats.spearmanr(t.tau_A, t.tau_T)[0]
        md.append(f"- **{cls}**: {len(t)} donors; Spearman(tau_A, tau_T) = {r:.2f}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F1_tau_overview.png"), dpi=150)
    plt.close(fig)
    md.append("")


def f2_validation(R, md):
    rows = []
    for cls, r in R.items():
        v = r["val"]
        if v is None:
            continue
        v = v[(v.controlling == "-") & v.variable.isin(VALID_VARS)]
        for _, x in v.iterrows():
            rows.append({"row": f"{cls} {x.tau}", "variable": x.variable, "rho": x.rho, "n": x.n})
    if not rows:
        return
    V = pd.DataFrame(rows)
    M = V.pivot(index="row", columns="variable", values="rho").reindex(columns=[c for c in VALID_VARS if c in set(V.variable)])
    N = V.pivot(index="row", columns="variable", values="n").reindex(columns=M.columns)
    fig, ax = plt.subplots(figsize=(1.6 * M.shape[1] + 3, 0.55 * M.shape[0] + 1.5))
    im = ax.imshow(M.to_numpy(float), cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M.iat[i, j]):
                ax.text(j, i, f"{M.iat[i, j]:.2f}\nn={int(N.iat[i, j])}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=30, ha="right")
    ax.set_yticks(range(M.shape[0]), M.index)
    plt.colorbar(im, ax=ax, label="Spearman rho")
    ax.set_title("tau vs held-out variables (not used in training)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F2_tau_validation.png"), dpi=150)
    plt.close(fig)
    md += ["## 2. tau vs held-out variables (Spearman rho)\n", M.round(3).to_string(), ""]

OUTCOMES = [("MMSE", "linear"), ("cogdx", "linear"), ("Dementia", "logistic"), ("AD_dementia", "logistic")]


def _logit_ll(y, X, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = p * (1 - p)
        H = (X * W[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = np.clip(1 / (1 + np.exp(-(X @ b))), 1e-12, 1 - 1e-12)
    return float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def _rss(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return float(r @ r)


def _zs(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-12)


def _nested(y, X0, X1, kind):
    """added value of the extra columns of X1 over X0: (delta R2 or delta McFadden R2, p)."""
    k = X1.shape[1] - X0.shape[1]
    n = len(y)
    if kind == "linear":
        r0, r1, tss = _rss(y, X0), _rss(y, X1), float(((y - y.mean()) ** 2).sum())
        F = ((r0 - r1) / k) / (r1 / (n - X1.shape[1]))
        return (r0 - r1) / tss, float(stats.f.sf(F, k, n - X1.shape[1]))
    l0, l1 = _logit_ll(y, X0), _logit_ll(y, X1)
    lnull = _logit_ll(y, np.ones((n, 1)))
    return (l1 - l0) / -lnull, float(stats.chi2.sf(2 * (l1 - l0), k))


def f2b_baseline(R, md):
    """Does tau say more about cognition than the stages it was trained on?"""
    single, nested = [], []
    for cls, r in R.items():
        t = r["tau"].copy()
        for c in ("Braak", "CERAD"):
            t[c] = pd.to_numeric(t[c], errors="coerce").where(lambda v: v >= 0)
        t["stage_score"] = t.Braak / 6 + t.CERAD / 3
        t["tau_mean"] = (t.tau_A + t.tau_T) / 2
        if "tau_A_stage" in t:
            t["tau_stage_mean"] = (t.tau_A_stage + t.tau_T_stage) / 2
        preds = [c for c in ("Braak", "CERAD", "stage_score", "tau_stage_mean", "tau_A", "tau_T", "tau_mean") if c in t]
        for out, kind in OUTCOMES:
            if out not in t or pd.to_numeric(t[out], errors="coerce").notna().sum() < 30:
                continue
            y_all = pd.to_numeric(t[out], errors="coerce")
            for pr in preds:
                ok = y_all.notna() & t[pr].notna()
                rho = stats.spearmanr(t.loc[ok, pr], y_all[ok])[0] if ok.sum() > 10 else np.nan
                single.append({"class": cls, "outcome": out, "predictor": pr, "rho": rho, "n": int(ok.sum())})
            cols = ["Braak", "CERAD", "age", "sex", "tau_A", "tau_T"] + (["tau_A_stage", "tau_T_stage"] if "tau_A_stage" in t else [])
            d = pd.concat([y_all.rename("y"), t[cols].apply(pd.to_numeric, errors="coerce")], axis=1).dropna()
            if len(d) < 40:
                continue
            dummies = pd.get_dummies(d.Braak.astype(int), prefix="B", drop_first=True).join(
                pd.get_dummies(d.CERAD.astype(int), prefix="C", drop_first=True)).astype(float).to_numpy()
            X0 = np.column_stack([np.ones(len(d)), _zs(d.age), _zs(d.sex) if d.sex.std() > 0 else np.zeros(len(d)), dummies])
            y = d.y.to_numpy(float)
            row = {"class": cls, "outcome": out, "n": len(d)}
            row["gain_tau"], row["p_tau"] = _nested(y, X0, np.column_stack([X0, _zs(d.tau_A), _zs(d.tau_T)]), kind)
            if "tau_A_stage" in d:      # negative control: tau computed from the stages alone should add ~nothing
                row["gain_tau_stage"], row["p_tau_stage"] = _nested(
                    y, X0, np.column_stack([X0, _zs(d.tau_A_stage), _zs(d.tau_T_stage)]), kind)
            # partial Spearman of mean tau with the outcome given stages + age + sex (rank residuals)
            rk = lambda v: stats.rankdata(v).astype(float)
            Xr = X0
            res = lambda v: v - Xr @ np.linalg.lstsq(Xr, v, rcond=None)[0]
            row["partial_rho_tau_mean"] = float(stats.pearsonr(res(rk((d.tau_A + d.tau_T) / 2)), res(rk(y)))[0])
            row["metric"] = "delta R2" if kind == "linear" else "delta McFadden R2"
            nested.append(row)
    if not single:
        return
    S = pd.DataFrame(single)
    N = pd.DataFrame(nested)
    S.to_csv(os.path.join(FIG, "F2b_baseline_single.csv"), index=False)
    N.to_csv(os.path.join(FIG, "F2b_baseline_nested.csv"), index=False)
    outs = [o for o, _ in OUTCOMES if o in set(S.outcome)]
    fig, axes = plt.subplots(1, len(outs), figsize=(5.2 * len(outs), 4.6), squeeze=False)
    for ax, o in zip(axes[0], outs):
        P = S[S.outcome == o].pivot(index="predictor", columns="class", values="rho")
        P = P.reindex([p for p in ("Braak", "CERAD", "stage_score", "tau_stage_mean", "tau_A", "tau_T", "tau_mean") if p in P.index])
        P.abs().plot.bar(ax=ax, width=0.8)
        ax.set_ylabel("|Spearman rho|")
        ax.set_title(o)
        txt = "\n".join(f"{x['class']}: +tau {x['gain_tau']:.3f} (p {x['p_tau']:.1g})"
                         for _, x in N[N.outcome == o].iterrows()) if len(N) else ""
        ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=7,
                bbox=dict(facecolor="white", alpha=0.8, lw=0))
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("cognition: stages alone vs tau (box: added value of tau over Braak + CERAD + age + sex)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F2b_tau_vs_stages.png"), dpi=150)
    plt.close(fig)
    md += ["## 2b. Does tau add to the stages? (held-out cognition)\n",
           "single predictors (Spearman rho):\n",
           S.pivot_table(index=["outcome", "predictor"], columns="class", values="rho").round(3).to_string(), "",
           "nested models: base = age + sex + Braak (categories) + CERAD (categories); gain_tau = adding tau_A + tau_T; "
           "gain_tau_stage = adding the stage-only tau (negative control, should be ~0)\n",
           N.round(4).to_string(index=False) if len(N) else "(not enough donors)", ""]


def f3_across(R, md):
    cl = [c for c in R if R[c]["tau"] is not None]
    pairs = [(a, b) for i, a in enumerate(cl) for b in cl[i + 1:]]
    if not pairs:
        return
    fig, axes = plt.subplots(2, len(pairs), figsize=(4.6 * len(pairs), 8.6), squeeze=False)
    md.append("## 3. The same donor's tau from different cell classes (Spearman)\n")
    for j, (a, b) in enumerate(pairs):
        J = R[a]["tau"][["tau_A", "tau_T"]].join(R[b]["tau"][["tau_A", "tau_T"]], lsuffix="_a", rsuffix="_b",
                                                 how="inner")
        line = []
        for i, ax_ in enumerate(("A", "T")):
            x, y = J[f"tau_{ax_}_a"], J[f"tau_{ax_}_b"]
            r = stats.spearmanr(x, y)[0]
            axes[i, j].scatter(x, y, s=8)
            axes[i, j].plot([0, 1], [0, 1], color="grey", lw=0.7)
            axes[i, j].set_xlabel(f"tau_{ax_} from {a}")
            axes[i, j].set_ylabel(f"tau_{ax_} from {b}")
            axes[i, j].set_title(f"rho {r:.2f} (n={len(J)})")
            line.append(f"tau_{ax_} {r:.2f}")
        md.append(f"- {a} vs {b} (n={len(J)}): " + ", ".join(line))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F3_tau_across_classes.png"), dpi=150)
    plt.close(fig)
    md.append("")


def f4_hits(R, md):
    rows = []
    for cls, r in R.items():
        G = r["genes"]
        if G is None or "q_prog" not in G:
            continue
        for ct, g in G.groupby("celltype"):
            s = g[g.q_prog <= Q]
            led = np.where(s.p_A < s.p_T, "amyloid-led", "tau-led")
            rows.append({"class": cls, "celltype": ct, "tested": int(g.p_prog.notna().sum()), "hits": len(s),
                         "up": int((s.lm_beta_prog > 0).sum()), "down": int((s.lm_beta_prog < 0).sum()),
                         "amyloid_led": int((led == "amyloid-led").sum()), "tau_led": int((led == "tau-led").sum()),
                         "top_up": ", ".join(s[s.lm_beta_prog > 0].nsmallest(5, "p_prog").gene),
                         "top_down": ", ".join(s[s.lm_beta_prog < 0].nsmallest(5, "p_prog").gene)})
    if not rows:
        return
    H = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(14, 0.5 * len(H) + 2.5))
    y = np.arange(len(H))
    lab = H["class"] + " / " + H.celltype
    ax[0].barh(y, H.up, color="#c0392b", label="up")
    ax[0].barh(y, -H.down, color="#2471a3", label="down")
    ax[0].set_yticks(y, lab)
    ax[0].axvline(0, color="k", lw=0.6)
    ax[0].set_xlabel(f"genes with q_prog <= {Q} (left: down, right: up)")
    ax[0].legend()
    ax[1].barh(y, H.amyloid_led, color="#d68910", label="amyloid-led (p_A < p_T)")
    ax[1].barh(y, H.tau_led, left=H.amyloid_led, color="#7d3c98", label="tau-led")
    ax[1].set_yticks(y, lab)
    ax[1].set_xlabel("which axis carries the change")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F4_gene_hits.png"), dpi=150)
    plt.close(fig)
    md += [f"## 4. Genes changing with progression (q_prog <= {Q})\n", H.to_string(index=False), ""]
    allg = pd.concat([r["genes"] for r in R.values() if r["genes"] is not None])
    rec = allg[allg.p_prog < 1e-3].groupby("gene").agg(n_types=("celltype", "nunique"),
                                                         mean_effect=("lm_beta_prog", "mean"))
    rec = rec[rec.n_types >= 3].sort_values("n_types", ascending=False).head(30)
    if len(rec):
        md += ["Genes with p_prog < 0.001 in >= 3 cell types:\n", rec.round(3).to_string(), ""]


def f5_curves(R, n_top=6):
    for cls, r in R.items():
        cv, G = r["curves"], r["genes"]
        if cv is None or G is None:
            continue
        cts, genes, grid = list(cv["celltypes"]), list(cv["genes"]), cv["grid"]
        gi = {g: i for i, g in enumerate(genes)}
        fig, axes = plt.subplots(len(cts), 2, figsize=(12, 3.6 * len(cts)), squeeze=False)
        for k, ct in enumerate(cts):
            g = G[(G.celltype == ct) & G.p_prog.notna()]
            top = pd.concat([g[g.lm_beta_prog > 0].nsmallest(n_top, "p_prog"),
                             g[g.lm_beta_prog < 0].nsmallest(n_top, "p_prog")])
            for j, (key, lab) in enumerate((("along_A", "tau_A (tau_T at median)"),
                                            ("along_T", "tau_T (tau_A at median)"))):
                ax = axes[k, j]
                F = cv[key][k].astype(float)                     # grid x genes
                for _, row in top.iterrows():
                    f = F[:, gi[row.gene]]
                    ax.plot(grid, (f - f[0]) / np.log(2), color="#c0392b" if row.lm_beta_prog > 0 else "#2471a3",
                            lw=1)
                    ax.text(grid[-1], (f[-1] - f[0]) / np.log(2), f" {row.gene}", fontsize=7, va="center")
                ax.axhline(0, color="grey", lw=0.5)
                ax.set_xlabel(lab)
                ax.set_ylabel("log2 change from tau = 0")
                ax.set_title(f"{cls} / {ct}: top {n_top} up and down genes (by p_prog)")
                ax.set_xlim(0, 1.18)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, f"F5_trajectories_{cls}.png"), dpi=130)
        plt.close(fig)


def f6_repro(R, md):
    rows = {c: r["repro"] for c, r in R.items() if r["repro"]}
    if not rows:
        return
    S = pd.DataFrame(rows).T
    keys = [("tau_A_icc_shared", "tau_A ICC, shared donors"), ("tau_T_icc_shared", "tau_T ICC, shared donors"),
            ("A_effect_spearman_all", "gene effects exp2 vs mit, shared donors"),
            ("B_effect_spearman_all", "gene effects U1 vs U2, all genes"),
            ("B_effect_spearman_union", "gene effects U1 vs U2, discoveries"),
            ("B_U1_to_U2_same_sign", "U1 hits: same sign in U2"),
            ("B_U2_to_U1_same_sign", "U2 hits: same sign in U1"),
            ("B_U1_to_U2_replicated_p05", "U1 hits: same sign and p < 0.05 in U2")]
    keys = [(k, l) for k, l in keys if k in S]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    w = 0.8 / max(1, len(S))
    for i, (cls, row) in enumerate(S.iterrows()):
        ax.bar(np.arange(len(keys)) + i * w, [float(row.get(k, np.nan)) for k, _ in keys], w, label=cls)
    ax.set_xticks(np.arange(len(keys)) + w * (len(S) - 1) / 2, [l for _, l in keys], rotation=25, ha="right")
    ax.axhline(0.5, color="grey", lw=0.6, ls="--")
    ax.set_ylim(min(0, float(np.nanmin(S[[k for k, _ in keys]].to_numpy(float)))) - 0.05, 1)
    ax.legend()
    ax.set_title("reproducibility: technical (same donors, two datasets) and independent donors (U1 vs U2)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F6_reproducibility.png"), dpi=150)
    plt.close(fig)
    md += ["## 6. Reproducibility\n", S.apply(pd.to_numeric, errors="coerce").round(3).T.to_string(), ""]


def f7_core(R, md):
    rows = [r["core"].assign(cls=c) for c, r in R.items() if r["core"] is not None and len(r["core"])]
    if not rows:
        return
    K = pd.concat(rows)
    K["col"] = K.cls + "/" + K.celltype
    K["score"] = np.sign(K.lm_beta_prog) * -np.log10(K.p_prog.clip(lower=1e-30))
    M = K.pivot_table(index="gene", columns="col", values="score")
    fig, ax = plt.subplots(figsize=(0.7 * M.shape[1] + 4, 0.45 * M.shape[0] + 2))
    im = ax.imshow(M.to_numpy(float), cmap="RdBu_r", vmin=-6, vmax=6)
    exp = K.drop_duplicates("gene").set_index("gene").seaad_direction
    ax.set_yticks(range(M.shape[0]), [f"{g} (SEA-AD {exp.get(g, '?')})" for g in M.index])
    ax.set_xticks(range(M.shape[1]), M.columns, rotation=45, ha="right")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            if np.isfinite(v) and abs(v) > -np.log10(0.05):
                ok = (v > 0) == (exp.get(M.index[i]) == "up")
                ax.text(j, i, "✓" if ok else "✗", ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="sign x -log10 p_prog (ROSMAP)")
    ax.set_title("SEA-AD core genes in ROSMAP (✓ / ✗: p < 0.05, same / opposite direction)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "F7_seaad_core.png"), dpi=150)
    plt.close(fig)
    sig = K[K.p_prog < 0.05]
    md += ["## 7. SEA-AD core genes\n",
           f"{len(sig)} cell type x gene pairs with p_prog < 0.05; {int(sig.agrees.sum())} in the SEA-AD direction.\n",
           sig[["cls", "celltype", "gene", "seaad_direction", "rosmap_direction", "lm_beta_prog", "p_prog"]]
           .sort_values("p_prog").round(4).to_string(index=False), ""]


def main():
    os.makedirs(FIG, exist_ok=True)
    R = {c: load(c) for c in C.CLASSES}
    R = {c: r for c, r in R.items() if r is not None}
    if not R:
        sys.exit(f"no step-3 results under {C.MODEL_DIR}")
    print("classes with results:", list(R))
    md = ["# ROSMAP ProgVI summary\n",
          f"classes: {', '.join(R)}; donor table: {C.DONOR_TABLE}\n"]
    for f in (f1_tau, f2_validation, f2b_baseline, f3_across, f4_hits, f6_repro, f7_core):
        try:
            f(R, md)
        except Exception as e:  # noqa: BLE001
            print(f"{f.__name__} failed: {e!r}")
    try:
        f5_curves(R)
    except Exception as e:  # noqa: BLE001
        print(f"f5_curves failed: {e!r}")
    for c in R:
        for src, dst in ((os.path.join(C.MODEL_DIR, c, "diagnostics.png"), f"diagnostics_{c}.png"),
                         (os.path.join(C.REPRO_DIR, c, "reproducibility.png"), f"reproducibility_{c}.png")):
            if os.path.exists(src):
                shutil.copy(src, os.path.join(FIG, dst))
    out = os.path.join(C.OUT_BASE, "summary.md")
    with open(out, "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print(f"\nfigures -> {FIG}\nsummary -> {out}")
    print("\n".join(sorted(os.listdir(FIG))))


if __name__ == "__main__":
    main()

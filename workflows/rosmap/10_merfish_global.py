"""Step 10 (CPU, ~10-20 min, MERFISH only): is the laminar weakening in SEA-AD MERFISH gene-specific, or a global
shift that moves (almost) every gene - and is it technical?

Step 9 found that with the SEA-AD progression score (CPS) the superficial - deep difference falls for ~90% of the
MERFISH genes. Here, per class (glut, gaba, nonneuronal), with every donor (27) and all 180 panel genes:

A. technical / structural read-outs per layer: spots (transcripts) per cell, genes detected per cell, cell
   volume, and the share of the class among all cells of the layer (neuron loss) -
   (i) absolute donor-level layer means ~ CPS (which layers move), (ii) section-centred superficial - deep
   contrast ~ CPS / Braak (+ age, sex)
B. gene contrasts (section-centred superficial - deep, per donor) ~ CPS / Braak:
     raw            as in step 9
     global-removed + the donor's global contrast (median over all genes) as a covariate: what is left is a
                    gene-specific laminar change beyond the shift shared by all genes
     spots-adjusted + the donor's spots-per-cell contrast as a covariate (is the shift explained by depth?)
C. gene-specific MERFISH slopes vs the ROSMAP contrast slopes (step 8; glut and gaba)
D. figures: G1 read-outs by layer vs CPS, G2 global vs gene-specific, G3 slices (spots per cell,
   section-centred) from donors across CPS, G4 top gene-specific genes

    python 10_merfish_global.py                       # all three classes;  bash submit.sh run_10_global.sbatch --debug
    python 10_merfish_global.py --classes glut
outputs: diagnostics/merfish_global/<cls>/{qc_contrast.csv, gene_contrast.csv, report.md, G1..G4 png}
"""
import argparse
import importlib
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
import tools_obs as T  # noqa: E402

S9 = importlib.import_module("09_project_to_slice")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_KEY = {"glut": "glutamatergic", "gaba": "gabaergic", "nonneuronal": "non-neuronal"}
QC = {"log_spots": "Number of spots", "log_genes": "Genes detected", "log_volume": "Cell volume"}
T0 = time.time()


def smooth(xy, v, k=15):
    from scipy.spatial import cKDTree
    if len(v) <= k:
        return v
    _, nb = cKDTree(xy).query(xy, k=k)
    return v[nb].mean(1)


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def load_meta(path, spatial_key):
    import h5py
    cols = T.obs_columns(path)
    p = S9.pick
    cn = dict(donor=p(cols, ["Donor ID", "donor"]), section=p(cols, ["Section", "section"]),
              klass=p(cols, ["Class", "class"]), braak=p(cols, ["Braak", "braak"]),
              layer=p(cols, ["Layer annotation", "layer"]), sex=p(cols, ["Sex", "sex"]),
              age=p(cols, ["Age at Death", "age"]), cps=p(cols, ["Continuous Pseudo-progression Score", "CPS"]))
    for k, v in QC.items():
        cn[k] = p(cols, [v])
    log(f"MERFISH columns: {cn}")
    meta = pd.DataFrame({k: T.read_obs(path, v) for k, v in cn.items() if v})
    meta["braak_num"] = meta.braak.astype(str).str.replace("Braak", "").str.strip().map(S9.ROMAN)
    meta["layer"] = meta.layer.astype(str).where(meta.layer.astype(str).isin(S9.MF_LAYERS))
    meta["age_num"] = pd.to_numeric(meta.age.astype(str).str.replace("+", "", regex=False), errors="coerce")
    meta["sex_num"] = meta.sex.astype(str).str.lower().str.startswith("m").astype(float)
    meta["cps"] = pd.to_numeric(meta.cps, errors="coerce")
    for k in QC:
        if k in meta:
            meta[k] = np.log10(pd.to_numeric(meta[k], errors="coerce").clip(lower=1e-3))
    kl = meta.klass.astype(str).str.lower()
    meta["cls"] = np.select([kl.str.contains("glutamatergic"), kl.str.contains("gabaergic"),
                             kl.str.contains("non-neuronal")], ["glut", "gaba", "nonneuronal"], "other")
    with h5py.File(path, "r") as f:
        xy = f["obsm"][spatial_key][()]
    meta["x"], meta["y"] = xy[:, 0], xy[:, 1]
    log(f"{len(meta):,} cells, {meta.donor.nunique()} donors; with a layer {meta.layer.notna().sum():,}; "
        f"QC non-missing: " + str({k: int(meta[k].notna().sum()) for k in QC if k in meta}))
    return meta


def donor_table(meta):
    return meta.drop_duplicates("donor").set_index("donor")[["braak_num", "cps", "age_num", "sex_num"]]


def per_layer_abs(meta, idx, cols):
    """donor x layer mean (not centred), averaging sections."""
    m = meta.loc[idx]
    g = m.groupby(["section", "layer"])[cols].median()
    n = m.groupby(["section", "layer"]).size()
    g = g[n >= S9.MIN_CELLS].reset_index()
    g["donor"] = g.section.map(m.drop_duplicates("section").set_index("section").donor)
    return g.groupby(["donor", "layer"])[cols].mean()


def class_share(meta, cls):
    m = meta[meta.layer.notna()]
    g = m.groupby(["section", "layer"]).agg(n=("cls", "size"), k=("cls", lambda s: (s == cls).mean()))
    g = g[g.n >= 50].reset_index()
    g["donor"] = g.section.map(m.drop_duplicates("section").set_index("section").donor)
    return g.groupby(["donor", "layer"]).k.mean().rename("class_share").to_frame()


def fit(y, X):
    b, se, p, n = T.ols(np.asarray(y, float), X)
    return b, se, p, n


def design(dd, pred, extra=None):
    cols = [np.ones(len(dd)), dd[pred].to_numpy(float)]
    if extra is not None:
        cols.append(np.asarray(extra, float))
    cols += [T.zcol(dd[c]) for c in ("age_num", "sex_num")]
    return np.column_stack(cols)


def contrast_of(DL, up, dp, donors):
    U = DL[DL.index.get_level_values(1).isin(up)].groupby(level=0).mean().reindex(donors)
    D = DL[DL.index.get_level_values(1).isin(dp)].groupby(level=0).mean().reindex(donors)
    return U - D


def run_class(cls, meta, panel, args, md):
    out = os.path.join(C.OUT_BASE, "diagnostics", "merfish_global", cls)
    os.makedirs(out, exist_ok=True)
    idx = meta.index[(meta.cls == cls) & meta.layer.notna()]
    lays = sorted(meta.loc[idx, "layer"].dropna().unique(), key=lambda x: T.LAYER_RANK.get(x, 99))
    up, dp = sorted(set(lays) & S9.UPPER), sorted(set(lays) & S9.DEEP)
    dd_all = donor_table(meta)
    md.append(f"# {cls}: {len(idx):,} cells with a layer, layers {lays}; superficial {up} vs deep {dp}\n")
    log(f"[{cls}] {len(idx):,} cells, layers {lays}")

    # ---------------- A: read-outs
    qcols = [k for k in QC if k in meta and meta.loc[idx, k].notna().mean() > 0.5]
    A_abs = per_layer_abs(meta, idx, qcols).join(class_share(meta, cls), how="outer")
    Qc = S9.donor_layer_centred(meta, meta.loc[idx, qcols].dropna(how="all")) if qcols else pd.DataFrame()
    sh = class_share(meta, cls)
    shc = sh.class_share.unstack()
    shc = shc.sub(shc.mean(1), axis=0).stack().rename("class_share").to_frame()
    Qc = Qc.join(shc, how="outer") if len(Qc) else shc
    donors = sorted(set(Qc.index.get_level_values(0)) & set(dd_all.index))
    dd = dd_all.reindex(donors)
    Qcon = contrast_of(Qc, up, dp, donors)
    rowsA = []
    for pred in ("cps", "braak_num"):
        X = design(dd, pred)
        for c in Qcon.columns:
            b, se, p, n = fit(Qcon[c], X)
            rowsA.append({"readout": c, "predictor": pred, "contrast_slope": b[1], "se": se[1], "p": p[1], "n": n})
        for c in A_abs.columns:                                    # absolute per layer
            for L_ in lays:
                y = A_abs[c].xs(L_, level=1).reindex(donors) if L_ in A_abs.index.get_level_values(1) else None
                if y is None or y.notna().sum() < 8:
                    continue
                b, se, p, n = fit(y, X)
                rowsA.append({"readout": f"{c} [{L_}, absolute]", "predictor": pred, "contrast_slope": b[1],
                              "se": se[1], "p": p[1], "n": n})
    QA = pd.DataFrame(rowsA)
    QA.to_csv(os.path.join(out, "qc_contrast.csv"), index=False)
    md += ["## A. read-outs: superficial - deep contrast (section-centred) and absolute layer means vs progression\n",
           QA.round(4).to_string(index=False), ""]

    # ---------------- B: genes
    genes = sorted(panel)
    E = S9.load_expr(C.MERFISH_H5AD, np.asarray(idx), genes)
    E.index = idx
    DL = S9.donor_layer_centred(meta, E)
    Cn = contrast_of(DL, up, dp, donors)
    glob = Cn.median(1)                                             # donor global contrast
    spots = Qcon["log_spots"] if "log_spots" in Qcon else None
    rows = []
    for pred in ("cps", "braak_num"):
        b0, se0, p0, _ = fit(glob, design(dd, pred))
        md.append(f"global contrast (median over {len(genes)} genes) ~ {pred}: slope {b0[1]:.4f} (p {p0[1]:.3g})")
        if spots is not None:
            bs, _, ps, _ = fit(spots, design(dd, pred))
            r = T.spearman(glob, spots)[0]
            md.append(f"   spots-per-cell contrast ~ {pred}: slope {bs[1]:.4f} (p {ps[1]:.3g}); "
                      f"Spearman(global gene contrast, spots contrast) = {r:.2f}")
        for g in genes:
            y = Cn[g]
            b, se, p, n = fit(y, design(dd, pred))
            bg, seg, pg, _ = fit(y, design(dd, pred, extra=T.zcol(glob)))
            row = {"gene": g, "predictor": pred, "raw_slope": b[1], "raw_p": p[1], "specific_slope": bg[1],
                   "specific_p": pg[1], "n_donors": n}
            if spots is not None:
                bsd, _, psd, _ = fit(y, design(dd, pred, extra=T.zcol(spots.to_numpy(float))))
                row["spots_adj_slope"], row["spots_adj_p"] = bsd[1], psd[1]
            rows.append(row)
    md.append("")
    G = pd.DataFrame(rows)
    for c in ("raw_p", "specific_p", "spots_adj_p"):
        if c in G:
            G[c.replace("_p", "_q")] = G.groupby("predictor")[c].transform(lambda s: pd.Series(T.bh(s.to_numpy()), index=s.index))
    # C: ROSMAP
    lam = os.path.join(C.OUT_BASE, "diagnostics", "laminar", cls, "layer_trend_mit.csv")
    if os.path.exists(lam):
        ros = S9.rosmap_contrast(pd.read_csv(lam), up, dp)
        G = G.merge(ros, left_on="gene", right_index=True, how="left")
    G.to_csv(os.path.join(out, "gene_contrast.csv"), index=False)
    for pred in ("cps", "braak_num"):
        s = G[G.predictor == pred]
        line = (f"{pred}: genes with raw q <= 0.1: {int((s.raw_q <= 0.1).sum())} (median raw slope "
                f"{s.raw_slope.median():.4f}, {(s.raw_slope < 0).mean():.0%} negative); gene-specific q <= 0.1: "
                f"{int((s.specific_q <= 0.1).sum())}")
        if "spots_adj_q" in s:
            line += f"; spots-adjusted q <= 0.1: {int((s.spots_adj_q <= 0.1).sum())} (median slope {s.spots_adj_slope.median():.4f})"
        md.append(line)
        if "rosmap_slope" in s and s.rosmap_slope.notna().sum() > 5:
            k = s.dropna(subset=["rosmap_slope"])
            md.append(f"   vs ROSMAP contrast slope (n={len(k)}): Spearman raw {T.spearman(k.raw_slope, k.rosmap_slope)[0]:.3f}, "
                      f"gene-specific {T.spearman(k.specific_slope, k.rosmap_slope)[0]:.3f}")
    md += ["", "top gene-specific laminar changes (CPS):\n",
           G[G.predictor == "cps"].sort_values("specific_p").head(20).round(4).to_string(index=False), ""]
    log(f"[{cls}] done")
    try:
        figures(cls, meta, idx, A_abs, lays, dd, Cn, glob, G, up, dp, out)
    except Exception as e:  # noqa: BLE001
        log(f"[{cls}] figures failed: {e!r}")


# ------------------------------------------------------------------------------------------ figures
def figures(cls, meta, idx, A_abs, lays, dd, Cn, glob, G, up, dp, out):
    vc = plt.get_cmap("viridis")
    cols = list(A_abs.columns)
    fig, axes = plt.subplots(1, len(cols), figsize=(4.4 * len(cols), 4), squeeze=False)
    for ax, c in zip(axes[0], cols):
        for i, L_ in enumerate(lays):
            if L_ not in A_abs.index.get_level_values(1):
                continue
            y = A_abs[c].xs(L_, level=1).reindex(dd.index)
            ok = y.notna() & dd.cps.notna()
            col = vc(i / max(len(lays) - 1, 1))
            ax.scatter(dd.cps[ok], y[ok], s=12, color=col, label=L_)
            if ok.sum() > 3:
                z = np.polyfit(dd.cps[ok], y[ok], 1)
                xx = np.linspace(dd.cps.min(), dd.cps.max(), 10)
                ax.plot(xx, np.polyval(z, xx), color=col, lw=1)
        ax.set_xlabel("CPS")
        ax.set_title(f"{c} by layer (donor means)", fontsize=9)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle(f"{cls}: technical / structural read-outs by layer vs CPS", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "G1_readouts_by_layer.png"), dpi=130)
    plt.close(fig)

    s = G[G.predictor == "cps"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(s.raw_slope, bins=30, color="#7f8c8d", alpha=0.7, label="raw")
    axes[0].hist(s.specific_slope, bins=30, color="#c0392b", alpha=0.6, label="global removed")
    axes[0].axvline(0, color="k", lw=0.7)
    axes[0].set_xlabel("(superficial - deep) slope vs CPS")
    axes[0].legend(fontsize=7)
    axes[0].set_title("all panel genes", fontsize=9)
    axes[1].scatter(dd.cps, glob.reindex(dd.index), s=18)
    axes[1].set_xlabel("CPS")
    axes[1].set_ylabel("donor global contrast (median over genes)")
    axes[1].set_title("shift shared by all genes", fontsize=9)
    axes[2].scatter(s.specific_slope, -np.log10(s.specific_p), s=10, color="grey")
    top = s.nsmallest(10, "specific_p")
    axes[2].scatter(top.specific_slope, -np.log10(top.specific_p), s=14, color="#c0392b")
    for _, r in top.iterrows():
        axes[2].text(r.specific_slope, -np.log10(r.specific_p), r.gene, fontsize=6)
    axes[2].set_xlabel("gene-specific slope vs CPS")
    axes[2].set_ylabel("-log10 p")
    axes[2].set_title("beyond the global shift", fontsize=9)
    fig.suptitle(f"{cls}: global vs gene-specific laminar change (MERFISH)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "G2_global_vs_specific.png"), dpi=130)
    plt.close(fig)

    if "log_spots" in meta:
        m = meta.loc[idx]
        secs = m.groupby("section").agg(n=("layer", "size"), donor=("donor", "first"))
        secs["cps"] = secs.donor.map(dd.cps)
        secs = secs[secs.n >= 200].dropna(subset=["cps"]).sort_values("cps")
        if not len(secs):
            return
        pickq = np.unique(np.linspace(0, len(secs) - 1, min(5, len(secs))).round().astype(int))
        chosen = secs.iloc[pickq]
        fig, axes = plt.subplots(1, len(chosen), figsize=(3.6 * len(chosen), 4), squeeze=False)
        for ax, (sec, r) in zip(axes[0], chosen.iterrows()):
            allc = meta[meta.section == sec]
            cl = m[m.section == sec]
            v = (cl.log_spots - cl.log_spots.median()).to_numpy()
            v = smooth(np.c_[cl.x, cl.y], v)
            ax.scatter(allc.x, allc.y, c="#efefef", s=0.3, linewidths=0, rasterized=True)
            sc = ax.scatter(cl.x, cl.y, c=v, cmap="RdBu_r", vmin=-0.25, vmax=0.25, s=1.5, linewidths=0, rasterized=True)
            ax.set_title(f"{r.donor}\nCPS {r.cps:.2f}", fontsize=8)
            ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(sc, ax=axes[0, -1], fraction=0.04).set_label("log10 spots/cell - section median", fontsize=7)
        fig.suptitle(f"{cls}: transcripts per cell (section-centred, smoothed) across CPS", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "G3_spots_slices.png"), dpi=130)
        plt.close(fig)

    top = s.nsmallest(6, "specific_p").gene
    if not len(top):
        return
    fig, axes = plt.subplots(1, len(top), figsize=(3.6 * len(top), 3.6), squeeze=False)
    for ax, g in zip(axes[0], top):
        y = Cn[g].reindex(dd.index)
        r = s.set_index("gene").loc[g]
        ax.scatter(dd.cps, y, s=14, color="#2471a3")
        ax.scatter(dd.cps, y - glob.reindex(dd.index), s=10, color="#c0392b", alpha=0.6)
        ax.set_title(f"{g}\nraw p {r.raw_p:.2g} | specific p {r.specific_p:.2g}", fontsize=8)
        ax.set_xlabel("CPS")
    axes[0, 0].set_ylabel("superficial - deep (blue raw, red minus global)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "G4_top_specific.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=["glut", "gaba", "nonneuronal"])
    ap.add_argument("--spatial_key", default="spatial")
    args = ap.parse_args()
    meta = load_meta(C.MERFISH_H5AD, args.spatial_key)
    panel = T.read_var_names(C.MERFISH_H5AD)
    for cls in args.classes:
        md = []
        try:
            run_class(cls, meta, panel, args, md)
        except Exception as e:  # noqa: BLE001
            import traceback
            log(f"[{cls}] failed: {e!r}\n{traceback.format_exc()}")
            continue
        out = os.path.join(C.OUT_BASE, "diagnostics", "merfish_global", cls)
        with open(os.path.join(out, "report.md"), "w") as fh:
            fh.write("\n".join(md))
        print("\n".join(md[:40]))
    log("done")


if __name__ == "__main__":
    main()

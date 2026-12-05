"""Step 9 (CPU, ~10-20 min, after step 8): ROSMAP laminar changes on SEA-AD MERFISH slices.

Part 1 - simulation (any ROSMAP gene, also those not measured by MERFISH: NPTX2, PDE10A, SPRY4-AS1, ...)
  The change of a gene in each layer at each Braak bin, learned from ROSMAP snRNA (step 8), is drawn on the
  neurons of one SEA-AD template slice according to their layer: what the slice would look like at
  Braak 0-I, II, III, IV, V-VI if every neuron changed like its layer does in ROSMAP. This SHOWS the ROSMAP
  laminar result in space; it is not a spatial measurement.
    sim_<gene>.png   row 1 expression level (log CPM) per Braak bin, row 2 change vs Braak 0-I
                     (pale = change within 2 SE of 0); right: per-layer level and change with half-change stage

Part 2 - comparison with what MERFISH measures (panel genes only: 180 genes, few change in ROSMAP)
  SEA-AD MERFISH has 27 donors but only 2 at Braak 0-II, so changes cannot be taken against an early
  reference. Instead, for every donor: per-section layer means of the class neurons, centred within the
  section (removes donor / section / run offsets), averaged over sections; then over all donors
     superficial - deep contrast ~ Braak (number) + age + sex      (and ~ CPS instead of Braak)
  i.e. "does the difference between layers change with Braak?". The same contrast slope from ROSMAP
  (step 8 per-layer Braak slopes) is compared gene by gene (correlation, gene-shuffle null, sign agreement).
    compare_contrast.csv, C0_compare.png, C1_<gene>.png (donor contrast vs Braak, MERFISH + ROSMAP slope)

    python 09_project_to_slice.py --cls glut                    # mit layers; --file exp2 for upper / deep
    python 09_project_to_slice.py --cls glut --genes NPTX2 PDE10A --section <section id>
outputs: diagnostics/spatial_projection/<cls>/<file>/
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

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BINS = [b[0] for b in T.STAGE_BINS]
CENTERS = np.array([b[2] for b in T.STAGE_BINS])
ROMAN = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}
CLASS_KEY = {"glut": "glutamatergic", "gaba": "gabaergic"}
MF_LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
TO_EXP2 = {"L2/3": "upper", "L4": "upper", "L5": "deep", "L6": "deep"}
UPPER, DEEP = {"L1", "L2/3", "L4", "upper"}, {"L5", "L6", "deep"}
MIN_CELLS = 20
NOTE = "simulation: ROSMAP snRNA laminar changes drawn on a SEA-AD slice by layer (not a spatial measurement)"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pick(cols, cands):
    low = {c.lower(): c for c in cols}
    return next((low[c.lower()] for c in cands if c.lower() in low), None)


# ------------------------------------------------------------------------------------------ MERFISH
def load_meta(path, cls, spatial_key, layer_map):
    import h5py
    cols = T.obs_columns(path)
    cn = dict(donor=pick(cols, ["Donor ID", "donor_id", "donor"]), section=pick(cols, ["Section", "section"]),
              klass=pick(cols, ["Class", "class"]), braak=pick(cols, ["Braak", "braak"]),
              layer=pick(cols, ["Layer annotation", "layer_annotation", "layer"]),
              sex=pick(cols, ["Sex", "sex"]), age=pick(cols, ["Age at Death", "age_death", "age"]),
              cps=pick(cols, ["Continuous Pseudo-progression Score", "CPS"]))
    log(f"MERFISH columns: {cn}")
    meta = pd.DataFrame({k: T.read_obs(path, v) for k, v in cn.items() if v})
    meta["braak_num"] = meta.braak.astype(str).str.replace("Braak", "").str.strip().map(ROMAN)
    meta["bin"] = meta.braak_num.map(T.stage_bin)
    lay = meta.layer.astype(str).where(meta.layer.astype(str).isin(MF_LAYERS))
    meta["layer"] = lay.map(layer_map) if layer_map else lay
    meta["is_class"] = meta.klass.astype(str).str.lower().str.contains(CLASS_KEY[cls]).to_numpy()
    if "age" in meta:
        meta["age_num"] = pd.to_numeric(meta.age.astype(str).str.replace("+", "", regex=False), errors="coerce")
    if "sex" in meta:
        meta["sex_num"] = meta.sex.astype(str).str.lower().str.startswith("m").astype(float)
    if "cps" in meta:
        meta["cps"] = pd.to_numeric(meta.cps, errors="coerce")
    with h5py.File(path, "r") as f:
        xy = f["obsm"][spatial_key][()]
    meta["x"], meta["y"] = xy[:, 0], xy[:, 1]
    d = meta[meta.is_class].drop_duplicates("donor")
    log(f"MERFISH: {len(meta):,} cells, {meta.donor.nunique()} donors, {meta.section.nunique()} sections; "
        f"{cls} neurons with a layer: {(meta.is_class & meta.layer.notna()).sum():,}; donors per Braak bin "
        f"{d.bin.value_counts().reindex(BINS).fillna(0).astype(int).to_dict()}")
    return meta


def load_expr(path, rows, genes):
    import h5py
    panel = T.read_var_names(path)
    gi = [panel.index(g) for g in genes]
    X = np.zeros((len(rows), len(gi)), np.float32)
    with h5py.File(path, "r") as f:
        node = f["X"]
        if isinstance(node, h5py.Dataset):
            step = 200_000
            for st in range(0, node.shape[0], step):
                en = min(st + step, node.shape[0])
                m = (rows >= st) & (rows < en)
                if m.any():
                    X[m] = node[st:en][rows[m] - st][:, gi]
        else:                                                   # CSR
            indptr = node["indptr"][()]
            data, ind = node["data"][()], node["indices"][()]
            rowid = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
            pos = np.full(len(indptr) - 1, -1)
            pos[rows] = np.arange(len(rows))
            for j, g in enumerate(gi):
                mm = (ind == g) & (pos[rowid] >= 0)
                X[pos[rowid[mm]], j] = data[mm]
    return pd.DataFrame(np.log1p(X), index=rows, columns=genes)


def pick_template(meta, layers):
    m = meta[meta.is_class & meta.layer.notna()]
    g = m.groupby("section").agg(n=("layer", "size"), nl=("layer", "nunique"))
    g = g[g.nl >= min(len(layers), g.nl.max())]
    return g.n.idxmax()


# ------------------------------------------------------------------------------------------ part 1
def sim_genes(args, pred, patterns):
    if args.genes:
        return [g for g in args.genes if g in set(pred.gene)]
    out = [g for g in C.SEAAD_CORE if g in set(pred.gene)]
    if len(patterns):
        for pat in ("superficial->deep", "deep->superficial", "opposite directions", "synchronous"):
            out += list(patterns[patterns.pattern == pat].sort_values("min_q").gene.head(args.n_top))
    return list(dict.fromkeys(out))[: args.max_genes]


def fig_sim(g, meta, template, pred, trend, cls, file, out):
    tm = meta[meta.section == template]
    cl = tm[tm.is_class & tm.layer.notna()]
    p = pred[pred.gene == g]
    tr = trend[trend.gene == g].set_index("layer")
    layers = sorted(p.layer.unique(), key=lambda x: T.LAYER_RANK.get(x, 99))
    base = {L_: np.log(tr.cpm[L_]) for L_ in layers if L_ in tr.index}
    dl = {(r.layer, r.bin): (r.delta, r.se) for r in p.itertuples()}
    nb = len(BINS)
    fig, axes = plt.subplots(2, nb + 1, figsize=(3.1 * (nb + 1), 6.9), squeeze=False)
    lev = {bn: np.array([base.get(l, np.nan) + (0 if bn == BINS[0] else dl.get((l, bn), (np.nan,))[0])
                         for l in cl.layer]) for bn in BINS}
    allv = np.concatenate([v[np.isfinite(v)] for v in lev.values()]) if len(cl) else np.array([0.0])
    lo, hi = (np.percentile(allv, 1), np.percentile(allv, 99)) if len(allv) else (0, 1)
    dmax = max([abs(dl[k][0]) for k in dl] + [1e-3])
    for j, bn in enumerate(BINS):
        for r in range(2):
            ax = axes[r, j]
            ax.scatter(tm.x, tm.y, c="#efefef", s=0.3, linewidths=0, rasterized=True)
            ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        ok = np.isfinite(lev[bn])
        s1 = axes[0, j].scatter(cl.x[ok], cl.y[ok], c=lev[bn][ok], cmap="viridis", vmin=lo, vmax=hi, s=1.6,
                                linewidths=0, rasterized=True)
        axes[0, j].set_title(f"Braak {bn}", fontsize=9)
        if bn == BINS[0]:
            axes[1, j].set_title("reference (change = 0)", fontsize=8)
            continue
        d = np.array([dl.get((l, bn), (np.nan, np.nan))[0] for l in cl.layer])
        se = np.array([dl.get((l, bn), (np.nan, np.nan))[1] for l in cl.layer])
        sig = np.abs(d) >= 2 * se
        ok = np.isfinite(d)
        for mask, alpha in ((ok & ~sig, 0.25), (ok & sig, 1.0)):
            s2 = axes[1, j].scatter(cl.x[mask], cl.y[mask], c=d[mask], cmap="RdBu_r", vmin=-dmax, vmax=dmax, s=1.6,
                                    linewidths=0, alpha=alpha, rasterized=True)
        axes[1, j].set_title(f"change Braak {bn} vs 0-I", fontsize=8)
    fig.colorbar(s1, ax=axes[0, nb - 1], fraction=0.04).set_label("log CPM (ROSMAP)", fontsize=7)
    fig.colorbar(s2, ax=axes[1, nb - 1], fraction=0.04).set_label("log CPM change", fontsize=7)
    cmap = plt.get_cmap("magma")
    ax = axes[0, nb]
    for k, bn in enumerate(BINS):
        y = [base.get(l, np.nan) + (0 if bn == BINS[0] else dl.get((l, bn), (np.nan,))[0]) for l in layers]
        ax.plot(range(len(layers)), y, "-o", ms=3, color=cmap(0.1 + 0.75 * k / (nb - 1)), label=bn)
    ax.set_xticks(range(len(layers)), layers, fontsize=7)
    ax.set_title("level by layer", fontsize=8)
    ax.legend(fontsize=6, title="Braak", title_fontsize=6)
    ax = axes[1, nb]
    vc = plt.get_cmap("viridis")
    for i, L_ in enumerate(layers):
        ys = [0] + [dl.get((L_, bn), (np.nan,))[0] for bn in BINS[1:]]
        es = [0] + [dl.get((L_, bn), (np.nan, np.nan))[1] for bn in BINS[1:]]
        col = vc(i / max(len(layers) - 1, 1))
        ax.errorbar(CENTERS, ys, yerr=es, color=col, marker="o", ms=3, capsize=2, lw=1.2, label=L_)
        if L_ in tr.index and np.isfinite(tr.t50[L_]):
            ax.axvline(tr.t50[L_], color=col, lw=0.6, ls=":")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xticks(CENTERS, BINS, fontsize=6)
    ax.set_title("change by layer (dotted: half-change)", fontsize=8)
    ax.legend(fontsize=6)
    pat = ""
    pp = os.path.join(C.OUT_BASE, "diagnostics", "laminar", cls, f"patterns_{file}.csv")
    if os.path.exists(pp):
        P = pd.read_csv(pp).set_index("gene")
        pat = f" | ROSMAP pattern: {P.pattern.get(g, 'not changed')}"
    fig.suptitle(f"{g} in {cls} neurons, ROSMAP {file}{pat}\ntemplate {template} | {NOTE}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"sim_{g.replace('/', '_')}.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ part 2
def donor_layer_centred(meta, E):
    """per section x layer mean, centred within section, averaged per donor -> donor x layer x gene."""
    m = meta.loc[E.index]
    keep = m.layer.notna()
    m, E = m[keep], E[keep]
    g = E.groupby([m.section, m.layer])
    mean, n = g.mean(), g.size()
    mean = mean[n >= MIN_CELLS]
    nl = mean.groupby(level=0).size()
    mean = mean[mean.index.get_level_values(0).isin(nl.index[nl >= 2])]
    cen = mean - mean.groupby(level=0).transform("mean")
    sec_donor = m.drop_duplicates("section").set_index("section").donor
    cen = cen.reset_index()
    cen.columns = ["section", "layer"] + list(E.columns)
    cen["donor"] = cen.section.map(sec_donor)
    return cen.groupby(["donor", "layer"])[list(E.columns)].mean()


def contrast_tests(DL, ddf, genes):
    lays = set(DL.index.get_level_values(1))
    up, dp = sorted(lays & UPPER), sorted(lays & DEEP)
    donors = sorted(set(DL.index.get_level_values(0)))
    U = DL[DL.index.get_level_values(1).isin(up)].groupby(level=0).mean().reindex(donors)
    Dp = DL[DL.index.get_level_values(1).isin(dp)].groupby(level=0).mean().reindex(donors)
    Cn = U - Dp                                                  # donors x genes
    dd = ddf.reindex(donors)
    rows = []
    for pred in ("braak_num", "cps"):
        if pred not in dd or dd[pred].isna().all():
            continue
        X = np.column_stack([np.ones(len(dd)), dd[pred].to_numpy(float)] +
                            [T.zcol(dd[c]) for c in ("age_num", "sex_num") if c in dd])
        for g in genes:
            b, se, p, n = T.ols(Cn[g].to_numpy(float), X)
            rows.append({"gene": g, "predictor": pred, "slope": b[1], "se": se[1], "p": p[1], "n_donors": n})
    R = pd.DataFrame(rows)
    R["q"] = R.groupby("predictor").p.transform(lambda s: pd.Series(T.bh(s.to_numpy()), index=s.index))
    return R, Cn, dd, up, dp


def rosmap_contrast(trend, up, dp):
    t = trend.copy()
    df = max(int(t.n_donors.median()) - 6, 10)
    t["se"] = t.slope_braak.abs() / np.maximum(T.stats.t.isf(t.p.clip(1e-300, 1) / 2, df), 1e-9)
    u = t[t.layer.isin(up)].groupby("gene").agg(su=("slope_braak", "mean"), vu=("se", lambda s: (s ** 2).mean() / len(s)))
    d = t[t.layer.isin(dp)].groupby("gene").agg(sd=("slope_braak", "mean"), vd=("se", lambda s: (s ** 2).mean() / len(s)))
    J = u.join(d, how="inner")
    J["rosmap_slope"] = J.su - J.sd
    J["rosmap_se"] = np.sqrt(J.vu + J.vd)
    J["rosmap_p"] = 2 * T.stats.norm.sf(np.abs(J.rosmap_slope / J.rosmap_se))
    return J[["rosmap_slope", "rosmap_se", "rosmap_p"]]


def compare(args, cls, meta, trend, out, md, rng):
    panel = set(T.read_var_names(C.MERFISH_H5AD))
    genes = sorted(set(trend.gene) & panel)
    log(f"part 2: {len(genes)} genes in the MERFISH panel and tested in ROSMAP")
    if not genes:
        return
    rows = np.where((meta.is_class & meta.layer.notna()).to_numpy())[0]
    E = load_expr(C.MERFISH_H5AD, rows, genes)
    DL = donor_layer_centred(meta, E)
    ddf = meta.drop_duplicates("donor").set_index("donor")[[c for c in ("braak_num", "cps", "age_num", "sex_num")
                                                            if c in meta]]
    R, Cn, dd, up, dp = contrast_tests(DL, ddf, genes)
    ros = rosmap_contrast(trend, up, dp)
    J = R[R.predictor == "braak_num"].set_index("gene").join(ros, how="inner")
    J.to_csv(os.path.join(out, "compare_contrast.csv"))
    R.to_csv(os.path.join(out, "merfish_contrast_tests.csv"), index=False)
    r = J.slope.corr(J.rosmap_slope, method="spearman") if len(J) > 5 else np.nan
    null = np.array([T.stats.spearmanr(rng.permutation(J.slope.to_numpy()), J.rosmap_slope)[0] for _ in range(5000)]) \
        if len(J) > 5 else np.array([np.nan])
    p_perm = (np.sum(np.abs(null) >= abs(r)) + 1) / (len(null) + 1)
    either = J[(J.p < 0.05) | (J.rosmap_p < 0.05)]
    agree = (np.sign(either.slope) == np.sign(either.rosmap_slope)).mean() if len(either) else np.nan
    nsig = {k: int((R[R.predictor == k].q <= 0.1).sum()) for k in R.predictor.unique()}
    md += ["## Part 2: does the superficial - deep difference change with Braak? (MERFISH panel genes)\n",
           f"layers: superficial {up} vs deep {dp}; MERFISH donors {int(J.n_donors.median()) if len(J) else 0}; "
           f"genes {len(J)}",
           f"MERFISH genes whose laminar contrast changes (q <= 0.1): {nsig}",
           f"ROSMAP vs MERFISH contrast slope, Spearman {r:.3f} (gene-shuffle p {p_perm:.3g}); "
           f"same sign among genes with p < 0.05 in either: {agree:.2f} (n={len(either)})", "",
           J.sort_values("p").head(25).round(4).to_string(), ""]
    log(f"part 2: Spearman {r:.3f} (p {p_perm:.3g}); MERFISH contrast changes (q<=0.1) {nsig}")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    sig = J.p < 0.05
    ax.errorbar(J.rosmap_slope, J.slope, xerr=J.rosmap_se, yerr=J.se, fmt="none", ecolor="#dddddd", lw=0.6)
    ax.scatter(J.rosmap_slope[~sig], J.slope[~sig], s=10, color="grey")
    ax.scatter(J.rosmap_slope[sig], J.slope[sig], s=14, color="#c0392b", label="MERFISH p < 0.05")
    for g in J.sort_values("p").head(10).index:
        ax.text(J.rosmap_slope[g], J.slope[g], g, fontsize=6)
    ax.axhline(0, color="grey", lw=0.5), ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("ROSMAP: (superficial - deep) slope per Braak stage")
    ax.set_ylabel("MERFISH: (superficial - deep) slope per Braak stage")
    ax.set_title(f"Spearman {r:.2f}, gene-shuffle p {p_perm:.2g}", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    for k, col in (("braak_num", "#2471a3"), ("cps", "#d68910")):
        s = R[R.predictor == k].p
        if len(s):
            ax.hist(s, bins=20, range=(0, 1), alpha=0.6, color=col, label=f"~ {k}")
    ax.set_xlabel("MERFISH p (laminar contrast vs progression)")
    ax.set_title("uniform = no laminar remodelling in MERFISH", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    if len(R):
        ax.hist(null, bins=40, color="lightgrey")
        ax.axvline(r, color="#c0392b", lw=2)
        ax.set_title("gene-shuffle null of the Spearman", fontsize=9)
    fig.suptitle(f"{cls}: change of the laminar contrast with Braak, ROSMAP snRNA vs SEA-AD MERFISH", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "C0_compare.png"), dpi=130)
    plt.close(fig)
    for g in J.sort_values("p").head(args.n_compare_figs).index:
        fig, ax = plt.subplots(figsize=(5, 4))
        x = dd.braak_num.to_numpy(float)
        ax.scatter(x + np.random.default_rng(0).uniform(-0.12, 0.12, len(x)), Cn[g], s=22, color="#2471a3",
                   label="SEA-AD donors (MERFISH)")
        b = J.loc[g]
        xx = np.linspace(np.nanmin(x), np.nanmax(x), 20)
        c0 = np.nanmean(Cn[g]) - b.slope * np.nanmean(x)
        ax.plot(xx, c0 + b.slope * xx, color="#2471a3", lw=1.5, label=f"MERFISH slope {b.slope:.3f} (p {b.p:.2g})")
        ax.plot(xx, c0 + b.rosmap_slope * (xx - np.nanmean(x)) + b.slope * np.nanmean(x), color="#c0392b", ls="--",
                lw=1.5, label=f"ROSMAP slope {b.rosmap_slope:.3f} (p {b.rosmap_p:.2g})")
        ax.set_xlabel("Braak")
        ax.set_ylabel("superficial - deep (section-centred log1p)")
        ax.set_title(f"{g}: laminar contrast vs Braak", fontsize=9)
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"C1_{g}.png"), dpi=130)
        plt.close(fig)


# ------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int, help="0 glut, 1 gaba")
    g.add_argument("--cls", choices=["glut", "gaba"])
    ap.add_argument("--file", default="mit", help="ROSMAP layer table: mit (L2/3..L6) or exp2 (upper / deep)")
    ap.add_argument("--genes", nargs="*", default=None, help="genes to simulate (default: SEA-AD core + top per pattern)")
    ap.add_argument("--n_top", type=int, default=3, help="top genes per ROSMAP laminar pattern to simulate")
    ap.add_argument("--max_genes", type=int, default=20)
    ap.add_argument("--n_compare_figs", type=int, default=6)
    ap.add_argument("--section", default=None, help="template SEA-AD section")
    ap.add_argument("--spatial_key", default="spatial")
    ap.add_argument("--skip_compare", action="store_true")
    args = ap.parse_args()
    cls = ["glut", "gaba"][args.task] if args.task is not None else args.cls
    lam = os.path.join(C.OUT_BASE, "diagnostics", "laminar", cls)
    out = os.path.join(C.OUT_BASE, "diagnostics", "spatial_projection", cls, args.file)
    os.makedirs(out, exist_ok=True)
    pred = pd.read_csv(os.path.join(lam, f"delta_table_{args.file}.csv"))
    trend = pd.read_csv(os.path.join(lam, f"layer_trend_{args.file}.csv"))
    pp = os.path.join(lam, f"patterns_{args.file}.csv")
    patterns = pd.read_csv(pp) if os.path.exists(pp) and os.path.getsize(pp) > 5 else pd.DataFrame()
    layer_map = TO_EXP2 if args.file == "exp2" else None
    meta = load_meta(C.MERFISH_H5AD, cls, args.spatial_key, layer_map)
    layers = sorted(pred.layer.unique(), key=lambda x: T.LAYER_RANK.get(x, 99))
    template = args.section or pick_template(meta, layers)
    md = [f"# {cls}: ROSMAP ({args.file}) laminar changes on SEA-AD MERFISH\n",
          f"template section {template}; ROSMAP layers {layers}\n", "## Part 1: simulation\n"]
    genes = sim_genes(args, pred, patterns)
    log(f"part 1: simulating {genes} on {template}")
    for gname in genes:
        fig_sim(gname, meta, template, pred, trend, cls, args.file, out)
    md += [f"simulated genes: {', '.join(genes)} (sim_<gene>.png)", ""]
    if not args.skip_compare:
        compare(args, cls, meta, trend, out, md, np.random.default_rng(0))
    with open(os.path.join(out, "report.md"), "w") as fh:
        fh.write("\n".join(md))
    print("\n".join(md[:12]))
    log(f"done -> {out}")


if __name__ == "__main__":
    main()

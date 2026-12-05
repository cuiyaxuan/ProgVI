#!/usr/bin/env python
"""
Step 3 (GPU): train ProgVI on one ROSMAP class (both batches merged) and write every output.

  - every donor counted ONCE: shared donors (group S) have one disease time and one donor effect; the batch
    is a technical covariate of each cell; donor-level tests sum a donor's cells across batches
  - stage links as in config (default Braak -> tau_T, CERAD -> tau_A); continuous amyloid / tangles held out
  - outputs in models/<class>/:
      model.pt, history.csv, run.json
      donor_tau.csv          posterior tau_A / tau_T (+ sd) and tau from the stages only
      gene_table.csv.gz      per subclass x gene: amplitudes, onset, steepness, donor-level p_prog / q_prog, p_A, p_T
      curves.npz             trajectories on a tau grid
      tau_validation.csv     tau vs held-out amyloid / tangles, cognition, APOE4 (Spearman, partial)
      seaad_core.csv         SEA-AD core genes in ROSMAP: direction and significance per subclass
      diagnostics.png

  python 03_train.py --task 1            # 0 glut, 1 gaba, 2 nonneuronal
  python 03_train.py --cls gaba --quick  # 30k cells, 3 epochs (pipeline check)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from progvi.flex import calibrate, export, train  # noqa: E402
from progvi.flex.data import from_prepared  # noqa: E402
from progvi.flex.model import ProgVIConfig  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def spearman(d, a, b, adj=()):
    x = d[[a, b, *adj]].apply(pd.to_numeric, errors="coerce").replace(-1, np.nan).dropna()
    if len(x) < 10 or x[a].std() == 0 or x[b].std() == 0:
        return np.nan, len(x)
    if not adj:
        return stats.spearmanr(x[a], x[b])[0], len(x)
    r = x.rank()
    X = np.c_[np.ones(len(r)), r[list(adj)].to_numpy()]
    res = lambda c: r[c] - X @ np.linalg.lstsq(X, r[c], rcond=None)[0]
    return stats.pearsonr(res(a), res(b))[0], len(x)


def validate_tau(tau):
    rows = []
    held = [c for c in ("amyloid", "tangles") if c not in [n for n, _ in C.CONTINUOUS]]
    checks = []
    for v in held:
        checks += [("tau_A", v, ()), ("tau_T", v, ()), ("tau_A", v, ("tau_T",)), ("tau_T", v, ("tau_A",))]
    checks += [("tau_A", "amyloid", ("CERAD",)), ("tau_T", "tangles", ("Braak",))] if held else []
    for v in ("MMSE", "Dementia", "AD_dementia", "cogdx", "APOE4_carrier", "niareagan_AD", "age"):
        checks += [("tau_A", v, ()), ("tau_T", v, ())]
    checks += [("CERAD", "amyloid", ()), ("Braak", "tangles", ())]
    for a, b, adj in checks:
        if b in tau and a in tau and all(c in tau for c in adj):
            r, n = spearman(tau, a, b, adj)
            rows.append({"tau": a, "variable": b, "controlling": "+".join(adj) or "-", "rho": r, "n": n})
    return pd.DataFrame(rows)


def diagnostics(hist, tau, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 5, figsize=(23, 4))
    ax[0].plot(hist.epoch, hist.recon)
    ax[0].set_title("reconstruction (NB, per cell)")
    ax[1].plot(hist.epoch, hist.stage, label="stage")
    ax[1].plot(hist.epoch, hist.adv, label="adversary")
    ax[1].legend()
    ax[1].set_title("donor stage term / adversary")
    for a, col, t in ((ax[2], "Braak", "tau_T"), (ax[3], "CERAD", "tau_A")):
        ok = tau[col] >= 0
        lv = sorted(tau.loc[ok, col].unique())
        a.boxplot([tau.loc[ok & (tau[col] == v), t] for v in lv], positions=lv, widths=0.5)
        a.set_xlabel(col)
        a.set_ylabel(t)
        a.set_title(f"{t} vs {col}")
    c = pd.to_numeric(tau.get("cogdx"), errors="coerce") if "cogdx" in tau else None
    sc = ax[4].scatter(tau.tau_A, tau.tau_T, c=c, cmap="viridis", s=12)
    if c is not None:
        plt.colorbar(sc, ax=ax[4], label="cogdx")
    ax[4].set_xlabel("tau_A (amyloid)")
    ax[4].set_ylabel("tau_T (tau)")
    ax[4].set_title("donors in the 2-D progression space")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int)
    g.add_argument("--cls", choices=C.CLASSES)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--max_cells", type=int, default=C.MAX_CELLS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cls = C.CLASSES[args.task] if args.task is not None else args.cls
    if args.quick:
        args.max_cells, args.epochs = 30_000, 3
    import torch
    log(f"class {cls} | torch {torch.__version__} | cuda {torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    data = from_prepared(os.path.join(C.PREP_DIR, f"{cls}.h5ad"), C.DONOR_TABLE, max_cells=args.max_cells,
                         seed=args.seed)
    log(f"{data.n_cells:,} cells x {data.n_genes} genes | {len(data.donor_names)} donors "
        f"(groups {data.donors.group.value_counts().to_dict()}) | {len(data.celltype_names)} subclasses | "
        f"batches {data.batch_names}")
    for col, _, _ in C.ORDINAL:
        log(f"   donors per {col}: {data.donors[col].value_counts().sort_index().to_dict()}")

    cfg = ProgVIConfig(epochs=args.epochs, seed=args.seed, ordinal=C.ORDINAL, continuous=C.CONTINUOUS,
                       **C.MODEL_OVERRIDES)
    log(f"config: {cfg.__dict__}")
    model, hist = train.fit(data, cfg, log=log, log_every=1)
    od = os.path.join(C.MODEL_DIR, cls)
    os.makedirs(od, exist_ok=True)
    train.save_model(model, data, os.path.join(od, "model.pt"), extra={"class": cls, "quick": args.quick})
    hist.to_csv(os.path.join(od, "history.csv"), index=False)

    z = train.encode_cells(model, data)
    tau_stage = calibrate.tau_from_stages(model, data)
    tau = train.donor_tau(model, data).join(tau_stage, rsuffix="_stage")
    extra = [c for c in data.donors.columns if c not in tau.columns]
    tau = tau.join(data.donors[extra])
    tau.to_csv(os.path.join(od, "donor_tau.csv"))
    V = validate_tau(tau)
    V.to_csv(os.path.join(od, "tau_validation.csv"), index=False)
    log("tau validation (held-out pathology, cognition, APOE4):\n" + V.round(3).to_string(index=False))

    log("donor-level tests (tau from stages; each donor once, cells of both batches summed)")
    tests = calibrate.donor_tests(data, tau_stage)
    T = export.gene_table(model, data, z, tests).sort_values("p_prog")
    T.to_csv(os.path.join(od, "gene_table.csv.gz"), index=False)
    for qc, lab in (("q_prog", "1-df progression test"), ("q", "2-df joint test")):
        s = T[T[qc] <= 0.1]
        log(f"   {lab}: {len(s):,} subclass x gene pairs with q <= 0.1 "
            f"({int((s.p_A < s.p_T).sum())} amyloid-led, {int((s.p_T <= s.p_A).sum())} tau-led)")
    rec = T[T.p_prog < 1e-3].gene.value_counts()
    log(f"   genes with p_prog < 0.001 in >= 3 subclasses: {rec[rec >= 3].to_dict()}")
    core = T[T.gene.isin(C.SEAAD_CORE)].copy()
    core["seaad_direction"] = core.gene.map(C.SEAAD_CORE)
    core["rosmap_direction"] = np.where(core.lm_beta_prog > 0, "up", "down")
    core["agrees"] = core.seaad_direction == core.rosmap_direction
    core = core[["celltype", "gene", "seaad_direction", "rosmap_direction", "agrees", "lm_beta_prog", "p_prog",
                 "q_prog", "p_A", "p_T"]].sort_values(["gene", "p_prog"])
    core.to_csv(os.path.join(od, "seaad_core.csv"), index=False)
    sig = core[core.p_prog < 0.05]
    log(f"   SEA-AD core genes: {len(sig)} subclass x gene pairs with p_prog < 0.05, of which "
        f"{int(sig.agrees.sum())} in the SEA-AD direction\n"
        + sig.head(30).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    np.savez_compressed(os.path.join(od, "curves.npz"), **export.curves(model, data, tau, z))
    diagnostics(hist, tau, os.path.join(od, "diagnostics.png"))
    with open(os.path.join(od, "run.json"), "w") as fh:
        json.dump({"class": cls, "args": vars(args), "cfg": cfg.__dict__, "n_cells": data.n_cells,
                   "n_genes": data.n_genes, "learned": train.hyperparameters(model),
                   "minutes": (time.time() - T0) / 60}, fh, indent=2, default=str)
    log(f"done: {od}")


if __name__ == "__main__":
    main()

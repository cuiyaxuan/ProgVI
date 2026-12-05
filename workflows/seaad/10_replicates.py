#!/usr/bin/env python
"""
Step 10 (GPU): replicate runs of the paper version of ProgVI (v2 settings = ProgVIConfig defaults) for
Fig. 4-6: several training seeds and donor-bootstrap replicates per class.

  seed run (--seed k)    same data as the main run (cell subsample with seed k), training seed k.
                         Writes the full gene table INCLUDING the donor-level tests (q_prog, p_A, p_T, ...).
                         seed 0 = the primary, pre-specified analysis; seeds 1.. = model stability.
  bootstrap (--boot b)   donors resampled with replacement (cell subsample of seed 0), training seed 1000 + b.
                         No tests (duplicated donors make p-values meaningless): only effects / curves / onsets,
                         used for donor-bootstrap confidence intervals (Fig. 6a-b).

Outputs: <out>/<class>/<seed{k} | boot{b}>/
  gene_table.csv.gz   export.gene_table (+ tests for seed runs) + progression-path statistics
                      (path_change, path_t20/t50/t80, path_width, path_mono; see progvi/trajstats.py)
  path_curves.npz     curves (K x n x G, float16): change of every gene along the cohort progression path
  donor_tau.csv       posterior tau (+ tau from the stages only)
  surfaces.npz        (seed runs) f(tau_A, tau_T) on a 41 x 41 grid for the representative genes in every
                      subclass + the strongest pairs (Fig. 5d)
  zbar.npy, history.csv, run.json, model.pt (seed runs only)

Usage:
  python 10_replicates.py --cls gaba --seed 0
  python 10_replicates.py --cls gaba --boot 7
  python 10_replicates.py --cls gaba --seed 0 --quick                         # 30k cells, 3 epochs (pipeline check)
  python 10_replicates.py --cls gaba --seed 0 --prep_dir <DLPFC prepared/> --donor_table <csv> \
                          --out replicates_dlpfc                              # replication cohort (Fig. 6c)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402
from progvi import calibrate, export, replicate, train, trajstats  # noqa: E402
from progvi.data import from_h5ad  # noqa: E402
from progvi.model import ProgVIConfig  # noqa: E402

T0 = time.time()
REP_GENES = ["PDE10A", "NPTX2", "KCNN2", "RPH3A", "UST", "ST8SIA2", "PTPRG", "CD9", "CREB5"]


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task", type=int, help="0 glut, 1 gaba, 2 nonneuronal")
    g.add_argument("--cls", choices=C.CLASSES)
    r = ap.add_mutually_exclusive_group(required=True)
    r.add_argument("--seed", type=int)
    r.add_argument("--boot", type=int)
    ap.add_argument("--out", default=os.path.join(C.OUT_BASE, "replicates"))
    ap.add_argument("--prep_dir", default=C.PREP_DIR)
    ap.add_argument("--donor_table", default=C.DONOR_TABLE)
    ap.add_argument("--max_cells", type=int, default=C.MAX_CELLS)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--n_path", type=int, default=51)
    ap.add_argument("--surface_genes", nargs="*", default=REP_GENES + [g for g, _ in C.TARGETS])
    ap.add_argument("--n_surface_top", type=int, default=150, help="also store surfaces of the N pairs with "
                                                                    "the smallest p_prog")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cls = C.CLASSES[args.task] if args.task is not None else args.cls
    boot = args.boot is not None
    tag = f"boot{args.boot}" if boot else f"seed{args.seed}"
    if args.quick:
        args.max_cells, args.epochs = 30_000, 3
    od = os.path.join(args.out, cls, tag)
    os.makedirs(od, exist_ok=True)
    import torch
    log(f"{cls} {tag} | torch {torch.__version__} | cuda {torch.cuda.is_available()} | out {od}")

    # ------------------------------------------------------------------ data
    sub_seed = 0 if boot else args.seed
    data = from_h5ad(os.path.join(args.prep_dir, f"{cls}.h5ad"), args.donor_table, max_cells=args.max_cells,
                     seed=sub_seed)
    if boot:
        data, pick = replicate.bootstrap_donors(data, args.boot)
        log(f"donor bootstrap {args.boot}: {len(np.unique(pick))} distinct donors of {len(pick)}")
    log(f"{data.n_cells:,} cells x {data.n_genes} genes | {len(data.donor_names)} donors | "
        f"{len(data.celltype_names)} subclasses")

    # ------------------------------------------------------------------ train (v2 settings = defaults)
    cfg = ProgVIConfig(epochs=args.epochs, seed=(1000 + args.boot) if boot else args.seed)
    log(f"config: {cfg.__dict__}")
    model, hist = train.fit(data, cfg, log=log, log_every=5)
    hist.to_csv(os.path.join(od, "history.csv"), index=False)

    # ------------------------------------------------------------------ outputs
    z = train.encode_cells(model, data)
    zb = train.type_mean_z(model, data, z)
    np.save(os.path.join(od, "zbar.npy"), zb)
    tau = train.donor_tau(model, data)
    tau_stage = calibrate.tau_from_stages(model, data)
    tau.join(tau_stage, rsuffix="_stage").to_csv(os.path.join(od, "donor_tau.csv"))
    tests = None
    if not boot:
        log("donor-level tests (tau from stages)")
        tests = calibrate.donor_tests(data, tau_stage)
    T = export.gene_table(model, data, z, tests)

    PC, q, P = replicate.path_curves(model, tau, zb, args.n_path)
    st = trajstats.curve_stats(np.moveaxis(PC, 1, -1), q)                      # K x G x n -> each K x G
    ci = {c: i for i, c in enumerate(data.celltype_names)}
    gi = {g_: i for i, g_ in enumerate(data.genes)}
    kk = T["celltype"].map(ci).to_numpy()
    gg = T["gene"].map(gi).to_numpy()
    for c in trajstats.PATH_COLS:
        T[c] = st[c][kk, gg]
    T = T.sort_values("p_prog") if "p_prog" in T else T
    T.to_csv(os.path.join(od, "gene_table.csv.gz"), index=False)
    np.savez_compressed(os.path.join(od, "path_curves.npz"), curves=PC.astype(np.float16), q=q, path=P,
                        celltypes=np.array(data.celltype_names), genes=np.array(data.genes))
    log(f"path: tau_A {P[0, 0]:.2f} -> {P[-1, 0]:.2f}, tau_T {P[0, 1]:.2f} -> {P[-1, 1]:.2f}")

    if not boot:
        pairs = [(ci[c], gi[g_]) for g_ in args.surface_genes if g_ in gi for c in data.celltype_names
                 if (data.celltype == ci[c]).any()]
        top = T[T["cpm"] >= 1].nsmallest(args.n_surface_top, "p_prog")
        pairs += [(ci[c], gi[g_]) for c, g_ in zip(top.celltype, top.gene)]
        pairs = list(dict.fromkeys(pairs))
        S, grid = replicate.surfaces(model, zb, pairs)
        np.savez_compressed(os.path.join(od, "surfaces.npz"), S=S.astype(np.float16), grid=grid,
                            celltype=np.array([data.celltype_names[k] for k, _ in pairs]),
                            gene=np.array([data.genes[i] for _, i in pairs]))
        train.save_model(model, data, os.path.join(od, "model.pt"), extra={"class": cls, "tag": tag})
        sig = T[(T.q_prog <= 0.1) & (T.cpm >= 1)]
        rel = sig[(sig.path_change.abs() >= 0.1) & (sig.path_mono >= 0.9)]
        log(f"q_prog <= 0.1: {len(sig)} pairs ({int((sig.lm_beta_prog > 0).sum())} up); "
            f"onset t50 (reliable, n={len(rel)}): median {rel.path_t50.median():.2f}, sd {rel.path_t50.std():.2f}")
        log("\n" + T.head(15)[["celltype", "gene", "amp_A", "amp_T", "path_change", "path_t50", "lm_beta_prog",
                                "p_A", "p_T", "q_prog"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    with open(os.path.join(od, "run.json"), "w") as fh:
        json.dump({"class": cls, "tag": tag, "args": vars(args), "cfg": cfg.__dict__, "n_cells": data.n_cells,
                   "n_donors": len(data.donor_names), "learned": train.hyperparameters(model),
                   "minutes": (time.time() - T0) / 60}, fh, indent=2, default=str)
    log(f"done: {od} ({(time.time() - T0) / 60:.1f} min)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
ProgVI end to end on a small simulated cohort (runs on a CPU; faster on a GPU).

  1. simulate 40 donors with Braak stage, Thal phase and CPS (progbench)
  2. train ProgVI                                        -> two disease times per donor, a trajectory per gene
  3. neuropathology-derived disease time                 -> tau from the stage links only (no expression)
  4. calibrated donor-level test on that disease time    -> which cell type-gene pairs change (q <= 0.1)
  5. gene table                                          -> how they change (amplitude, onset, axis)

Usage:  python examples/quickstart.py [--epochs 10] [--out examples/output]
"""
import argparse
import os

import numpy as np

from progbench.simulate import SimConfig, simulate
from progvi import calibrate, export, train
from progvi.data import from_sim
from progvi.model import ProgVIConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = simulate(SimConfig(n_donors=40, n_genes=200, cells_per_donor_type=60, seed=0))
    data = from_sim(ds)
    print(f"{data.n_cells:,} cells x {data.n_genes} genes, {len(data.donor_names)} donors, "
          f"{len(data.celltype_names)} cell types")

    model, history = train.fit(data, ProgVIConfig(epochs=args.epochs, batch_size=512, seed=0), log_every=2)

    tau_post = train.donor_tau(model, data)                 # posterior disease times (use for description)
    tau_np = calibrate.tau_from_stages(model, data)         # neuropathology-derived disease times (use for tests)
    tests = calibrate.donor_tests(data, tau_np)              # one row per cell type x gene
    table = export.gene_table(model, data, train.encode_cells(model, data), tests)

    sig = table[(table.q_prog <= 0.1) & (table.cpm >= 1)]
    truth = ds["truth"].set_index(["celltype", "gene"])
    hit = sig.set_index(["celltype", "gene"]).join(truth[["affected"]], how="left").affected.fillna(0).astype(bool)
    r = np.corrcoef(tau_post.tau_T, ds["donors"].loc[tau_post.index, "tau_T"])[0, 1]
    print(f"disease time tau_T vs simulated truth: r = {r:.2f}")
    print(f"significant pairs (q_prog <= 0.1): {len(sig)}, of which truly changing: {int(hit.sum())}")

    tau_post.join(tau_np, rsuffix="_np").to_csv(os.path.join(args.out, "donor_tau.csv"))
    table.to_csv(os.path.join(args.out, "gene_table.csv"), index=False)
    print(f"written: {args.out}/donor_tau.csv, {args.out}/gene_table.csv")


if __name__ == "__main__":
    main()

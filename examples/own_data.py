#!/usr/bin/env python
"""
ProgVI on your own cohort (one AnnData file per cell class, e.g. neurons or glia).

Input
  counts.h5ad   cells x genes, RAW counts in .X (or a layer, --layer); obs with a donor id, a cell type and,
                optionally, a technical batch and a per-cell quality value (e.g. mitochondrial fraction)
  donors.csv    one row per donor (first column = donor id) with the neuropathological stages, plus age, sex
                (1 = male) and quality if available. Missing values may be left empty.

The stage links are configurable (progvi.flex): each ordinal stage is tied to one axis ("A" amyloid, "T" tau),
continuous measures to "A", "T" or both ("AT"). Example with Braak stage, Thal phase and CERAD score:

  python examples/own_data.py counts.h5ad donors.csv --celltype subclass --donor donor_id \
         --ordinal Braak:7:T Thal:6:A --continuous CPS:AT --out results/

Use about 4,000 informative genes (for example highly variable genes plus genes of interest) and a GPU for
cohorts with more than ~100,000 cells.
"""
import argparse
import os

import anndata as ad
import pandas as pd

from progvi.flex import calibrate, export, train
from progvi.flex.data import from_anndata
from progvi.flex.model import ProgVIConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5ad")
    ap.add_argument("donors")
    ap.add_argument("--donor", default="donor", help="obs column with the donor id")
    ap.add_argument("--celltype", default="cell_type", help="obs column with the cell type")
    ap.add_argument("--batch", default=None, help="obs column with the technical batch (optional)")
    ap.add_argument("--qc", default=None, help="obs column with a positive per-cell quality value (optional)")
    ap.add_argument("--layer", default=None, help="layer with raw counts (default: .X)")
    ap.add_argument("--ordinal", nargs="*", default=["Braak:7:T", "Thal:6:A"],
                    help="NAME:N_LEVELS:AXIS, levels coded 0..N_LEVELS-1")
    ap.add_argument("--continuous", nargs="*", default=[], help="NAME:AXIS with AXIS in A, T, AT")
    ap.add_argument("--max_cells", type=int, default=250_000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="progvi_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ordinal = [[n, int(k), a] for n, k, a in (s.split(":") for s in args.ordinal)]
    continuous = [[n, a] for n, a in (s.split(":") for s in args.continuous)]
    donors = pd.read_csv(args.donors, index_col=0)
    data = from_anndata(ad.read_h5ad(args.h5ad), donors, donor_col=args.donor, celltype_col=args.celltype,
                        batch_col=args.batch, qc_col=args.qc, layer=args.layer, max_cells=args.max_cells,
                        seed=args.seed)
    print(f"{data.n_cells:,} cells x {data.n_genes} genes, {len(data.donor_names)} donors, "
          f"{len(data.celltype_names)} cell types")

    cfg = ProgVIConfig(epochs=args.epochs, seed=args.seed, ordinal=ordinal, continuous=continuous)
    model, history = train.fit(data, cfg)
    history.to_csv(os.path.join(args.out, "history.csv"), index=False)

    tau_post = train.donor_tau(model, data)
    tau_np = calibrate.tau_from_stages(model, data)          # from the stages only: use this for testing
    tests = calibrate.donor_tests(data, tau_np)
    table = export.gene_table(model, data, train.encode_cells(model, data), tests)
    tau_post.join(tau_np, rsuffix="_np").to_csv(os.path.join(args.out, "donor_tau.csv"))
    table.sort_values("p_prog").to_csv(os.path.join(args.out, "gene_table.csv.gz"), index=False)
    train.save_model(model, data, os.path.join(args.out, "model.pt"))
    n = int(((table.q_prog <= 0.1) & (table.cpm >= 1)).sum())
    print(f"{n} cell type-gene pairs with q_prog <= 0.1; results in {args.out}/")


if __name__ == "__main__":
    main()

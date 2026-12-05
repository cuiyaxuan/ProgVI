#!/usr/bin/env bash
# ROSMAP replication of the paper (controlled-access data; see README.md). Outputs go to $ROSMAP_OUT (default here).
# Inputs: ROSMAP_EXP2_H5AD (dataset 1, syn31512863), ROSMAP_MIT_H5AD (dataset 2, syn52293417); SEAAD_MERFISH_H5AD for 09-10.
# GPU strongly recommended for 02-04.
set -euo pipefail
cd "$(dirname "$0")"

python 00_inspect.py                               # read-only summary of the two h5ad files
python 01_prepare.py                               # harmonise donors / cell types, donor groups S, U1, U2
python 02_test.py                                  # tests (stage links, real-data smoke test)
for t in 0 1 2; do python 03_train.py --task "$t"; done            # ProgVI per class, replication of SEA-AD pairs
for t in 0 1 2; do python 04_reproducibility.py --task "$t"; done  # per-dataset models, shared donors
python 05_summary.py                               # figures/ + summary.md
python 06_diagnose_nonneuronal.py                  # sequencing-depth confound (Supp. Note 10)
for t in 0 1; do python 07_neuron_subtypes.py --task "$t"; done    # within-subtype vs composition
for t in 0 1; do python 08_laminar.py --task "$t"; done            # onset by laminar identity (Supp. Note 12)
python 09_project_to_slice.py --task 0 --file mit                  # optional: ROSMAP changes on SEA-AD sections
python 10_merfish_global.py                        # optional: global versus gene-specific laminar change
python 11_retest_depth.py                          # final tests with depth covariates (Fig. 6)
python 08_laminar.py --cls glut --donor_set unique
python 08_laminar.py --cls gaba --donor_set unique

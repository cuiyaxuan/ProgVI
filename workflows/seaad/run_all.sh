#!/usr/bin/env bash
# SEA-AD analysis of the paper, step by step (run from any folder; outputs go to $PROGVI_OUT, default this folder).
# Inputs: SEAAD_SC_H5AD (snRNA-seq), SEAAD_MERFISH_H5AD (MERFISH); see README.md.
# GPU strongly recommended for 01, 08 and 10 (one training run ~20-40 min on one A100 GPU, hours on CPU).
# On a cluster, submit the loops of step 10 as job arrays (one task per class x run).
set -euo pipefail
cd "$(dirname "$0")"

python 00_prepare_data.py                          # per-class counts + donor table (CPU, ~200 GB RAM, 1-2 h)
python 01_test_unit.py                             # unit + integration tests on simulated data

# disease time: held-out validation (models without CPS), permutation control      -> Fig. 2, Supp. Tables 3-4
for cls in glut gaba nonneuronal; do python 08_validate_tau.py --cls "$cls"; done

# 5 training runs and 30 donor-bootstrap runs per class (run 1 = seed 0 = primary)  -> Figs. 1, 3, 4
for task in 0 1 2; do
  for s in 0 1 2 3 4; do python 10_replicates.py --task "$task" --seed "$s"; done
  for b in $(seq 0 29); do python 10_replicates.py --task "$task" --boot "$b"; done
done

bash get_gmt.sh                                    # GO BP / CC 2023 and Reactome 2022 from Enrichr
python 11_fig4_atlas.py --gmt gmt/*.txt            # significant pairs, shapes, enrichment            -> Fig. 3
python 12_fig5_axis.py                             # amyloid versus tau attribution                    -> Fig. 4
python 13_fig6_cascade.py --gmt gmt/*.txt          # onsets by group, glia-first hypothesis            -> Fig. 3, Supp. Table 5

# tissue level (MERFISH)                                                                                -> Fig. 5
python 15_merfish_audit.py                         # depth coverage, donors, cache for 16-19
python 16_merfish_interaction.py                   # direct depth-by-progression tests (Supp. Note 8)
python 17_spatiotemporal_maps.py                   # interpretable tissue model, decomposition, validation
python 18_layer_composition.py                     # composition by annotated layer, layer thickness
python 19_export_sections.py --auto 4              # cell positions of example sections (illustrations)

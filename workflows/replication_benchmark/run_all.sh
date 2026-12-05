#!/usr/bin/env bash
# Comparison with simple analyses (Fig. 7): SEA-AD discoveries of each analysis, replication in ROSMAP.
# Needs the prepared data of both workflows and the SEA-AD replicate runs (see README.md). CPU only.
set -euo pipefail
cd "$(dirname "$0")"
for ds in seaad rosmap; do
  for cls in glut gaba nonneuronal; do python 01_pseudobulk.py --dataset "$ds" --cls "$cls"; done
done
mkdir -p logs
python 02_tests.py | tee logs/02.out           # the log is read by paper_figures/R7_benchmark/code/prepare_data.py
python 03_evaluate.py --ref ref_stagescore     # main reference: Braak + CERAD
python 03_evaluate.py --ref ref_braak          # sensitivity: Braak only

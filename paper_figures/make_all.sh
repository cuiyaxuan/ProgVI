#!/usr/bin/env bash
# Redraw Figs. 1-7 and Supplementary Figs. 1-20 from the summary tables in */data (CPU, under a minute).
# Output: output/main/Fig1-7 and output/supplementary/Supplementary_Fig_01-20 (.png and .pdf).
# Needs numpy, pandas, scipy, matplotlib and pillow (all installed with `pip install progvi[figures]`).
set -euo pipefail
cd "$(dirname "$0")"
for s in R1_model/code/make_fig1.py R2_tau/code/make_fig2.py R3_atlas/code/make_fig3.py R4_axes/code/make_fig4.py \
         R5_spatial/code/make_fig5.py R5_spatial/code/make_figS13.py R5_spatial/code/make_figS17.py \
         R5_spatial/code/make_supp_figs.py R6_rosmap/code/make_fig6.py R7_benchmark/code/make_fig7.py \
         spatial_illustration/code/make_illustrations.py; do
  echo "== $s"
  (cd "$(dirname "$s")" && python "$(basename "$s")")
done
python collect_figures.py
echo "figures written to $(pwd)/output"

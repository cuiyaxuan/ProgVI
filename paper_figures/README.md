# Figures of the paper

`bash make_all.sh` redraws Figs. 1–7 and Supplementary Figs. 1–20 from the summary tables in `*/data`
(CPU, under a minute) and copies them to `output/main` and `output/supplementary` under their numbers in the paper.
Fonts: Arial when installed, otherwise Liberation Sans / DejaVu Sans.

The tables contain cell type–gene and donor-level summary statistics of SEA-AD (public donor identifiers) and
cell type–gene summary statistics of ROSMAP. Donor-level ROSMAP results are controlled data and are not included:
Supplementary Fig. 17a,b shows a placeholder unless `R6_rosmap/code/prepare_data.py` has been run with access.
See `../docs/reproduce.md` for the figure-to-folder map.

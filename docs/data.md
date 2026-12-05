# Data

No expression data are distributed with this repository. All paths are set with environment variables (or by
placing the files in the default locations below).

## SEA-AD (public)

Download from the Seattle Alzheimer's Disease Brain Cell Atlas (https://SEA-AD.org; AWS open data registry):

| file | variable | default location |
|---|---|---|
| `SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad` (snRNA-seq, raw UMIs in `layers['UMIs']`) | `SEAAD_SC_H5AD` | `workflows/seaad/data/` |
| `SEAAD_MTG_MERFISH.2024-12-11.h5ad` (MERFISH) | `SEAAD_MERFISH_H5AD` | `workflows/seaad/data/` |
| `Global_and_Local_CPS.20260105.csv` (continuous pseudo-progression score) | — | included in `workflows/seaad/data/` |

`workflows/seaad/00_prepare_data.py` writes the inputs of every SEA-AD step to `$SEAAD_PREP_DIR`
(default `workflows/seaad/prepared/`):

* `glut.h5ad`, `gaba.h5ad`, `nonneuronal.h5ad`: raw counts of each cell class; 4,096 highly variable genes
  (seurat_v3 on raw counts, batch = sequencing method and PCR cycles, mitochondrial genes excluded) plus curated AD
  genes; `obs`: donor, class, subclass, supertype, method_pcr, sex, age, n_umis, frac_mito
* `donor_metadata_cps.csv`: one row per donor with numeric stages (`Braak_num`, `Thal_num`, `CERAD_num`,
  `ADNC_num`), demographics, cognition (`Last MMSE Score`, `Last CASI Score`, `Dementia`), co-pathologies,
  `median_frac_mito` and the MTG CPS columns

All outputs go to `$PROGVI_OUT` (default `workflows/seaad/`).

## ROSMAP (controlled access)

Request access through the AD Knowledge Portal (https://adknowledgeportal.synapse.org; data use certificate) and,
for additional clinical data, the RADC Research Resource Sharing Hub (https://www.radc.rush.edu).

| dataset in the paper | Synapse | variable |
|---|---|---|
| dataset 1: Gene Expression (snRNAseq – DLPFC, Experiment 2) | syn31512863 | `ROSMAP_EXP2_H5AD` |
| dataset 2: MIT ROSMAP Single-Nucleus Multiomics Study | syn52293417 | `ROSMAP_MIT_H5AD` |

Each file is one h5ad with raw counts and, in `obs`, the ROSMAP project identifier (`projid`), the cell-type
annotation and the pathology variables (`braaksc`, `ceradsc`, ...). Column names are detected automatically
(`workflows/rosmap/config.py`; check the log of `00_inspect.py`). `01_prepare.py` writes
`$ROSMAP_OUT/prepared/` (default `workflows/rosmap/prepared/`).

**Do not commit ROSMAP files or any output that contains ROSMAP donor identifiers.** The `.gitignore` excludes
the default data and output folders.

# ProgVI

**ProgVI** describes how gene expression changes in each cell type along the two neuropathological processes of
Alzheimer's disease (AD), amyloid-β plaques and tau tangles, from post-mortem single-nucleus RNA-seq in which every
donor is observed once.

* Each donor gets two **disease times**, τ<sub>A</sub> (amyloid) and τ<sub>T</sub> (tau), in (0, 1). They are
  anchored to the neuropathological stages (Thal phase → τ<sub>A</sub>, Braak stage → τ<sub>T</sub>; optionally a
  continuous score such as SEA-AD's CPS, or any other stage system).
* Each gene in each cell type gets an interpretable **trajectory** along each axis: an amplitude (change from
  τ = 0 to 1, log scale), an onset and a steepness.
* A **calibrated donor-level test** (pseudobulk, limma-style moderation, Benjamini–Hochberg) decides *whether* a
  gene changes; the model describes *how* significant genes change.

![ProgVI overview (Fig. 1 of the paper)](docs/overview_fig1.png)

This repository contains the `progvi` Python package, the complete analysis workflows of the paper
(SEA-AD, ROSMAP, MERFISH tissue model, comparison with simple analyses) and the scripts and summary tables that
draw every figure of the paper.

> Cui, Y. & Yan, J. Two-axis disease time maps neuronal expression changes to tau progression in Alzheimer's
> disease. *[Journal]* (2026). [DOI]

---

## Installation

ProgVI needs Python ≥ 3.10 and PyTorch ≥ 2.1. A CUDA GPU is strongly recommended for real data (one training run
of 250,000 nuclei took a median of 14 min on one A100 or H100 GPU in the paper); the examples and tests run on a
CPU.

```bash
git clone https://github.com/cuiyaxuan/ProgVI.git
cd ProgVI

# 1) PyTorch for your hardware (see https://pytorch.org); for example CUDA 12.6:
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2) ProgVI (add [all] for the preprocessing, figure and test extras)
pip install -e ".[all]"
```

or with conda: `conda env create -f environment.yml && conda activate progvi` (installs the CPU or default
PyTorch build; install a CUDA build of PyTorch first if you have a GPU).

The paper was run with Python 3.11, PyTorch 2.7.1 + CUDA 12.6, NumPy < 2.3, pandas 2, anndata 0.10–0.11.

Check the installation (runs on a CPU):

```bash
pytest -q tests
```

## Quick start

```bash
python examples/quickstart.py          # simulated cohort of 40 donors; runs on a CPU
```

simulates a cohort with Braak stage, Thal phase and CPS, trains ProgVI, computes the neuropathology-derived
disease time, runs the donor-level test and writes `examples/output/donor_tau.csv` and `gene_table.csv`.

## Using ProgVI on your own data

Prepare one AnnData per cell class (e.g. excitatory neurons, inhibitory neurons, non-neuronal cells), with **raw
counts** and about 4,000 informative genes, and a donor table with the stages:

```bash
python examples/own_data.py counts.h5ad donors.csv \
    --donor donor_id --celltype subclass --batch batch --qc pct_mito \
    --ordinal Braak:7:T Thal:6:A --continuous CPS:AT --out results/
```

or in Python:

```python
import anndata as ad, pandas as pd
from progvi.flex import calibrate, export, train
from progvi.flex.data import from_anndata
from progvi.flex.model import ProgVIConfig

data = from_anndata(ad.read_h5ad("counts.h5ad"), pd.read_csv("donors.csv", index_col=0),
                    donor_col="donor_id", celltype_col="subclass", batch_col="batch", qc_col="pct_mito")
cfg = ProgVIConfig(ordinal=[["Braak", 7, "T"], ["Thal", 6, "A"]],   # [column, number of levels, axis]
                   continuous=[["CPS", "AT"]])                        # optional continuous measures
model, history = train.fit(data, cfg)

tau = train.donor_tau(model, data)                 # posterior disease times (uses expression; descriptive)
tau_np = calibrate.tau_from_stages(model, data)    # neuropathology-derived disease times (no expression)
tests = calibrate.donor_tests(data, tau_np)        # calibrated donor-level test
table = export.gene_table(model, data, train.encode_cells(model, data), tests)
significant = table[(table.q_prog <= 0.1) & (table.cpm >= 1)]
```

**Inputs**

| | |
|---|---|
| counts | cells × genes, raw counts in `.X` or a layer (`layer=`) |
| `obs` | donor id, cell type; optional technical batch and a positive per-cell quality value (e.g. mitochondrial fraction) |
| donor table | index = donor id; the stage columns named in `ordinal` (integer levels 0 … n−1) and `continuous`; `age`, `sex` (1 = male) and `quality` are used as covariates of the donor-level test when present; missing values as NaN |

Stage systems are configurable: for ROSMAP the paper used `ordinal=[["Braak", 7, "T"], ["CERAD", 4, "A"]]`.
`progvi` (without `.flex`) is the same model with the SEA-AD links (Braak, Thal, CPS) fixed; it was used for all
SEA-AD analyses of the paper.

**Outputs**

`donor_tau.csv`: `tau_A`, `tau_T` (posterior means) and their SD; the `_np` columns are the
neuropathology-derived disease times.

`gene_table.csv`, one row per cell type × gene:

| column | meaning |
|---|---|
| `amp_A`, `amp_T` | change along each axis from τ = 0 to 1 (natural log), with `sd_A`, `sd_T`, `z_A`, `z_T` |
| `onset_A`, `onset_T`, `slope_A`, `slope_T` | half-change point and steepness of the trajectory on each axis |
| `main_axis`, `onset`, `onset_reliable` | axis with the larger amplitude, its onset, and whether that amplitude is ≥ 0.1 |
| `donor_sd` | learned donor-to-donor SD |
| `lm_beta_prog`, `p_prog`, `q_prog` | donor-level test of one slope on the mean of the two disease times (main test) |
| `lm_beta_A`, `lm_beta_T`, `p_A`, `p_T` | slopes and Wald tests of each axis in the joint model (axis attribution) |
| `cpm`, `n_donors` | mean counts per million and number of donors tested |

**Recommendations from the paper**

* Decide significance with the donor-level test on the **neuropathology-derived** disease time
  (`calibrate.tau_from_stages`), not with the posterior disease time, which also uses expression.
* Interpret trajectory shapes and onsets only for significant pairs whose model change agrees in direction with
  the donor-level slope; for highly expressed genes the two can disagree.
* Treat the trajectory parameters as descriptive; their uncertainty is best obtained from repeated training runs
  and donor-bootstrap runs (`workflows/seaad/10_replicates.py`).

## Repository structure

```
src/progvi/              the model (SEA-AD stage links), training, donor-level test, outputs, trajectory statistics
src/progvi/flex/         the same model with configurable stage links and an AnnData entry point
src/progbench/           simulation of cohorts and baseline methods (used by the tests)
examples/                quickstart.py (simulated data), own_data.py (your cohort)
tests/                   fast package tests (pytest)
workflows/seaad/         SEA-AD analysis: preprocessing, tests, training runs, disease-time validation, figures' data, MERFISH tissue model
workflows/rosmap/        ROSMAP replication (two datasets, 629 donors)
workflows/replication_benchmark/   comparison with simple analyses (Fig. 7)
paper_figures/           scripts and summary tables that draw Figs. 1-7 and Supplementary Figs. 1-20
docs/                    data access and reproduction details
```

## Reproducing the paper

**Figures from the summary tables (no data access needed; CPU, under a minute):**

```bash
bash paper_figures/make_all.sh        # -> paper_figures/output/main/Fig1-7, output/supplementary/
```

Supplementary Fig. 17a,b needs donor-level ROSMAP disease times, which are controlled data and are not included;
these two panels are drawn only when `paper_figures/R6_rosmap/code/prepare_data.py` has been run with ROSMAP access.

**Full analysis from the raw data:** see [docs/reproduce.md](docs/reproduce.md). In short:

| Paper | Workflow | Main scripts |
|---|---|---|
| Fig. 1, Supplementary Figs. 1–2 | `workflows/seaad` | `10_replicates.py`, `19_export_sections.py` |
| Fig. 2, Supplementary Figs. 3–4, Supplementary Tables 3–4 | `workflows/seaad` | `08_validate_tau.py` |
| Fig. 3, Supplementary Figs. 5–7, Supplementary Table 5 | `workflows/seaad` | `10_replicates.py`, `11_fig4_atlas.py`, `13_fig6_cascade.py` |
| Fig. 4, Supplementary Figs. 8–10, Supplementary Table 6 | `workflows/seaad` | `12_fig5_axis.py` |
| Fig. 5, Supplementary Figs. 11–15, Supplementary Tables 7–9 | `workflows/seaad` | `15`–`18_*.py` |
| Fig. 6, Supplementary Figs. 16–20, Supplementary Tables 10–13 | `workflows/rosmap` | `01`–`11_*.py` |
| Fig. 7, Supplementary Tables 14–17 | `workflows/replication_benchmark` | `01`–`03_*.py` |

Each workflow has a `run_all.sh` listing every step with the settings used in the paper, and a `config.py` whose
paths are set by environment variables (see [docs/data.md](docs/data.md)). Training steps were run as SLURM job
arrays on GPU nodes; `run_all.sh` lists the same commands sequentially.

## Data

* **SEA-AD** (public): snRNA-seq and MERFISH of the middle temporal gyrus, donor metadata and CPS,
  https://SEA-AD.org. The CPS table used in the paper is included (`workflows/seaad/data/`).
* **ROSMAP** (controlled access, AD Knowledge Portal, data use certificate): dataset 1, Gene Expression
  (snRNAseq – DLPFC, Experiment 2), Synapse syn31512863; dataset 2, MIT ROSMAP Single-Nucleus Multiomics Study,
  Synapse syn52293417. ROSMAP donor identifiers and donor-level results are never written to this repository.

## Citation

If you use ProgVI, please cite the paper above (see also `CITATION.cff`).

## License

MIT (see `LICENSE`). Contact: Jingwen Yan, jingyan@iu.edu.

# Reproducing the analyses of the paper

The commands below are those of `workflows/*/run_all.sh`. Training steps (GPU) were run as SLURM job arrays,
one task per class and run; any scheduler works because every step is a single `python` command.

## 1. SEA-AD (`workflows/seaad`)

```bash
export SEAAD_SC_H5AD=/data/SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad
export SEAAD_MERFISH_H5AD=/data/SEAAD_MTG_MERFISH.2024-12-11.h5ad
cd workflows/seaad
python 00_prepare_data.py                                # CPU, ~200 GB RAM
python 01_test_unit.py                                   # tests on simulated data (GPU or CPU)
python 08_validate_tau.py --cls glut                     # also gaba, nonneuronal: models without CPS
python 10_replicates.py --task 0 --seed 0                # task 0-2 = glut, gaba, nonneuronal; seeds 0-4
python 10_replicates.py --task 0 --boot 0                # donor-bootstrap runs 0-29
bash get_gmt.sh                                          # gene-set libraries (Enrichr)
python 11_fig4_atlas.py --gmt gmt/*.txt
python 12_fig5_axis.py
python 13_fig6_cascade.py --gmt gmt/*.txt
python 15_merfish_audit.py && python 16_merfish_interaction.py
python 17_spatiotemporal_maps.py && python 18_layer_composition.py
python 19_export_sections.py --auto 4
```

The primary analysis is training run 1 (`--seed 0`) of each class; `replicates/<class>/seed0/gene_table.csv.gz`
holds the 92 significant cell type–gene pairs (`q_prog <= 0.1`, `cpm >= 1`).

Settings of the paper are the defaults of `progvi.model.ProgVIConfig` and of each script (250,000 donor-balanced
nuclei per class, 40 epochs, mini-batches of 1,024, learning rate 2 × 10⁻³).

## 2. ROSMAP (`workflows/rosmap`)

```bash
export ROSMAP_EXP2_H5AD=/data/DLPFC_Experiment2_combined.h5ad
export ROSMAP_MIT_H5AD=/data/ROSMAP_enriched_metadata.h5ad
cd workflows/rosmap && bash run_all.sh
```

The replication of the SEA-AD pairs reads `workflows/seaad/replicates/` (set `PROGVI_OUT` if the SEA-AD outputs
are elsewhere). Final tests with sequencing-depth covariates: `11_retest_depth.py`.

## 3. Comparison with simple analyses (`workflows/replication_benchmark`)

```bash
cd workflows/replication_benchmark && bash run_all.sh
bash tests/run_synthetic_test.sh        # end-to-end check on synthetic data, seconds, no data needed
```

Reads the prepared data of both workflows and `workflows/seaad/replicates/<class>/seed0`; results in
`results/ref_stagescore/` (main reference) and `results/ref_braak/` (Braak-only reference). The analysis is
independent of the `progvi` package except for the disease times it reads.

## 4. Figures (`paper_figures`)

The `*/data` folders hold the summary tables copied from the workflow outputs (`R6_rosmap/code/prepare_data.py`
and `R7_benchmark/code/prepare_data.py` collect them for Figs. 6 and 7). `bash paper_figures/make_all.sh` redraws
all figures from these tables.

| folder | figure |
|---|---|
| `R1_model` | Fig. 1, Supplementary Figs. 1–2 |
| `R2_tau` | Fig. 2, Supplementary Figs. 3–4 |
| `R3_atlas` | Fig. 3, Supplementary Figs. 5–7 |
| `R4_axes` | Fig. 4, Supplementary Figs. 8–10 |
| `spatial_illustration`, `R5_spatial` | Fig. 5, Supplementary Figs. 11–15 |
| `R6_rosmap` | Fig. 6, Supplementary Figs. 16–20 |
| `R7_benchmark` | Fig. 7 |

## Runtime (paper runs, one A100 or H100 GPU per job)

| step | time |
|---|---|
| one training run (`10_replicates.py`, one class, 250,000 nuclei) | median 14 min (7–43 min over 107 runs) |
| disease-time validation (`08_validate_tau.py`, one class, three runs of 150,000 nuclei) | ~30 min |
| all SEA-AD training runs (3 classes × (5 + 30) runs) | ~25 GPU hours |
| MERFISH steps 15–19 (CPU) | < 1 h |

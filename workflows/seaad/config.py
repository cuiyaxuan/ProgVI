"""Configuration of the SEA-AD workflow (paths, settings, genes).

Paths are taken from environment variables when set, otherwise from the defaults below:
  SEAAD_PREP_DIR      prepared/<class>.h5ad and donor_metadata_cps.csv written by 00_prepare_data.py
  SEAAD_MERFISH_H5AD  SEA-AD MTG MERFISH h5ad (SEAAD_MTG_MERFISH.2024-12-11.h5ad)
  PROGVI_OUT          where every output is written (default: this folder)
"""
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BASE = os.environ.get("PROGVI_OUT", PROJECT_DIR)

# ----------------------------------------------------------------------------- inputs (read only)
PREP_DIR = os.environ.get("SEAAD_PREP_DIR", os.path.join(OUT_BASE, "prepared"))   # <class>.h5ad (raw UMIs)
DONOR_TABLE = os.path.join(PREP_DIR, "donor_metadata_cps.csv")                    # Braak_num, Thal_num, CPS_Local, ...
MERFISH_H5AD = os.environ.get("SEAAD_MERFISH_H5AD",
                              os.path.join(PROJECT_DIR, "data", "SEAAD_MTG_MERFISH.2024-12-11.h5ad"))

# ----------------------------------------------------------------------------- outputs
MODEL_DIR = os.path.join(OUT_BASE, "models")          # step 3: checkpoints, donor tau, gene tables, curves
FIG_DIR = os.path.join(OUT_BASE, "figures")           # steps 3-5
CACHE_DIR = os.path.join(OUT_BASE, "cache")           # step 4: MERFISH metadata cache

CLASSES = ["glut", "gaba", "nonneuronal"]

# ----------------------------------------------------------------------------- data / training
MAX_CELLS = 250_000            # donor-balanced cells per class used for training (None = all)
EPOCHS = 40
CELLS_PER_SUBCLASS = 6000      # donor-balanced cells per subclass that get generated expression

# ----------------------------------------------------------------------------- exports
# ONE trained model per class gives every export below (no retraining per axis).
#   axis   T = tau_T (linked to Braak), A = tau_A (linked to Thal)
#   other  coupled = the other axis follows its median at that stage (natural joint progression;
#                    comparable to the PIANO braak / thal runs)
#          median  = the other axis fixed at the cohort median (effect of this axis alone;
#                    comparable to PIANO thal_given_braak)
#   stage / states / labels / measured_adjust are read by 04_spatial_figures.py and 05_gene_screen.py
MODELS = {
    "progvi21_braak": {"axis": "T", "other": "coupled", "stage": "Braak_num", "states": [0, 1, 2, 3, 4, 5, 6],
                     "labels": ["Braak 0", "Braak I", "Braak II", "Braak III", "Braak IV", "Braak V", "Braak VI"]},
    "progvi21_braak_given_thal": {"axis": "T", "other": "median", "stage": "Braak_num",
                                "states": [0, 1, 2, 3, 4, 5, 6],
                                "labels": ["Braak 0", "Braak I", "Braak II", "Braak III", "Braak IV", "Braak V",
                                           "Braak VI"],
                                "measured_adjust": ["Thal_num"]},
    "progvi21_thal": {"axis": "A", "other": "coupled", "stage": "Thal_num", "states": [0, 1, 2, 3, 4, 5],
                    "labels": ["Thal 0", "Thal 1", "Thal 2", "Thal 3", "Thal 4", "Thal 5"]},
    "progvi21_thal_given_braak": {"axis": "A", "other": "median", "stage": "Thal_num", "states": [0, 1, 2, 3, 4, 5],
                                "labels": ["Thal 0", "Thal 1", "Thal 2", "Thal 3", "Thal 4", "Thal 5"],
                                "measured_adjust": ["Braak_num"]},
}

# (gene, subclass) pairs drawn on the slice; the first four are the examples of PIANO Figure 6
TARGETS = [("APOE", "Immune"), ("MAPK8", "Pvalb"), ("MME", "Sst"), ("APP", "L2/3 IT")]

# genes whose generated expression is exported for every subclass (targets are always added)
SAVE_GENES = [
    "APOE", "APP", "MAPT", "PSEN1", "PSEN2", "BACE1", "ADAM10", "TREM2", "TYROBP", "CLU", "BIN1",
    "PICALM", "CR1", "ABCA7", "SORL1", "CD33", "MS4A6A", "MS4A4A", "INPP5D", "PLCG2", "ABI3", "SPI1",
    "CD2AP", "EPHA1", "PTK2B", "CASS4", "FERMT2", "SLC24A4", "ACE", "HLA-DRB1", "MEF2C", "CELF1",
    "ZCWPW1", "IQCK", "ADAMTS4", "WWOX", "CLNK", "TNIP1", "APH1B", "MME", "MAPK8", "SST", "NPY", "VGF",
    "BDNF", "NPTX2", "SCG2", "CRH", "GFAP", "AQP4", "SERPINA3", "CHI3L1", "C3", "C1QA", "C1QB", "CD74",
    "SPP1", "CST3", "GPNMB", "LPL", "CD9", "APOC1", "CTSD", "CTSB", "SNAP25", "SYT1", "GRIN2B",
    "CAMK2A", "SNCA", "TARDBP", "GRN", "TMEM106B", "HSPA1A", "HSPB1", "CRYAB", "MT1X", "MT2A", "FOS",
    "ARC", "EGR1", "NRGN", "CALB1", "PVALB", "RELN",
]

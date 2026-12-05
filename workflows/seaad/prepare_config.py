"""Configuration of 00_prepare_data.py (SEA-AD MTG snRNA-seq -> per-class count matrices + donor table).

Paths are taken from environment variables when set:
  SEAAD_SC_H5AD   SEA-AD MTG snRNA-seq h5ad (SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad; raw UMIs in layers['UMIs'])
  SEAAD_PREP_DIR  output folder (default: <PROGVI_OUT or this folder>/prepared), read by config.py
"""
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SC_H5AD = os.environ.get("SEAAD_SC_H5AD",
                         os.path.join(PROJECT_DIR, "data", "SEAAD_MTG_RNAseq_final-nuclei.2026-06-22.h5ad"))
# continuous pseudo-progression scores (SEA-AD release, file Global_and_Local_CPS.20260105.csv; bundled in data/)
CPS_CSV = os.path.join(PROJECT_DIR, "data", "Global_and_Local_CPS.20260105.csv")
CPS_REGION = "MTG"
OUT_BASE = os.environ.get("PROGVI_OUT", PROJECT_DIR)
PREP_DIR = os.environ.get("SEAAD_PREP_DIR", os.path.join(OUT_BASE, "prepared"))

# ----------------------------------------------------------------------------- data
COUNT_LAYER = "UMIs"
OBS_COLS = {
    "donor": "Donor ID",
    "class": "Class",
    "subclass": "Subclass",
    "supertype": "Supertype",
    "sex": "Sex",
    "age": "Age at Death",
    "method": "method",
    "pcr": "pcr_cycles",
    "n_umis": "Number of UMIs",
    "frac_mito": "Fraction mitochondrial UMIs",
}
# short name -> keyword that identifies the class in obs['Class']
CLASSES = {
    "glut": "Glutamatergic",
    "gaba": "GABAergic",
    "nonneuronal": "Non-neuronal",
}

# ----------------------------------------------------------------------------- genes
N_HVG = 4096                    # highly variable genes per class (seurat_v3 on raw counts)
HVG_SAMPLE_PER_CLASS = 100_000  # cells per class used to select HVGs
# curated AD-related genes always added to every class (if present in the data)
AD_GENES = [
    "APOE", "APP", "MAPT", "PSEN1", "PSEN2", "BACE1", "ADAM10", "TREM2", "TYROBP", "CLU", "BIN1",
    "PICALM", "CR1", "ABCA7", "SORL1", "CD33", "MS4A6A", "MS4A4A", "INPP5D", "PLCG2", "ABI3", "SPI1",
    "CD2AP", "EPHA1", "PTK2B", "CASS4", "FERMT2", "SLC24A4", "ACE", "HLA-DRB1", "MEF2C", "CELF1",
    "ZCWPW1", "IQCK", "ADAMTS4", "WWOX", "CLNK", "TNIP1", "APH1B", "MME", "MAPK8", "SST", "NPY", "VGF",
    "BDNF", "NPTX2", "SCG2", "CRH", "GFAP", "AQP4", "SERPINA3", "CHI3L1", "C3", "C1QA", "C1QB", "CD74",
    "SPP1", "CST3", "GPNMB", "LPL", "CD9", "APOC1", "CTSD", "CTSB", "SNAP25", "SYT1", "GRIN2B",
    "CAMK2A", "SNCA", "TARDBP", "GRN", "TMEM106B", "HSPA1A", "HSPB1", "CRYAB", "MT1X", "MT2A", "FOS",
    "ARC", "EGR1", "NRGN", "CALB1", "PVALB", "RELN",
]

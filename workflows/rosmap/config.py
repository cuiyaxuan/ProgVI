"""Configuration of the ROSMAP ProgVI project (standalone; nothing outside this folder is used except the data).

Edit the first block only if the data move or the automatic column detection (see logs of step 0 / 1) is wrong.
Everything the project writes goes under OUT_BASE (default: this folder).
"""
import os

# ----------------------------------------------------------------------------- inputs (read only)
# Two snRNA-seq datasets from the AD Knowledge Portal (controlled access; data use certificate required):
#   exp2  dataset 1, Gene Expression (snRNAseq - DLPFC, Experiment 2), Synapse syn31512863
#   mit   dataset 2, MIT ROSMAP Single-Nucleus Multiomics Study, Synapse syn52293417
# Set ROSMAP_EXP2_H5AD / ROSMAP_MIT_H5AD to the h5ad files (raw UMIs; obs with projid, cell types, Braak, CERAD, ...).
_HERE = os.path.dirname(os.path.abspath(__file__))
H5AD = {   # batch name -> file; the batch name becomes the technical batch of every cell
    "exp2": os.environ.get("ROSMAP_EXP2_H5AD", os.path.join(_HERE, "data", "DLPFC_Experiment2_combined.h5ad")),
    "mit": os.environ.get("ROSMAP_MIT_H5AD", os.path.join(_HERE, "data", "ROSMAP_enriched_metadata.h5ad")),
}
CLINICAL_CSV = os.environ.get("ROSMAP_CLINICAL_CSV")   # optional; by default pathology is read from the h5ad obs

# column names: None = detect automatically (first candidate found, case-insensitive)
DONOR_COL = "projid"   # both files have projid (exp2 also has individualID = R..., a different id system)
DONOR_CANDIDATES = ["projid", "individualID", "individual_id", "subject", "donor_id", "donor", "patient_id",
                    "Sample", "sample_id"]
MAJOR_COL = None       # broad cell type (Exc / Inh / Ast / Mic / Oli / OPC / ...)
# exp2: cell_type (CUX2+/CUX2-/Inhibitory/...); mit: major_cell_type (Exc/Inh/Ast/...)
MAJOR_CANDIDATES = ["major_cell_type", "cell_type", "celltype", "major.celltype", "broad_cell_type", "cell_class",
                    "class", "major_celltype", "broad.cell.type"]
FINE_COL = None        # finer type (used as "subclass" only if both batches share most labels)
FINE_CANDIDATES = ["cell_type_high_resolution", "subclass", "subtype", "cell_subtype", "fine_cell_type",
                   "cell_type_fine", "Subcluster", "state"]
COUNTS = "auto"        # where the raw UMIs are: "auto", "X", "layers/counts", "raw/X"
GENE_SYMBOL_COLS = ["gene_symbols", "gene_symbol", "feature_name", "gene_name", "symbol", "gene_ids_symbol"]

# broad type -> class (regex on the broad label, first match wins); unmatched / doublets are dropped
CLASS_RULES = [
    ("drop", r"(doublet|unknown|unassigned|low.?qual|^nan$|^na$)"),
    ("glut", r"(^exc|^ex$|^ex[ _.-]|glut|excit|^l[2-6]|cux2)"),
    ("gaba", r"(^inh|^in$|^in[ _.-]|gaba|interneur|pvalb|sst|vip|lamp5|sncg)"),
    ("nonneuronal", r"(ast|mic|oli|opc|endo|^end|vasc|vlmc|^per|pericyte|fib|smc|imm|macro|^cam|t.?cell|^vas|glia)"),
]
CLASSES = ["glut", "gaba", "nonneuronal"]

# ---- common cell-type labels across the two files (used instead of CLASS_RULES when CELLTYPE_MAP is set)
# exp2 cell_subclass: CUX2+/CUX2- (excitatory, upper / deep layers), Inhibitory, Astrocytes, Oligodendrocytes, MFOL,
#                     OPCs, COP, Microglia, Endothelial, Pericytes, SMC, Fibroblast, + rare immune / erythrocytes
# mit major_cell_type: Exc, Inh, Ast, Oli, OPC, Mic, End, Per, Fib, SMC, T cells, CAMs
CELLTYPE_SOURCE = {"exp2": "cell_subclass", "mit": "major_cell_type"}   # obs column holding the label, per file
CELLTYPE_MAP = {          # raw label (lower case) -> common subclass; labels not listed are dropped
    "cux2+": "Exc", "cux2-": "Exc", "exc": "Exc",                 # mit has no CUX2 split at this level -> merged
    "inhibitory": "Inh", "inh": "Inh",
    "astrocytes": "Ast", "ast": "Ast",
    "oligodendrocytes": "Oli", "mfol": "Oli", "oli": "Oli",
    "opcs": "OPC", "cop": "OPC", "opc": "OPC",
    "microglia": "Mic", "mic": "Mic",
    # vascular types are ~5-20 cells per donor each -> pooled so the donor pseudobulk is usable
    "endothelial": "Vasc", "pericytes": "Vasc", "smc": "Vasc", "fibroblast": "Vasc",
    "end": "Vasc", "per": "Vasc", "fib": "Vasc",
    # dropped: macrophages / CAMs, T / NK cells, neutrophils, erythrocytes (too few, and unbalanced between files)
}
# SEA-AD MERFISH (step 9: ROSMAP laminar changes projected onto SEA-AD slices; step 8 only reads its gene panel)
MERFISH_H5AD = os.environ.get("SEAAD_MERFISH_H5AD",
                              os.path.join(_HERE, "..", "seaad", "data", "SEAAD_MTG_MERFISH.2024-12-11.h5ad"))
# finer neuron labels, per file (used by 07_neuron_subtypes.py inside each file; the two schemes differ)
FINE_SOURCE = {"mit": "cell_type_high_resolution", "exp2": "cell_state"}
SUBCLASS_CLASS = {"Exc": "glut", "Inh": "gaba",
                  "Ast": "nonneuronal", "Oli": "nonneuronal", "OPC": "nonneuronal", "Mic": "nonneuronal",
                  "Vasc": "nonneuronal"}

# donor-level pathology / clinical columns (first candidate found); values are harmonised in 01_prepare.py
PATHOLOGY = {
    "Braak":   ["braaksc", "braak", "Braak", "braak_stage"],
    "CERAD":   ["ceradsc", "cerad", "CERAD", "cerad_score"],
    "amyloid": ["amyloid", "amyloid_sqrt", "amyloid_load"],
    "tangles": ["tangles", "tangles_sqrt", "tangle_density", "nft"],
    "gpath":   ["gpath"],
    "niareagan": ["niareagansc"],
    "cogdx":   ["cogdx"],
    "MMSE":    ["cts_mmse30_lv", "mmse", "MMSE", "cts_mmse30"],
    "age":     ["age_death", "age_at_death", "age"],
    "sex":     ["msex", "sex", "Sex"],
    "pmi":     ["pmi", "PMI"],
    "APOE":    ["apoe_genotype", "apoe", "APOE"],
}
CERAD_REVERSED = True   # ROSMAP ceradsc: 1 = definite AD ... 4 = no AD  ->  CERAD = 4 - ceradsc (0 = none ... 3 = definite)

# ----------------------------------------------------------------------------- preparation
MAX_CELLS_PER_CLASS_PREP = 400_000   # donor-balanced cap per class in prepared/<class>.h5ad
MIN_CELLS_DONOR_CLASS = 20           # donors with fewer cells of a class are dropped from that class
N_HVG = 3500                         # highly variable genes per class (+ EXTRA_GENES)
EXTRA_GENES = [  # always kept when present: AD genes + core genes found in SEA-AD (for replication)
    "APOE", "APP", "MAPT", "PSEN1", "PSEN2", "TREM2", "CLU", "BIN1", "PICALM", "SORL1", "ABCA7", "CD33", "MS4A6A",
    "PTK2B", "CR1", "INPP5D", "MEF2C", "SPI1", "PLCG2", "GRN", "CTSD", "C1QA", "CD74", "GFAP", "AQP4", "CHI3L1",
    "SST", "NPY", "PVALB", "VIP", "CALB1", "RELN", "SNAP25", "SYT1", "CAMK2A", "BDNF", "VGF", "SCG2", "CRH",
    "PDE10A", "NPTX2", "KCNN2", "RPH3A", "UST", "ST8SIA2", "SPRY4-AS1", "PTPRG", "CD9", "CREB5", "MT2A", "SNCA",
]
SEAAD_CORE = {  # SEA-AD findings (direction along progression) checked for replication in 03_train.py
    "PDE10A": "down", "NPTX2": "down", "KCNN2": "down", "RPH3A": "down", "UST": "down", "ST8SIA2": "down",
    "SPRY4-AS1": "down", "PTPRG": "up", "CD9": "up", "CREB5": "up",
}

# ----------------------------------------------------------------------------- model
# stage observations used for TRAINING. Continuous amyloid / tangles are HELD OUT by default so they can
# validate the inferred disease time (03_train.py); put them in CONTINUOUS to use them for training instead.
ORDINAL = [["Braak", 7, "T"], ["CERAD", 4, "A"]]
CONTINUOUS = []                       # e.g. [["amyloid", "A"], ["tangles", "T"]]
MAX_CELLS = 250_000                   # donor-balanced cells per class used for training
EPOCHS = 40
# model switches (see ProgVIConfig); default = the settings validated on SEA-AD (v2)
MODEL_OVERRIDES = dict(use_centre=False, use_donor_cov=False, shape_lr_mult=1.0, slope_init=6.0, hyper_freeze=0.0)

# ----------------------------------------------------------------------------- outputs
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_BASE = os.environ.get("ROSMAP_OUT", PROJECT_DIR)
PREP_DIR = os.path.join(OUT_BASE, "prepared")         # <class>.h5ad + donors.csv
REPORT_DIR = os.path.join(OUT_BASE, "reports")        # preparation checks
MODEL_DIR = os.path.join(OUT_BASE, "models")          # step 3
REPRO_DIR = os.path.join(OUT_BASE, "reproducibility")  # step 4
DONOR_TABLE = os.path.join(PREP_DIR, "donors.csv")

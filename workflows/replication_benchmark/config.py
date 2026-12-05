"""Paths and settings of the replication benchmark (stand-alone project; edit the first block only).

Only data files are read from the other projects; no code is imported from them.
"""
import os

# ----------------------------------------------------------------------------- inputs (read only)
# defaults = the output folders of the two other workflows in this repository
WF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEAAD_OUT = os.environ.get("PROGVI_OUT", os.path.join(WF, "seaad"))
SEAAD_PREP = os.environ.get("SEAAD_PREP_DIR", os.path.join(SEAAD_OUT, "prepared"))   # <class>.h5ad, raw UMIs in X
SEAAD_DONORS = os.path.join(SEAAD_PREP, "donor_metadata_cps.csv")       # Braak_num, Thal_num, CPS_Local, ...
PROGVI_RUNS = os.path.join(SEAAD_OUT, "replicates")                     # <class>/seed0/{donor_tau.csv, gene_table.csv.gz}
PROGVI_NOCPS = os.path.join(SEAAD_OUT, "validation")                    # <class>/donor_tau_noCPS_seed0.csv (models without CPS)
ROSMAP_PREP = os.path.join(os.environ.get("ROSMAP_OUT", os.path.join(WF, "rosmap")), "prepared")  # <class>.h5ad + donors.csv

# ----------------------------------------------------------------------------- outputs
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("BENCH_OUT", PROJECT_DIR)
PB_DIR = os.path.join(OUT, "pseudobulk")       # step 1
TEST_DIR = os.path.join(OUT, "tests")          # step 2
RES_DIR = os.path.join(OUT, "results")         # step 3

CLASSES = ["glut", "gaba", "nonneuronal"]

# SEA-AD subclass -> ROSMAP cell type (ROSMAP resolves only these seven types)
ROSMAP_TYPE = {"glut": "Exc", "gaba": "Inh"}
NONNEURONAL_MAP = {"Astrocyte": "Ast", "Immune": "Mic", "Microglia-PVM": "Mic", "OPC": "OPC",
                   "Oligodendrocyte": "Oli", "Endothelial": "Vasc", "VLMC & Perivascular": "Vasc", "VLMC": "Vasc"}

# ----------------------------------------------------------------------------- column names
SEAAD_OBS = {"donor": "donor", "celltype": "subclass"}
ROSMAP_OBS = {"donor": "donor", "celltype": "subclass"}
SEAAD_COLS = {"braak": "Braak_num", "thal": "Thal_num", "cps": "CPS_Local", "age": "Age at Death", "sex": "Male",
              "quality": "median_frac_mito"}
ROSMAP_COLS = {"braak": "Braak", "cerad": "CERAD", "age": "age", "sex": "sex", "quality": "quality"}

# ----------------------------------------------------------------------------- test settings (identical for every method)
MIN_CELLS = 10          # nuclei per donor and cell type for a pseudobulk sample
MIN_DONORS = 8
MIN_CPM = 1.0           # mean counts per million over donors: "expressed"
Q_CUT = 0.1             # discovery threshold (Benjamini-Hochberg within a class and method)
BLOCK_ROWS = 100_000    # rows read at a time from the h5ad files

"""Method registry (baselines + ProgVI)."""
import importlib.util

from .external import Lemur, MrVI
from .piano_cf import PianoCF
from .progvi_method import ProgVIMethod
from .pseudobulk import PB_METHODS

REGISTRY = dict(PB_METHODS)
REGISTRY["piano_cf_cps"] = PianoCF
REGISTRY["mrvi"] = MrVI
REGISTRY["lemur"] = Lemur
REGISTRY["progvi"] = ProgVIMethod

DEFAULT_CPU = ["pb_linear_cps", "pb_ordinal_braak", "pb_ordinal_thal",
               "pb_joint_braak_thal", "pb_joint_braak_thal_q", "cell_naive_cps",
               "oracle_joint_truetau"]
DEFAULT_GPU = ["progvi", "piano_cf_cps"]   # piano_cf_cps is skipped if piano is not installed


def available(name):
    cls = REGISTRY[name]
    missing = [m for m in cls.requires if importlib.util.find_spec(m) is None]
    return not missing, missing

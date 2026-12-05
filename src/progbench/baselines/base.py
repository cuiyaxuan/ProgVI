"""Common interface for every method in the benchmark (baselines and, later, the new model).

A method gets a dataset (progbench.simulate.load / simulate output) and returns a MethodResult:

  table      one row per (celltype, gene) with at least
               effect   signed change from the earliest to the latest disease state (log scale)
               score    ranking score for "is this gene affected" (higher = more evidence)
               pvalue   donor-level p-value if the method has one (else NaN)
             optional: onset (disease time at which half of the change is reached, 0-1 scale of
               the method's own covariate), p_A / p_T (evidence for the amyloid / tau axis)
  donor_fit  {celltype: (donor_ids, matrix genes x donors)} fitted change of every gene at every
             donor relative to the earliest state -> compared with the true trajectory
  info       anything else (runtime, settings)
"""
import time
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class MethodResult:
    table: pd.DataFrame
    donor_fit: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)


class Method:
    name = "method"
    requires = []          # python modules; the runner skips the method if one is missing
    uses_gpu = False

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, ds) -> MethodResult:
        raise NotImplementedError

    def run(self, ds) -> MethodResult:
        t0 = time.time()
        res = self.fit(ds)
        res.info["runtime_s"] = time.time() - t0
        res.info["method"] = self.name
        return res

"""Wrappers for external methods that need their own environment. They are listed so that the
benchmark table has a place for them; the runner skips them when the dependency is missing.

  mrvi    scvi-tools (scvi.external.MRVI): sample-level covariate effects per cell. Needs
          `pip install "scvi-tools[jax]"`; implement fit() following the scvi-tools MrVI tutorial
          (differential expression with a continuous sample covariate) and return MethodResult.
  lemur   R/Bioconductor `lemur`: export with progbench.simulate.to_anndata -> zellkonverter,
          design = ~ splines::ns(CPS, 3) + age + sex, test_de + find_de_neighborhoods(group_by=
          vars(donor)); read the table back into a MethodResult (see scripts/lemur_template.R).
"""
from .base import Method


class MrVI(Method):
    name = "mrvi"
    requires = ["scvi", "jax"]
    uses_gpu = True

    def fit(self, ds):
        raise NotImplementedError("MrVI wrapper not implemented yet (see module docstring)")


class Lemur(Method):
    name = "lemur"
    requires = ["rpy2"]

    def fit(self, ds):
        raise NotImplementedError("LEMUR wrapper not implemented yet (see module docstring)")

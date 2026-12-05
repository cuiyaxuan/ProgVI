"""Scenario grids. Each scenario = one simulated cohort (SimConfig)."""
import itertools

from .simulate import SimConfig


def _id(c):
    return f"n{c.n_donors}_conf{c.confound}_corr{c.axis_corr}_skew{c.late_skew}_s{c.seed}"


def grid(name):
    if name == "smoke":                                    # seconds; for testing the code
        combos = [dict(n_donors=30, n_genes=200, cells_per_donor_type=40, seed=0)]
    elif name == "quick":                                  # ~10 min CPU
        combos = [dict(n_donors=n, confound=c, seed=s)
                  for n, c, s in itertools.product([40, 84], [0.0, 0.6], [0, 1])]
    elif name == "full":                                   # main benchmark
        combos = [dict(n_donors=n, confound=c, axis_corr=r, seed=s)
                  for n, c, r, s in itertools.product([40, 84, 200, 500], [0.0, 0.3, 0.6],
                                                      [0.3, 0.65, 0.9], [0, 1, 2])]
    elif name == "staging":                                # how much does skew / scarce early donors hurt
        combos = [dict(n_donors=84, late_skew=k, seed=s) for k, s in itertools.product([1.0, 1.6, 2.5], [0, 1, 2])]
    else:
        raise ValueError(name)
    out = []
    for kw in combos:
        c = SimConfig(**kw)
        c.name = _id(c)
        out.append(c)
    return out

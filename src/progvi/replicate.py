"""Replicate runs of ProgVI for uncertainty (Fig. 1c, 5, 6): donor bootstrap + trajectory exports.

bootstrap_donors   resample donors with replacement; a donor drawn twice becomes two donors
                   (<name>__b<j>), each with its own copy of the cells, donor effect and tau
path_curves        change of every gene in every subclass along the cohort progression path
                   (trajstats.progression_path), K x n x G
surfaces           f(tau_A, tau_T) on a 2-D grid for selected (subclass, gene) pairs (Fig. 5d)
"""
import numpy as np
import torch

from . import trajstats
from .data import CellData
from .train import trajectories


def bootstrap_donors(data, seed):
    rng = np.random.default_rng(seed)
    D = len(data.donor_names)
    pick = rng.integers(0, D, D)
    cells = data.donor_cells()
    rows, new_d, names, cid = [], [], [], []
    for j, d in enumerate(pick):
        r = cells[d]
        rows.append(r)
        new_d.append(np.full(len(r), j))
        names.append(f"{data.donor_names[d]}__b{j}")
        cid.append(np.char.add(data.cell_ids[r].astype(str), f"__b{j}"))
    rows = np.concatenate(rows)
    donors = data.donors.iloc[pick].copy()
    donors.index = names
    obs = data.obs.iloc[rows].copy()
    obs.index = np.concatenate(cid)
    out = CellData(data.X[rows], data.genes, np.concatenate(cid), data.celltype[rows], data.celltype_names,
                   data.batch[rows], data.batch_names, np.concatenate(new_d), names, data.qc[rows], donors, obs)
    return out, pick


@torch.no_grad()
def path_curves(model, tau, zb, n=51):
    """K x n x G float32 change (vs q = 0) along the progression path; q, path (n x 2)."""
    q, P = trajstats.progression_path(tau, n)
    C = np.stack([trajectories(model, P, k, zb[k]) for k in range(len(zb))])
    return (C - C[:, :1]).astype(np.float32), q, P


@torch.no_grad()
def surfaces(model, zb, pairs, n=41):
    """pairs: list of (k, gene index). Returns S (P x n x n), axis grid g; S[p, i, j] = f(tau_A = g[i], tau_T = g[j])
    minus f(0, 0)."""
    g = np.linspace(0, 1, n, dtype=np.float32)
    A, T = np.meshgrid(g, g, indexing="ij")
    grid = np.c_[A.ravel(), T.ravel()]
    S = np.zeros((len(pairs), n, n), np.float32)
    by_k = {}
    for p, (k, gi) in enumerate(pairs):
        by_k.setdefault(int(k), []).append((p, int(gi)))
    for k, items in by_k.items():
        F = trajectories(model, grid, k, zb[k])                 # n*n x G
        F = F - F[:1]                                            # grid[0] = (0, 0)
        for p, gi in items:
            S[p] = F[:, gi].reshape(n, n)
    return S, g

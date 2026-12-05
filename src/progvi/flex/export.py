"""Outputs of a trained ProgVI model.

gene_table            one row per (cell type, gene): amplitudes along tau_A / tau_T, posterior sd, onset,
                      + calibrated donor-level p-values (calibrate.donor_tests)
donor_fit             fitted change of every gene at every donor (for progbench trajectory scoring)
curves                trajectories on a tau grid (per cell type, per axis)

"""
import numpy as np
import pandas as pd

from .train import encode_cells, gene_parameters, trajectories, type_mean_z


def gene_table(model, data, z=None, tests=None):
    z = encode_cells(model, data) if z is None else z
    zb = type_mean_z(model, data, z)
    rows = []
    for k, name in enumerate(data.celltype_names):
        if not (data.celltype == k).any():
            continue
        A, sd, onset, _ = gene_parameters(model, k, zb[k])
        c, slope = (t.detach().cpu().numpy() for t in model.traj.onset_slope(k))
        dsd = model.re.sigma()[k].detach().cpu().numpy()
        main = np.where(np.abs(A[:, 0]) >= np.abs(A[:, 1]), "A", "T")
        rows.append(pd.DataFrame({
            "celltype": name, "gene": data.genes, "amp_A": A[:, 0], "amp_T": A[:, 1], "sd_A": sd[:, 0],
            "sd_T": sd[:, 1], "z_A": A[:, 0] / sd[:, 0], "z_T": A[:, 1] / sd[:, 1], "onset_A": onset[:, 0],
            "onset_T": onset[:, 1], "effect": A[:, 0] + A[:, 1], "main_axis": main,
            "onset": np.where(main == "A", onset[:, 0], onset[:, 1]), "slope_A": slope[:, 0],
            "slope_T": slope[:, 1], "donor_sd": dsd,
            "onset_reliable": np.abs(np.where(main == "A", A[:, 0], A[:, 1])) >= 0.1}))
    T = pd.concat(rows, ignore_index=True)
    if tests is not None:
        T = T.merge(tests, on=["celltype", "gene"], how="left")
    return T


def donor_fit(model, data, tau, z=None):
    """{cell type: (donor names, genes x donors)} change at each donor vs the earliest donor."""
    zb = type_mean_z(model, data, z)
    out = {}
    for k, name in enumerate(data.celltype_names):
        ud = np.unique(data.donor[data.celltype == k])
        if len(ud) == 0:
            continue
        dn = np.array([data.donor_names[i] for i in ud])
        t = tau.loc[dn, ["tau_A", "tau_T"]].to_numpy(np.float32)
        Fk = trajectories(model, t, k, zb[k]).T                         # G x D
        out[name] = (dn, Fk - Fk[:, [np.argmin(t.sum(1))]])
    return out


def curves(model, data, tau, z=None, n=51):
    """Per cell type: f along tau_A (tau_T at median) and along tau_T (tau_A at median); float16."""
    zb = type_mean_z(model, data, z)
    g = np.linspace(0, 1, n, dtype=np.float32)
    mA, mT = float(tau["tau_A"].median()), float(tau["tau_T"].median())
    CA = np.stack([trajectories(model, np.c_[g, np.full(n, mT)], k, zb[k]) for k in range(len(zb))])
    CT = np.stack([trajectories(model, np.c_[np.full(n, mA), g], k, zb[k]) for k in range(len(zb))])
    return {"grid": g, "along_A": CA.astype(np.float16), "along_T": CT.astype(np.float16),
            "celltypes": np.array(data.celltype_names), "genes": np.array(data.genes)}

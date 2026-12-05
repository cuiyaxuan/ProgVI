"""Fast checks of the installed package on a tiny simulated cohort (GPU when available, otherwise CPU).
The full test suite of the paper (components, calibration, recovery of simulated truth) is
workflows/seaad/01_test_unit.py."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def sim():
    from progbench.simulate import SimConfig, simulate
    return simulate(SimConfig(n_donors=24, n_celltypes=3, n_genes=80, cells_per_donor_type=30, seed=1))


def test_import():
    from progvi.model import LogisticTrajectory  # noqa: F401  (import check)
    import progvi
    assert progvi.__version__


def test_progvi_end_to_end(sim):
    from progvi import calibrate, export, train
    from progvi.data import from_sim
    from progvi.model import ProgVIConfig
    data = from_sim(sim)
    model, hist = train.fit(data, ProgVIConfig(epochs=2, batch_size=256, seed=0), device=None, log_every=10)
    assert np.isfinite(hist.loss).all()
    tau = train.donor_tau(model, data)
    assert ((tau[["tau_A", "tau_T"]] > 0) & (tau[["tau_A", "tau_T"]] < 1)).all().all()
    ts = calibrate.tau_from_stages(model, data)
    tests = calibrate.donor_tests(data, ts)
    p = tests["p_prog"].to_numpy(float)
    p = p[np.isfinite(p)]
    assert len(p) and p.min() >= 0 and p.max() <= 1
    table = export.gene_table(model, data, train.encode_cells(model, data), tests)
    assert {"celltype", "gene", "amp_A", "amp_T", "p_prog", "q_prog"} <= set(table.columns)


def test_flex_from_anndata(sim):
    ad = pytest.importorskip("anndata")
    from progvi.flex import calibrate, train
    from progvi.flex.data import from_anndata
    from progvi.flex.model import ProgVIConfig
    a = ad.AnnData(sim["counts"].tocsr().astype(np.float32), obs=sim["obs"].copy())
    a.var_names = list(sim["genes"])
    data = from_anndata(a, sim["donors"], donor_col="donor", celltype_col="celltype")
    cfg = ProgVIConfig(epochs=1, batch_size=256, ordinal=[["Braak", 7, "T"], ["Thal", 6, "A"]],
                       continuous=[["CPS", "AT"]])
    model, hist = train.fit(data, cfg, device=None, log_every=10)
    assert np.isfinite(hist.loss).all()
    tests = calibrate.donor_tests(data, calibrate.tau_from_stages(model, data))
    assert "p_prog" in tests.columns

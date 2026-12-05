#!/usr/bin/env python
"""
Step 2 (GPU, a few minutes; CPU works too): tests of this project.

  A  stage links     ordinal links for any stage system (Braak 7 levels, CERAD 4 levels), continuous measures,
                     missing values, gradients finite
  B  end-to-end      synthetic cohort written in the SAME format as 01_prepare.py (prepared h5ad with two
                     batches and shared donors + donors.csv with Braak / CERAD / amyloid / tangles) ->
                     from_prepared -> training -> tau recovery (vs true tau), donor-level test calibration,
                     gene table, restrict_donors (U1 / U2 / single batch), save / load
  C  real data       if prepared/<class>.h5ad exists: 5,000 cells, 2 epochs (smoke test only)

  python 02_test.py              # A + B + C
  python 02_test.py --only A B
Exit code 1 if anything fails; a SUMMARY is printed at the end.
"""
import argparse
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C  # noqa: E402

RESULTS = []
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def check(name, cond, msg=""):
    RESULTS.append((name, bool(cond), msg))
    log(("PASS " if cond else "FAIL ") + name + (f"  ({msg})" if msg else ""))


def section(name, fn, *a):
    log(f"===== {name}")
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        RESULTS.append((name + " [exception]", False, repr(e)[:200]))


def test_links():
    import torch
    from progvi.flex.model import ProgVI, ProgVIConfig
    cfg = ProgVIConfig(ordinal=[["Braak", 7, "T"], ["CERAD", 4, "A"]], continuous=[["amyloid", "A"], ["tangles", "T"]])
    m = ProgVI(20, 2, 1, 6, cfg, 10)
    tau = torch.rand(6, 2, requires_grad=True)
    ords = torch.tensor([[0, 0], [3, 1], [6, 3], [-1, 2], [2, -1], [-1, -1]])
    conts = torch.tensor([[0.1, -0.2], [float("nan"), 0.3], [1.0, float("nan")], [0.0, 0.0],
                          [float("nan"), float("nan")], [0.5, 0.5]])
    ll = m.stage_loglik(tau, ords, conts)
    ll.sum().backward()
    check("A1 stage log-lik finite with missing stages / measures", bool(torch.isfinite(ll).all()))
    check("A1 gradients finite", bool(torch.isfinite(tau.grad).all()))
    t5 = torch.rand(5)                        # the same donors for every level (was redrawn per level: test bug)
    P = torch.stack([m.ord_links[1].log_prob(t5, torch.full((5,), k, dtype=torch.long)).exp() for k in range(4)], 1)
    check("A2 CERAD link: 4 levels sum to 1", float((P.sum(1) - 1).abs().max()) < 1e-5)
    check("A3 continuous measures attached to their axis", m.cont_mask.tolist() == [[1.0, 0.0], [0.0, 1.0]])


def make_synthetic(td):
    """Synthetic cohort in the prepared format: two batches, ~30% donors in both."""
    import anndata as ad
    from progbench.simulate import SimConfig, simulate
    ds = simulate(SimConfig(n_donors=60, n_genes=200, cells_per_donor_type=50, seed=3))
    obs, don = ds["obs"].copy(), ds["donors"].copy()
    rng = np.random.default_rng(0)
    names = list(don.index.astype(str))
    grp = rng.choice(["S", "U1", "U2"], len(names), p=[0.3, 0.35, 0.35])
    gmap = dict(zip(names, grp))
    batch = []
    for d in obs.donor.astype(str):
        g = gmap[d]
        batch.append("b1" if g == "U1" else "b2" if g == "U2" else rng.choice(["b1", "b2"]))
    o = pd.DataFrame({"donor": obs.donor.astype(str).values, "subclass": obs.celltype.astype(str).values,
                      "major": obs.celltype.astype(str).values, "batch": batch,
                      "frac_mito": rng.uniform(0.001, 0.05, len(obs)), "n_umi": 1000.0},
                     index=[f"c{i}" for i in range(len(obs))])
    a = ad.AnnData(X=ds["counts"].astype(np.float32), obs=o, var=pd.DataFrame(index=[str(g) for g in ds["genes"]]))
    a.write_h5ad(os.path.join(td, "gaba.h5ad"))
    D = pd.DataFrame({
        "Braak": don.Braak.astype(int).values, "CERAD": np.clip(don.Thal.astype(int).values * 4 // 6, 0, 3),
        "amyloid": don.tau_A.values + rng.normal(0, 0.1, len(don)), "tangles": don.tau_T.values + rng.normal(0, 0.1, len(don)),
        "age": don.age.values, "sex": don.sex.values, "quality": don.quality.values,
        "group": grp, "tau_A_true": don.tau_A.values, "tau_T_true": don.tau_T.values}, index=names)
    D.to_csv(os.path.join(td, "donors.csv"))
    return ds, D


def test_end_to_end(epochs):
    from scipy import stats
    from progvi.flex import calibrate, export, train
    from progvi.flex.data import from_prepared, restrict_donors
    from progvi.flex.model import ProgVIConfig
    with tempfile.TemporaryDirectory() as td:
        ds, D = make_synthetic(td)
        data = from_prepared(os.path.join(td, "gaba.h5ad"), os.path.join(td, "donors.csv"))
        check("B1 from_prepared: two batches, all donors", len(data.batch_names) == 2 and len(data.donor_names) == len(D),
              f"{data.n_cells} cells, {len(data.donor_names)} donors, batches {data.batch_names}")
        cfg = ProgVIConfig(epochs=epochs, batch_size=512, ordinal=C.ORDINAL, continuous=C.CONTINUOUS, **C.MODEL_OVERRIDES)
        model, hist = train.fit(data, cfg, log=log, log_every=max(1, epochs // 4))
        check("B2 training loss finite and decreasing", np.isfinite(hist.loss).all() and hist.recon.iloc[-1] < hist.recon.iloc[0],
              f"{hist.recon.iloc[0]:.1f} -> {hist.recon.iloc[-1]:.1f}")
        tau = train.donor_tau(model, data)
        rA = stats.spearmanr(tau.tau_A, D.loc[tau.index, "tau_A_true"])[0]
        rT = stats.spearmanr(tau.tau_T, D.loc[tau.index, "tau_T_true"])[0]
        check("B3 tau recovery with Braak + CERAD (rho > 0.7)", rA > 0.7 and rT > 0.7, f"tau_A {rA:.2f}, tau_T {rT:.2f}")
        ts = calibrate.tau_from_stages(model, data)
        tests = calibrate.donor_tests(data, ts)
        truth = ds["truth"].set_index(["celltype", "gene"])
        J = tests.set_index(["celltype", "gene"]).join(truth, how="inner")
        null = J[(~J.affected.astype(bool)) & (~J.is_quality_gene.astype(bool))].p_prog.dropna()
        ks = stats.kstest(null, "uniform").statistic
        check("B4 null p-values ~ uniform (KS < 0.1)", ks < 0.1, f"KS {ks:.3f}, n {len(null)}")
        T = export.gene_table(model, data, train.encode_cells(model, data), tests)
        check("B5 gene table", {"amp_A", "amp_T", "onset", "p_prog", "q_prog"} <= set(T.columns), f"{len(T)} rows")
        for lab in ("U1", "U2"):
            sub = restrict_donors(data, D.index[D.group == lab])
            t = calibrate.donor_tests(sub, calibrate.tau_from_stages(model, sub))
            check(f"B6 restrict_donors {lab}", len(sub.donor_names) == int((D.group == lab).sum()) and len(t) > 0,
                  f"{len(sub.donor_names)} donors, {sub.n_cells} cells")
        rows = np.where(np.array(data.batch_names)[data.batch] == "b1")[0]
        b1 = restrict_donors(data.subset(rows), {data.donor_names[d] for d in data.donor[rows]})
        check("B7 single-batch subset", set(np.array(b1.batch_names)[b1.batch]) == {"b1"}, f"{len(b1.donor_names)} donors")
        p = os.path.join(td, "m.pt")
        train.save_model(model, data, p)
        m2, _ = train.load_model(p)
        a1 = train.encode_cells(model, data.subset(np.arange(100)))
        a2 = train.encode_cells(m2, data.subset(np.arange(100)))
        check("B8 save / load", np.allclose(a1, a2, atol=1e-5))


def test_real():
    from progvi.flex import train
    from progvi.flex.data import from_prepared
    from progvi.flex.model import ProgVIConfig
    for cls in C.CLASSES:
        p = os.path.join(C.PREP_DIR, f"{cls}.h5ad")
        if os.path.exists(p) and os.path.exists(C.DONOR_TABLE):
            data = from_prepared(p, C.DONOR_TABLE, max_cells=5000)
            cfg = ProgVIConfig(epochs=2, ordinal=C.ORDINAL, continuous=C.CONTINUOUS, **C.MODEL_OVERRIDES)
            model, hist = train.fit(data, cfg, log=log)
            tau = train.donor_tau(model, data, n_draws=3)
            check(f"C1 real {cls}: 2 epochs on 5,000 cells", np.isfinite(hist.loss).all() and tau[["tau_A", "tau_T"]].notna().all().all(),
                  f"{data.n_genes} genes, {len(data.donor_names)} donors, {len(data.celltype_names)} subclasses")
            return
    log("C skipped: no prepared data yet (run step 1 first)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list("ABC"))
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    import torch
    log(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    if "A" in args.only:
        section("A stage links", test_links)
    if "B" in args.only:
        section("B end-to-end (synthetic, prepared format)", test_end_to_end, args.epochs)
    if "C" in args.only:
        section("C real prepared data", test_real)
    print("\n================ SUMMARY ================")
    for n, ok, msg in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {n}" + (f"   {msg}" if msg else ""))
    nf = sum(not ok for _, ok, _ in RESULTS)
    print(f"{len(RESULTS) - nf}/{len(RESULTS)} passed, total {time.time() - T0:.0f}s")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()

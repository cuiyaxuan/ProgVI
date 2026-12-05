#!/usr/bin/env python
"""
Step 1: unit + integration tests of ProgVI on small simulated data (minutes on one GPU, also runs on CPU).

  A  components   monotone trajectory (m(0)=0, m(1)=1, increasing), ordinal link (probabilities sum to 1),
                  NB likelihood (= torch.distributions), Set Transformer permutation invariance,
                  gradient reversal
  B  training     a few epochs on a progbench "smoke" cohort: finite loss, loss goes down
  C  outputs      donor tau (recovery of the TRUE simulated tau), tau from stages, donor-level tests
                  (null p-values ~ uniform), gene table, save / load round trip
  D  export       braak_spatial-format npz (keys, shapes, non-decreasing stage -> tau map)
  E  SEA-AD I/O   from_h5ad on a tiny fake prepared/<class>.h5ad + donor table (same columns as SEA-AD)
  F  benchmark    progbench adapter + metrics vs two baselines (pb_joint_braak_thal_q, oracle) on one cohort

Usage:
  python 01_test_unit.py                 # everything (~5-10 min on a GPU)
  python 01_test_unit.py --fast          # A, B, D, E only with tiny training (~1 min)
  python 01_test_unit.py --only A C
Exit code 1 if any test fails; a summary table is printed at the end.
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
    except Exception as e:
        traceback.print_exc()
        RESULTS.append((name + " [exception]", False, repr(e)[:200]))
        return None


# --------------------------------------------------------------------------------------------- A
def test_components():
    import torch
    from progvi.model import DonorEffects, GradReverse, LogisticTrajectory, OrdinalLink, ProgVI, SetEncoder
    torch.manual_seed(0)
    tr = LogisticTrajectory(3, 50, 4)
    with torch.no_grad():
        tr.c_raw.normal_(0, 2)
        tr.s_raw.normal_(0, 2)
    g = torch.linspace(0, 1, 201)
    m = tr.shape_k(torch.stack([g, g], 1), 1)                             # 201 x 50 x 2
    check("A1 monotone m(0)=0", float(m[0].abs().max()) < 1e-5, f"max |m(0)| = {float(m[0].abs().max()):.2e}")
    check("A1 monotone m(1)=1", float((m[-1] - 1).abs().max()) < 1e-4, f"max |m(1)-1| = {float((m[-1]-1).abs().max()):.2e}")
    check("A1 monotone increasing", float(m.diff(dim=0).min()) > -1e-6, f"min step {float(m.diff(dim=0).min()):.2e}")
    ct = torch.tensor([0, 1, 2, 1])
    f = tr(torch.rand(4, 2), ct, torch.randn(4, 4), sample=False)
    check("A1 trajectory shape", tuple(f.shape) == (4, 50))
    on = tr.onset(1)
    mid = torch.stack([tr.shape_k(on[g][None], 1)[0, g] for g in range(5)])
    check("A1 onset = tau where m = 0.5", float((mid - 0.5).abs().max()) < 1e-3, f"max |m(onset)-0.5| = {float((mid - 0.5).abs().max()):.1e}")
    pt = tr.prior_term()
    check("A6 amplitude prior term finite", bool(torch.isfinite(pt)), f"{float(pt):.1f}")
    with torch.no_grad():
        tr.amp_mu[:, :25] = 0.0
        tr.amp_mu[:, 25:] = 1.0
    big = float(tr.prior_term())
    with torch.no_grad():
        tr.amp_mu.zero_()
    check("A6 prior prefers zero amplitudes (spike)", float(tr.prior_term()) < big)
    with torch.no_grad():
        tr.amp_mu.normal_(0, 0.3)
    tt, cc, zz = torch.rand(6, 2), torch.tensor([0, 1, 2, 0, 1, 2]), torch.zeros(6, 4)
    f1 = tr(tt, cc, zz, sample=False)
    with torch.no_grad():
        tr.amp_mu += 0.7                                   # common shift of all genes (unidentifiable)
    f2 = tr(tt, cc, zz, sample=False)
    check("A8 [v2.1] centring removes the common amplitude shift", float((f1 - f2).abs().max()) < 1e-5,
          f"max diff {float((f1 - f2).abs().max()):.1e}")
    with torch.no_grad():
        tr.amp_mu.zero_()
    re = DonorEffects(5, 3, 20)
    kl0 = float(re.kl())
    with torch.no_grad():
        re.mu.weight.normal_(0, 1)
    check("A7 donor-effect KL >= 0 and grows with effects", kl0 >= -1e-3 and float(re.kl()) > kl0,
          f"{kl0:.2f} -> {float(re.kl()):.2f}")
    u1 = re(torch.tensor([0, 1]), torch.tensor([2, 0]), sample=False)
    check("A7 donor effects shape", tuple(u1.shape) == (2, 20))

    link = OrdinalLink(7)
    tau = torch.rand(20)
    P = torch.stack([link.log_prob(tau, torch.full((20,), k)).exp() for k in range(7)], 1)
    check("A2 ordinal probabilities sum to 1", float((P.sum(1) - 1).abs().max()) < 1e-5)
    hi = link.log_prob(torch.tensor([0.95]), torch.tensor([6])) > link.log_prob(torch.tensor([0.05]), torch.tensor([6]))
    check("A2 high tau -> high stage more likely", bool(hi))
    check("A2 missing stage -> log p = 0", float(link.log_prob(tau[:3], torch.tensor([-1, -1, -1])).abs().sum()) == 0)

    x = torch.poisson(torch.full((30, 40), 3.0))
    log_mu = torch.randn(30, 40) * 0.5 + 1
    log_th = torch.randn(30, 40) * 0.3 + 1
    ours = ProgVI.nb_logprob(x, log_mu, log_th)
    ref = torch.distributions.NegativeBinomial(total_count=log_th.exp(), logits=log_mu - log_th).log_prob(x)
    check("A3 NB log-likelihood matches torch", float((ours - ref).abs().max()) < 1e-3,
          f"max diff {float((ours - ref).abs().max()):.2e}")

    enc = SetEncoder(12, 32).eval()
    s = torch.randn(3, 25, 12)
    perm = torch.randperm(25)
    with torch.no_grad():
        d = float((enc(s) - enc(s[:, perm])).abs().max())
    check("A4 set encoder is permutation invariant", d < 1e-4, f"max diff {d:.2e}")

    xx = torch.randn(5, requires_grad=True)
    GradReverse.apply(xx, 0.7).sum().backward()
    check("A5 gradient reversal", torch.allclose(xx.grad, torch.full((5,), -0.7)))


# --------------------------------------------------------------------------------------------- B, C
def make_sim(name="smoke", **kw):
    from progbench.simulate import SimConfig, simulate
    base = dict(n_donors=40, n_genes=200, cells_per_donor_type=60, seed=0) if name == "smoke" else {}
    base.update(kw)
    return simulate(SimConfig(**base))


def test_training(ds, epochs):
    from progvi import train
    from progvi.data import from_sim
    from progvi.model import ProgVIConfig
    data = from_sim(ds)
    log(f"sim data: {data.n_cells:,} cells x {data.n_genes} genes, {len(data.donor_names)} donors, "
        f"{len(data.celltype_names)} cell types")
    cfg = ProgVIConfig(epochs=epochs, batch_size=512, seed=0)
    model, hist = train.fit(data, cfg, log=log, log_every=max(1, epochs // 5))
    check("B1 loss finite", np.isfinite(hist.loss).all())
    dc = model.donor_cov.cpu().numpy()
    check("B3 [v2.1] donor covariates (age, sex, quality) loaded", dc.shape[1] == 3 and (dc.std(0) > 0).sum() >= 2,
          f"sd per covariate {np.round(dc.std(0), 2).tolist()}")
    check("B4 [v2.1] centring mask built", bool(model.traj.expr_mask.any(1).all()),
          f"expressed genes per type {model.traj.expr_mask.sum(1).cpu().numpy().tolist()}")
    k = max(1, len(hist) // 4)
    check("B2 reconstruction decreases", hist.recon.iloc[-k:].mean() < hist.recon.iloc[:k].mean(),
          f"{hist.recon.iloc[:k].mean():.1f} -> {hist.recon.iloc[-k:].mean():.1f}")
    return data, model, hist


def test_outputs(ds, data, model, strict):
    from scipy import stats
    from progvi import calibrate, export, train
    tau = train.donor_tau(model, data)
    tr = ds["donors"].loc[tau.index]
    rA = stats.spearmanr(tau.tau_A, tr.tau_A)[0]
    rT = stats.spearmanr(tau.tau_T, tr.tau_T)[0]
    rA_obs = stats.spearmanr(tr.Thal, tr.tau_A)[0]
    rT_obs = stats.spearmanr(tr.Braak, tr.tau_T)[0]
    log(f"tau recovery: Spearman(tau_A_hat, true) = {rA:.3f} (Thal alone: {rA_obs:.3f}); "
        f"Spearman(tau_T_hat, true) = {rT:.3f} (Braak alone: {rT_obs:.3f})")
    check("C1 tau_A recovers true amyloid time", rA > (0.7 if strict else 0.3), f"rho = {rA:.2f}")
    check("C1 tau_T recovers true tau time", rT > (0.7 if strict else 0.3), f"rho = {rT:.2f}")
    tv = tau[["tau_A", "tau_T"]].to_numpy()
    check("C1 tau in (0,1), sd finite", bool(((tv > 0) & (tv < 1)).all())
          and np.isfinite(tau[["tau_A_sd", "tau_T_sd"]]).all().all())
    ts = calibrate.tau_from_stages(model, data)
    rs = stats.spearmanr(ts.tau_T, tr.Braak)[0]
    check("C2 tau from stages follows Braak", rs > 0.8, f"rho = {rs:.2f}")
    tests = calibrate.donor_tests(data, ts)
    p = tests.pvalue.to_numpy()
    check("C3 p-values in [0,1]", np.nanmin(p) >= 0 and np.nanmax(p) <= 1 and np.isfinite(p).mean() > 0.9)
    truth = ds["truth"].set_index(["celltype", "gene"])
    J = tests.set_index(["celltype", "gene"]).join(truth, how="inner")
    null = J[(~J.affected.astype(bool)) & (~J.is_quality_gene.astype(bool))].pvalue.dropna()
    ks = stats.kstest(null, "uniform").statistic
    aff = J[J.affected.astype(bool)].pvalue.dropna()
    log(f"null p-values: n = {len(null)}, KS = {ks:.3f}, fraction < 0.05 = {(null < 0.05).mean():.3f}; "
        f"affected: fraction < 0.05 = {(aff < 0.05).mean():.3f}")
    check("C3 null p-values ~ uniform (KS < 0.1)", ks < 0.1, f"KS = {ks:.3f}")
    z = train.encode_cells(model, data)
    T = export.gene_table(model, data, z, tests)
    need = {"celltype", "gene", "amp_A", "amp_T", "onset", "p_A", "p_T", "pvalue", "q"}
    check("C4 gene table columns", need <= set(T.columns), str(sorted(need - set(T.columns))))
    J2 = T.set_index(["celltype", "gene"]).join(truth, how="inner", rsuffix="_true")
    a = J2[J2.affected.astype(bool)]
    r_eff = np.corrcoef(a.effect, a.logfc)[0, 1] if len(a) > 5 else np.nan
    log(f"effect size vs truth (affected pairs): r = {r_eff:.3f}")
    check("C4 model effects correlate with true log fold changes", r_eff > (0.5 if strict else 0.0),
          f"r = {r_eff:.2f}")
    with tempfile.TemporaryDirectory() as td:
        pth = os.path.join(td, "m.pt")
        train.save_model(model, data, pth)
        m2, _ = train.load_model(pth)
        a1 = train.encode_cells(model, data.subset(np.arange(200)))
        a2 = train.encode_cells(m2, data.subset(np.arange(200)))
        check("C5 save / load round trip", np.allclose(a1, a2, atol=1e-5))
    return tau


def test_export(data, model, tau):
    import config as C
    from progvi import export
    with tempfile.TemporaryDirectory() as td:
        for name, spec in C.MODELS.items():
            out = os.path.join(td, f"{name}_test.npz")
            genes = data.genes[:15]
            _, M = export.export_counterfactual(model, data, tau, out, spec["axis"], spec["states"], spec["labels"],
                                                spec["stage"], other=spec["other"], genes=genes, n_per_type=120)
            z = np.load(out, allow_pickle=True)
            keys = {"L", "observed", "genes", "states", "labels", "stage", "cell_id", "donor", "subclass",
                    "supertype"}
            ok = keys <= set(z.files)
            S, N, G = z["L"].shape
            ok &= S == len(spec["states"]) and G == 15 and z["observed"].shape == (N, G)
            ok &= len(z["cell_id"]) == N and np.isfinite(z["L"].astype(np.float32)).all()
            own = M[:, 0 if spec["axis"] == "A" else 1]
            ok &= bool(np.all(np.diff(own) >= -1e-6))
            check(f"D1 export {name}", ok, f"L{z['L'].shape}, tau({spec['axis']}) per state {np.round(own, 2).tolist()}")


# --------------------------------------------------------------------------------------------- E
def test_h5ad_io(ds):
    import anndata as ad
    from progvi.data import from_h5ad
    obs = ds["obs"].copy()
    donors = ds["donors"]
    obs = pd.DataFrame({"donor": obs.donor.astype(str).values, "subclass": obs.celltype.astype(str).values,
                        "supertype": obs.celltype.astype(str).values + "_1",
                        "method_pcr": np.where(np.arange(len(obs)) % 3 == 0, "10xv3_pcr1", "10xMulti_pcr0"),
                        "frac_mito": np.random.default_rng(0).uniform(0.001, 0.05, len(obs)),
                        "age": 85.0, "sex": "Female"}, index=[f"cell{i}" for i in range(len(obs))])
    a = ad.AnnData(X=ds["counts"].astype(np.float32), obs=obs,
                   var=pd.DataFrame(index=[str(g) for g in ds["genes"]]))
    dt = pd.DataFrame({"Braak_num": donors.Braak, "Thal_num": donors.Thal, "CPS_Local": donors.CPS,
                       "Age at Death": donors.age, "Male": donors.sex, "median_frac_mito": donors.quality,
                       "Braak": "Braak " + donors.Braak.astype(str)}, index=donors.index)
    dt.index.name = "donor"
    with tempfile.TemporaryDirectory() as td:
        a.write_h5ad(os.path.join(td, "x.h5ad"))
        dt.to_csv(os.path.join(td, "d.csv"))
        d = from_h5ad(os.path.join(td, "x.h5ad"), os.path.join(td, "d.csv"), max_cells=3000)
    ok = d.n_cells <= 3000 + len(d.donor_names) and d.n_genes == len(ds["genes"])
    ok &= len(d.batch_names) == 2 and d.donors.Braak.dtype.kind == "i" and np.isfinite(d.qc).all()
    check("E1 from_h5ad (SEA-AD column names)", ok,
          f"{d.n_cells} cells, {len(d.donor_names)} donors, batches {d.batch_names}")


# --------------------------------------------------------------------------------------------- F
def test_benchmark(epochs):
    from progbench import metrics
    from progbench.baselines import REGISTRY
    ds = make_sim("quick", n_donors=84, n_genes=300, seed=1, confound=0.6)
    rows = []
    for m in ["pb_joint_braak_thal_q", "oracle_joint_truetau", "progvi"]:
        res = REGISTRY[m](progvi_epochs=epochs).run(ds)
        variants = res.info.pop("variants", {})
        for name, r in [(m, res)] + list(variants.items()):
            sc = metrics.evaluate(r, ds)
            sc["method"] = name
            rows.append(sc)
    M = pd.DataFrame(rows).set_index("method")
    cols = [c for c in ["AUPRC", "power", "FDR", "null_KS", "quality_FP", "effect_r", "effect_sign_all",
                        "null_effect", "traj_r", "onset_rho", "axis_acc"] if c in M]
    log("benchmark (84 donors, confound 0.6):\n" + M[cols].round(3).to_string())
    v, b = M.loc["progvi"], M.loc["pb_joint_braak_thal_q"]
    check("F1 progvi runs in the benchmark", np.isfinite(v["AUPRC"]))
    check("F2 [perf] trajectories >= pseudobulk baseline - 0.05", v["traj_r"] >= b["traj_r"] - 0.05,
          f"{v['traj_r']:.3f} vs {b['traj_r']:.3f}")
    check("F3 [perf] FDR controlled (<= 0.2 at q 0.1)", v["FDR"] <= 0.2, f"FDR = {v['FDR']:.3f}")
    check("F4 [perf] effect sizes track truth (r >= baseline - 0.05)", v["effect_r"] >= b["effect_r"] - 0.05,
          f"{v['effect_r']:.3f} vs {b['effect_r']:.3f}")
    check("F5 [perf] null genes shrunk (median |effect| <= baseline)", v["null_effect"] <= b["null_effect"] * 1.05,
          f"{v['null_effect']:.3f} vs {b['null_effect']:.3f}")
    if "onset_rho" in v and np.isfinite(v["onset_rho"]):
        check("F6 [perf] onset ordering (rho >= 0.5)", v["onset_rho"] >= 0.5, f"{v['onset_rho']:.3f}")
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="subset of A B C D E F")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()
    want = set(args.only or (["A", "B", "D", "E"] if args.fast else list("ABCDEF")))
    import torch
    log(f"torch {torch.__version__} | cuda {torch.cuda.is_available()}"
        + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    epochs = args.epochs or (4 if args.fast else 30)
    if "A" in want:
        section("A components", test_components)
    ds = model = data = tau = None
    if want & set("BCDE"):
        ds = make_sim()
    if want & set("BCD"):
        r = section("B training", test_training, ds, epochs)
        if r:
            data, model, _ = r
    if "C" in want and model is not None:
        tau = section("C outputs", test_outputs, ds, data, model, not args.fast)
    if "D" in want and model is not None:
        if tau is None:
            from progvi import train
            tau = train.donor_tau(model, data)
        section("D export", test_export, data, model, tau)
    if "E" in want:
        section("E SEA-AD I/O", test_h5ad_io, ds)
    if "F" in want:
        section("F benchmark", test_benchmark, max(epochs, 30))
    print("\n================ SUMMARY ================")
    for n, ok, msg in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {n}" + (f"   {msg}" if msg else ""))
    nf = sum(not ok for _, ok, _ in RESULTS)
    print(f"{len(RESULTS) - nf}/{len(RESULTS)} passed, total {time.time() - T0:.0f}s")
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()

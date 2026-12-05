# synthetic SEA-AD / ROSMAP inputs in the expected layout (a real shared progression signal + noise)
import os, pickle, sys
import numpy as np, pandas as pd, scipy.sparse as sp
R = sys.argv[1]; rng = np.random.default_rng(1)
G = 400; genes = np.array([f"G{i}" for i in range(G)])
eff = np.zeros(G); idx = rng.choice(G, 80, replace=False); eff[idx] = rng.normal(0, 0.5, 80)   # true progression genes
base = rng.normal(0, 1.5, G) - 1
def cat(vals):
    c = np.array(sorted(set(vals))); return {"__g__": {"codes": np.searchsorted(c, vals).astype(np.int8), "categories": c.astype("S")}}
def h5ad(path, donors, prog, types, ncell):
    rows, dl, tl = [], [], []
    for d, p in zip(donors, prog):
        for t in types:
            n = rng.poisson(ncell)
            mu = np.exp(base + eff * p * (1.3 if t in ("Exc", "L2/3 IT", "Astrocyte", "Ast") else 0.8) + rng.normal(0, 0.15, G))
            lib = rng.lognormal(0, 0.3, (n, 1))
            rows.append(sp.csr_matrix(rng.poisson(mu * lib * 3))); dl += [d] * n; tl += [t] * n
    X = sp.vstack(rows).tocsr()
    obs = {"__g__": {"donor": cat(np.array(dl)), "subclass": cat(np.array(tl)), "_index": np.arange(len(dl)).astype("S")}}
    var = {"__g__": {"_index": genes.astype("S")}, "__attrs__": {"_index": "_index"}}
    Xg = {"__g__": {"data": X.data.astype(np.float32), "indices": X.indices, "indptr": X.indptr}, "__attrs__": {"encoding-type": "csr_matrix"}}
    os.makedirs(os.path.dirname(path), exist_ok=True); pickle.dump({"obs": obs, "var": var, "X": Xg}, open(path, "wb"))
# SEA-AD
nd = 60; ds = np.array([f"H{i:02d}" for i in range(nd)]); prog = rng.uniform(0, 1, nd)
braak = np.clip(np.round(prog * 6 + rng.normal(0, 0.8, nd)), 0, 6); thal = np.clip(np.round(prog * 5 + rng.normal(0, 0.8, nd)), 0, 5)
cps = np.clip(prog + rng.normal(0, 0.05, nd), 0, 1)
adnc = np.where(prog > 0.6, "High", np.where(prog > 0.45, "Intermediate", np.where(prog > 0.2, "Low", "Not AD")))
P = f"{R}/ad_trajectory/prepared"
pd.DataFrame({"Braak_num": braak, "Thal_num": thal, "CPS_Local": cps, "Age at Death": rng.normal(85, 6, nd), "Male": rng.integers(0, 2, nd),
              "median_frac_mito": rng.uniform(0, .02, nd), "Overall AD neuropathological Change": adnc}, index=pd.Index(ds, name="donor")).to_csv(f"{P}/donor_metadata_cps.csv") if os.makedirs(P, exist_ok=True) is None else None
types = {"glut": ["L2/3 IT", "L4 IT"], "gaba": ["Sst", "Pvalb"], "nonneuronal": ["Astrocyte", "Microglia-PVM", "Oligodendrocyte", "OPC"]}
for c, t in types.items():
    h5ad(f"{P}/{c}.h5ad", ds, prog, t, 40)
    o = f"{R}/progvi_v2_1/replicates/{c}/seed0"; os.makedirs(o, exist_ok=True)
    tA = 1 / (1 + np.exp(-(thal - 2.5))); tT = 1 / (1 + np.exp(-(braak - 3)))
    pd.DataFrame({"tau_A": np.clip(tA + rng.normal(0, .05, nd), .01, .99), "tau_T": np.clip(0.5 * tT + 0.5 * prog, .01, .99),
                  "tau_A_stage": tA, "tau_T_stage": tT, "Braak": braak, "Thal": thal, "CPS": cps}, index=pd.Index(ds, name="donor")).to_csv(f"{o}/donor_tau.csv")
    rows = [{"celltype": ct, "gene": g, "lm_beta_prog": rng.normal(), "p_prog": rng.uniform(), "q_prog": rng.uniform(), "cpm": 50.0, "n_donors": nd} for ct in t for g in genes]
    pd.DataFrame(rows).to_csv(f"{o}/gene_table.csv.gz", index=False)
# ROSMAP
nr = 90; rs = np.array([f"R{i:03d}" for i in range(nr)]); pr = rng.uniform(0, 1, nr)
P = f"{R}/rosmap_progvi/prepared"; os.makedirs(P, exist_ok=True)
pd.DataFrame({"Braak": np.clip(np.round(pr * 6 + rng.normal(0, 1, nr)), 0, 6), "CERAD": np.clip(np.round(pr * 3 + rng.normal(0, .6, nr)), 0, 3),
              "age": rng.normal(88, 5, nr), "sex": rng.integers(0, 2, nr), "quality": rng.uniform(0, 1, nr)}, index=pd.Index(rs, name="donor")).to_csv(f"{P}/donors.csv")
rt = {"glut": ["Exc"], "gaba": ["Inh"], "nonneuronal": ["Ast", "Mic", "Oli", "OPC"]}
for c, t in rt.items(): h5ad(f"{P}/{c}.h5ad", rs, pr, t, 60)
print("synthetic inputs in", R)

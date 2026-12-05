"""Training loop and post-training outputs of ProgVI."""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .model import GradReverse, ProgVI, ProgVIConfig


def _z(v):
    v = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(float)
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / (sd if sd > 0 else 1.0)


def stage_obs(data, cfg):
    """Donor stage observations as configured: ordinal D x n_ord (int, -1 missing), continuous D x n_cont
    (z-scored, NaN missing)."""
    d = data.donors
    D = len(d)
    ords = np.stack([pd.to_numeric(d[n], errors="coerce").fillna(-1).astype(int).clip(-1, int(k) - 1).to_numpy()
                     for n, k, _ in cfg.ordinal], 1) if cfg.ordinal else np.zeros((D, 0), int)
    conts = np.stack([_z(d[n]) for n, _ in cfg.continuous], 1) if cfg.continuous else np.zeros((D, 0))
    return ords.astype(np.int64), conts.astype(np.float32)


def donor_features(data, cfg):
    """Observed donor information given to the donor encoder: one-hot of every configured ordinal stage +
    presence flag, every configured continuous measure (z) + flag, age, sex."""
    ords, conts = stage_obs(data, cfg)
    feats = []
    for j, (_, n, _) in enumerate(cfg.ordinal):
        v = ords[:, j]
        oh = np.zeros((len(v), int(n)), np.float32)
        ok = v >= 0
        oh[np.where(ok)[0], v[ok]] = 1
        feats += [oh, ok[:, None].astype(np.float32)]
    for j in range(conts.shape[1]):
        feats += [np.nan_to_num(conts[:, j])[:, None], np.isfinite(conts[:, j])[:, None]]
    for c in ("age", "sex"):
        feats.append(np.nan_to_num(_z(data.donors[c]) if c in data.donors else np.zeros(len(data.donors)))[:, None])
    return np.concatenate(feats, 1).astype(np.float32)


def donor_covariates(data):
    """z-scored age, sex, donor quality (missing -> cohort mean 0); same covariates as the donor-level test."""
    cols = []
    for c in ("age", "sex", "quality"):
        v = pd.to_numeric(data.donors[c], errors="coerce").to_numpy(float) if c in data.donors else np.zeros(len(data.donors))
        sd = np.nanstd(v)
        cols.append(np.nan_to_num((v - np.nanmean(v)) / (sd if sd > 0 else 1.0)))
    return np.stack(cols, 1).astype(np.float32)


def expressed_mask(data, cpm=10.0):
    """K x G: genes with >= cpm counts per million in each cell type (define the centring median)."""
    import scipy.sparse as sp
    K = len(data.celltype_names)
    M = sp.csr_matrix((np.ones(data.n_cells), (data.celltype, np.arange(data.n_cells))), shape=(K, data.n_cells))
    S = np.asarray((M @ data.X).todense(), float)
    cp = S / np.maximum(S.sum(1, keepdims=True), 1) * 1e6
    mask = cp >= cpm
    mask[mask.sum(1) < 20] = True                                             # tiny types: use all genes
    return mask


def build(data, cfg):
    m = ProgVI(data.n_genes, len(data.celltype_names), len(data.batch_names), len(data.donor_names), cfg,
               donor_features(data, cfg).shape[1])
    with torch.no_grad():
        m.donor_cov.copy_(torch.as_tensor(donor_covariates(data)))
        m.traj.expr_mask.copy_(torch.as_tensor(expressed_mask(data, cfg.expr_cpm_centre)))
    return m


class _Tensors:
    def __init__(self, data, device, cfg):
        self.data, self.device = data, device
        t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)
        self.ct, self.bt = t(data.celltype, torch.long), t(data.batch, torch.long)
        self.donor, self.qc = t(data.donor, torch.long), t(data.qc, torch.float32)
        self.dfeat = t(donor_features(data, cfg), torch.float32)
        ords, conts = stage_obs(data, cfg)
        self.ords, self.conts = t(ords, torch.long), t(conts, torch.float32)
        self.donor_rows = data.donor_cells()

    def x(self, rows):
        return torch.as_tensor(self.data.X[rows].toarray(), dtype=torch.float32, device=self.device)

    def donor_sample(self, S, rng):
        rows = np.concatenate([rng.choice(r, S, replace=len(r) < S) for r in self.donor_rows])
        return rows


def _kl_normal(mu, logsd, pmu, plogsd):
    return (plogsd - logsd + (torch.exp(2 * logsd) + (mu - pmu) ** 2) / (2 * torch.exp(2 * plogsd)) - 0.5)


def fit(data, cfg: ProgVIConfig = None, device=None, log=print, log_every=1):
    cfg = cfg or ProgVIConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build(data, cfg).to(device)
    T = _Tensors(data, device, cfg)
    shape_params = [model.traj.c_raw, model.traj.s_raw]
    ids = {id(p) for p in shape_params}
    opt = torch.optim.Adam([{"params": [p for p in model.parameters() if id(p) not in ids], "lr": cfg.lr},
                            {"params": shape_params, "lr": cfg.lr * cfg.shape_lr_mult}])
    N, G = data.n_cells, data.n_genes
    steps_per_epoch = max(1, int(np.ceil(N / cfg.batch_size)))
    total = steps_per_epoch * cfg.epochs
    warm = max(1, int(cfg.kl_warmup * total))
    prior_logsd_tau = float(np.log(cfg.tau_prior_sd))
    hist, step, t0 = [], 0, time.time()
    for ep in range(cfg.epochs):
        perm = rng.permutation(N)
        acc = {"loss": 0.0, "recon": 0.0, "kl_z": 0.0, "stage": 0.0, "adv": 0.0}
        for b in range(steps_per_epoch):
            rows = np.sort(perm[b * cfg.batch_size:(b + 1) * cfg.batch_size])
            if len(rows) == 0:
                continue
            ramp = min(1.0, (step + 1) / warm)
            model.traj.freeze_hyper = step < int(cfg.hyper_freeze * total)
            x = T.x(rows)
            ct, bt, dn, qc = T.ct[rows], T.bt[rows], T.donor[rows], T.qc[rows]
            # donors: set encoder on a fresh sample of every donor's cells
            srows = T.donor_sample(cfg.set_cells, rng)
            qm, qls = model.encode_donors(T.x(srows), T.ct[srows], T.bt[srows], T.dfeat)
            u = qm + torch.exp(qls) * torch.randn_like(qm)
            tau = torch.sigmoid(u)
            kl_tau = _kl_normal(qm, qls, torch.zeros_like(qm), torch.full_like(qm, prior_logsd_tau)).sum(1)
            stage_ll = model.stage_loglik(tau, T.ords, T.conts)
            # cells
            mu, logsd = model.encode(x, ct, bt)
            z = mu + torch.exp(logsd) * torch.randn_like(mu)
            eta = model.decode_eta(z, ct, bt, qc, dn, tau[dn])
            lib = x.sum(1).clamp_min(1.0)
            log_mu = F.log_softmax(eta, 1) + torch.log(lib)[:, None]
            recon = -model.nb_logprob(x, log_mu, model.log_theta(ct)).sum(1)
            kl_z = _kl_normal(mu, logsd, model.prior_mu[ct], model.prior_logsd[ct]).sum(1)
            pred = model.adv(GradReverse.apply(z, ramp * cfg.adv_weight))
            adv = ((pred - qm[dn].detach()) ** 2).sum(1).mean()
            stage_term = (-stage_ll + kl_tau).mean()
            loss = ((recon + ramp * kl_z).mean() + cfg.stage_weight * G * stage_term + adv
                    + model.global_penalty() / N)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            step += 1
            for k, v in (("loss", loss), ("recon", recon.mean()), ("kl_z", kl_z.mean()), ("stage", stage_term),
                         ("adv", adv)):
                acc[k] += float(v.detach()) / steps_per_epoch
        acc["epoch"] = ep + 1
        acc["time_s"] = time.time() - t0
        hist.append(acc)
        if log and ((ep + 1) % log_every == 0 or ep == cfg.epochs - 1):
            log(f"epoch {ep + 1:3d}/{cfg.epochs}  loss {acc['loss']:.1f}  recon {acc['recon']:.1f}  "
                f"kl_z {acc['kl_z']:.2f}  stage {acc['stage']:.3f}  adv {acc['adv']:.3f}  ({acc['time_s']:.0f}s)")
        if not np.isfinite(acc["loss"]):
            raise FloatingPointError(f"loss is not finite at epoch {ep + 1}")
    model.traj.freeze_hyper = False
    model.eval()
    return model, pd.DataFrame(hist)


# ====================================================================== post-training outputs
@torch.no_grad()
def donor_tau(model, data, n_draws=20, seed=1):
    """Posterior mean / sd of (tau_A, tau_T) per donor (over cell subsamples and q samples)."""
    dev = next(model.parameters()).device
    T = _Tensors(data, dev, model.cfg)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        srows = T.donor_sample(model.cfg.set_cells, rng)
        qm, qls = model.encode_donors(T.x(srows), T.ct[srows], T.bt[srows], T.dfeat)
        draws.append(torch.sigmoid(qm + torch.exp(qls) * torch.randn_like(qm)).cpu().numpy())
    A = np.stack(draws)                                               # draws x D x 2
    out = pd.DataFrame({"tau_A": A[..., 0].mean(0), "tau_A_sd": A[..., 0].std(0),
                        "tau_T": A[..., 1].mean(0), "tau_T_sd": A[..., 1].std(0)}, index=data.donor_names)
    cols = [n for n, _, _ in model.cfg.ordinal] + [n for n, _ in model.cfg.continuous]
    return out.join(data.donors[[c for c in cols if c in data.donors]])


@torch.no_grad()
def encode_cells(model, data, chunk=4096):
    dev = next(model.parameters()).device
    T = _Tensors(data, dev, model.cfg)
    out = []
    for s in range(0, data.n_cells, chunk):
        rows = np.arange(s, min(s + chunk, data.n_cells))
        mu, _ = model.encode(T.x(rows), T.ct[rows], T.bt[rows])
        out.append(mu.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def type_mean_z(model, data, z=None):
    z = encode_cells(model, data) if z is None else z
    return np.stack([z[data.celltype == k].mean(0) if (data.celltype == k).any() else np.zeros(z.shape[1])
                     for k in range(len(data.celltype_names))]).astype(np.float32)


@torch.no_grad()
def trajectories(model, tau, k, zbar):
    """Change of every gene in cell type k, state zbar, for each tau row (N x 2) -> N x G (natural log)."""
    dev = next(model.parameters()).device
    t = torch.as_tensor(np.asarray(tau, np.float32), device=dev)
    ct = torch.full((len(t),), int(k), dtype=torch.long, device=dev)
    z = torch.as_tensor(np.repeat(np.asarray(zbar, np.float32)[None], len(t), 0), device=dev)
    return model.traj(t, ct, z, sample=False).cpu().numpy()


@torch.no_grad()
def gene_parameters(model, k, zbar, grid_n=101):
    """Cell type k: amplitude per gene x axis (in state zbar), posterior sd, onset (tau where m = 0.5),
    steepness, and the shape curves m on a tau grid (grid_n x G x 2)."""
    tr = model.traj
    dev = next(model.parameters()).device
    zb = torch.as_tensor(np.asarray(zbar, np.float32), device=dev)
    A = (tr.centred_mu()[k] + torch.einsum("gaz,z->ga", tr.V, zb)).cpu().numpy()
    sd = torch.exp(tr.amp_logsd[k]).cpu().numpy()
    grid = torch.linspace(0, 1, grid_n, device=dev)
    m = tr.shape_k(torch.stack([grid, grid], 1), int(k)).cpu().numpy()          # grid x G x 2
    onset = tr.onset(int(k)).cpu().numpy()                                       # G x 2
    return A, sd, onset, m


@torch.no_grad()
def hyperparameters(model):
    """Learned empirical-Bayes quantities: amplitude prior (per axis) and donor-effect sd per type x gene."""
    tr = model.traj
    return {"amp_prior_pi_null": torch.sigmoid(tr.pi_logit).cpu().numpy().tolist(),
            "amp_centre_per_type": tr.centre().cpu().numpy().round(4).tolist(),
            "amp_prior_slab_sd": torch.exp(tr.log_slab).cpu().numpy().tolist(),
            "donor_sd_median_per_type": torch.median(model.re.sigma(), 1).values.cpu().numpy().tolist()}


def save_model(model, data, path, extra=None):
    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg.__dict__, "genes": data.genes,
                "celltype_names": data.celltype_names, "batch_names": data.batch_names,
                "donor_names": data.donor_names, "donor_feat_dim": int(model.tau_head[0].in_features
                                                                         - model.cfg.set_dim),
                "extra": extra or {}}, path)


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ProgVIConfig(**ck["cfg"])
    m = ProgVI(len(ck["genes"]), len(ck["celltype_names"]), len(ck["batch_names"]), len(ck["donor_names"]), cfg,
               ck["donor_feat_dim"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck

"""
ProgVI: donor-aware generative model of gene-expression trajectories along latent disease progression.

  cell encoder        q(z | x, cell type, batch)                         Gaussian, amortised
  conditional prior   p(z | cell type)                                    iVAE-style auxiliary variable
  donor encoder       q(tau_d | set of the donor's cells, stages)        Set Transformer (SAB + PMA) on its own
                                                                          cell embedding + observed stages
                      tau_d = (tau_A, tau_T) in (0,1)^2, logit-normal
  stage links         CONFIGURABLE (cfg.ordinal / cfg.continuous): each ordinal stage ~ ordinal-logit of one axis
                      (ROSMAP: Braak -> tau_T, CERAD (reversed, 0..3) -> tau_A); each continuous measure ~
                      Normal(w . tau + b, s) on its axis (A, T or AT; e.g. sqrt amyloid / tangle burden)
  trajectory head     f_kg(tau, z) = sum_a (a_kga + V_ga . z) * m_kga(tau_a)      (k = cell type)
                      m_kga(t) = [sig(s (t - c)) - sig(-s c)] / [sig(s (1 - c)) - sig(-s c)]
                      -> monotone, m(0) = 0, m(1) = 1, onset parameter c and steepness s per gene x type x axis
                         (s -> 0 gives a straight line; large s a step at c)
                      a_kga ~ spike-and-slab-like scale mixture  pi N(0, 0.02^2) + (1 - pi) N(0, s1^2),
                      pi and s1 learned per axis (empirical Bayes) -> null genes are pulled to 0
  donor effects       u_dkg ~ N(0, sigma_kg^2) with a Gaussian variational posterior and sigma_kg LEARNED
                      per gene x cell type -> donor-to-donor noise goes into u, not into the trajectory
  optional            (off by default and in the paper: ProgVIConfig.use_centre / use_donor_cov)
                      centring of the amplitudes per cell type and axis on the median expressed gene;
                      age, sex and donor quality as decoder covariates
  decoder             eta = base[type] + MLP(z) + batch + qc[type] * qc + cov_d . beta[type]
                            + f(tau, z) + u_d,type
                      x ~ NegBin(lib * softmax(eta), theta[type])
  invariance          adversary predicts tau from z through gradient reversal
"""
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = float(np.log(2 * np.pi))


@dataclass
class ProgVIConfig:
    n_latent: int = 10
    n_hidden: int = 256
    set_dim: int = 64
    set_cells: int = 32            # cells sampled per donor for the donor encoder, every step
    # stage observations: ordinal [name, n_levels, axis] and continuous [name, axis] (axis: "A", "T", "AT")
    ordinal: list = field(default_factory=lambda: [["Braak", 7, "T"], ["CERAD", 4, "A"]])
    continuous: list = field(default_factory=list)
    amp_spike_sd: float = 0.02     # "spike" of the amplitude prior (no change)
    amp_slab_init: float = 0.5     # initial sd of the "slab" (learned)
    amp_pi_init: float = 0.9       # initial prior fraction of genes without change (learned after warm-up)
    expr_cpm_centre: float = 10.0  # genes with >= this CPM in a cell type define its centring median
    use_centre: bool = False       # optional: centre amplitudes per type x axis (off in the paper)
    use_donor_cov: bool = False    # optional: age / sex / donor quality in the decoder (off in the paper)
    slope_init: float = 6.0        # initial steepness of the logistic shape
    shape_lr_mult: float = 1.0     # learning-rate multiplier for onset / steepness parameters
    hyper_freeze: float = 0.0      # fraction of steps with the amplitude prior (pi, slab) frozen
    v_prior_sd: float = 0.1        # prior on cell-state interaction
    re_init_sd: float = 0.2        # initial donor-effect sd (learned per gene x cell type)
    tau_prior_sd: float = 1.6      # prior on logit(tau)
    stage_weight: float = 0.05     # weight of the donor stage likelihood, multiplied by n_genes
    adv_weight: float = 1.0
    kl_warmup: float = 0.3         # fraction of steps for KL / adversary warm-up
    lr: float = 2e-3
    batch_size: int = 1024
    epochs: int = 40
    seed: int = 0


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def mlp(d_in, d_hidden, d_out, n_layers=2):
    layers, d = [], d_in
    for _ in range(n_layers):
        layers += [nn.Linear(d, d_hidden), nn.LayerNorm(d_hidden), nn.GELU()]
        d = d_hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class MAB(nn.Module):
    """Multihead attention block (Set Transformer, Lee et al. 2019)."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, q, k):
        h = self.ln1(q + self.att(q, k, k, need_weights=False)[0])
        return self.ln2(h + self.ff(h))


class SetEncoder(nn.Module):
    """Permutation-invariant summary of a donor's cells: in-projection -> SAB -> PMA (1 seed)."""

    def __init__(self, d_in, d):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.sab = MAB(d)
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.pma = MAB(d)

    def forward(self, x):                      # x: donors x cells x d_in
        h = self.sab(self.inp(x), self.inp(x))
        return self.pma(self.seed.expand(x.shape[0], -1, -1), h).squeeze(1)


class OrdinalLink(nn.Module):
    """P(stage <= k | tau) = sigmoid(c_k - beta * tau), increasing cut-points c_k."""

    def __init__(self, n_levels, beta=8.0):
        super().__init__()
        self.log_beta = nn.Parameter(torch.tensor(float(np.log(beta))))
        step = beta / n_levels
        self.c0 = nn.Parameter(torch.tensor(float(step)))
        self.dc = nn.Parameter(torch.full((n_levels - 2,), float(np.log(np.expm1(step)))))

    def cutpoints(self):
        return torch.cat([self.c0.view(1), self.c0 + torch.cumsum(F.softplus(self.dc) + 1e-3, 0)])

    def log_prob(self, tau, y):                # tau: (D,), y: (D,) long, -1 = missing
        c = self.cutpoints()
        cdf = torch.sigmoid(c[None, :] - torch.exp(self.log_beta) * tau[:, None])
        zeros, ones = torch.zeros_like(cdf[:, :1]), torch.ones_like(cdf[:, :1])
        cdf = torch.cat([zeros, cdf, ones], 1)
        yy = y.clamp_min(0)
        p = cdf.gather(1, (yy + 1)[:, None]).squeeze(1) - cdf.gather(1, yy[:, None]).squeeze(1)
        return torch.where(y >= 0, torch.log(p.clamp_min(1e-8)), torch.zeros_like(p))


class LogisticTrajectory(nn.Module):
    """Cell-type specific monotone trajectories with explicit onset (v2).

    f_kg(tau, z) = sum_a (a_kga + V_ga . z) * m_kga(tau_a)
      m_kga(t)  normalised logistic: m(0) = 0, m(1) = 1, monotone, onset c_kga, steepness s_kga
      a_kga     amplitude = log-scale change from tau_a = 0 to 1 (Gaussian posterior,
                scale-mixture prior with learned weight / slab sd per axis)
      V_ga      within-type cell-state interaction (shared across types)
    """

    def __init__(self, n_types, n_genes, n_latent, slope_init=6.0, amp_init_sd=0.02, spike_sd=0.02,
                 slab_init=0.5, pi_init=0.9):
        super().__init__()
        self.c_raw = nn.Parameter(torch.zeros(n_types, n_genes, 2))
        self.s_raw = nn.Parameter(torch.full((n_types, n_genes, 2), float(np.log(np.expm1(slope_init - 0.5)))))
        self.amp_mu = nn.Parameter(torch.zeros(n_types, n_genes, 2))
        self.amp_logsd = nn.Parameter(torch.full((n_types, n_genes, 2), float(np.log(amp_init_sd))))
        self.V = nn.Parameter(torch.zeros(n_genes, 2, n_latent))
        self.spike_sd = spike_sd
        self.log_slab = nn.Parameter(torch.full((2,), float(np.log(slab_init))))
        self.pi_logit = nn.Parameter(torch.full((2,), float(np.log(pi_init / (1 - pi_init)))))
        self.register_buffer("expr_mask", torch.ones(n_types, n_genes, dtype=torch.bool))
        self.freeze_hyper = False
        self.use_centre = True

    def centre(self):
        """Median amplitude of the expressed genes, per cell type and axis (K x 2)."""
        out = []
        for k in range(self.amp_mu.shape[0]):
            m = self.expr_mask[k]
            a = self.amp_mu[k][m] if bool(m.any()) else self.amp_mu[k]
            out.append(a.median(0).values)
        return torch.stack(out)

    def centred_mu(self):
        if not self.use_centre:
            return self.amp_mu
        return self.amp_mu - self.centre()[:, None, :]

    def onset_slope(self, k=None):
        c_raw, s_raw = (self.c_raw, self.s_raw) if k is None else (self.c_raw[k], self.s_raw[k])
        return torch.sigmoid(c_raw), F.softplus(s_raw) + 0.5

    def shape_k(self, tau, k):                 # tau: (N, 2), one cell type -> (N, G, 2)
        c, s = self.onset_slope(k)                                              # G x 2
        lo = torch.sigmoid(-s * c)
        den = torch.sigmoid(s * (1 - c)) - lo
        num = torch.sigmoid(s[None] * (tau[:, None, :] - c[None])) - lo[None]
        return num / den.clamp_min(1e-6)[None]

    def shape(self, tau, ct):                  # tau: (N, 2), ct: (N,) -> (N, G, 2)
        out = tau.new_empty(tau.shape[0], self.c_raw.shape[1], 2)
        for k in torch.unique(ct).tolist():
            r = ct == k
            out[r] = self.shape_k(tau[r], k)
        return out

    def onset(self, k):
        """tau where m = 0.5 (closed form), G x 2."""
        c, s = self.onset_slope(k)
        lo = torch.sigmoid(-s * c)
        y = lo + 0.5 * (torch.sigmoid(s * (1 - c)) - lo)
        return (c + torch.logit(y.clamp(1e-6, 1 - 1e-6)) / s).clamp(0, 1)

    def amplitude(self, ct, z, sample=True):   # -> (N, G, 2)
        amp = self.centred_mu()[ct]
        if sample:
            amp = amp + torch.exp(self.amp_logsd[ct]) * torch.randn_like(amp)
        return amp + torch.einsum("gaz,nz->nga", self.V, z)

    def forward(self, tau, ct, z, sample=True):
        return (self.amplitude(ct, z, sample) * self.shape(tau, ct)).sum(-1)       # N x G

    def prior_term(self):
        """Monte-Carlo KL(q(a) || mixture prior), one reparameterised sample."""
        sd = torch.exp(self.amp_logsd)
        mu = self.centred_mu()
        a = mu + sd * torch.randn_like(sd)
        log_q = -0.5 * ((a - mu) / sd) ** 2 - self.amp_logsd - 0.5 * LOG2PI
        pl, ls = (self.pi_logit.detach(), self.log_slab.detach()) if self.freeze_hyper else (self.pi_logit, self.log_slab)
        pi = torch.sigmoid(pl)                                                  # per axis
        slab = torch.exp(ls).clamp_min(self.spike_sd * 1.5)

        def lognorm(x, s):
            return -0.5 * (x / s) ** 2 - torch.log(s) - 0.5 * LOG2PI
        spike = torch.as_tensor(self.spike_sd, device=a.device)
        log_p = torch.logsumexp(torch.stack([torch.log(pi) + lognorm(a, spike),
                                             torch.log1p(-pi) + lognorm(a, slab)]), 0)
        hyper = 0.5 * ((self.log_slab - float(np.log(0.5))) ** 2).sum()          # weak N(log 0.5, 1) on slab sd
        return (log_q - log_p).sum() + hyper + 0.5 * (self.c_raw ** 2).sum() / 4.0


class DonorEffects(nn.Module):
    """u_dkg ~ N(0, sigma_kg^2), q(u) = N(mu, sd^2); sigma_kg learned (empirical Bayes)."""

    def __init__(self, n_donors, n_types, n_genes, init_sd=0.2):
        super().__init__()
        self.n_types = n_types
        self.mu = nn.Embedding(n_donors * n_types, n_genes)
        nn.init.zeros_(self.mu.weight)
        self.logsd = nn.Embedding(n_donors * n_types, n_genes)
        nn.init.constant_(self.logsd.weight, float(np.log(init_sd / 4)))
        self.log_sigma = nn.Parameter(torch.full((n_types, n_genes), float(np.log(init_sd))))

    def forward(self, donor, ct, sample=True):
        idx = donor * self.n_types + ct
        u = self.mu(idx)
        if sample:
            u = u + torch.exp(self.logsd(idx).clamp(-8, 2)) * torch.randn_like(u)
        return u

    def kl(self):
        D = self.mu.weight.shape[0] // self.n_types
        mu = self.mu.weight.view(D, self.n_types, -1)
        lsd = self.logsd.weight.clamp(-8, 2).view(D, self.n_types, -1)
        ls = self.log_sigma.clamp(-6, 2)[None]
        return (ls - lsd + (torch.exp(2 * lsd) + mu ** 2) / (2 * torch.exp(2 * ls)) - 0.5).sum()

    def sigma(self):
        return torch.exp(self.log_sigma.clamp(-6, 2))


class ProgVI(nn.Module):
    def __init__(self, n_genes, n_types, n_batches, n_donors, cfg: ProgVIConfig, donor_feat_dim):
        super().__init__()
        self.cfg = cfg
        self.n_genes, self.n_types, self.n_batches, self.n_donors = n_genes, n_types, n_batches, n_donors
        Z, H = cfg.n_latent, cfg.n_hidden
        self.enc = mlp(n_genes + n_types + n_batches, H, 2 * Z)
        self.prior_mu = nn.Parameter(torch.randn(n_types, Z) * 0.5)
        self.prior_logsd = nn.Parameter(torch.zeros(n_types, Z))
        # the donor encoder has its own cell embedding: z must stay free of disease time (adversary below),
        # while the donor summary must carry it
        self.set_cell = mlp(n_genes + n_types, 128, cfg.set_dim, n_layers=1)
        self.set_enc = SetEncoder(cfg.set_dim, cfg.set_dim)
        self.tau_head = mlp(cfg.set_dim + donor_feat_dim, 64, 4, n_layers=1)
        self.ord_links = nn.ModuleList([OrdinalLink(int(n)) for _, n, _ in cfg.ordinal])
        self.ord_axis = [0 if ax == "A" else 1 for _, _, ax in cfg.ordinal]
        nc = len(cfg.continuous)
        mask = torch.tensor([[1.0 if "A" in ax else 0.0, 1.0 if "T" in ax else 0.0] for _, ax in cfg.continuous]
                            ).reshape(nc, 2)
        self.register_buffer("cont_mask", mask)
        self.cont_w = nn.Parameter(torch.zeros(nc, 2))
        self.cont_b = nn.Parameter(torch.zeros(nc))
        self.cont_logsd = nn.Parameter(torch.full((nc,), float(np.log(0.3))))
        self.dec_h = mlp(Z, 128, 128, n_layers=1)
        self.dec_w = nn.Linear(128, n_genes)
        self.base = nn.Embedding(n_types, n_genes)
        self.batch_eff = nn.Embedding(n_batches, n_genes)
        self.qc_coef = nn.Embedding(n_types, n_genes)
        self.re = DonorEffects(n_donors, n_types, n_genes, cfg.re_init_sd)
        self.n_cov = 3                                                        # age, sex, donor quality
        self.register_buffer("donor_cov", torch.zeros(n_donors, self.n_cov))
        self.cov_coef = nn.Parameter(torch.zeros(n_types, self.n_cov, n_genes))
        for e in (self.batch_eff, self.qc_coef):
            nn.init.zeros_(e.weight)
        self.log_theta = nn.Embedding(n_types, n_genes)
        nn.init.constant_(self.log_theta.weight, float(np.log(10.0)))
        self.traj = LogisticTrajectory(n_types, n_genes, Z, cfg.slope_init, spike_sd=cfg.amp_spike_sd,
                                       slab_init=cfg.amp_slab_init, pi_init=cfg.amp_pi_init)
        self.traj.use_centre = cfg.use_centre
        self.adv = mlp(Z, 32, 2, n_layers=1)

    # ------------------------------------------------------------------ encoders
    def encode(self, x, ct, bt):
        lib = x.sum(1, keepdim=True).clamp_min(1.0)
        h = torch.cat([torch.log1p(x / lib * 1e4), F.one_hot(ct, self.n_types).float(),
                       F.one_hot(bt, self.n_batches).float()], 1)
        out = self.enc(h)
        mu, logsd = out.chunk(2, 1)
        return mu, logsd.clamp(-6, 2)

    def encode_donors(self, x, ct, bt, donor_feat):
        """x: (D*S) x G cells grouped by donor (S per donor). Returns q(logit tau) mean, logsd: D x 2."""
        D = donor_feat.shape[0]
        lib = x.sum(1, keepdim=True).clamp_min(1.0)
        e = self.set_cell(torch.cat([torch.log1p(x / lib * 1e4), F.one_hot(ct, self.n_types).float()], 1))
        s = e.view(D, -1, e.shape[1])
        out = self.tau_head(torch.cat([self.set_enc(s), donor_feat], 1))
        m, logsd = out[:, :2], out[:, 2:].clamp(-5, 1)
        return m, logsd

    # ------------------------------------------------------------------ decoder
    def decode_eta(self, z, ct, bt, qc, donor, tau, sample=True, batch_mean=False, use_re=True, use_cov=True):
        eta = self.base(ct) + self.dec_w(self.dec_h(z)) + self.qc_coef(ct) * qc[:, None]
        if use_cov and self.cfg.use_donor_cov:
            eta = eta + torch.einsum("nc,ncg->ng", self.donor_cov[donor], self.cov_coef[ct])
        eta = eta + (self.batch_eff.weight.mean(0)[None] if batch_mean else self.batch_eff(bt))
        eta = eta + self.traj(tau, ct, z, sample=sample)
        if use_re:
            eta = eta + self.re(donor, ct, sample=sample)
        return eta

    @staticmethod
    def nb_logprob(x, log_mu, log_theta):
        theta = torch.exp(log_theta)
        log_theta_mu = torch.logsumexp(torch.stack([log_theta, log_mu]), 0)
        return (torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1)
                + theta * (log_theta - log_theta_mu) + x * (log_mu - log_theta_mu))

    # ------------------------------------------------------------------ donor stage likelihood
    def stage_loglik(self, tau, ords, conts):
        """tau: D x 2; ords: D x n_ord long (-1 = missing); conts: D x n_cont float (NaN = missing, z-scored)."""
        ll = tau.new_zeros(tau.shape[0])
        for j, link in enumerate(self.ord_links):
            ll = ll + link.log_prob(tau[:, self.ord_axis[j]], ords[:, j])
        if conts.shape[1]:
            w = (F.softplus(self.cont_w) + 0.05) * self.cont_mask                  # n_cont x 2, positive
            mean = tau @ w.T + self.cont_b                                       # D x n_cont
            sd = torch.exp(self.cont_logsd)
            ok = torch.isfinite(conts)
            safe = torch.where(ok, conts, mean.detach())
            lc = -0.5 * ((safe - mean) / sd) ** 2 - torch.log(sd) - 0.5 * LOG2PI
            ll = ll + torch.where(ok, lc, torch.zeros_like(lc)).sum(1)
        return ll

    def global_penalty(self):
        """Global KL / prior terms (trajectory amplitudes + shapes, donor effects, nuisance terms)."""
        c = self.cfg
        p = self.traj.prior_term() + self.re.kl()
        p = p + 0.5 * (self.traj.V ** 2).sum() / c.v_prior_sd ** 2
        p = p + 1e-2 * ((self.qc_coef.weight ** 2).sum() + (self.batch_eff.weight ** 2).sum()
                        + (self.cov_coef ** 2).sum())
        return p


def config_dict(cfg):
    return asdict(cfg)

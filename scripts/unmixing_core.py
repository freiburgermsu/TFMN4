"""
unmixing_core - linear-Gaussian "community unmixing" engine shared by the s15 stages.

The model (docs/METHODS.md §12). Each culture-transfer cell (c,t) with a measured community
exponential-phase rate mu_{c,t} (s08) is one equation in the per-variant absolute rates r_i:

    mu_{c,t} = alpha_t + g_c + sum_i f_{c,t,i} * r_i + eps_{c,t}

  f_{c,t,i}  observed read fraction of variant i in that cell (rows sum to 1)
  r_i        = m + u_i, the variant's absolute growth rate [1/h]; m = community level
  alpha_t    per-transfer offset (fixed); zero on average over the reference transfers
  g_c        per-culture (well) effect ~ N(0, tau_c^2)
  u          variant deviations ~ N(0, K):
               'var'          K = tau_e^2 I                         (iid variants)
               'verA','verB'  K += tau_A^2 Z_A Z_A' + tau_B^2 Z_B Z_B'  (allele-additive)
  eps        ~ N(0, kappa * se_{c,t}^2 + sigma0_t^2): s08's slope SE, rescaled by kappa, plus a
             per-transfer noise floor sigma0_t. All are estimated: the 3-reading-window SE of
             s08 is a rough noise proxy (in the WGS run it exceeds the whole between-culture SD
             of mu), so its scale is learned rather than trusted; and the floor is per transfer
             because an iid variant effect adds variance tau^2 * sum_i f_i^2 to a cell -- large
             in a cell dominated by one variant, ~0 in a diverse one -- so with ONE pooled floor,
             extra noise at the late (dominated) transfers would masquerade as variant effects.
             (The pooled floor sigma0 is kept as a sensitivity: noise_comps(d, pooled=True).)

Because every row of f sums to 1, F 1 = 1, so the common level m is the intercept and the
variant deviations only explain variation of mu ACROSS cultures within a transfer (and the
part of the change over transfers that differs between cultures).

Nothing is hand-tuned: every variance (tau_c, tau_e, tau_A, tau_B, kappa, sigma0) is estimated by
restricted maximum likelihood (REML), so the amount of shrinkage of each variant toward the
community level is set by the data (an empirical-Bayes ridge, lambda = noise / tau^2). If the
data hold no composition signal, REML sets tau to 0 and every variant collapses onto m.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize
from scipy import stats

LOG_VAR_BOUNDS = (np.log(1e-10), np.log(1.0))   # variances in (1/h)^2; 1e-10 == "zero"
LOG_KAPPA_BOUNDS = (np.log(1e-4), np.log(100.0))  # 'se' component: multiplier on s08's SE^2
NOISE = ["se", "resid"]                          # pooled noise: kappa * se^2 + sigma0^2
COMPONENTS = ("culture", "verA", "verB", "var", "se", "resid")


def _bounds(c):
    return LOG_KAPPA_BOUNDS if c == "se" else LOG_VAR_BOUNDS


def _start(c, yv, f):
    return np.log(1.0) if c == "se" else np.log(max(yv * f, 1e-8))


@dataclass
class Design:
    """One environment's unmixing problem (all arrays aligned to `cells`)."""
    y: np.ndarray            # (n,) community rate per cell [1/h]
    se2: np.ndarray          # (n,) s08 slope variance per cell
    X: np.ndarray            # (n,p) fixed effects; column 0 = intercept m
    F: np.ndarray            # (n,V) read fractions
    culture: np.ndarray      # (n,) culture index
    ZA: np.ndarray           # (V,nA) verA incidence
    ZB: np.ndarray           # (V,nB) verB incidence
    extra: dict = None       # optional extra random-effect groupings: name -> (n,) labels
    transfer: np.ndarray = None   # (n,) transfer labels: per-transfer noise floors
    G: dict = field(default_factory=dict)   # name -> (n,n) covariance kernel

    def __post_init__(self):
        n = len(self.y)
        self.extra = dict(self.extra or {})
        FA, FB = self.F @ self.ZA, self.F @ self.ZB
        self.FA, self.FB = FA, FB
        self.G = {"culture": _same(self.culture, self.culture), "verA": FA @ FA.T,
                  "verB": FB @ FB.T, "var": self.F @ self.F.T, "se": np.diag(self.se2),
                  "resid": np.eye(n)}
        for name, lab in self.extra.items():
            self.G[name] = _same(lab, lab)
        self.transfer = np.zeros(n, int) if self.transfer is None else np.asarray(self.transfer)
        for t in np.unique(self.transfer):
            self.G[f"resid_T{t}"] = np.diag((self.transfer == t).astype(float))

    def noise_comps(self, pooled=False):
        """kappa * se^2 plus a noise floor per transfer (default) or one pooled floor."""
        if pooled:
            return list(NOISE)
        return ["se"] + [f"resid_T{t}" for t in np.unique(self.transfer)]

    def noise_var(self, var):
        """Per-cell noise variance under fitted variances `var`."""
        v = var.get("se", 0.0) * self.se2 + var.get("resid", 0.0)
        for t in np.unique(self.transfer):
            v = v + var.get(f"resid_T{t}", 0.0) * (self.transfer == t)
        return v

    def groups(self):
        """Grouping random effects (shared by cells with equal labels)."""
        return {"culture": self.culture, **self.extra}

    def subset(self, idx):
        idx = np.asarray(idx)
        X = self.X[idx]
        keep = np.abs(X).sum(axis=0) > 0          # drop fixed effects absent from the subset
        return Design(self.y[idx], self.se2[idx], X[:, keep], self.F[idx], self.culture[idx],
                      self.ZA, self.ZB, extra={k: v[idx] for k, v in self.extra.items()},
                      transfer=self.transfer[idx]), keep

    def with_y(self, y):
        """Same design, new response (simulations)."""
        return Design(y, self.se2, self.X, self.F, self.culture, self.ZA, self.ZB,
                      extra=self.extra, transfer=self.transfer)


def _same(a, b):
    """1 where the group labels match (a block-incidence kernel Z Z')."""
    return (np.asarray(a)[:, None] == np.asarray(b)[None, :]).astype(float)


def _V(d: Design, comps, var):
    V = np.zeros((len(d.y), len(d.y)))
    for c, v in zip(comps, var):
        V = V + v * d.G[c]
    return V


def reml_terms(d: Design, comps, var):
    """REML log-likelihood and the pieces reused by gradients / BLUPs."""
    n, p = d.X.shape
    V = _V(d, comps, var)
    L = np.linalg.cholesky(V)
    Vi = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
    ViX = Vi @ d.X
    XtViX = d.X.T @ ViX
    L2 = np.linalg.cholesky(XtViX)
    Cb = np.linalg.solve(L2.T, np.linalg.solve(L2, np.eye(p)))
    P = Vi - ViX @ Cb @ ViX.T
    beta = Cb @ (ViX.T @ d.y)
    Py = P @ d.y
    ll = -0.5 * (2 * np.log(np.diag(L)).sum() + 2 * np.log(np.diag(L2)).sum()
                 + d.y @ Py + (n - p) * np.log(2 * np.pi))
    return dict(ll=ll, V=V, Vi=Vi, P=P, Py=Py, beta=beta, Cb=Cb, ViX=ViX)


def fit_reml(d: Design, comps, starts=None, fixed=None):
    """Maximize the REML likelihood over log-variances (analytic gradient).
    comps: kernel names (include the NOISE pair). fixed: {name: variance} held constant.
    Returns dict(var={name: variance}, ll, terms)."""
    fixed = fixed or {}
    comps = [c for c in comps if c in d.G]      # e.g. a transfer absent from a LOCO subset
    free = [c for c in comps if c not in fixed]
    allc = list(comps)

    def unpack(phi):
        v = dict(fixed)
        v.update({c: float(np.exp(x)) for c, x in zip(free, phi)})
        return [v[c] for c in allc]

    def negll(phi):
        var = unpack(phi)
        try:
            t = reml_terms(d, allc, var)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros_like(phi)
        P, Py = t["P"], t["Py"]
        g = np.empty(len(free))
        for k, c in enumerate(free):
            Gk = d.G[c]
            dl = -0.5 * (np.sum(P * Gk) - Py @ Gk @ Py)          # d ll / d var_k
            g[k] = dl * np.exp(phi[k])                           # chain rule to log-variance
        return -t["ll"], -g

    if not free:
        var = unpack(np.array([]))
        t = reml_terms(d, allc, var)
        return dict(var=dict(zip(allc, var)), ll=t["ll"], terms=t)
    yv = float(np.var(d.y)) if len(d.y) > 1 else 1e-3
    if starts is None:
        starts = [np.array([_start(c, yv, f) for c in free]) for f in (0.5, 0.1, 0.01)]
    best = None
    for s0 in starts:
        res = minimize(negll, s0, jac=True, method="L-BFGS-B",
                       bounds=[_bounds(c) for c in free],
                       options=dict(maxiter=500, ftol=1e-13, gtol=1e-9))
        if best is None or res.fun < best.fun:
            best = res
    var = unpack(best.x)
    t = reml_terms(d, allc, var)
    return dict(var=dict(zip(allc, var)), ll=t["ll"], terms=t)


def KFt(d: Design, var: dict):
    """K F' (V x n) and diag(K) for the variant-deviation prior."""
    V = d.F.shape[1]
    M = np.zeros((V, len(d.y)))
    dK = np.zeros(V)
    if var.get("var", 0) > 0:
        M += var["var"] * d.F.T
        dK += var["var"]
    if var.get("verA", 0) > 0:
        M += var["verA"] * d.ZA @ d.FA.T
        dK += var["verA"] * d.ZA.sum(axis=1)
    if var.get("verB", 0) > 0:
        M += var["verB"] * d.ZB @ d.FB.T
        dK += var["verB"] * d.ZB.sum(axis=1)
    return M, dK


def variant_posterior(d: Design, fit):
    """Empirical-Bayes posterior (BLUP) of every variant's absolute rate r_i = m + u_i.
    Var(r_hat - r) = Var(m_hat) + PEV(u_i) + 2 Cov(m_hat - m, u_hat_i - u_i), with
    PEV(u) = K - K F' P F K and Cov(beta_hat - beta, u_hat - u) = -Cb X' V^-1 F K."""
    t, var = fit["terms"], fit["var"]
    M, dK = KFt(d, var)
    u = M @ t["Py"]
    pev = dK - np.einsum("ij,ij->i", M @ t["P"], M)
    cross = -(M @ t["ViX"] @ t["Cb"])[:, 0]          # column 0 of X = intercept m
    m, var_m = float(t["beta"][0]), float(t["Cb"][0, 0])
    v_r = np.clip(var_m + pev + 2 * cross, 0, None)
    info = np.where(dK > 0, 1 - np.sqrt(np.clip(pev, 0, None) / np.where(dK > 0, dK, 1)), np.nan)
    return dict(r=m + u, sd=np.sqrt(v_r), u=u, pev=pev, prior_var=dK, info_gain=info,
                m=m, m_se=np.sqrt(var_m))


def allele_posterior(d: Design, fit, side):
    """Posterior of the allele deviations a (side='verA') or b ('verB') [1/h]."""
    t, var = fit["terms"], fit["var"]
    tau2 = var.get(side, 0.0)
    FZ = d.FA if side == "verA" else d.FB
    n_al = FZ.shape[1]
    if tau2 <= 0:
        return np.zeros(n_al), np.zeros(n_al)
    a = tau2 * FZ.T @ t["Py"]
    pev = tau2 - tau2 ** 2 * np.einsum("ij,jk,ki->i", FZ.T, t["P"], FZ)
    return a, np.sqrt(np.clip(pev, 0, None))


def data_only_se(d: Design, fit0):
    """Prior-free resolvability of each variant: the GLS standard error its rate would have
    as a single extra fixed effect in the composition-blind model M0 (offsets + culture
    effect + noise). = 1/sqrt(F_i' P0 F_i); inf when the variant carries no information
    (absent, or at a constant share within every transfer)."""
    P0 = fit0["terms"]["P"]
    info = np.einsum("ji,jk,ki->i", d.F, P0, d.F)
    with np.errstate(divide="ignore"):
        return np.where(info > 1e-12, 1 / np.sqrt(np.clip(info, 1e-300, None)), np.inf)


def lr_pvalue_boundary(lr, k=1):
    """Asymptotic p for testing k variance components = 0 (chi-bar-square, equal-weight
    mixture of chi2_0..chi2_k); k=1 is the familiar 0.5*chi2_1."""
    if lr <= 0:
        return 1.0
    from scipy.special import comb
    w = np.array([comb(k, j) for j in range(k + 1)]) / 2 ** k
    return float(sum(w[j] * stats.chi2.sf(lr, j) for j in range(1, k + 1)))


def predict_heldout(d: Design, train, test, comps, start_fit=None):
    """Fit REML on `train` cells, then predict `test` cells by Gaussian conditioning:
    y_test_hat = X_test beta_hat + C_test,train V_train^-1 (y_train - X_train beta_hat), with
    C = F_test K F_train' + sum over grouping effects of tau_g^2 [same group]. The held-out
    culture's own effect is unknown (prior mean 0); a grouping it shares with training cells
    (e.g. its construct at that transfer) contributes. Returns (pred, mask, fit)."""
    dtr, keep = d.subset(train)
    Xte = d.X[test]
    ok = np.abs(Xte[:, ~keep]).sum(axis=1) == 0      # test cells whose transfer was trained
    fit = fit_reml(dtr, comps)
    t = fit["terms"]
    pred = Xte[:, keep] @ t["beta"]
    M, _ = KFt(dtr, fit["var"])                       # K F_train'  (V x n_train)
    Cte = d.F[test] @ M
    for name, lab in d.groups().items():
        if name in comps and fit["var"].get(name, 0) > 0:
            Cte = Cte + fit["var"][name] * _same(lab[test], lab[train])
    if Cte.any():
        pred = pred + Cte @ (t["Vi"] @ (dtr.y - dtr.X @ t["beta"]))
    return pred, ok, fit


TAU_GRID = np.concatenate([[0.0], np.geomspace(1e-4, 0.5, 60)])   # SD grid [1/h]


def integrated_posterior(d: Design, comps, target="var", grid=TAU_GRID):
    """Variant posterior averaged over the uncertainty in tau = SD of `target`.

    Plugging in the REML tau is over-confident exactly when the data are weak: if REML
    collapses tau toward 0, every variant is reported as m +/- (almost nothing). Here tau
    gets a flat prior on [0, 0.5] 1/h; for each grid value the other variances are profiled
    (REML-maximized) and the conditional posterior computed; the results are mixed with
    weights  profile-likelihood x grid spacing. Returns the mixture mean/SD per variant,
    the tau posterior (grid, weights) and its median / 95% upper quantile."""
    lls, posts = [], []
    for sd in grid:
        f = fit_reml(d, comps, fixed={target: max(sd ** 2, 1e-12)})
        lls.append(f["ll"])
        posts.append(variant_posterior(d, f))
    lls = np.array(lls)
    dx = np.gradient(grid)                               # trapezoid-like spacing weights
    w = np.exp(lls - lls.max()) * dx
    w /= w.sum()
    R = np.array([p["r"] for p in posts])                # (grid, V)
    S = np.array([p["sd"] for p in posts])
    mean = w @ R
    var = w @ (S ** 2 + R ** 2) - mean ** 2
    info = w @ np.nan_to_num(np.array([p["info_gain"] for p in posts]))
    cdf = np.cumsum(w)
    q = lambda p: float(np.interp(p, cdf, grid))
    return dict(r=mean, sd=np.sqrt(np.clip(var, 0, None)), weights=w, grid=grid, ll=lls,
                tau_median=q(0.5), tau_upper95=q(0.95), info_gain=info,
                m=float(w @ np.array([p["m"] for p in posts])))


def profile_upper(d: Design, comps, target="var", level=0.95, grid=None):
    """One-sided upper confidence bound on the SD of component `target` from the profile
    REML likelihood (boundary-corrected: 2*drop = chi2_1 quantile at 2*(1-level))."""
    full = fit_reml(d, comps)
    crit = stats.chi2.ppf(1 - 2 * (1 - level), 1)          # 2.71 for 95% one-sided
    grid = grid if grid is not None else np.concatenate([[0.0], np.geomspace(1e-4, 0.5, 60)])
    prof = []
    for sd in grid:
        f = fit_reml(d, comps, fixed={target: max(sd ** 2, 1e-12)})
        prof.append(f["ll"])
    prof = np.array(prof)
    drop = 2 * (max(full["ll"], prof.max()) - prof)
    sd_hat = np.sqrt(full["var"].get(target, 0))
    above = np.where((grid > sd_hat) & (drop > crit))[0]
    if not len(above):
        return np.inf, grid, drop
    j = above[0]
    if j == 0:
        return float(grid[0]), grid, drop
    # linear interpolation of the crossing
    x0, x1, y0, y1 = grid[j - 1], grid[j], drop[j - 1], drop[j]
    return float(x0 + (crit - y0) * (x1 - x0) / (y1 - y0)), grid, drop

"""
s15b - Power of community unmixing: could these community data detect the variant rate
differences that the read trajectories imply, and how precise would the community growth
measurement have to be?

Simulation on the REAL design of this environment (its cells, compositions, transfer
offsets, culture effects and noise as fitted by the composition-blind model M0 in s15):

    mu* = X beta_M0 + F u_true + lambda * (g* + eps*)
    u_true  = s09b count-derived relative rates (beta_pooled / tau_exp) -- the variant
              differences the trajectories say exist (missing -> 0, i.e. community mean)
    g*, eps* drawn from M0's fitted culture and noise variances; lambda scales them
              (1 = today's measurement noise; 0.1 = a 10x more precise community rate)

For each lambda, fit M0 and M1 by REML and record whether the composition term is detected
(chi-bar-square LR test, p < 0.05), tau_hat, and how well the unmixed deviations recover
u_true on the dominant variants (max frequency >= 0.10 in some cell).

Two configurations: 'with_culture_effect' (the s15 primary models; a per-well effect can
absorb the signal of a variant that dominates only one culture, so power is limited even
without noise) and 'without_culture_effect' (no well effect in either the truth or the
models: the most favourable case for unmixing).

Two truths (column `truth`): 'counts' = the s09b trajectory-only rates (no OD enters them,
so they are the fair truth for testing what OD can add), and 's12' = the s12 global rates
(primary configuration only). The s12 rates spread 2-45x wider than the count-derived ones; if their
differences would be readily detected yet the forward check with them fails (s15), the
community data reject the s12 spread rather than merely failing to confirm it.

Output (C.OUT): community_unmixing_power.csv
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
import config as C
import unmixing_core as U
import s15_community_unmixing as S

NOISE_MULTIPLIERS = (1.0, 0.5, 0.25, 0.1, 0.05)
N_SIM = 100
DOMINANT_FREQ = 0.10
ALPHA = 0.05


CONFIGS = {"with_culture_effect": lambda d: (S.models(d)["M0_composition_blind"],
                                            S.models(d)["M1_iid_variants"]),
           "without_culture_effect": lambda d: (d.noise_comps(), ["var"] + d.noise_comps())}


def _one(d, base, v0, u_true, lam, dom, m0, m1, seed):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, np.sqrt(v0.get("culture", 0.0)), int(d.culture.max()) + 1)
    eps = rng.normal(0, np.sqrt(d.noise_var(v0)))
    y = base + d.F @ u_true + lam * (g[d.culture] + eps)
    ds = d.with_y(y)
    f0, f1 = U.fit_reml(ds, m0), U.fit_reml(ds, m1)
    lr = max(2 * (f1["ll"] - f0["ll"]), 0.0)
    u_hat = U.variant_posterior(ds, f1)["u"]
    rc = 0.0
    if np.std(u_hat[dom]) > 1e-12:
        rc = float(stats.pearsonr(u_hat[dom], u_true[dom])[0])
    return U.lr_pvalue_boundary(lr, 1) < ALPHA, float(np.sqrt(f1["var"]["var"])), rc


def simulate(d, u_true, dom, cfg, seed0, n_sim, truth, true_sd, comp_sd):
    """Detection / recovery at every noise multiplier for one truth and model configuration."""
    m0, m1 = CONFIGS[cfg](d)
    f0 = U.fit_reml(d, m0)                       # nuisance truth from the composition-blind fit
    v0, base = f0["var"], d.X @ f0["terms"]["beta"]
    noise_sd = float(np.sqrt(np.median(d.noise_var(v0)) + v0.get("culture", 0.0)))
    rows = []
    for k, lam in enumerate(NOISE_MULTIPLIERS):
        res = Parallel(n_jobs=S.N_JOBS)(delayed(_one)(d, base, v0, u_true, lam, dom, m0, m1,
                                                      seed0 + 1000 * k + i) for i in range(n_sim))
        det, tau, rc = map(np.array, zip(*res))
        rows.append(dict(
            truth=truth, config=cfg, noise_multiplier=lam, noise_sd_per_cell=round(lam * noise_sd, 4),
            n_sim=n_sim, detection_rate=round(float(det.mean()), 3),
            median_tau_hat=round(float(np.median(tau)), 4),
            true_sd_variant_rates=round(true_sd, 4), true_sd_composition_term=round(comp_sd, 4),
            n_dominant_variants=int(dom.sum()),
            median_recovery_corr_dominant=round(float(np.median(rc)), 3),
            frac_recovery_corr_positive=round(float(np.mean(rc > 0)), 3)))
    return rows


def main(n_sim=N_SIM):
    d4, bulk, tau_exp, variants, alle = S.load_inputs()
    d, meta = S.build_design(d4, bulk, variants, alle)
    if S.n_wells(meta) < S.MIN_CULTURES:
        print(f"[s15b] {C.DATASET}: too few cultures for unmixing; skipped.")
        return None
    ind = d.F.sum(axis=0) > 0
    w = d.F.sum(axis=0)
    dom = d.F.max(axis=0) >= DOMINANT_FREQ

    def centred(x):
        x = np.nan_to_num(x)
        return np.where(ind, x - np.average(x[ind], weights=w[ind]), 0.0)

    pool = pd.read_csv(C.OUT / "variant_pooled.csv").set_index("Candidate")["beta_pooled_per_cycle"]
    g12 = pd.read_csv(C.OUT / "global_variant_growth_rates.csv").set_index("Candidate")["r_global_per_h"]
    truths = {"counts": (centred(pool.reindex(variants).to_numpy(float) / tau_exp), list(CONFIGS), 0),
              "s12": (centred(g12.reindex(variants).to_numpy(float)), ["with_culture_effect"], 50000)}
    rows = []
    for truth, (u_true, cfgs, seed0) in truths.items():
        true_sd = float(np.sqrt(np.average(u_true[ind] ** 2, weights=w[ind])))
        comp_sd = float(np.std(d.F @ u_true, ddof=1))
        for cfg in cfgs:
            rows += simulate(d, u_true, dom, cfg, seed0, n_sim, truth, true_sd, comp_sd)
    out = pd.DataFrame(rows)
    out.to_csv(C.OUT / "community_unmixing_power.csv", index=False)
    for tr, g in out.groupby("truth", sort=False):
        print(f"[s15b] truth = {tr} rates: SD {g.true_sd_variant_rates.iloc[0]:.4f}/h over variants, "
              f"composition term SD {g.true_sd_composition_term.iloc[0]:.4f}/h across cells; today's "
              f"noise SD {g.noise_sd_per_cell.iloc[0]:.4f}/h per cell (incl. culture effect)")
    for r in out.itertuples():
        print(f"        {r.truth:6s} {r.config:23s} noise x{r.noise_multiplier:<4}: detect {r.detection_rate:.2f}, "
              f"tau_hat {r.median_tau_hat:.3f}, recovery r {r.median_recovery_corr_dominant:+.2f} "
              f"({r.n_dominant_variants} dominant variants)")
    print("[s15b] wrote community_unmixing_power.csv")
    return out


if __name__ == "__main__":
    main()

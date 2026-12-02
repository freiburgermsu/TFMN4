"""
s15 - COMPLEMENTARY community unmixing: per-variant absolute growth rates from community data.

Question: is a culture's measured community growth rate the abundance-weighted sum of its
variants' growth rates, and if so, can each variant's (absolute) rate be recovered from the
community data alone -- instead of from how its relative frequency changes (s03/s09/s12)?

Every culture-transfer cell with a reliable s08 exponential-phase rate mu_{c,t} is one
equation (the replicator identity mu = sum_i f_i r_i, which s08 cites):

    mu_{c,t} = alpha_t + g_c + sum_i f_{c,t,i} r_i + eps          (unmixing_core.py)

The only inputs are the per-cell community rate (OD) and the per-cell composition (reads).
Unlike s12, no frequency TRAJECTORY enters: the rates are recovered from how community
growth differs between communities of different make-up. All regularization is estimated
from the data (REML), so no weight is hand-set; see METHODS §12 for the derivation.

Design decisions (stated, each checked by a sensitivity row in the summary):
  * per-transfer offsets alpha_t are fixed effects: cycle-level effects that are not
    compositional (TFMN7's slow first cycle, plate/medium batches) are absorbed instead of
    being blamed on whichever variants dominate that cycle. The absolute level m is pinned
    by the repo's reference transfers (RELIABLE_OD_TRANSFERS: offsets average 0 there).
    -> sensitivity 'identity_reference_only' fits the literal identity (no offsets, no
       culture effect) on the reference transfers alone.
  * every s08-reliable cell at a sequenced transfer is used (not only the reference ones):
    the offsets make early slow cycles harmless and every between-culture contrast counts.
  * composition = the cell's own end-of-cycle (harvest) read fractions, available for every
    cell. -> sensitivity 'inoculum_composition' uses the previous transfer's fractions
       (the inoculum of that cycle) where that transfer was sequenced.
  * a per-culture (well) effect g_c, estimated by REML, keeps a persistent well effect from
    being credited to that well's dominant variant. -> sensitivity 'no_culture_effect'.

Models compared on the same cells: M0 composition-blind (offsets + culture + noise),
M1 iid variant effects, M2 allele-additive variant effects (verA + verB + residual).
Evidence that composition explains community growth: REML likelihood ratio vs M0
(asymptotic chi-bar-square and parametric-bootstrap p) and leave-one-culture-out (LOCO)
prediction of held-out cultures' mu from their composition.

Forward check (answers the question directly with rates obtained WITHOUT the OD data):
the count-derived relative rates (s09b beta_pooled / tau_exp) weighted by each cell's
composition should predict the within-transfer differences in mu with slope 1.

Outputs (C.OUT):
  community_unmixing_rates.csv         per variant: unmixed absolute rate +/- SD, leverage,
                                       resolvability, s12 / count-derived rates alongside
  community_unmixing_alleles.csv       per allele (M2): community-derived allele deviation
  community_unmixing_cells.csv         per cell: mu, composition summary, forward-check and
                                       fitted / held-out predictions
  community_unmixing_summary.csv       per model and sensitivity: variances, LR tests, LOCO
  community_unmixing_forward.csv       forward check: slope of mu on composition-weighted rates
  community_unmixing_signal_budget.csv per transfer: composition-driven vs observed spread
  community_unmixing_concordance.csv   unmixed rates vs s12 / count-derived rates
  intermediate/s15_tau_posterior.csv   profile likelihood + posterior weights of tau (M1)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")       # tiny matrices: threads only add overhead
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
import config as C
import unmixing_core as U

MIN_CULTURES = 3          # below this there is no between-culture contrast to unmix
SE_RESOLVABLE = 0.05      # 1/h: data-only SE at or below which a variant's rate is resolvable
N_BOOT = 200              # parametric-bootstrap replicates for the LR tests
LOCO_TIE = 0.01           # relative change in a culture's held-out MSE that counts as better/worse
N_JOBS = int(os.environ.get("TFMN4_S15_JOBS", "8"))


def models(d, pooled=False):
    """The three nested models on design d (noise: kappa*se^2 + per-transfer floors)."""
    nz = d.noise_comps(pooled)
    return {"M0_composition_blind": ["culture"] + nz,
            "M1_iid_variants": ["culture", "var"] + nz,
            "M2_allele_additive": ["culture", "verA", "verB", "var"] + nz}


# ---------------------------------------------------------------------------
# data -> design
# ---------------------------------------------------------------------------
def load_inputs():
    d4 = pd.read_csv(C.INTER / "barcode_4transfer_long.csv")
    bulk = pd.read_csv(C.INTER / "od_bulk_rate.csv")
    ref_mask = bulk.reliable & bulk.transfer.isin(list(C.RELIABLE_OD_TRANSFERS))
    tau_exp = float(bulk.loc[ref_mask, "tau_exp_h"].median())     # s10/s11 convention
    variants = sorted(d4["Candidate"].unique())
    alle = d4.drop_duplicates("Candidate").set_index("Candidate")[["verA", "verB"]].loc[variants]
    return d4, bulk, tau_exp, variants, alle


def n_wells(meta):
    """Independent cultures = distinct plate wells (the B4-only amplicon datasets present one
    well as three primer-set 'samples' sharing one OD curve)."""
    wm = pd.read_csv(C.INTER / "sample_well_map.csv").drop_duplicates("Sample")
    wells = wm.set_index("Sample")["Microtiter_plate_well"].astype(str)
    return int(wells.reindex(meta["cells"].Sample.unique()).nunique())


def fixed_effects(tr, ref):
    """Intercept m + per-transfer offsets; the reference transfers' offsets average 0."""
    T = sorted(set(tr))
    R = [t for t in ref if t in T] or [max(T)]
    cols, names = [np.ones(len(tr))], ["m"]
    for t in T:
        if t not in R:
            cols.append((tr == t).astype(float)); names.append(f"alpha_T{t}")
    for t in R[:-1]:
        cols.append((tr == t).astype(float) - (tr == R[-1]).astype(float))
        names.append(f"alpha_T{t}_minus_T{R[-1]}")
    return np.column_stack(cols), names, R


def build_design(d4, bulk, variants, alle, composition="harvest", cells_filter=None,
                 offsets=True):
    """cells = s08-reliable (culture, sequenced transfer); F from that cell's reads
    ('harvest') or from the previous transfer's reads ('inoculum', only where sequenced)."""
    freq = d4.pivot_table(index=["Sample", "Transfer"], columns="Candidate", values="freq",
                          aggfunc="sum", fill_value=0.0).reindex(columns=variants, fill_value=0.0)
    cells = bulk[bulk.reliable & bulk.transfer.isin(list(C.TRANSFERS))].copy()
    cells["comp_transfer"] = cells.transfer - (1 if composition == "inoculum" else 0)
    have = set(freq.index)
    cells = cells[[(s, t) in have for s, t in zip(cells.Sample, cells.comp_transfer)]]
    if cells_filter is not None:
        cells = cells[cells_filter(cells)]
    if cells.empty:
        return None, dict(composition=composition)
    cells = cells.sort_values(["Sample", "transfer"]).reset_index(drop=True)
    F = freq.loc[list(zip(cells.Sample, cells.comp_transfer))].to_numpy(float)
    F = F / F.sum(axis=1, keepdims=True)
    tr = cells.transfer.to_numpy()
    if offsets:
        X, xnames, R = fixed_effects(tr, C.RELIABLE_OD_TRANSFERS)
    else:
        X, xnames, R = np.ones((len(cells), 1)), ["m"], sorted(set(tr))
    cult_names, cult = np.unique(cells.Sample.to_numpy(), return_inverse=True)
    a_lv, a_idx = np.unique(alle["verA"].to_numpy(), return_inverse=True)
    b_lv, b_idx = np.unique(alle["verB"].to_numpy(), return_inverse=True)
    ZA = np.zeros((len(variants), len(a_lv))); ZA[np.arange(len(variants)), a_idx] = 1
    ZB = np.zeros((len(variants), len(b_lv))); ZB[np.arange(len(variants)), b_idx] = 1
    se2 = np.nan_to_num(cells.mu_se.to_numpy(float) ** 2, nan=np.nanmedian(cells.mu_se) ** 2)
    # construct (library / sub-library) x transfer grouping, for the confound sensitivity:
    # replicate cultures of one construct share variants AND sit in one plate column
    wm = pd.read_csv(C.INTER / "sample_well_map.csv").drop_duplicates("Sample").set_index("Sample")
    cons = cells.Sample.map(wm["DNA_construct"]).astype(str)
    _, ct = np.unique((cons + "|T" + cells.transfer.astype(str)).to_numpy(), return_inverse=True)
    d = U.Design(cells.mu_bulk_per_h.to_numpy(float), se2, X, F, cult, ZA, ZB,
                 extra={"construct_transfer": ct}, transfer=tr)
    meta = dict(cells=cells, xnames=xnames, ref=R, alleles_A=a_lv, alleles_B=b_lv,
                cultures=cult_names, composition=composition, n_constructs=int(cons.nunique()))
    return d, meta


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------
def _simulate_m0(d, fit0, rng):
    v = fit0["var"]
    g = rng.normal(0, np.sqrt(v["culture"]), int(d.culture.max()) + 1) if "culture" in v else 0
    eps = rng.normal(0, np.sqrt(d.noise_var(v)))
    y = d.X @ fit0["terms"]["beta"] + (g[d.culture] if np.ndim(g) else 0) + eps
    return d.with_y(y)


def _boot_one(d, fit0, comps0, alts, seed):
    rng = np.random.default_rng(seed)
    ds = _simulate_m0(d, fit0, rng)
    l0 = U.fit_reml(ds, comps0)["ll"]
    return [max(2 * (U.fit_reml(ds, c)["ll"] - l0), 0.0) for c in alts]


def loco(d, comps_list):
    """Leave-one-culture-out predictions of every cell for each model."""
    n = len(d.y)
    preds = {k: np.full(n, np.nan) for k in comps_list}
    for c in np.unique(d.culture):
        test = np.where(d.culture == c)[0]
        train = np.where(d.culture != c)[0]
        if len(np.unique(d.culture[train])) < 2:
            continue
        for k, comps in comps_list.items():
            p, ok, _ = U.predict_heldout(d, train, test, comps)
            preds[k][test[ok]] = p[ok]
    return preds


def loco_scores(d, preds, null_key):
    out = {}
    base = preds[null_key]
    for k, p in preds.items():
        ok = np.isfinite(p) & np.isfinite(base)
        mse, mse0 = np.mean((d.y[ok] - p[ok]) ** 2), np.mean((d.y[ok] - base[ok]) ** 2)
        better = worse = 0
        for c in np.unique(d.culture[ok]):
            mc = ok & (d.culture == c)
            e, e0 = np.mean((d.y[mc] - p[mc]) ** 2), np.mean((d.y[mc] - base[mc]) ** 2)
            better += e < e0 * (1 - LOCO_TIE)       # a culture counts only if its held-out
            worse += e > e0 * (1 + LOCO_TIE)        # error moves by more than 1%
        out[k] = dict(loco_rmse=float(np.sqrt(mse)), loco_skill_vs_M0=float(1 - mse / mse0),
                      loco_cultures_better=int(better), loco_cultures_worse=int(worse),
                      loco_n_cultures=len(np.unique(d.culture[ok])), loco_n_cells=int(ok.sum()))
    return out


def variance_decomposition(x, transfer, culture):
    """Where a per-cell composition term varies: between transfers (absorbed by the offsets),
    between cultures after that (confounded with a well effect when the variant is
    culture-specific), and within a culture over time (the cleanest unmixing signal).
    Sequential sums of squares; fractions of the total."""
    x = np.asarray(x, float)
    ss = np.sum((x - x.mean()) ** 2)
    if ss <= 0:
        return dict(frac_between_transfer=np.nan, frac_between_culture=np.nan,
                    frac_within_culture=np.nan)
    r1 = x - pd.Series(x).groupby(transfer).transform("mean").to_numpy()
    r2 = r1 - pd.Series(r1).groupby(culture).transform("mean").to_numpy()
    return dict(frac_between_transfer=round(float(1 - np.sum(r1 ** 2) / ss), 3),
                frac_between_culture=round(float((np.sum(r1 ** 2) - np.sum(r2 ** 2)) / ss), 3),
                frac_within_culture=round(float(np.sum(r2 ** 2) / ss), 3))


def fitted(d, fit):
    """In-sample fitted values (fixed + culture + composition BLUPs) = y - R P y."""
    return d.y - d.noise_var(fit["var"]) * fit["terms"]["Py"]


def fit_models(d, models, n_boot, seed=0):
    """REML fit of each model + LR vs the first (null) model with asymptotic and
    parametric-bootstrap p-values."""
    keys = list(models)
    fits = {k: U.fit_reml(d, models[k]) for k in keys}
    null = keys[0]
    alts = keys[1:]
    lr = {k: max(2 * (fits[k]["ll"] - fits[null]["ll"]), 0.0) for k in alts}
    boot = np.array(Parallel(n_jobs=N_JOBS)(
        delayed(_boot_one)(d, fits[null], models[null], [models[k] for k in alts], seed + b)
        for b in range(n_boot))) if n_boot else np.empty((0, len(alts)))
    p_boot = {k: float((1 + np.sum(boot[:, j] >= lr[k] - 1e-9)) / (1 + len(boot)))
              if n_boot else np.nan for j, k in enumerate(alts)}
    n_extra = {k: len(models[k]) - len(models[null]) for k in alts}
    p_asym = {k: U.lr_pvalue_boundary(lr[k], n_extra[k]) for k in alts}
    return fits, lr, p_boot, p_asym


def summary_row(label, d, meta, fit, null_fit=None, lr=np.nan, p_asym=np.nan, p_boot=np.nan,
                n_var_params=0):
    v = fit["var"]
    t = fit["terms"]
    row = dict(model=label, composition=meta["composition"], n_cells=len(d.y),
               n_cultures=len(np.unique(d.culture)),
               transfers=";".join(map(str, sorted(set(meta["cells"].transfer)))),
               reference_transfers=";".join(map(str, meta["ref"])),
               n_variants_in_design=int((d.F.sum(axis=0) > 0).sum()),
               m_hat_per_h=round(float(t["beta"][0]), 4),
               m_se=round(float(np.sqrt(t["Cb"][0, 0])), 4))
    for c in ("culture", "verA", "verB", "var"):
        row[f"sd_{c}"] = round(float(np.sqrt(v[c])), 4) if c in v else np.nan
    row["se_scale"] = round(float(np.sqrt(v["se"])), 3) if "se" in v else np.nan   # sqrt(kappa)
    row["sd_noise_floor"] = (f"pooled:{np.sqrt(v['resid']):.4f}" if "resid" in v else
                             ";".join(f"{k[6:]}:{np.sqrt(x):.4f}" for k, x in v.items()
                                      if k.startswith("resid_T")))
    row.update(reml_loglik=round(float(fit["ll"]), 3), n_variance_params=len(v),
               reml_aic=round(float(-2 * fit["ll"] + 2 * len(v)), 3),
               lr_vs_M0=round(float(lr), 3) if np.isfinite(lr) else np.nan,
               p_asymptotic=p_asym, p_bootstrap=p_boot)
    if null_fit is not None:
        e1, e0 = d.y - fitted(d, fit), d.y - fitted(d, null_fit)
        row["insample_r2_gain_vs_M0"] = round(float(1 - np.sum(e1 ** 2) / np.sum(e0 ** 2)), 4)
    return row


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(n_boot=N_BOOT):
    d4, bulk, tau_exp, variants, alle = load_inputs()
    d, meta = build_design(d4, bulk, variants, alle)
    n_cult = n_wells(meta)
    if n_cult < MIN_CULTURES:
        print(f"[s15] {C.DATASET}: only {n_cult} independent culture(s) (wells) with a reliable community rate -> "
              f"nothing to unmix (needs >= {MIN_CULTURES}); skipped.")
        return None
    cells = meta["cells"]
    print(f"[s15] {len(d.y)} cells ({n_cult} cultures x transfers "
          f"{sorted(set(cells.transfer))}; reference {meta['ref']}), "
          f"{int((d.F.sum(0) > 0).sum())} variants in the design, tau_exp={tau_exp:.1f} h")

    # ---- models, LR tests, LOCO --------------------------------------------
    MODELS = models(d)
    M0, M1 = MODELS["M0_composition_blind"], MODELS["M1_iid_variants"]
    fits, lr, p_boot, p_asym = fit_models(d, MODELS, n_boot)
    preds = loco(d, MODELS)
    cv = loco_scores(d, preds, "M0_composition_blind")
    rows = []
    for k in MODELS:
        rows.append(summary_row(k, d, meta, fits[k], fits["M0_composition_blind"],
                                lr.get(k, np.nan), p_asym.get(k, np.nan), p_boot.get(k, np.nan)))
        rows[-1].update(cv[k])

    # ---- headline variant rates: M1 integrated over tau; M2 + plug-in alongside ----
    ip = U.integrated_posterior(d, M1)
    ub_prof, grid, drop = U.profile_upper(d, M1)
    rows[1].update(tau_var_posterior_median=round(ip["tau_median"], 4),
                   tau_var_upper95_bayes=round(ip["tau_upper95"], 4),
                   tau_var_upper95_profile=round(ub_prof, 4))
    pd.DataFrame(dict(tau_sd=grid, profile_reml_loglik=ip["ll"], posterior_weight=ip["weights"],
                      lr_drop=drop)).to_csv(C.INTER / "s15_tau_posterior.csv", index=False)
    post1 = U.variant_posterior(d, fits["M1_iid_variants"])
    post2 = U.variant_posterior(d, fits["M2_allele_additive"])
    se_do = U.data_only_se(d, fits["M0_composition_blind"])

    # ---- sensitivities (M1 vs M0 on altered designs) --------------------------
    # each entry: design, and (M0, M1) as a function of that design
    blind = lambda x: x.noise_comps()
    sens = {
        "pooled_noise_floor": dict(design=(d, meta), mods=lambda x: (
            models(x, pooled=True)["M0_composition_blind"], models(x, pooled=True)["M1_iid_variants"])),
        "no_culture_effect": dict(design=(d, meta), mods=lambda x: (blind(x), ["var"] + blind(x))),
        "inoculum_composition": dict(design=build_design(d4, bulk, variants, alle, "inoculum"),
                                     mods=lambda x: (models(x)["M0_composition_blind"],
                                                     models(x)["M1_iid_variants"])),
        "identity_reference_only": dict(
            design=build_design(d4, bulk, variants, alle, offsets=False,
                                cells_filter=lambda c: c.transfer.isin(list(C.RELIABLE_OD_TRANSFERS))),
            mods=lambda x: (blind(x), ["var"] + blind(x))),
        # a construct x transfer effect absorbs any construct- or plate-column-level shift at a
        # transfer, so composition must explain differences between replicate cultures of one
        # construct (TFMN7 4MXB: sub-libraries 4/5/9 run fast at T3/T4 only)
        "construct_by_transfer_effect": dict(design=(d, meta), mods=lambda x: (
            M0 + ["construct_transfer"], M1 + ["construct_transfer"])),
    }
    resolv = se_do <= SE_RESOLVABLE
    for name, s in sens.items():
        ds, ms = s["design"]
        if ds is None or len(ds.y) < 4 or len(np.unique(ds.culture)) < MIN_CULTURES:
            rows.append(dict(model=f"sensitivity:{name}", composition=ms["composition"],
                             n_cells=0 if ds is None else len(ds.y), note="too few cells"))
            continue
        if name == "construct_by_transfer_effect" and ms["n_constructs"] == len(np.unique(ds.culture)):
            rows.append(dict(model=f"sensitivity:{name}", composition=ms["composition"],
                             n_cells=len(ds.y), note="one culture per construct: same as culture effect"))
            continue
        m0s, m1s = s["mods"](ds)
        mods = {"M0": m0s, "M1": m1s}
        f, l, pb, pa = fit_models(ds, mods, n_boot=0)
        r = summary_row(f"sensitivity:{name}", ds, ms, f["M1"], f["M0"], l["M1"], pa["M1"])
        if "construct_transfer" in m1s:
            r["sd_construct_transfer"] = round(float(np.sqrt(f["M1"]["var"]["construct_transfer"])), 4)
            r["sd_construct_transfer_M0"] = round(float(np.sqrt(f["M0"]["var"]["construct_transfer"])), 4)
        r.update({k: v for k, v in loco_scores(ds, loco(ds, mods), "M0")["M1"].items()})
        ps = U.integrated_posterior(ds, m1s)
        r["tau_var_upper95_bayes"] = round(ps["tau_upper95"], 4)
        both = resolv & np.isfinite(ps["r"])
        if both.sum() >= 5:
            r["spearman_vs_primary_resolvable"] = round(float(stats.spearmanr(ps["r"][both], ip["r"][both]).statistic), 3)
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(C.OUT / "community_unmixing_summary.csv", index=False)

    # ---- forward check: composition-weighted rates obtained without OD -------
    pool = pd.read_csv(C.OUT / "variant_pooled.csv").set_index("Candidate")["beta_pooled_per_cycle"]
    g12 = pd.read_csv(C.OUT / "global_variant_growth_rates.csv").set_index("Candidate")["r_global_per_h"]
    counts_rel = pool.reindex(variants).to_numpy(float) / tau_exp       # 1/h, relative
    r12 = g12.reindex(variants).to_numpy(float)
    has_b = np.isfinite(counts_rel)
    pred_counts = d.F @ np.nan_to_num(counts_rel)
    cover_counts = d.F @ has_b.astype(float)
    pred_s12 = d.F @ np.nan_to_num(r12, nan=np.nanmedian(r12))
    t0 = fits["M0_composition_blind"]["terms"]
    fwd = []
    for name, x, note in (("counts_only_beta_pooled_over_tau_exp", pred_counts,
                           "s09b relative rates from read trajectories only (no OD)"),
                          ("s12_global_rate", pred_s12,
                           "s12 rates (fit WITH the OD anchor: partly circular)")):
        Xa = np.column_stack([d.X, x])
        A = Xa.T @ t0["Vi"] @ Xa
        cov = np.linalg.inv(A)
        b = cov @ Xa.T @ t0["Vi"] @ d.y
        k, k_se = float(b[-1]), float(np.sqrt(cov[-1, -1]))
        # within-transfer Pearson of the demeaned pairs
        dm = lambda v: v - pd.Series(v).groupby(cells.transfer.values).transform("mean").values
        r_w = stats.pearsonr(dm(d.y), dm(x)) if np.std(dm(x)) > 0 else (np.nan, np.nan)
        dec = variance_decomposition(x, cells.transfer.values, d.culture)
        fwd.append(dict(predictor=name, note=note, n_cells=len(d.y), **dec, slope_k=round(k, 3),
                        slope_se=round(k_se, 3), ci95_lo=round(k - 1.96 * k_se, 3),
                        ci95_hi=round(k + 1.96 * k_se, 3),
                        p_slope_eq_0=float(2 * stats.norm.sf(abs(k / k_se))),
                        p_slope_eq_1=float(2 * stats.norm.sf(abs((k - 1) / k_se))),
                        within_transfer_pearson=round(float(r_w[0]), 3),
                        within_transfer_p=float(r_w[1]),
                        sd_predictor_within_transfer=round(float(np.std(dm(x), ddof=1)), 4)))
    fwd = pd.DataFrame(fwd)
    fwd.to_csv(C.OUT / "community_unmixing_forward.csv", index=False)

    # ---- signal budget per transfer -------------------------------------------
    v0 = fits["M0_composition_blind"]["var"]
    noise_sd = float(np.sqrt(np.median(d.noise_var(v0))))        # median cell, M0
    bud = []
    for t, g in cells.assign(pred=pred_counts).groupby("transfer"):
        bud.append(dict(transfer=int(t), n_cells=len(g),
                        sd_composition_predicted=round(float(g.pred.std(ddof=1)), 4) if len(g) > 1 else np.nan,
                        sd_mu_observed=round(float(g.mu_bulk_per_h.std(ddof=1)), 4) if len(g) > 1 else np.nan,
                        median_mu_se=round(float(g.mu_se.median()), 4),
                        noise_sd_model=round(noise_sd, 4)))
    bud = pd.DataFrame(bud)
    bud["signal_to_noise"] = (bud.sd_composition_predicted / bud.noise_sd_model).round(3)
    bud.to_csv(C.OUT / "community_unmixing_signal_budget.csv", index=False)

    # ---- per-cell table ---------------------------------------------------------
    top = d.F.argmax(axis=1)
    cell_out = pd.DataFrame(dict(
        Sample=cells.Sample, culture=cells.Sample.str.replace(C.SAMPLE_PREFIX, "", regex=False),
        transfer=cells.transfer, is_reference=cells.transfer.isin(meta["ref"]),
        mu_obs_per_h=cells.mu_bulk_per_h, mu_se=cells.mu_se,
        n_variants_present=(d.F > 0).sum(axis=1), n_effective=np.round(1 / (d.F ** 2).sum(axis=1), 2),
        dominant_variant=np.array(variants)[top], dominant_freq=np.round(d.F.max(axis=1), 4),
        composition_term_counts_per_h=np.round(pred_counts, 5),
        counts_rate_coverage=np.round(cover_counts, 4),
        composition_term_s12_per_h=np.round(pred_s12, 5),
        fitted_M0=np.round(fitted(d, fits["M0_composition_blind"]), 5),
        fitted_M1=np.round(fitted(d, fits["M1_iid_variants"]), 5),
        fitted_M2=np.round(fitted(d, fits["M2_allele_additive"]), 5),
        loco_pred_M0=np.round(preds["M0_composition_blind"], 5),
        loco_pred_M1=np.round(preds["M1_iid_variants"], 5),
        loco_pred_M2=np.round(preds["M2_allele_additive"], 5)))
    cell_out.to_csv(C.OUT / "community_unmixing_cells.csv", index=False)

    # ---- per-variant table ------------------------------------------------------
    m_hat = ip["m"]
    rates = pd.DataFrame(dict(
        Candidate=variants, verA=alle["verA"].values, verB=alle["verB"].values,
        in_design=d.F.sum(axis=0) > 0, n_cells_present=(d.F > 0).sum(axis=0),
        max_freq=np.round(d.F.max(axis=0), 4), exposure=np.round(d.F.sum(axis=0), 4),
        leverage=np.round((d.F ** 2).sum(axis=0), 5),
        se_data_only=np.round(se_do, 4), resolvable=resolv,
        r_unmix_per_h=np.round(ip["r"], 4), r_unmix_sd=np.round(ip["sd"], 4),
        ci95_lo=np.round(ip["r"] - 1.96 * ip["sd"], 4), ci95_hi=np.round(ip["r"] + 1.96 * ip["sd"], 4),
        deviation_from_community=np.round(ip["r"] - m_hat, 4),
        info_gain=np.round(ip["info_gain"], 3),
        r_unmix_plugin_per_h=np.round(post1["r"], 4), r_unmix_plugin_sd=np.round(post1["sd"], 4),
        r_allele_model_per_h=np.round(post2["r"], 4), r_allele_model_sd=np.round(post2["sd"], 4),
        r_s12_per_h=np.round(r12, 4), counts_rel_per_h=np.round(counts_rel, 4)))
    rates = rates.sort_values(["resolvable", "se_data_only"], ascending=[False, True])
    rates.to_csv(C.OUT / "community_unmixing_rates.csv", index=False)

    # ---- alleles (M2) --------------------------------------------------------------
    al = []
    for side, lv, FZ in (("verA", meta["alleles_A"], d.FA), ("verB", meta["alleles_B"], d.FB)):
        a, a_sd = U.allele_posterior(d, fits["M2_allele_additive"], side)
        cnt = pd.read_csv(C.OUT / f"allele_effects_{side}.csv").set_index("allele")["marginal_s_per_cycle"]
        for j, name in enumerate(lv):
            al.append(dict(allele_kind=side, allele=name, exposure=round(float(FZ[:, j].sum()), 4),
                           max_freq=round(float(FZ[:, j].max()), 4),
                           deviation_per_h=round(float(a[j]), 5), deviation_sd=round(float(a_sd[j]), 5),
                           counts_marginal_per_h=round(float(cnt.get(name, np.nan)) / tau_exp, 5)))
    pd.DataFrame(al).sort_values(["allele_kind", "exposure"], ascending=[True, False]).to_csv(
        C.OUT / "community_unmixing_alleles.csv", index=False)

    # ---- concordance with the trajectory-based rates (resolvable variants) -----
    conc = []
    for name, other in (("s12_global_rate", r12), ("counts_only_beta_pooled_over_tau_exp", counts_rel)):
        for subset, msk in (("resolvable", resolv), ("max_freq>=0.10", d.F.max(axis=0) >= 0.10)):
            ok = msk & np.isfinite(other)
            if ok.sum() >= 5:
                sr = stats.spearmanr(ip["r"][ok], other[ok])
                conc.append(dict(compared_with=name, subset=subset, n=int(ok.sum()),
                                 spearman=round(float(sr.statistic), 3), p=float(sr.pvalue)))
            else:
                conc.append(dict(compared_with=name, subset=subset, n=int(ok.sum())))
    pd.DataFrame(conc).to_csv(C.OUT / "community_unmixing_concordance.csv", index=False)

    # ---- console ---------------------------------------------------------------------
    s1, s2 = summ.iloc[1], summ.iloc[2]
    fc = fwd.iloc[0]
    print(f"[s15] community level m = {m_hat:.3f}/h; noise SD per cell ~{noise_sd:.3f}/h")
    print(f"[s15] FORWARD: mu vs composition-weighted count-derived rates: slope k={fc.slope_k:.2f} "
          f"[{fc.ci95_lo:.2f},{fc.ci95_hi:.2f}] (expect 1); within-transfer r={fc.within_transfer_pearson:.2f}")
    print(f"[s15] budget: composition-driven SD {bud.sd_composition_predicted.median():.4f}/h vs "
          f"observed {bud.sd_mu_observed.median():.4f}/h vs noise {noise_sd:.4f}/h (median over transfers)")
    print(f"[s15] M1 iid: sd_var={s1.sd_var:.4f} (upper95 {ip['tau_upper95']:.3f}/h), LR={s1.lr_vs_M0:.2f} "
          f"p_boot={s1.p_bootstrap:.3f}; LOCO skill {s1.loco_skill_vs_M0:+.3f} "
          f"({int(s1.loco_cultures_better)} cultures better, {int(s1.loco_cultures_worse)} worse of {int(s1.loco_n_cultures)})")
    print(f"[s15] M2 allele: sd A/B/e={s2.sd_verA:.4f}/{s2.sd_verB:.4f}/{s2.sd_var:.4f}, LR={s2.lr_vs_M0:.2f} "
          f"p_boot={s2.p_bootstrap:.3f}; LOCO skill {s2.loco_skill_vs_M0:+.3f} "
          f"({int(s2.loco_cultures_better)} better, {int(s2.loco_cultures_worse)} worse)")
    print(f"[s15] resolvable variants (data-only SE <= {SE_RESOLVABLE}/h): {int(resolv.sum())} of "
          f"{int(rates.in_design.sum())} in the design")
    print("[s15] wrote community_unmixing_{rates,alleles,cells,summary,forward,signal_budget,concordance}.csv")
    return summ


if __name__ == "__main__":
    main()

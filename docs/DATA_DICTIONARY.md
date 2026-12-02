# Data dictionary — `outputs/`

Units: `s_per_cycle` = selection coefficient per **transfer-cycle** (primary,
gauge-robust); `s_per_generation` uses the OD-derived generations axis (≈3.3
gen/cycle); `s_per_hour_*` divide the per-cycle value by the cycle length
(`measured` = 26.4 h, `nominal` = 10 h). All `s` are **relative to the community
mean** of the culture (replicator gauge), so within a Sample they roughly center
on zero.

---

## `growth_matrix_selection_per_cycle.csv` — HEADLINE

Matrix: **rows = `Candidate` (variant), columns = `Sample`, cells = `s_per_cycle`.**
- Blank/empty cell → variant absent from that culture.
- `NaN` → present at only one timepoint (not estimable).
- Rows ordered by breadth (number of cultures with an estimate), then mean `s`.
- Column names have the `TFMN4.exp2.ACN3788.` prefix stripped.

## `growth_matrix_selection_per_generation.csv`
Same shape, cells = `s_per_generation`.

## `selection_coefficients_long.csv` — full per-(Sample, Candidate) table
| Column | Meaning |
|---|---|
| `Sample`, `DNA_construct`, `Replicate` | culture identifiers |
| `Candidate`, `verA`, `verB` | variant and its two enzyme parts |
| `n_obs_timepoints` | # transfers with count > 0 (1–4) |
| `total_reads`, `max_count` | summed / peak read count across transfers |
| `transfers_observed` | which of {3,4,6,13} had count > 0 |
| `freq_T3`, `freq_T13` | within-Sample frequency (count/depth) at first/last transfer |
| `s_per_cycle`, `se_per_cycle`, `r2_per_cycle` | selection coeff, its SE, weighted R² of the slope fit |
| `s_per_generation`, `se_per_generation` | same on the OD generations axis |
| `s_per_hour_measured`, `s_per_hour_nominal` | per-hour at 26.4 h / 10 h per cycle |
| `monotonic` | log-frequency moves one direction across observed timepoints |
| `quality` | `high` (4 pts, R²≥0.8) · `good` (≥3 pts, R²≥0.6) · `fair` (≥2 pts) · `none` |
| `estimable` | `True` if `n_obs_timepoints ≥ 2` |
| `sweep_winner` | most abundant variant in the Sample at T13 |

## `sample_summary.csv` — one row per culture
| Column | Meaning |
|---|---|
| `n_candidates`, `n_estimable` | variants total / with a fitted slope |
| `sweep_winner`, `winner_verA`, `winner_freq_T13` | dominant Candidate at T13, its verA, its frequency |
| `top_s_per_cycle`, `bottom_s_per_cycle` | fastest / slowest estimable variant |
| `n_variants_T3…T13` | distinct variants per transfer (richness collapse) |

## `allele_effects_verA.csv`, `allele_effects_verB.csv` — reproducible signal
| Column | Meaning |
|---|---|
| `allele` | verA (or verB) identifier |
| `marginal_s_per_cycle`, `se` | inverse-variance weighted mean selection coeff across cultures |
| `n_pairs` | # estimable (Sample, Candidate) pairs carrying this allele |
| `n_samples` | # cultures the allele appears in |
| `sweep_wins` | # cultures whose T13 winner carries this allele (verA file) |
| `drift_null_p` | two-sided p vs the neutral-drift (Multinomial resampling) null |
| `null_lo`, `null_hi` | 2.5/97.5 percentile of the null marginal |
| `exceeds_drift_null` | `drift_null_p < 0.05` |
| `robust_selection` | exceeds null **and** `n_pairs ≥ 5` **and** `n_samples ≥ 3` (trust these) |

---

## Cross-sample integration + OD anchor (`s08`–`s11`; see METHODS §8)

### `variant_bridged_relative.csv` — per-variant effect on one common scale
| Column | Meaning |
|---|---|
| `Candidate`, `verA`, `verB` | variant and parts |
| `n_samples` | cultures the variant is estimable in |
| `bridged` | appears in ≥2 samples (contributes to the gauge) |
| `beta_per_cycle` | cross-sample variant effect (common relative scale), per cycle |
| `beta_se` | SE, **overdispersion-inflated** by √φ (φ=2.53) |
| `beta_se_raw` | sampling SE (φ=1), used for the EB pooling in `s09b` |
| `beta_per_generation` | `beta_per_cycle` ÷ (generations/cycle ≈ 3.46) |
| `I2_heterogeneity` | across-sample heterogeneity (multi-sample variants) |
| `samples` | which cultures contributed |

### `sample_gauge.csv` — per-sample gauge from the bridge model
`Sample`, `gamma_c` (per-sample offset, Σ=0), `bridge_degree` (# samples sharing a
variant), `n_bridge_variants`, `weakly_anchored` (degree ≤ 1).

### `variant_pooled.csv` — partial-pooled variant effects (`s09b`)
Adds `allele_pred_per_cycle` (additive verA+verB prediction), `beta_pooled_per_cycle`
(EB blend), `shrinkage_lambda` (1 = keep own estimate, 0 = full pool to allele mean).

### `allele_growth_advantage.csv` — graded allele table (`s10`)
Per allele (verA & verB): `marginal_s_per_cycle`, `marginal_s_per_generation`, `se`,
`n_pairs`, `n_samples`, `drift_null_p`, `exceeds_drift_null`, `robust_selection`,
then the **derived, flagged** OD-clock columns `R_allele_OD_clock_per_h`,
`R_allele_lo/hi` (interval over the community μ_bulk), `correction_frac_of_mubulk`,
and assumption booleans `flag_anchor_is_community_level`,
`flag_correction_is_few_pct_of_mubulk`, `flag_OD_not_biomass`, `flag_derived_not_measured`.
**These OD/h numbers are community-dominated derivations, not per-variant measurements.**

### `global_variant_growth_rates.csv` — global static-rate fit (`s12`/`s12b`; METHODS §9)
Per variant, one mostly-static growth rate shared across all samples, fit to jointly
reproduce relative counts + community OD, **with error**:
| Column | Meaning |
|---|---|
| `Candidate`, `verA`, `verB`, `n_samples` | variant, parts, # cultures present |
| `has_slope_info` | observed at ≥2 timepoints in ≥1 sample (else rate is prior-driven) |
| `r_global_per_h` | global static growth rate (per hour; community-dominated absolute) |
| `rel_advantage_per_h` | `r_global − μ_bar` (the data-driven relative offset) |
| `doubling_h` | ln2 / r_global |
| `se_laplace` | inverse-Hessian SE |
| `se_boot`, `ci_boot_lo/hi` | bootstrap SE + 95% CI (counts + μ_bulk resampling) |
| `loso_heterogeneity_sd` | leave-one-sample-out SD ("is the rate static?") |
| `sens_to_OD_weight` | \|Δr\| as the OD anchor goes 0→20 |
| `identifiability` | `data-pinned` / `mixed` / `anchor-prior-driven` |
| `ci_laplace_lo/hi` | `r_global_per_h ± 1.96·se_laplace` |
| `boot_loso_refits_converged` | every bootstrap/LOSO refit ended with ‖grad‖ < 10⁻² (they are solved to convergence, typically < 10⁻⁶) |

Every fit behind this table is solved to convergence (L-BFGS, then damped Newton;
`scripts/newton_solver.py`). `intermediate/s12_solution.npy` holds the converged s12
optimum (s12b's refits start there); `intermediate/s12b_refit_convergence.csv` lists the
final gradient norm of every s12b refit (`refit` = bootstrap / loso / sensitivity_wOD=0 /
sensitivity_wOD=20, `grad_norm`).

### `segmented_growth_rates.csv` — complementary two-phase breakpoint fit (`s14`; METHODS §11)
One row per estimable `(Sample, Candidate)` trajectory. A **continuous broken-stick**
CLR fit that allows the growth rate to change **once**, at an interior sampled transfer.
Does **not** replace `s03`/`s12` — offered alongside them. **Only an INCREASE in rate is
permitted** (`r_final > r_init`); a variant whose data prefer a decrease keeps the
constant fit. Switches to two-phase only if that increasing fit improves on a
strong-evidence weighted BIC (`ΔBIC>6`) **and** the rate increases by `>10%`; otherwise
it reports the constant fit (then `r_init == r_final`, blank breakpoint). The **four
requested parameters** are the first four rows below.
| Column | Meaning |
|---|---|
| `logA_init` | **initial abundance**: fitted CLR (log rel. abundance) at the first sampled transfer |
| `r_init_per_cycle` | **initial growth rate**: slope of the first segment (per transfer-cycle) |
| `r_final_per_cycle` | **final growth rate**: slope of the second segment (= `r_init` if constant; else `> r_init`) |
| `breakpoint_transfer` | **inter-sample breakpoint**: transfer where `r_init`→`r_final` (blank if constant) |
| `model_selected` | `two_phase` or `constant` (the chosen model) |
| `direction` | `accelerating` or `constant` (only increases are adopted) |
| `unconstrained_direction` | direction the best fit would take if decreases were allowed (`accelerating`/`decelerating`/`none`); a `constant` row with `decelerating` here was held constant by the increasing-only rule |
| `breakpoint_testable` | ≥4 observed timepoints with ≥2 per segment (else constant is forced) |
| `delta_bic` | `BIC_const − BIC_two_phase` (>6 = strong evidence for the switch; blank if untestable) |
| `rel_rate_change`, `abs_rate_change` | \|Δrate\| relative to max(\|r_init\|, 0.05), and absolute |
| `r2_selected`, `r2_constant`, `r2_two_phase` | weighted R² of the chosen / constant / best two-phase fit |
| `wrss_constant`, `wrss_two_phase` | weighted residual sum of squares (the BIC inputs) |
| `s_constant_per_cycle` | the single-slope fit (matches `s03`'s `s_per_cycle`; sanity cross-check) |
| `r_init/r_final_per_generation` | the selected model's slopes on the cumulative-generation axis |
| `r_init/r_final_per_hour_measured` | per-cycle slopes ÷ 26.4 h (measured cycle length) |
| `n_obs_timepoints`, `transfers_observed`, `total_reads`, `freq_init`, `freq_final` | trajectory context |

### segmented rollups (`s14b`; METHODS §11.5)
Three communication tables aggregating `segmented_growth_rates.csv`:

- **`segmented_model_selection.csv`** — one `metric,value` row per audit item: the
  thresholds used (`bic_margin_strong_evidence`, `rel_rate_change_min`,
  `min_obs_for_breakpoint`, `increasing_only`, …) and the classification counts
  (`n_estimable_trajectories`, `n_breakpoint_testable`, `n_two_phase_adopted_increasing`,
  `n_held_constant_decrease_not_permitted`, `n_weak_constant`) plus the adopted-set
  medians (ΔBIC, R² constant vs two-phase, acceleration, `r_init`/`r_final`). The
  reproducible decision summary for the dataset.
- **`segmented_sample_summary.csv`** — one row per culture: `n_estimable`, `n_testable`,
  `n_accelerating` (adopted), `n_held_decrease`, `frac_accelerating`, breakpoint tally
  (`bp_T4`, `bp_T6`), and the median adopted `r_init`/`r_final`/acceleration + median
  `logA_init`. Which cultures show late speed-ups.
- **`segmented_allele_effects.csv`** — stacked per `level` (`verA`/`verB`), one row per
  allele: `n_variants`, `n_testable`, `n_accelerating`, `frac_of_testable_accelerating`,
  `mean_acceleration`, `mean_r_init_adopted`, `mean_r_final_adopted`, `modal_breakpoint`.
  Whether acceleration clusters in particular enzyme parts (e.g. verB `B26` accelerates
  in 5/5 testable variants; verA `A78`/`A81` in 4 each).

### 4-variable vs 1-variable comparison (`s14d`; METHODS §11.6)
Head-to-head of the segmented model against the original constant-rate model (`s03`),
using the *fair* (nested-aware) axes:

- **`model_comparison_summary.csv`** — tidy `metric, one_variable, four_variable,
  interpretation`: free parameters, fittable/identical/differing counts, in-sample
  median R²/RSS (flagged as construction-favoured), BIC preference counts, the deployed
  decision split, and the out-of-sample **LOOCV** results under both an *elbow-learned*
  (fair) and *elbow-supplied* (shape-only) regime, plus the single-slope-vs-phase-swing
  blind-spot medians.
- **`model_comparison_by_trajectory.csv`** — one row per testable trajectory:
  `s_constant_per_cycle` (1-var), `r_init`/`r_final`/`breakpoint` (4-var), `r2_1var`,
  `r2_4var_capability` / `r2_4var_deployed`, `bic_1var` / `bic_4var_*`,
  `bic_prefers_4var_*`, `loocv_rmse_{1var,4var}_free` (elbow re-learned per fold) and
  `..._fixedelbow` (elbow supplied) with fold counts, `oos_4var_better_free`,
  `abs_phase_range`, and `deployed_model`.
  On 3-transfer datasets (0 testable) the summary just records "models identical
  everywhere" and the by-trajectory table is empty.

### fit-error comparison (`s14e`; METHODS §11.7)
A focused error-only comparison (metric: unweighted **CLR RMSE**):

- **`model_fit_error.csv`** — tidy `fit_error_metric, one_variable, four_variable,
  interpretation`: in-sample CLR RMSE (all-testable and adopted-only), in-sample
  weighted RSS and R² (adopted), the dof-adjusted residual SE, the out-of-sample LOOCV
  RMSE (adopted), the optimism gap (LOOCV − in-sample) for each model, and the count of
  trajectories with identical error (224/237).
- **`model_fit_error_by_trajectory.csv`** — one row per testable trajectory:
  `rmse_1var`/`rmse_4var` (in-sample CLR RMSE), `wrss_1var`/`wrss_4var`,
  `r2_1var`/`r2_4var`, `rse_dofadj_1var`/`rse_dofadj_4var`,
  `loocv_rmse_1var`/`loocv_rmse_4var`, and `deployed_model`. The 4-var here is the
  *deployed* fit (two-phase only where adopted; constant — identical to the 1-var —
  elsewhere).

### `figures/`
`growth_matrix_overview.png` (variant×sample heatmap + distribution),
`od_anchor_falsification.png` (go/no-go, μ_bulk vs transfer, bridge graph, allele forest),
`global_growth_fit.png` (Laplace-vs-bootstrap SE, rate forest±CI, LOSO heterogeneity, OD-weight sensitivity),
`segmented_growth_examples.png` (`s14` broken-stick fits for the strongest rate switches: observed CLR, constant vs two-phase line, breakpoint).

Segmented figure suite (`s14c`; METHODS §11.5):
`segmented_overview.png` (model selection + the increasing-only constraint: classification bars, `r_init` vs `r_final` with the y=x permit line, the two decision gates, constant-vs-two-phase fit quality),
`segmented_parameters.png` (the four fitted parameters: `r_init`→`r_final` dumbbell per adopted variant, breakpoint tally, initial abundance vs acceleration, normalized acceleration shapes),
`segmented_gallery.png` (every adopted two-phase fit as small multiples),
`segmented_allele.png` (per-verA / per-verB acceleration tallies).
On 3-transfer datasets (amplicon), only a reduced `segmented_overview.png` is drawn (nothing is testable → the constant-slope distribution).

4-var vs 1-var comparison (`s14d`; METHODS §11.6):
`model_comparison.png` (coverage/agreement, in-sample R² with the 53 kept points on the identity line, the BIC parsimony funnel, and out-of-sample LOOCV under learned-vs-supplied elbow),
`model_comparison_blindspot.png` (|single slope| vs |phase swing| for adopted variants + two illustrative trajectories where the 1-var looks near-neutral but the 4-var reveals a dip-then-rise).
`model_fit_error.png` (`s14e`: per-variant in-sample RMSE dumbbell, the 1-var's residual structure by timepoint, the in-sample-vs-out-of-sample optimism ladder, and the paired RMSE scatter showing error is identical except on the 13 refined).
Drawn only for datasets with adopted switches (WGS).

### Community unmixing (`s15`/`s15b`/`s15c`; METHODS §12, docs/COMMUNITY_UNMIXING.md)
COMPLEMENTARY to everything above: each variant's **absolute** rate is recovered from how
the **community growth rate** (s08 μ_bulk) differs between cultures of different
**composition** — the replicator identity μ = Σᵢ fᵢ rᵢ inverted across culture × transfer
cells — without using how any frequency changes over time. All variances are REML
estimates (no hand-set weights). Written for every dataset with ≥ 3 independent cultures
(wells); the B4-only amplicon runs are skipped.

**`community_unmixing_rates.csv`** — one row per variant (most resolvable first).
| Column | Meaning |
|---|---|
| `in_design` | the variant has reads in at least one cell with a reliable community rate |
| `n_cells_present`, `max_freq`, `exposure`, `leverage` | cells it appears in; its peak read fraction; Σ f; Σ f² over cells |
| `se_data_only` | prior-free resolvability: the GLS SE its rate would have as a single extra fixed effect in the composition-blind model (∞ = no information) |
| `resolvable` | `se_data_only ≤ 0.05/h` |
| `r_unmix_per_h`, `r_unmix_sd`, `ci95_lo`, `ci95_hi` | **headline**: unmixed absolute rate [1/h] ± posterior SD and 95% interval, from the iid model (M1) **averaged over the uncertainty in the variant spread τ** (flat prior on τ; calibrated when the signal is weak, where a plug-in τ̂ ≈ 0 would be over-confident) |
| `deviation_from_community` | `r_unmix_per_h` minus the community level m |
| `info_gain` | 1 − posterior SD / prior SD of the deviation (0 = the data taught nothing) |
| `r_unmix_plugin_per_h`, `r_unmix_plugin_sd` | M1 with the REML τ̂ plugged in (collapses to m when τ̂ = 0) |
| `r_allele_model_per_h`, `r_allele_model_sd` | allele-additive model M2 (verA + verB + residual), plug-in |
| `r_s12_per_h`, `counts_rel_per_h` | for comparison: the s12 global rate, and the s09b count-derived relative rate `beta_pooled_per_cycle / τ_exp` [1/h] |

**`community_unmixing_summary.csv`** — one row per model and sensitivity. `model`
(`M0_composition_blind`, `M1_iid_variants`, `M2_allele_additive`, `sensitivity:<name>`),
`composition` (`harvest` = the cell's own end-of-cycle reads; `inoculum` = previous transfer),
`n_cells`, `n_cultures`, `transfers`, `reference_transfers` (offsets average 0 there →
they pin the level), `n_variants_in_design`, `m_hat_per_h`/`m_se` (community level),
`sd_culture`/`sd_verA`/`sd_verB`/`sd_var` (REML SDs [1/h]), `se_scale` (√κ, the learned
multiplier on s08's slope SE), `sd_noise_floor` (per-transfer noise floors), `reml_loglik`,
`n_variance_params`, `reml_aic`, `lr_vs_M0`, `p_asymptotic` (χ̄² boundary mixture),
`p_bootstrap` (parametric bootstrap under M0, 200 draws; main models only),
`insample_r2_gain_vs_M0`, `loco_rmse`, `loco_skill_vs_M0` (1 − held-out MSE ratio, culture
left out), `loco_cultures_better`/`_worse` (held-out MSE moved > 1%), `loco_n_cultures`,
`loco_n_cells`, `tau_var_posterior_median`, `tau_var_upper95_bayes`,
`tau_var_upper95_profile`, `spearman_vs_primary_resolvable`, and for the construct
sensitivity `sd_construct_transfer` (M1) / `_M0`. Sensitivities: `pooled_noise_floor`,
`no_culture_effect`, `inoculum_composition`, `identity_reference_only` (the literal
μ = Σ f r on the reference transfers: no offsets, no culture effect),
`construct_by_transfer_effect`; `note` explains a skipped one.

**`community_unmixing_forward.csv`** — the forward check, one row per predictor
(`counts_only_beta_pooled_over_tau_exp` = rates from read trajectories only;
`s12_global_rate` = s12, partly circular because s12 was fit with the OD anchor): GLS slope
`slope_k` of μ on Σ f·rate with transfer offsets and the M0 covariance (expected 1),
`slope_se`, `ci95_lo/hi`, `p_slope_eq_0`, `p_slope_eq_1`, `within_transfer_pearson`/`_p`,
`sd_predictor_within_transfer`, and where the predictor varies:
`frac_between_transfer` (absorbed by offsets), `frac_between_culture` (confounded with a
well effect), `frac_within_culture` (the cleanest signal).

**`community_unmixing_signal_budget.csv`** — per transfer: `sd_composition_predicted`
(spread of μ across cultures that the count-derived rates predict), `sd_mu_observed`,
`median_mu_se`, `noise_sd_model` (median cell noise SD under M0), `signal_to_noise`.

**`community_unmixing_cells.csv`** — per culture × transfer cell: `mu_obs_per_h`, `mu_se`,
`is_reference`, `n_variants_present`, `n_effective` (1/Σ f²), `dominant_variant`/`_freq`,
`composition_term_counts_per_h`, `counts_rate_coverage` (share of the cell's reads with a
count-derived rate), `composition_term_s12_per_h`, `fitted_M0/M1/M2` (in-sample),
`loco_pred_M0/M1/M2` (culture held out).

**`community_unmixing_alleles.csv`** — from M2, per allele: `allele_kind`, `allele`,
`exposure`, `max_freq`, `deviation_per_h`, `deviation_sd`, `counts_marginal_per_h`
(s05 marginal / τ_exp).

**`community_unmixing_concordance.csv`** — Spearman of `r_unmix_per_h` with the s12 and
count-derived rates over the resolvable variants and over variants with peak frequency ≥ 0.10.

**`community_unmixing_power.csv`** (`s15b`) — simulation on the real design: per `truth`
(`counts` = the s09b trajectory-only rates; `s12` = the s12 global rates, primary model
only), `config` (`with_culture_effect` = primary models, `without_culture_effect`) and
`noise_multiplier` (1 = today's noise): `noise_sd_per_cell`,
`n_sim`, `detection_rate` (LR test p < 0.05), `median_tau_hat`, `true_sd_variant_rates`,
`true_sd_composition_term`, `n_dominant_variants` (peak frequency ≥ 0.10),
`median_recovery_corr_dominant`, `frac_recovery_corr_positive`.

`intermediate/s15_tau_posterior.csv` — the τ grid: `tau_sd`, `profile_reml_loglik`,
`posterior_weight`, `lr_drop`. Figure: `figures/community_unmixing.png` (`s15c`).

---

## `intermediate/`
- **`barcode_4transfer_long.csv`** — tidy rows: `Sample, DNA_construct, Replicate,
  Microtiter_plate_well, Transfer, verA, verB, Candidate, Count, depth, freq`
  (`depth` = total reads in that Sample×Transfer; `freq` = Count/depth).
- **`depth_by_sample_transfer.csv`** — sequencing depth per Sample×Transfer (the
  multinomial exposure, **not** a population size).
- **`sample_well_map.csv`** — `Sample → Microtiter_plate_well` (+ construct,
  replicate); used to join the OD file.
- **`od_time_axis.csv`** — per transfer: `hours_from_T0` (instrument clock),
  `delta_g` (generations that cycle), `cumgen` (cumulative generations),
  `is_sampled_transfer`, `measured_hours_per_transfer` (≈26.4).
- **`od_bulk_rate.csv`** — per `(Sample, transfer)`: `mu_bulk_per_h` (within-cycle
  max exponential-phase specific growth rate = community r̄), `mu_se`, `fit_r2`,
  `plateau_K`, `inoculum_net`, `n_band_readings`, `doubling_h`, `tau_exp_h`,
  `reliable` (T6/T13 reliable; T3/T4 mostly not).
- **`od_bulk_condition_summary.csv`** — community μ_bulk by construct family
  (concX vs concY) at reliable transfers — **the one genuinely absolute OD/h rate**.

---

## Joint WGS+amplicon fusion (`s13`/`s13b`; see METHODS §10, docs/INTEGRATION.md)

### `outputs_joint_4MXB/joint_variant_growth_rates_4MXB.csv`
Per variant, the fused 4MXB growth rate with a full error/identifiability accounting:
| Column | Meaning |
|---|---|
| `Candidate`, `verA`, `verB` | variant and parts |
| `r_joint_per_h` | joint (WGS+amplicon) global 4MXB growth rate (per hour; community-dominated absolute) |
| `se_joint` | Laplace SE from the joint fit (sampling error) |
| `se_wgs_only`, `se_ampl_only` | Laplace SE from the WGS-only and amplicon-B4-only fits (same machinery) |
| `se_reduction_ratio` | `min(se_wgs_only, se_ampl_only) / se_joint` (>1 = fusion tightened it) |
| `ESS_fold_vs_wgs` | `(se_wgs_only/se_joint)²` — WGS-equivalent information gain |
| `se_heterogeneity_loso` | leave-one-WGS-well-out SD of the rate (cross-culture variation) |
| `se_combined` | `sqrt(se_joint² + se_heterogeneity_loso²)` — honest headline CI half-width |
| `r_sensitivity_to_b_amp` | \|Δr\| when the assay-drift ridge is relaxed vs off |
| `r_wgs_only`, `r_ampl_only` | rate from each single-assay fit |
| `evidence_tier` | `both-deep` (tightened) / `amplicon-B4-only` (newly estimable) / `WGS-only` (unchanged) |
| `in_B4` | variant present in the deep amplicon (well B4) |

### `outputs_joint_4MXB/b4_concordance.csv`
Same-culture gate: `Candidate`, `r_WGS_B4`, `r_ampl_B4` for variants estimable in both
the WGS-B4-only and amplicon-B4-only fits (corr ≈ 0.42).

### `outputs_joint_4MXB/intermediate/combined_4MXB_long.csv`
The fused input: WGS (11 wells) + amplicon-B4, all 4MXB, columns `Sample, assay,
Microtiter_plate_well, Transfer, verA, verB, Candidate, Count, depth, freq`.

### `outputs_joint_4MXB/figures/joint_error_reduction.png`
SE scatter (joint vs WGS-only), ESS histogram, top-tightened forest, B4 concordance.

---

## LIMS re-analysis (`lims_data/`, `outputs_lims/`; see docs/LIMS_REANALYSIS.md)

### `outputs_lims/barcode/<env>/` and `outputs_lims/copy_number/<env>/`
Same files and columns as `outputs/` and `outputs_copynumber/`, one folder per environment
(`run.log` = the full console output). Differences:
- `variant_bridged_relative.csv`, `sample_gauge.csv`: extra `bridge_component` when the
  cultures' variant-overlap graph splits (each component has its own sum-to-zero gauge; effects
  are comparable only within a component).
- `segmented_sample_summary.csv`: one `bp_T<k>` column per interior sampled transfer.
- copy number: file names carry the region (`verAB_growth_rates.csv`, `KanR_segmented.csv`, …).
- `*_excl_A183/`: the TFMN4 amplicon sensitivity run with verA A183 removed (suspected contamination).

### `lims_data/`
| file | content |
|---|---|
| `manifest.json` | every environment: id, experiment, condition, carbon source, strain, assay, transfers, cultures, wells, depth, hours/transfer, reliable-OD transfers, input/output paths; QC settings |
| `barcodes/<env>.csv` | `Sample, DNA_construct, Replicate, Microtiter_plate_well, Transfer, verA, verB, Candidate, Count, Seqorder` (QC'd, complete trajectories) |
| `od/<env>.csv` | `Robotic_OD` rows of the environment's wells (run/plate) |
| `copy_number/<env>.csv` | `region, lineage, sample, transfer, copy_number, seqorder, experiment, condition, strain, context, genotype` |
| `inventory/tables.csv` | rows per DB table (live vs soft-deleted) |
| `inventory/barcode_orders.csv` | per sequencing order: assay, samples, reads, share of un-called-allele reads |
| `inventory/barcode_cells.csv` | every culture × transfer × order cell: identified depth, all reads, UNK share, top half-called lineage, `selected_run`, `qc_pass`, `qc_reason` |
| `inventory/barcode_cultures.csv` | every time-series culture: LIMS metadata, carbon source, control flag, inclusion + reason, UNK flag |
| `inventory/barcode_nodna_controls.csv` | barcode reads found in noDNA controls (contamination check) |
| `inventory/barcode_not_modelable.csv` | single-timepoint seqsamples and why they cannot be fitted |
| `inventory/copy_number_inventory.csv`, `copy_number_lineages.csv` | copy-number regions × orders × experiments (modelled or why not); per-lineage transfers |
| `inventory/od_runs.csv` | OD rows per robotic run × plate × condition |

### `outputs_lims/comparison/`
| file | content |
|---|---|
| `environment_summary_barcode.csv` | one row per barcode environment: design (cultures, transfers, depth, variants), richness first/last, μ_bulk, τ_exp, generations/cycle, selection spread (`s_per_gen_*`), sweep winners, robust alleles, bridge components, s12 fit (`global_fit_freq_R2`, `global_fit_OD_rmse_per_h`, rate range), 4-var model counts and LOOCV ratios |
| `environment_summary_copy_number.csv` | one row per copy-number environment: lineages, CI-reliable, FDR amplifying/losing, median rate, top amplifier, testable/adopted/decelerating, LOTO verdict |
| `allele_effects_across_environments.csv` | `allele_growth_advantage.csv` rows stacked with an `environment` column |
| `allele_concordance.csv` | per environment pair: shared alleles (≥3 pairs each), Spearman/Pearson of marginal s per generation, alleles robust in both, sign agreement among them |
| `variant_effects_across_environments.csv` | bridged per-variant effects + s12 global rates per environment |
| `wgs_vs_amplicon_TFMN4_frequency.csv` | same culture × transfer × variant: counts and frequencies in both assays |
| `wgs_vs_amplicon_TFMN4_slopes.csv` | per (culture, variant): `s_wgs_4T`, `s_amp_4T` (amplicon re-scored on T3/4/6/13), `s_amp_8T` |
| `wgs_vs_amplicon_TFMN4_stats.csv` | concordance statistics of the two files above |
| `cross_assay_discordance_TFMN4.csv` | cells where one assay predicts reads the other does not see (Poisson P < 0.001) |
| `sensitivity_excl_A183.csv` | main vs sensitivity run: allele-effect correlation, robust-set changes, rate correlation, top-12 overlap, 4-var counts, fit R² |
| `validation_wgs_db_vs_repo.csv` | DB-ingested WGS run vs committed `outputs/`, file by file |
| `community_unmixing_environments.csv` | `s15d`: one row per barcode environment — community level, noise, composition-predicted vs observed spread, forward-check slope and CI, M1/M2 variant spread (REML, 95% upper bound), LR and bootstrap p, held-out skill, resolvable variants, count-implied and s12-implied spreads, power today (and if the s12 rates were true), the s12 forward-check slope and CI (`forward_*_s12`), the noise multiplier needed for 80% power, sensitivity p-values (`p_<name>`) |
| `community_unmixing_forward_meta.csv` | `s15d`: inverse-variance pooled forward-check slope over the independent environments, once per TFMN4 representative (amplicon / excl. A183 / WGS share their OD cells): `pooled_slope`, `pooled_se`, `ci95_lo/hi`, `p_slope_eq_0/1`, `cochran_q`, `q_p`, `i2` |
| `figures/` | `environment_overview`, `allele_effects_heatmap`, `allele_concordance`, `top_variants_by_environment`, `wgs_vs_amplicon_TFMN4`, `copy_number_by_environment`, `sensitivity_excl_A183`, `community_unmixing_environments` (`s15d`) |

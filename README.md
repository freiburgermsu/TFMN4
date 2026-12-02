# TFMN4 — variant growth rates from barcode competition counts

Estimate the **growth rate of each enzyme variant (verA–verB pair) in each culture**
from serial-transfer barcode sequencing counts, by fitting an ODE-based
relative-fitness model.

**First assessment scope:** the **11 Samples observed at all four transfers
{3, 4, 6, 13}** (908 rows, 314 distinct variants).

> The full model derivation, identifiability analysis, and caveats are in
> [`docs/METHODS.md`](docs/METHODS.md). Output column definitions are in
> [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md). To browse every figure, open
> [`figure_atlas.html`](figure_atlas.html) in a browser from a checkout (rebuild it with
> `scripts/build_figure_atlas.py` after re-running the pipelines).

---

## The one-paragraph model

Sequencing counts are **compositional** (≈ fixed depth per timepoint), so they
measure *relative* frequencies, not absolute cell numbers. The latent ODE
`dN_i/dt = r_i·N_i` therefore collapses (via the replicator equation) to something
where only **rate differences** are identifiable. The estimable quantity is each
variant's **selection coefficient** `s` — the slope of its centered-log-ratio
(CLR) of counts versus time, i.e. its growth rate **relative to the community
mean**. Positive `s` ⇒ sweeps in; negative ⇒ sweeps out.

---

## Quick start

```bash
# Uses the project venv (see ~/.claude/CLAUDE.md)
~/Documents/py_venv/bin/python scripts/run_all.py            # WGS  -> outputs/

# Same pipeline on the deep verAB amplicon data (Plasmidsaurus), per carbon source:
TFMN4_DATASET=amplicon_4MXB     ~/Documents/py_venv/bin/python scripts/run_all.py   # -> outputs_amplicon_4MXB/
TFMN4_DATASET=amplicon_pyruvate ~/Documents/py_venv/bin/python scripts/run_all.py   # -> outputs_amplicon_pyruvate/
```

The default (no env var) is the original WGS run → `outputs/`. The `TFMN4_DATASET`
switch (see `config.py`) reuses the identical analysis code on the amplicon data,
writing to **separate** directories so nothing is overwritten. The amplicon design,
how it maps onto the pipeline, and its results are documented in
[`docs/AMPLICON.md`](docs/AMPLICON.md) — headline: one static rate per variant
reproduces the relative counts at **freq R² ≈ 0.995**, and **pyruvate grows ~3×
faster than 4-methoxybenzoate** at the community level (μ_bulk 0.83 vs 0.30 /h).

```bash
# Joint WGS+amplicon fusion for lower-error 4MXB per-variant rates -> outputs_joint_4MXB/
~/Documents/py_venv/bin/python scripts/s13_joint_4MXB.py
~/Documents/py_venv/bin/python scripts/s13b_joint_error.py
~/Documents/py_venv/bin/python scripts/s13c_error_reduction_fig.py
~/Documents/py_venv/bin/python scripts/s13d_counts_only.py   # counts-only (no amplicon) comparison
```

The WGS experiment is uniformly 4MXB, so it is fused with the amplicon 4MXB run (WGS
breadth + amplicon depth; WGS well B4 = the amplicon B4 culture) into one estimate of
each variant's 4MXB growth rate — see [`docs/INTEGRATION.md`](docs/INTEGRATION.md).
**Honest headline:** the fusion is valid (no systematic assay drift; positive
same-culture concordance) and **tightens the 81 shared/deep-B4 variants modestly
(~12 % lower SE, ESS ~1.4×) while making 131 variants newly estimable** from the deep
amplicon — an enhancement of *coverage* plus modest precision, not a dramatic global
error drop (the amplicon's depth is concentrated: 174/212 B4 variants have <30 reads).

`s13d_counts_only.py` re-runs that exact joint model **without the amplicon data** (WGS
SeqCenter counts only) and saves it separately (`joint_variant_growth_rates_4MXB_counts_only.csv`,
`counts_vs_amplicon_4MXB.csv`, `figures/counts_vs_amplicon_4MXB.png`) — a clean baseline
that isolates what the amplicon adds. (The standalone WGS pipeline `outputs/` is already
counts-only; the amplicon enters the barcode analysis *only* through this joint fusion.)
It confirms the amplicon **shifts no rate** (median |Δr| ≈ 0.002/h) and only tightens the
81 B4-present variants (~1.18× lower SE), leaving the 233 non-B4 variants unchanged.

## dgoA copy-number amplification (new data — `cn` pipeline)

`copy-number-dgoA_.csv` is a **direct** measurement of `dgoA*` gene copy number per
lineage over serial transfers (not compositional counts), so — unlike the barcode data —
each variant's **absolute amplification rate and its error are directly identifiable**.

```bash
~/Documents/py_venv/bin/python scripts/cn_run_all.py     # -> outputs_copynumber/
```

The **1-variable** model (OLS of `ln(copy_number)` vs transfer, on per-transfer means =
the unit of replication) gives the **per-variant amplification rate ± SE ± 95% CI**
(`dgoA_growth_rates.csv`, forest `dgoA_growth_rates_forest.png`). The **4-variable**
segmented model + the 1-var-vs-4-var comparison and fit error are regenerated for this
data (`model_comparison.png`, `model_fit_error.png`).

**Honest headline (hardened by an adversarial verification pass):** after per-transfer-mean
fitting, low-leverage flagging (the 55 `exp1` lineages have only 3 transfers → CIs not
calibrated), and BH-FDR multiplicity correction, **exactly one lineage is a robust dgoA
amplifier — `pgi.1`, r = +0.071 ± 0.011 /transfer (q = 0.019, 8 transfers)**; a naive fit
would have over-reported 11. The 4-var story inverts the barcode's: dgoA copy number
mostly **saturates** (20/24 testable lineages amplify-then-plateau), which the
increasing-only 4-var can't fit, and a bidirectional broken-stick predicts only *modestly*
better out-of-sample (Wilcoxon p≈0.08). Full write-up: [`docs/COPY_NUMBER.md`](docs/COPY_NUMBER.md).

## LIMS mirror re-analysis — every environment simulated separately (`lims_*`)

`lims_mirror.backup.db` (the lab LIMS mirror; SQLite, 445 MB, git-ignored) holds everything
above **plus** an 8-transfer amplicon time series of the 11 TFMN4 4MXB cultures, the TFMN7verAB
competition on four carbon sources (guaiacol in two host strains, isovanillate,
4-methoxybenzoate, veratrate), and new copy-number data (EASy dgoA/Kan, verAB cassette on
isovanillate/vanillate/methoxybenzoate, verC). The same pipelines are re-applied **one
environment at a time** (experiment × carbon source × host strain × assay; copy number:
region × carbon source × platform), each saved and visualised in its own folder:

```bash
~/Documents/py_venv/bin/python scripts/lims_run_all.py   # extract -> 15 environment runs (parallel) -> comparison
```

- `scripts/lims01_extract.py` — evaluates the DB (read-only) and writes QC'd inputs per environment
  to `lims_data/` (+ `lims_data/inventory/` = the database evaluation).
- every barcode environment runs the full `run_all.py` (`TFMN4_DATASET=lims_<env>`) →
  `outputs_lims/barcode/<env>/`; every copy-number environment runs `cn_run_all.py`
  (`TFMN4_CN_DATASET=lims_cn_<env>`) → `outputs_lims/copy_number/<env>/`.
- `scripts/lims_compare.py` — cross-environment tables/figures → `outputs_lims/comparison/`, and the
  auto-generated **[`outputs_lims/REPORT.md`](outputs_lims/REPORT.md)**.
- the iterative fits (`s12`/`s12b`/`s13`, JAX) are solved to convergence on every dataset and run
  on the GPU when JAX can see one (CPU otherwise; same results) — on the large LIMS problems the
  GPU is what makes converging every s12b refit affordable.

**Headlines** (full write-up and caveats: [`docs/LIMS_REANALYSIS.md`](docs/LIMS_REANALYSIS.md)):
- **Validation:** the DB's WGS counts reproduce `outputs/` exactly — every result number, now that
  every fit is solved to convergence (the repo's original iteration-capped refits moved by up to
  ~0.015/h between machines, between CPU and GPU, and even between two GPU runs).
- **Dense TFMN4 time series (8 transfers, ~3,900 reads/cell):** 5.6× more estimable trajectories;
  A81 still wins 6/11 sweeps with no marginal advantage (founder effect); the WGS-era **A90/A78
  advantages do not replicate**; the 4-parameter breakpoint model now predicts held-out
  timepoints better (LOOCV ratio 0.65, 50/53) instead of parity.
- **Suspected contamination:** verA **A183** (mostly A183-B63) appears abruptly at T10/T13 in all
  11 TFMN4 cultures, only in two amplicon orders and never in the WGS of the same cultures → a
  sensitivity run without A183 is provided (`…_amplicon_excl_A183/`).
- **Carbon source sets selection strength (TFMN7, library-matched):** guaiacol = hard sweeps by
  verA A183 in both host strains (richness 415→46 and 669→23); isovanillate/veratrate = weak
  selection (richness stays >150); 4MXB = intermediate with sub-library-specific winners. Allele
  effects barely replicate even within one environment (Spearman ≈0.17 between the two 4MXB
  experiments and between the two guaiacol hosts), so carbon-source-specific allele effects
  cannot be separated from experiment-level irreproducibility.
- **Copy number:** dgoA/pyruvate reproduces the repo (only `TFMN1.pgi.1` amplifies, FDR); EASy
  lineages show no FDR-significant dgoA/Kan trend; verAB copy number rises slightly in all 15
  vanillate lineages (5 FDR-significant), but the adjacent 6 kb region rises identically — a
  co-amplified segment or a technical drift, which the DB cannot resolve.

## Community unmixing — per-variant rates from community growth (`s15`, complementary)

Can the measured community growth rate be read as the abundance-weighted sum of the
variants' growth rates, and can each variant's rate be recovered from the community
data directly, instead of from how its relative frequency changes? `s15` inverts
μ_community = Σᵢ fᵢ rᵢ across every culture × transfer cell. The model has per-transfer
offsets, a well effect, REML-estimated shrinkage (nothing hand-tuned), and
τ-integrated posteriors. It reads the existing pipeline outputs and changes none of them.

```bash
~/Documents/py_venv/bin/python scripts/s15d_unmixing_all.py     # all datasets + cross-environment comparison
```

**Answer: in principle yes, in these data no.** Composition moves the community rate by
only 0.001–0.017/h between cultures; one OD max-slope μ carries 0.009–0.058/h of noise.
- The forward check fails to confirm the identity. Composition-weighted count-derived
  rates predict within-transfer μ differences with a pooled slope of 0.48 (95% CI
  −0.12 to 1.07) over 6 independent environments, where 1 is expected.
- Unmixing finds no detectable variant-rate spread in any environment (bootstrap
  p ≥ 0.11, no held-out skill). It only bounds the SD at ≤ 0.04–0.13/h, consistent with
  the 0.009–0.024/h implied by the trajectories but much looser. Just 1–11 dominant
  variants per environment are individually resolvable, and they sit within ±0.05/h
  of the community level.
- Power: today's data would detect the trajectory-implied differences 0–7% of the
  time. 80% needs about 6–11× more precise community rates plus cultures that share
  variants (defined mixtures), because founder-effect winners are confounded with
  well effects.
- The s12 absolute rates, which spread 2–45× wider, fail the forward check (slope ≈ 0.1;
  CI excludes 1 in 6 of 8 environments) even though a spread that large would be
  detectable (power 56–87% in TFMN4 and TFMN7 4MXB). Community growth rejects the s12
  spread, which is consistent with s12's own `anchor/prior-driven` flags.

Outputs per dataset: `community_unmixing_{rates,summary,forward,signal_budget,cells,alleles,concordance,power}.csv`
and `figures/community_unmixing.png`; across environments:
`outputs_lims/comparison/community_unmixing_{environments,forward_meta}.csv` and
`figures/community_unmixing_environments.png`. Write-up: [`docs/COMMUNITY_UNMIXING.md`](docs/COMMUNITY_UNMIXING.md)
(METHODS §12).

## Repository layout

```
scripts/
  config.py            shared paths, constants, CLR + weighted-fit helpers
  s01_prepare_data.py  subset to 11 four-transfer Samples; tidy + depth tables
  s02_time_axis.py     transfer timing + generations/cycle from the OD file
  s03_estimate_growth.py   CLR weighted-slope -> per-(Sample,Candidate) selection coeff
  s04_growth_matrix.py     pivot to the variant x Sample growth matrix + summary
  s05_allele_effects.py    verA/verB marginals + neutral-drift null
  s06_figures.py           diagnostic plots
  s07_growth_matrix_figure.py   growth-matrix heatmap + distribution
  s08_od_bulk_rate.py      community mu_bulk + tau_exp from the OD curves
  s09_bridge_meta.py       cross-sample two-way bridge model (common relative scale)
  s09b_partial_pooling.py  EB shrinkage of variant effects toward allele means
  s10_allele_effects_graded.py  graded allele table + flagged OD-clock rate
  s11_falsification_figures.py  OD-anchor go/no-go + bridge graph + forest
  s12_global_growth_fit.py      global static per-variant rate (jax; counts + OD)
  s12b_growth_rate_error.py     Laplace + bootstrap + LOSO + sensitivity error
  newton_solver.py              damped Newton on the exact Hessian: converges the s12/s12b/s13 fits
  s14_segmented_growth.py       COMPLEMENTARY two-phase (breakpoint) per-variant fit
  s14b_segmented_summary.py     segmented rollups (model-selection audit, sample, allele)
  s14c_segmented_figures.py     segmented figure suite (overview, params, gallery, allele)
  s14d_model_comparison.py      1-var (s03) vs 4-var (s14) head-to-head (tables + figures)
  s14e_fit_error.py             focused 1-var vs 4-var fit-error comparison (table + figure)
  unmixing_core.py              REML engine for community unmixing (variance components, BLUPs, LOCO)
  s15_community_unmixing.py     COMPLEMENTARY: per-variant rates from community growth x composition
  s15b_unmixing_power.py        power of unmixing vs community-rate noise (simulation on the real design)
  s15c_unmixing_figures.py      community_unmixing.png (forward check, budget, LOCO, rates, power)
  s15d_unmixing_all.py          run s15/s15b/s15c on every dataset + cross-environment comparison
  run_all.py               run the whole pipeline in order
  lims01_extract.py        evaluate the LIMS DB; per-environment inputs -> lims_data/
  lims_run_all.py          run every LIMS environment (barcode + copy number) in parallel
  lims_compare.py          cross-environment comparison + outputs_lims/REPORT.md
  build_figure_atlas.py    figure_atlas.html: every figure, by dataset and environment, with captions
docs/
  METHODS.md                model derivation, identifiability, cross-sample integration
  DATA_DICTIONARY.md        every output file + column
  EXPERIMENTAL_REQUIREMENTS.md   what data gives which growth-rate quantity (+ absolute)
  LIMS_REANALYSIS.md        the LIMS DB evaluation + per-environment re-analysis
  COMMUNITY_UNMIXING.md     per-variant rates from community growth (s15): model, results, confounds
lims_data/                 per-environment inputs extracted from the LIMS DB (+ inventory/)
outputs_lims/              barcode/<env>/, copy_number/<env>/, comparison/, REPORT.md
outputs/
  growth_matrix_selection_per_cycle.csv        <-- HEADLINE: variants x samples x growth
  growth_matrix_selection_per_generation.csv
  selection_coefficients_long.csv              full per-(Sample,Candidate) table + flags
  sample_summary.csv                           per-Sample winners, richness, ranges
  allele_effects_verA.csv / allele_effects_verB.csv
  variant_bridged_relative.csv                 cross-sample variant effects (one scale)
  variant_pooled.csv                           partial-pooled variant effects
  sample_gauge.csv                             per-sample gauge gamma_c + anchor flags
  allele_growth_advantage.csv                  graded allele table (+ derived OD-clock)
  global_variant_growth_rates.csv              global static per-variant rate + error (s12/s12b)
  segmented_growth_rates.csv                   complementary two-phase breakpoint fit (s14)
  segmented_model_selection.csv                segmented decision audit + counts (s14b)
  segmented_sample_summary.csv                 per-culture acceleration rollup (s14b)
  segmented_allele_effects.csv                 per-allele acceleration rollup (s14b)
  model_comparison_summary.csv                 1-var vs 4-var head-to-head (s14d)
  model_comparison_by_trajectory.csv           per-trajectory 1-var vs 4-var + LOOCV (s14d)
  model_fit_error.csv / _by_trajectory.csv     1-var vs 4-var fit-error comparison (s14e)
  community_unmixing_*.csv                     per-variant rates unmixed from community growth (s15/s15b)
  intermediate/        tidy data, depth, OD time axis, OD bulk rate (mu_bulk)
  figures/             richness, sweeps, growth heatmap, OD-anchor falsification, global-growth fit,
                       segmented_{overview,parameters,gallery,allele}.png (s14c two-phase figures),
                       model_comparison{,_blindspot}.png (s14d 1-var vs 4-var),
                       model_fit_error.png (s14e fit-error comparison)
```

## The headline output

`outputs/growth_matrix_selection_per_cycle.csv` — **rows = variants (Candidate),
columns = Samples, cells = selection coefficient `s` per transfer-cycle.** A blank
cell = the variant is absent from that culture; the cell is omitted (NaN) when the
variant is seen at only one timepoint (not estimable). Read it alongside the
`quality` / `monotonic` flags in `selection_coefficients_long.csv`.

`s` is in **per-transfer-cycle** units (gauge-robust). Convert to per generation
(≈ ÷3.3) via the per-generation matrix, or to per hour via ÷26.4 h (measured) or
÷10 h (nominal) — see the time-axis note below.

## Key findings (first assessment)

- A clear **selective sweep** in every culture: richness collapses (e.g.
  48→27→17→9 variants) at fixed depth.
- Selection coefficients span roughly **−0.37 to +0.67 per cycle**; clean sweeps
  (e.g. `A83-B40`: freq 0.008→0.59, R²≈0.98) sit at the top.
- **verA `A81` wins 6/11 cultures** — but its marginal advantage is **within the
  neutral-drift envelope** (it wins by starting abundance / founder effect).
- **verA `A90` (+0.104/cycle) and `A78` (+0.061/cycle)** are the **robust,
  drift-confirmed** growth advantages, despite rarely winning a sweep outright.
  *Update (LIMS re-analysis): the deep 8-transfer amplicon of the same cultures does not
  reproduce these — ranked against the median allele, A90/A78 fall from the 94th/88th
  percentile (WGS) to the 60th/50th on the same four transfers, and to the 7th/23rd over all
  eight; see [`docs/LIMS_REANALYSIS.md`](docs/LIMS_REANALYSIS.md) §4.1.*

### Cross-sample integration + absolute rates (`s08`–`s11`)
- The 11 samples form **one connected bridge graph**, so variant effects integrate
  onto a **common relative scale** (`variant_bridged_relative.csv`).
- The OD growth curves give **one absolute number**: the community bulk rate
  **μ_bulk ≈ 0.3 h⁻¹** (doubling ~2 h; concX > concY).
- **Absolute per-variant OD/h is not identifiable** — the OD-anchor fails its go/no-go
  test (`corr(γ_c, μ_bulk) ≈ 0`) and adds no per-variant information; the allele
  "advantage" is only 2–12 % of μ_bulk. See `od_anchor_falsification.png` and
  **`docs/EXPERIMENTAL_REQUIREMENTS.md`** for what data would unlock true biomass/h.

### Global static-rate fit (`s12`/`s12b`)
- A single global optimization assigns each variant **one static rate** (shared across
  all samples) that jointly reproduces the relative counts (**freq R²≈0.95**) and the
  community OD; rates span **0.15–0.46 h⁻¹** (doubling 1.5–4.5 h) around μ_bar≈0.32.
- Rates come **with error** (Laplace SE, bootstrap CI, leave-one-sample-out
  heterogeneity, OD-weight sensitivity); the fit and every refit behind them are solved
  to convergence. Cross-sample heterogeneity is small (~0.01/h
  → rates really are near-static), but the **absolute level is anchor-dependent**
  (most rates flagged `mixed`/`anchor-driven`) — the relative ordering is what's
  robust. See `global_growth_fit.png` and METHODS §9.

### Complementary two-phase / breakpoint fit (`s14`)
`s03` and `s12` fit **one** rate; `s14` is a **complementary** regression (it does not
replace them) that lets the rate change **once**, fitting **four** parameters per
variant: **initial abundance** (intercept), **initial growth rate**, **final growth
rate**, and the **inter-sample transfer at which the rate switches** (a continuous
broken-stick with the knot at an interior sampled transfer). **Only an *increase* in
growth rate is permitted** (`r_final > r_init`); a variant whose data prefer a decrease
keeps the constant fit. It adopts the change only when that increasing fit genuinely
improves the fit (weighted `ΔBIC>6`, strong evidence) **and** the rate increases by
**>10%**; otherwise it keeps the constant fit — so the rate does not have to change. Of
the 66 WGS trajectories seen at all four transfers, **13 show a strong *increasing*
two-phase change** (variants that lose ground early then surge, inflecting near T6),
**47 are held constant because their best fit was a decrease** (not permitted), and the
rest stay constant. Where adopted, the constant fit is genuinely poor (median weighted
R² ≈ 0.31 → ≈ 0.96 two-phase; caveat #3 below). Acceleration **clusters by allele** —
verB `B26` accelerates in 5/5 of its testable variants, verA `A78`/`A81` in 4 each.

This ships with a full table+figure communication layer (parallel to the single-variable
assessment): rollup tables `segmented_{model_selection,sample_summary,allele_effects}.csv`
(`s14b`) and a figure suite `segmented_{overview,parameters,gallery,allele}.png` (`s14c`,
on the data-viz skill's CVD-safe palette) — model-selection + the increasing-only
constraint, the four fitted parameters (incl. an `r_init`→`r_final` dumbbell), every
adopted fit as small multiples, and per-allele tallies. The tables + overview are emitted
for **all datasets**; the two 3-transfer amplicon runs are not breakpoint-testable (a
two-phase model needs ≥4 timepoints) so they report all-constant with a reduced overview.
See METHODS §11.

**1-variable vs 4-variable comparison (`s14d`).** Because the models are **nested** (the
4-var reduces to the 1-var when `r_init==r_final`), a raw fit contest is rigged, so
`s14d` reports the fair axes — `model_comparison{,_blindspot}.png` +
`model_comparison_{summary,by_trajectory}.csv`. Honest findings: the deployed 4-var is
**identical to the 1-var on 224/237** trajectories and refines only 13; in-sample R²
rises 0.31→0.96 but that's *expected* (more parameters). The fair **out-of-sample
LOOCV** test shows the 4-var only out-predicts the 1-var when the breakpoint **location
is supplied** (RMSE ratio 0.53, 11/13) — once the elbow must be learned per fold it's
**parity** (0.92, 7/13), because 4 timepoints can't pin `τ`. So the 1-var stays the
right default for *prediction*, while the 4-var's value is *descriptive*: it exposes
dip-then-rise dynamics the single slope averages to near-zero (median |s|=0.20 for a 0.59
phase swing). See METHODS §11.6.

**Fit error, specifically (`s14e`).** Zooming in on error alone
(`model_fit_error{,_by_trajectory}.csv`, `model_fit_error.png`): where the 4-var is
deployed it cuts **in-sample** CLR RMSE ~7× (0.40→0.06, R² 0.87→1.00) and leaves it
**identical on the other 224/237** trajectories; the 1-var's residual is *structured*
(worst at the elbow — mean |resid| 0.72 at T6 — because a straight line can't bend). But
**out-of-sample** (LOOCV) the two are essentially tied (1.71 vs 1.69) — the in-sample
drop is mostly overfitting. So the 4-var fits the *observed* trajectory much better but
does not predict *unseen* timepoints better at 4 transfers. See METHODS §11.7.

## ⚠️ Three things to know before using the numbers

1. **Relative, not absolute.** Each `s` is growth relative to the community mean of
   *its own culture*. Absolute per-variant growth rates are **not identifiable**
   from these data (compositional counts; OD is at stationary plateau when
   sampled). See METHODS §4.
2. **The time axis is ~26.4 h/transfer, not 10 h.** The OD instrument timestamps
   are unambiguous. This only rescales per-*hour* numbers (by 2.64×); per-cycle and
   per-generation are unaffected. **Tell me which convention you want for any
   per-hour reporting.**
3. **A single slope is a first-order summary.** ~76 % of fully-sampled trajectories
   are non-monotone (most of the sweep is in the unobserved T6→T13 gap). Filter to
   `quality ∈ {high, good}` for the cleanest estimates; the recommended upgrade is a
   hierarchical, per-interval Bayesian fit (METHODS §6).

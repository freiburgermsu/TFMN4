# Community unmixing — per-variant growth rates from community growth (`s15`)

**Question.** Is a culture's measured community growth rate the abundance-weighted sum of
its variants' growth rates? If so, can each variant's growth rate be recovered from the
community data directly, instead of from how its relative frequency changes over time?

**Short answer.** **In principle yes; in these data, no.** During exponential growth a culture's rate
*is* the abundance-weighted mean of its variants' rates (μ = Σᵢ fᵢ rᵢ). But the differences
in community growth that composition can produce between cultures here are small: about
0.001–0.017/h (SD across cultures), judged from the read-trajectory rates. The OD-derived
community rate has a per-cell noise of 0.009–0.058/h, 2–10× larger. Consequently:

1. **Composition × variant rate does not detectably predict community growth.** Over the
   six independent environments the pooled slope of μ on the composition-weighted
   count-derived rates is **0.48 (95% CI −0.12 to 1.07)** where 1 is expected. That
   confirms neither 1 (p = 0.09) nor 0 (p = 0.12). Weighting by the s12 rates
   instead gives slopes near 0.1 whose CIs exclude 1 in 6 of 8 environments. Because
   the s12 spread is large enough to be seen, that result rejects it rather than
   failing to confirm it (§2.1).
2. **Unmixing recovers no per-variant rate structure.** No environment shows a
   detectable spread of variant rates (bootstrap p ≥ 0.11), and held-out cultures are
   predicted no better than by the composition-blind model. The community data only
   bound the spread: SD ≤ 0.04–0.13/h, against the 0.009–0.024/h implied by the read
   trajectories.
3. **It is a power problem, not just a null result.** If the trajectory-implied rates
   are true, these data would detect them 0–7% of the time, i.e. at the
   false-positive rate. 80% power needs the community rate measured about 6–11× more
   precisely (noise ×0.09–0.16) in TFMN4, TFMN7 guaiacol ACN3788 and TFMN7 4MXB. It is
   not reached even at 20× in the other four environments. There, either each
   dominant variant is confined to one culture, so its effect is indistinguishable
   from a well effect, or selection is too weak to make cultures differ.

Per-variant absolute rates come out for only 1–11 dominant variants per environment
(data-only SE ≤ 0.05/h), and they sit within ±0.05/h of the community level. The relative
rates from read trajectories (s03/s09, and the ordering of s12, not its absolute
spread) remain the informative per-variant estimates. The community data are
consistent with them but add essentially nothing per variant.

This analysis is **complementary**: it reads the existing pipeline outputs (s08 community
rates, the per-cell read fractions, and for comparison only s09b/s12) and writes new files
(`community_unmixing_*.csv`, `figures/community_unmixing.png`); it changes no existing
output. Code: `scripts/unmixing_core.py` (estimation engine), `s15_community_unmixing.py`,
`s15b_unmixing_power.py`, `s15c_unmixing_figures.py`, `s15d_unmixing_all.py` (all datasets +
cross-environment comparison). Columns: [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md).

```bash
~/Documents/py_venv/bin/python scripts/s15d_unmixing_all.py      # every dataset + comparison (~20 min)
TFMN4_DATASET=lims_TFMN7_methoxybenzoate_ACN3788_amplicon \
  ~/Documents/py_venv/bin/python scripts/s15_community_unmixing.py   # one environment
```

---

## 1. The model

During exponential growth a mixed culture's specific growth rate is the abundance-weighted
mean of its members' rates — the replicator identity that s08 already cites:

    μ_community = d ln N / dt = Σᵢ fᵢ rᵢ

Every culture × transfer cell with a reliable s08 rate μ_{c,t} and sequenced composition
f_{c,t,·} is one linear equation in the unknown absolute rates rᵢ. Across many cells of
different make-up the system can, in principle, be inverted ("unmixed"). The fitted model:

    μ_{c,t} = α_t + g_c + Σᵢ f_{c,t,i} rᵢ + ε_{c,t},      rᵢ = m + uᵢ

| term | meaning | how it is set |
|---|---|---|
| f_{c,t,i} | read fraction of variant i in that cell (rows sum to 1) | data |
| m | community level [1/h] | intercept (identified because Σᵢ f = 1) |
| uᵢ | variant deviation | random: N(0, τ²) iid (M1), or verA + verB + residual (M2) |
| α_t | per-transfer offset | fixed; offsets average 0 over the repo's reference transfers |
| g_c | per-culture (well) effect | random: N(0, τ_c²) |
| ε | noise | N(0, κ·se²_{c,t} + σ²_t): s08's slope SE rescaled by κ, plus a per-transfer floor |

**Nothing is hand-tuned.** τ, τ_c, κ and every σ_t are restricted-maximum-likelihood (REML)
estimates, so how far each variant is shrunk toward the community level is decided by the
data — an empirical-Bayes ridge whose penalty is noise/τ². If the data hold no composition
signal, REML returns τ = 0 and every variant collapses onto m. (s12, by contrast, fixes its
ridge and OD weights by hand.) The REML gradient is analytic; the engine is checked against
finite differences and simulation (posterior z-scores have SD 1.00 when the variances are
known).

**Headline rates are averaged over τ.** Plugging in τ̂ is over-confident exactly when the
signal is weak: when REML collapses τ̂ toward 0, every variant comes out as m ± (almost
nothing). In simulation on a 20-culture design the plug-in posterior's z-scores had SD up to
4 at a small true τ. The reported `r_unmix_per_h` therefore integrates over τ (flat prior on
[0, 0.5]/h, the other variances profiled), which is calibrated when the signal is strong
(z SD ≈ 1.0) and conservative when it is weak.

### 1.1 Design decisions (each has a sensitivity row in `community_unmixing_summary.csv`)

- **Per-transfer offsets α_t.** Cycle-level effects that are not compositional — TFMN7's slow
  first cycle (0.13–0.16/h in every environment), plate and medium batches — must not be
  blamed on whichever variants dominate that cycle. With offsets, composition can only
  explain differences *between cultures within a transfer* (including culture-specific
  changes over time). The absolute level m is pinned by the repo's reference transfers
  (`RELIABLE_OD_TRANSFERS`, the last two sequenced ones), as for μ_bar in s08/s12.
  → `identity_reference_only` fits the literal μ = Σ f r on the reference transfers alone
  (no offsets, no culture effect).
- **All s08-reliable cells at sequenced transfers are used**, not only the reference
  transfers: the offsets make the slow early cycles harmless and every between-culture
  contrast is an extra equation.
- **Composition = the cell's own end-of-cycle (harvest) reads**, available for every cell.
  → `inoculum_composition` uses the previous transfer's reads (the inoculum of that cycle)
  where that transfer was sequenced.
- **A culture (well) effect g_c** keeps a persistent well effect from being credited to that
  well's dominant variant. → `no_culture_effect`.
- **Per-transfer noise floors σ_t.** An iid variant effect adds variance τ²·Σᵢ fᵢ² to a cell:
  large where one variant dominates (late transfers), near zero in a diverse culture (early
  ones). With a single pooled floor, extra measurement noise at the late, dominated transfers
  is indistinguishable from "variant effects" — this produced spurious detections (ACN3882
  guaiacol, TFMN7 4MXB) before the floors were made per transfer. The data strongly prefer
  per-transfer floors (TFMN7 4MXB: REML AIC −191.9 vs −136.9 with one pooled floor).
  → `pooled_noise_floor`.
- **s08's SE is rescaled, not trusted** (κ). Its 3-reading-window slope SE is a rough proxy;
  in the WGS run it exceeds the entire between-culture SD of μ.
- **Construct × transfer effect** (sensitivity only). Replicate cultures of one construct
  (sub-library) share variants *and* sit in one plate column, so a construct- or column-level
  shift at a transfer looks like the effect of their shared variants.
  → `construct_by_transfer_effect`.

### 1.2 Evidence that composition explains community growth

- **Likelihood ratio** of M1 (and M2) against the composition-blind M0, with a χ̄² boundary
  p-value and a parametric-bootstrap p-value (200 draws under the fitted M0).
- **Leave-one-culture-out (LOCO) prediction**: fit on the other cultures, predict the held-out
  culture's μ from its composition (its own culture effect unknown); skill = 1 − MSE(M1)/MSE(M0).
- **Forward check** (the first question, with rates obtained *without* OD): the count-derived
  relative rates (s09b `beta_pooled_per_cycle` / τ_exp, from read trajectories only), weighted
  by each cell's composition, should predict the within-transfer differences in μ with
  **slope 1** (GLS with offsets and the M0 covariance). The s12 rates are shown alongside but
  are partly circular (s12 was fit with the OD anchor).
- **Signal budget**: the spread of μ across cultures that the count-derived rates predict vs
  the observed spread vs the fitted noise.
- **Power** (`s15b`): simulate μ on the real design with the count-derived rates as the truth
  and the fitted M0 nuisance terms, scale the noise (×1 = today … ×0.05), refit, and record the
  detection rate and how well the unmixed deviations recover the truth.
- **Identifiability per variant**: `se_data_only` = the SE a variant's rate would have as a
  single extra fixed effect in M0 (prior-free); `resolvable` = SE ≤ 0.05/h.

---

## 2. Results (all LIMS barcode environments; `outputs_lims/comparison/community_unmixing_environments.csv`)

| environment | cultures / cells | level m [1/h] | noise SD / cell | composition-predicted SD | observed SD | forward slope (95% CI) | variant SD τ̂ (95% upper) | bootstrap p | held-out skill | resolvable / in design | power today | noise × for 80% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TFMN4 4MXB amplicon | 11 / 63 | 0.306 | 0.026 | 0.005 | 0.044 | 1.47 (−0.19, 3.12) | 0.033 (0.084) | 0.18 | −0.000 | 5 / 1,574 | 0.02 | ×0.09 |
| TFMN4 4MXB WGS | 11 / 26 | 0.297 | 0.056 | 0.017 | 0.045 | −0.11 (−0.96, 0.75) | 0 (0.043) | 1.00 | +0.053 | 6 / 197 | 0.03 | not reached |
| TFMN7 guaiacol ACN3788 | 10 / 38 | 0.304 | 0.031 | 0.003 | 0.028 | 0.19 (−1.93, 2.32) | 0.060 (0.100) | 0.11 | −0.023 | 4 / 2,563 | 0.06 | ×0.11 |
| TFMN7 guaiacol ACN3882 | 9 / 17 | 0.296 | 0.009 | 0.004 | 0.018 | −0.94 (−3.68, 1.79) | 0.031 (0.052) | 0.16 | +0.058 | 7 / 4,327 | 0.01 | not reached |
| TFMN7 isovanillate | 4 / 20 | 0.273 | 0.018 | 0.005 | 0.018 | 1.48 (−0.12, 3.09) | 0 (0.130) | 1.00 | −0.576 | 1 / 1,272 | 0.05 | not reached |
| TFMN7 4MXB | 19 / 86 | 0.286 | 0.058 | 0.009 | 0.058 | 0.06 (−0.72, 0.85) | 0.012 (0.059) | 0.20 | −0.008 | 11 / 2,703 | 0.07 | ×0.16 |
| TFMN7 veratrate | 4 / 20 | 0.244 | 0.011 | 0.001 | 0.012 | 2.38 (−0.91, 5.67) | 0 (0.096) | 1.00 | −0.013 | 5 / 1,565 | 0.00 | not reached |
| TFMN4 4MXB amplicon, excl. A183 | 11 / 63 | 0.308 | 0.026 | 0.005 | 0.044 | 1.20 (−0.37, 2.77) | 0.027 (0.074) | 0.18 | −0.002 | 5 / 1,555 | 0.04 | ×0.12 |

SDs are across cultures within a transfer (median over transfers), in 1/h. "Noise × for
80%" is how much smaller the community-rate noise would have to be for the M1 test to
detect the trajectory-implied variant differences 80% of the time ("not reached": not even
at ×0.05). The repo's original WGS run (`outputs/`) reproduces the LIMS WGS row exactly.

### 2.1 The forward check (question 1)

Within a transfer, cultures whose composition favours variants that the read trajectories
call fast should grow faster, with slope 1. They do not do so detectably. Individual
slopes range from −0.94 to 2.38 with wide CIs. The two best-powered environments, TFMN4
WGS and TFMN7 4MXB, have CIs that exclude 1. Pooled over the six independent
environments (`community_unmixing_forward_meta.csv`; the TFMN4 WGS, amplicon and
excl-A183 runs share one set of OD cells, so one of them is used at a time):

| TFMN4 entry | pooled slope (95% CI) | p (slope = 0) | p (slope = 1) | I² |
|---|---|---|---|---|
| amplicon (primary) | 0.48 (−0.12, 1.07) | 0.12 | 0.09 | 0.21 |
| amplicon, excl. A183 | 0.45 (−0.14, 1.05) | 0.13 | 0.07 | 0.13 |
| WGS | 0.17 (−0.34, 0.69) | 0.50 | 0.002 | 0.08 |

The reason is the **signal budget** (panel b of each figure). The spread of μ that
composition predicts is 0.001–0.017/h, while the observed spread across cultures is
0.012–0.058/h and the fitted noise is 0.009–0.058/h. Most of the observed spread is
therefore noise or non-compositional well and plate effects. Only 3–22% of the
composition term's variation is within a culture over time, the part that cannot be
confused with a well effect; the rest is between transfers (absorbed by the offsets) or
between cultures.

**Which rates count as "the truth".** The budget, the power analysis and the headline
forward check use the s09b rates. They come from read trajectories alone, so no OD
enters them, and they are the fair truth for asking what the OD data add. The s12 global
rates are on the same per-hour scale but spread 2–45× wider (SD across variants
0.027–0.46/h, against 0.009–0.024/h), because s12 also fits the OD and carries its own
prior and time axis.

**The community data reject the s12 spread.** Weighting each cell's composition by the
s12 rates predicts within-transfer differences of μ that the cultures do not show.
The slopes are near 0.1, and their CIs exclude 1 in 6 of 8 environments
(`community_unmixing_forward.csv`, row `s12_global_rate`): TFMN4 amplicon 0.11
(−0.26, 0.48), WGS 0.13 (−0.35, 0.62), guaiacol ACN3788 0.12 (−0.09, 0.33),
ACN3882 −0.03 (−0.13, 0.07), TFMN7 4MXB −0.15 (−0.31, 0.02), and excl. A183 0.07
(−0.23, 0.36). Unlike the count-derived case, this is not a power failure. s12-sized
differences would be detected by the unmixing LR test 56–87% of the time at today's
noise in TFMN4 and TFMN7 4MXB (`community_unmixing_power.csv`, `truth = s12`), and the
directional forward check is sharper still. In those six environments the variant
differences can be at most about 0.02–0.6× the s12 spread. This holds even though s12
was fit with an OD anchor, and it independently supports s12's own flag that most of its
absolute rates are anchor- or prior-driven (METHODS §9).

### 2.2 Unmixing (question 2)

Under the primary model no environment shows variant effects: M1 versus the
composition-blind M0 gives bootstrap p = 0.11–1.00, and the allele-additive M2 gives
0.06–1.00. Held-out skill is ≤ 0.06, and negative in five environments. In the
4-culture environments (isovanillate, veratrate) the LOCO fits are unstable (skill
down to −0.58). With so few cultures each held-out fit loses a quarter of the data.

What the community data do establish is an **upper bound** on how different the
variants can be. The 95% upper bound on the SD of variant rates is 0.04–0.13/h, 2–10×
the 0.009–0.024/h implied by the read trajectories. The two sources are consistent,
but the community data are far less informative. Only the few variants that dominate
cells are individually resolvable (`resolvable`, data-only SE ≤ 0.05/h). Their unmixed
rates stay within ±0.05/h of the community level, with 95% half-widths of 0.02–0.10/h
(panel d). Their ranks do not agree with the count-derived ranks
(`community_unmixing_concordance.csv`; for variants with peak frequency ≥ 0.10,
Spearman −0.66 to 0.37, none significant after accounting for 8 environments).

### 2.3 Apparent signals that turned out to be confounds

Every apparent "detection" seen while building the analysis traced to something other
than variant growth. These are why the primary model has the structure it has:

- **Noise that grows as cultures sweep.** With one pooled noise floor, ACN3882 guaiacol
  (cells at T1 and T17 only) and TFMN7 4MXB showed composition effects (p ≈ 0.005).
  T1 is hyper-diverse (n_eff ≈ 230) and T17 is dominated (n_eff ≈ 1.2), so the iid
  variant term (variance τ²·Σf²) simply absorbed the larger noise of the late,
  dominated cells. With per-transfer noise floors (strongly preferred: REML AIC
  −191.9 vs −136.9 in TFMN7 4MXB) the effect vanished (p = 0.16, 0.20).
- **A transient sub-library/plate-column effect (TFMN7 4MXB).** At T3/T4 the
  sub-library 4, 5 and 9 cultures (plate columns 4, 5, 8) grow at 0.47–0.79/h, against
  0.24–0.36/h for sub-libraries 1, 2 and 6; by T17 all are 0.21–0.30/h. Replicate
  cultures of a sub-library share variants, so models that do not absorb this find
  "variant effects": `pooled_noise_floor`, `inoculum_composition`,
  `identity_reference_only` and `construct_by_transfer_effect` give asymptotic χ̄²
  p = 0.0001–0.03 (sensitivities are not bootstrapped).
  Their implied spreads (0.05–0.14/h) are 3–10× what the trajectories allow, and the
  forward slope there is 0.06 (CI −0.72 to 0.85). This is a transfer-specific
  construct- or column-level growth effect, not variant growth.
- **Well effects labelled as founder winners (TFMN4).** Without a culture effect, TFMN4
  shows a composition signal (asymptotic p = 0.0005; 0.001 without A183; τ ≈ 0.07/h). Each
  variant carrying it dominates exactly one culture (A196-B168 in
  concX_smallLib…cleanup.3, A81-B6 in concX_largeLib_SpeI_cleanup.3, …), and the
  unmixed rates do not follow the count-derived ones (Spearman 0.18, p = 0.28). With
  founder-effect sweeps, a culture-specific winner and a well effect are the same
  column of data. Only variants shared across cultures, or composition changes within a
  culture, can separate them.

### 2.4 What it would take (`community_unmixing_power.csv`, panel f; cross-environment panel d)

In simulations on each real design, with the read-trajectory rates as the truth:

- **Precision.** At today's noise, detection is 0–7%, the false-positive rate. 80% needs
  the community-rate noise cut to about ×0.09–0.16 in TFMN4 amplicon, guaiacol
  ACN3788 and TFMN7 4MXB. Even then the recovered rates correlate only about 0.6–0.7
  with the truth on the dominant variants.
- **Design.** In TFMN4 WGS and isovanillate, precision alone is not enough. The
  dominant variants are culture-specific, so a well effect absorbs them; detection
  reaches 80% (at about ×0.26) only if wells are assumed interchangeable (no culture
  effect), and the TFMN4 sensitivity (§2.3) shows that assumption is unsafe. In
  ACN3882 guaiacol (17 cells at two transfers) and veratrate (weak selection: the
  composition term varies by only 0.001–0.004/h), 80% is not reached even then.

Unmixing community growth into per-variant rates would therefore need cultures of
**known, overlapping composition**: arrayed defined mixtures, or replicate wells seeded
with the same variants at different ratios. It would also need a community rate several-fold
more precise than one max-slope window, e.g. dense OD reads fitted with a growth model,
or replicate wells per mixture. Monoculture growth curves (EXPERIMENTAL_REQUIREMENTS
Goal B) remain the direct route to intrinsic per-variant rates.

---

## 3. Caveats

- **Composition timing.** Harvest (end-of-cycle) reads are paired with a within-cycle
  maximum slope. The inoculum-composition sensitivity, which is available only where
  the previous transfer was sequenced, does not change the conclusions except in TFMN7
  4MXB, where it is driven by the T3/T4 construct effect (§2.3).
- **Read fractions are treated as exact.** Their sampling error is small at amplicon
  depth (~4,000 reads) and moderate for WGS (~200 reads); it would attenuate a real
  composition signal slightly, not create one.
- **Max-slope rate.** s08's μ is the steepest 3-reading window of ln OD, which is noisy
  per cell. A model-based growth-curve fit would reduce the noise and is the cheapest
  lever in §2.4.
- **Static rates.** Like s12, the model assumes each variant's rate is the same at
  every transfer and in every culture. The two-phase results (s14) show that this is
  an approximation.
- **Multiplicity.** Eight environments (six independent) and five sensitivities each.
  The isolated p < 0.05 sensitivity results are those explained in §2.3.


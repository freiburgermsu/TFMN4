"""
s15c - Figure for the community-unmixing analysis (s15/s15b): figures/community_unmixing.png

  a  Forward check: within-transfer community rate vs the composition-weighted count-derived
     rates (no OD used to make them); expected slope 1 vs the fitted slope.
  b  Signal budget per transfer (log scale): spread of the community rate that composition
     predicts vs the observed spread across cultures vs the measurement noise.
  c  Leave-one-culture-out: held-out community rates predicted from composition (M1) vs
     the composition-blind model (M0).
  d  Unmixed absolute rates of the best-resolved variants (+/- 95% CI, tau-integrated)
     beside the community level and the count-derived rate on the same scale.
  e  Identifiability map: each variant's prior-free (data-only) SE vs its peak frequency.
  f  Power: detection rate of the count-implied variant differences vs community-rate noise
     (and of the s12-implied differences, which are ~10x larger).

Palette: the data-viz skill's validated default (the s14c roles): blue = the unmixing
result, orange = the count-derived / alternative series, gray ink = reference & observed.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from s14c_segmented_figures import (styled, SURFACE, INK, INK2, MUTED, GRID, BASELINE, BLUE,
                                    ORANGE, AQUA)

SE_RESOLVABLE = 0.05
N_FOREST = 14


def _panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=10.5)


def _note(ax, text, loc="upper left"):
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right")
    y, va = (0.97, "top") if "upper" in loc else (0.03, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color=INK2,
            bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID, lw=0.6))


@styled
def main():
    need = ["community_unmixing_cells.csv", "community_unmixing_summary.csv",
            "community_unmixing_forward.csv", "community_unmixing_rates.csv",
            "community_unmixing_signal_budget.csv"]
    if not all((C.OUT / f).exists() for f in need):
        print("[s15c] no s15 outputs for this dataset (skipped upstream); no figure.")
        return
    cells = pd.read_csv(C.OUT / "community_unmixing_cells.csv")
    summ = pd.read_csv(C.OUT / "community_unmixing_summary.csv").set_index("model")
    fwd = pd.read_csv(C.OUT / "community_unmixing_forward.csv").set_index("predictor")
    rates = pd.read_csv(C.OUT / "community_unmixing_rates.csv")
    bud = pd.read_csv(C.OUT / "community_unmixing_signal_budget.csv")
    pw_path = C.OUT / "community_unmixing_power.csv"
    power = pd.read_csv(pw_path) if pw_path.exists() else None
    m1 = summ.loc["M1_iid_variants"]
    m_hat = float(summ.loc["M0_composition_blind", "m_hat_per_h"])

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    (a, b, c), (dd, e, f) = axes

    # ---- a: forward check --------------------------------------------------------
    dm = lambda s: s - s.groupby(cells.transfer).transform("mean")
    x = dm(cells.composition_term_counts_per_h)
    y = dm(cells.mu_obs_per_h)
    a.scatter(x, y, s=34, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3,
              label="culture × transfer cell")
    fc = fwd.loc["counts_only_beta_pooled_over_tau_exp"]
    xs = np.linspace(x.min(), x.max(), 50) if np.ptp(x) > 0 else np.array([0, 0])
    a.plot(xs, xs, color=INK, lw=2, ls="--", label="expected (slope 1)")
    a.plot(xs, fc.slope_k * xs, color=ORANGE, lw=2, label=f"fitted (slope {fc.slope_k:.2f})")
    a.axhline(0, color=BASELINE, lw=0.8); a.axvline(0, color=BASELINE, lw=0.8)
    a.set_xlabel("composition-weighted count-derived rate\n(minus transfer mean) [1/h]")
    a.set_ylabel("community rate μ (minus transfer mean) [1/h]")
    lo, hi = y.min(), y.max()
    a.set_ylim(lo - 0.05 * (hi - lo), hi + 0.55 * (hi - lo))      # headroom for the key
    a.legend(loc="upper right", fontsize=8, frameon=False)
    _note(a, f"slope {fc.slope_k:.2f}  95% CI [{fc.ci95_lo:.2f}, {fc.ci95_hi:.2f}]\n"
             f"within-transfer r = {fc.within_transfer_pearson:.2f}")
    _panel(a, "a", "Does composition × rate predict community growth?")

    # ---- b: signal budget ------------------------------------------------------------
    bb = bud.dropna(subset=["sd_mu_observed"]).reset_index(drop=True)
    yy = np.arange(len(bb))
    series = [("sd_composition_predicted", BLUE, "o", "spread predicted by composition"),
              ("sd_mu_observed", INK2, "s", "observed spread across cultures"),
              ("noise_sd_model", ORANGE, "D", "measurement noise (fitted)")]
    vals = bb[[c for c, *_ in series]].to_numpy(float)
    for i in range(len(bb)):
        v = vals[i][np.isfinite(vals[i]) & (vals[i] > 0)]
        if len(v):
            b.plot([v.min(), v.max()], [i, i], color=GRID, lw=2.5, zorder=1)
    for col, colr, mk, lab in series:
        b.scatter(bb[col], yy, marker=mk, s=60, color=colr, edgecolor=SURFACE, linewidth=1.2,
                  label=lab, zorder=3)
    b.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    b.xaxis.set_major_locator(FixedLocator([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    b.xaxis.set_minor_locator(NullLocator())
    b.set_yticks(yy, [f"T{t} (n={n})" for t, n in zip(bb.transfer, bb.n_cells)])
    b.set_ylim(len(bb) - 0.4, -1.9)                                 # top headroom for the key
    b.set_xlabel("SD across cultures [1/h] (log scale)")
    b.legend(loc="upper left", fontsize=8, frameon=False, ncol=1)
    b.grid(axis="y", visible=False)
    _panel(b, "b", "Signal budget per transfer")

    # ---- c: LOCO -------------------------------------------------------------------
    ok = cells.loco_pred_M1.notna() & cells.loco_pred_M0.notna()
    cc = cells[ok]
    lo = min(cc.mu_obs_per_h.min(), cc.loco_pred_M0.min(), cc.loco_pred_M1.min())
    hi = max(cc.mu_obs_per_h.max(), cc.loco_pred_M0.max(), cc.loco_pred_M1.max())
    c.plot([lo, hi], [lo, hi], color=BASELINE, lw=1.2, zorder=1)
    c.scatter(cc.loco_pred_M0, cc.mu_obs_per_h, s=40, facecolor="none", edgecolor=INK2,
              linewidth=1.3, label="composition-blind (M0)", zorder=2)
    c.scatter(cc.loco_pred_M1, cc.mu_obs_per_h, s=26, color=BLUE, edgecolor=SURFACE,
              linewidth=1, label="+ variant rates (M1)", zorder=3)
    c.set_xlabel("held-out prediction (culture left out) [1/h]")
    c.set_ylabel("observed community rate μ [1/h]")
    c.legend(loc="center right", fontsize=8, frameon=False)
    pb = m1.p_bootstrap
    _note(c, f"M1 variant SD τ = {m1.sd_var:.3f}/h (95% upper {m1.tau_var_upper95_bayes:.3f})\n"
             f"LR vs M0 = {m1.lr_vs_M0:.2f}, bootstrap p = {pb:.3f}\n"
             f"held-out skill {m1.loco_skill_vs_M0:+.3f}\n"
             f"cultures better / worse: {int(m1.loco_cultures_better)} / "
             f"{int(m1.loco_cultures_worse)} of {int(m1.loco_n_cultures)}", loc="lower right")
    _panel(c, "c", "Predicting held-out cultures")

    # ---- d: forest of best-resolved variants -----------------------------------------
    top = rates[rates.in_design].nsmallest(N_FOREST, "se_data_only").iloc[::-1]
    yy = np.arange(len(top))
    dd.axvline(m_hat, color=INK2, lw=1.2, ls="--", zorder=1)
    dd.errorbar(top.r_unmix_per_h, yy, xerr=1.96 * top.r_unmix_sd, fmt="o", color=BLUE,
                ms=6, lw=2, capsize=0, label="unmixed (community data)", zorder=3)
    cnt = m_hat + top.counts_rel_per_h
    dd.scatter(cnt, yy, marker="D", s=30, facecolor="none", edgecolor=ORANGE, linewidth=1.5,
               label="count-derived", zorder=4)
    dd.set_yticks(yy, top.Candidate, fontsize=8)
    for tl, r in zip(dd.get_yticklabels(), top.resolvable):
        tl.set_color(INK if r else MUTED)
    dd.grid(axis="y", visible=False)
    dd.set_ylim(-0.7, len(top) + 0.9)                               # top headroom for the key
    dd.set_xlabel(f"absolute growth rate [1/h]   (dashed = community level {m_hat:.3f}/h)")
    dd.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    _panel(dd, "d", f"Best-resolved variants (gray name: SE > {SE_RESOLVABLE}/h)")

    # ---- e: identifiability map -------------------------------------------------------
    r = rates[rates.in_design & np.isfinite(rates.se_data_only)]
    res = r.resolvable
    e.scatter(r.max_freq[~res], r.se_data_only[~res], s=10, color=MUTED, alpha=0.55,
              edgecolor="none", label="not resolvable")
    e.scatter(r.max_freq[res], r.se_data_only[res], s=36, color=BLUE, edgecolor=SURFACE,
              linewidth=1, label=f"resolvable (n={int(res.sum())})", zorder=3)
    e.axhline(SE_RESOLVABLE, color=INK, lw=1.2, ls="--")
    e.set_xscale("log"); e.set_yscale("log")
    e.set_xlabel("peak frequency of the variant in any cell")
    e.set_ylabel("data-only SE of its rate [1/h]")
    e.legend(loc="upper right", fontsize=8, frameon=False)
    _note(e, f"{int(r.shape[0])} variants in the design;\nSE line = {SE_RESOLVABLE}/h",
          loc="lower left")
    _panel(e, "e", "Which variant rates can the data pin?")

    # ---- f: power ----------------------------------------------------------------------
    if power is not None and len(power):
        if "truth" not in power:
            power = power.assign(truth="counts")
        for tr, cfg, colr, lab in (("counts", "with_culture_effect", BLUE, "count-derived truth{}, primary model"),
                                   ("counts", "without_culture_effect", ORANGE, "count-derived truth, no culture effect"),
                                   ("s12", "with_culture_effect", AQUA, "s12 rates as truth{}, primary model")):
            p = power[(power.truth == tr) & (power.config == cfg)].sort_values("noise_multiplier", ascending=False)
            if p.empty:
                continue
            lab = lab.format(f" (SD {p.true_sd_variant_rates.iloc[0]:.3f}/h)")
            f.plot(p.noise_multiplier, p.detection_rate, "-o", color=colr, lw=2, ms=7,
                   markeredgecolor=SURFACE, markeredgewidth=1.2, label=lab)
        f.set_xscale("log"); f.invert_xaxis()
        f.axhline(0.8, color=INK2, lw=1, ls=":"); f.axhline(0.05, color=BASELINE, lw=1, ls=":")
        xmin = float(power.noise_multiplier.min())
        f.text(xmin, 0.81, "80% power ", color=INK2, fontsize=8, va="bottom", ha="right")
        f.set_ylim(-0.03, 1.5)                                       # headroom for the key
        f.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        xt = sorted(power.noise_multiplier.unique(), reverse=True)
        f.set_xticks(xt, [f"×{v:g}" for v in xt])
        f.minorticks_off()
        p1 = power[(power.truth == "counts") & (power.config == "with_culture_effect")
                   & (power.noise_multiplier == 1)].iloc[0]
        f.set_xlabel(f"community-rate noise (×1 = today, SD {p1.noise_sd_per_cell:.3f}/h per cell)")
        f.set_ylabel("detection rate (p < 0.05)")
        f.legend(loc="upper left", fontsize=8, frameon=False)
    else:
        f.text(0.5, 0.5, "power simulation not run", ha="center", transform=f.transAxes)
    _panel(f, "f", "Power: could the data detect the implied rates?")

    name = C.DATASET if not C.IS_LIMS else C.LIMS["name"]
    fig.suptitle(f"Community unmixing: per-variant growth rates from community growth "
                 f"({name}; level {m_hat:.3f}/h)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = C.FIG / "community_unmixing.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[s15c] wrote {out.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()

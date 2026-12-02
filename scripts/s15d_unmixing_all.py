"""
s15d - Run the community-unmixing stages (s15, s15b, s15c) on every dataset, then compare
the LIMS environments side by side.

    ~/Documents/py_venv/bin/python scripts/s15d_unmixing_all.py              # run + compare
    ~/Documents/py_venv/bin/python scripts/s15d_unmixing_all.py --compare-only

Each dataset runs in its own process (config.py binds TFMN4_DATASET at import). The stages
only read the existing pipeline outputs of that dataset (s01/s02/s08 intermediates, s09b,
s12, s05), so the regular pipeline must have run first. Datasets with fewer than three
independent cultures (the B4-only amplicon runs) are skipped by s15 itself.

Comparison outputs (outputs_lims/comparison/):
  community_unmixing_environments.csv   one row per LIMS environment: forward check, variant
                                        spread bound, LR tests, held-out skill, power, and the
                                        sensitivity p-values
  figures/community_unmixing_environments.png   the same, as four aligned dot plots
  community_unmixing_forward_meta.csv   inverse-variance pooled forward-check slope over the
                                        INDEPENDENT environments (the TFMN4 WGS, amplicon and
                                        excl-A183 runs share one set of OD cells, so only one
                                        of them enters each pooled estimate)
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
PY = sys.executable
MANIFEST = ROOT / "lims_data" / "manifest.json"
CMP = ROOT / "outputs_lims" / "comparison"
STAGES = ("s15_community_unmixing.py", "s15b_unmixing_power.py", "s15c_unmixing_figures.py")
BASE_DATASETS = ("wgs", "amplicon_4MXB", "amplicon_pyruvate")


def lims_datasets():
    return [d for d in json.loads(MANIFEST.read_text())["barcode_datasets"]]


def run_all():
    ids = list(BASE_DATASETS) + [d["id"] for d in lims_datasets()]
    for ds in ids:
        print(f"===== {ds}", flush=True)
        env = dict(os.environ, TFMN4_DATASET=ds)
        for st in STAGES:
            r = subprocess.run([PY, str(SCRIPTS / st)], env=env, cwd=ROOT)
            if r.returncode:
                raise SystemExit(f"{st} failed on {ds}")


def short_name(d):
    assay = "WGS" if d["assay"] == "wgs" else "amplicon"
    carbon = {"methoxybenzoate": "4MXB"}.get(d["carbon"], d["carbon"])
    tag = " (excl. A183)" if "excl_A183" in d["id"] else ""
    return f"{d['experiment'].replace('verAB', '')} {carbon} {d['strain']} {assay}{tag}"


def needed_multiplier(p, cfg, target=0.8):
    """Noise multiplier at which detection reaches `target` (log-linear interpolation)."""
    q = p[p.config == cfg].sort_values("noise_multiplier", ascending=False)
    x, y = np.log(q.noise_multiplier.to_numpy()), q.detection_rate.to_numpy()
    hit = np.where(y >= target)[0]
    if not len(hit):
        return np.nan
    j = hit[0]
    if j == 0:
        return float(np.exp(x[0]))
    return float(np.exp(x[j - 1] + (target - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1])))


def forward_meta(tab):
    """Fixed-effect inverse-variance pooling of the forward-check slope (expected 1) over
    independent environments, once per choice of TFMN4 representative."""
    from scipy import stats
    tfmn4 = tab.dataset.str.startswith("lims_TFMN4")
    out = []
    for rep in tab.dataset[tfmn4]:
        t = tab[~tfmn4 | (tab.dataset == rep)]
        w = 1 / t.forward_slope_se ** 2
        k = float(np.sum(w * t.forward_slope) / w.sum())
        se = float(1 / np.sqrt(w.sum()))
        q = float(np.sum(w * (t.forward_slope - k) ** 2))
        df = len(t) - 1
        out.append(dict(tfmn4_representative=rep.replace("lims_", ""), n_environments=len(t),
                        pooled_slope=k, pooled_se=se, ci95_lo=k - 1.96 * se, ci95_hi=k + 1.96 * se,
                        p_slope_eq_0=float(2 * stats.norm.sf(abs(k / se))),
                        p_slope_eq_1=float(2 * stats.norm.sf(abs((k - 1) / se))),
                        cochran_q=q, q_p=float(stats.chi2.sf(q, df)),
                        i2=max(0.0, (q - df) / q) if q > 0 else 0.0))
    return pd.DataFrame(out)


def compare():
    rows = []
    for d in lims_datasets():
        out = ROOT / d["out"]
        f = out / "community_unmixing_summary.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f).set_index("model")
        fw = pd.read_csv(out / "community_unmixing_forward.csv").set_index("predictor")
        fc = fw.loc["counts_only_beta_pooled_over_tau_exp"]
        bud = pd.read_csv(out / "community_unmixing_signal_budget.csv")
        rates = pd.read_csv(out / "community_unmixing_rates.csv")
        pw_all = pd.read_csv(out / "community_unmixing_power.csv")
        pw = pw_all[pw_all.truth == "counts"]
        p12 = pw_all[(pw_all.truth == "s12") & (pw_all.noise_multiplier == 1)].iloc[0]
        m1, m2 = s.loc["M1_iid_variants"], s.loc["M2_allele_additive"]
        p1 = pw[(pw.config == "with_culture_effect") & (pw.noise_multiplier == 1)].iloc[0]
        row = dict(environment=short_name(d), dataset=d["id"], n_cultures=int(m1.n_cultures),
                   n_cells=int(m1.n_cells), transfers=m1.transfers,
                   community_level_per_h=m1.m_hat_per_h,
                   noise_sd_per_cell=float(bud.noise_sd_model.iloc[0]),
                   composition_sd_predicted=float(bud.sd_composition_predicted.median()),
                   observed_sd_across_cultures=float(bud.sd_mu_observed.median()),
                   forward_slope=fc.slope_k, forward_slope_se=fc.slope_se,
                   forward_ci_lo=fc.ci95_lo, forward_ci_hi=fc.ci95_hi,
                   forward_p_slope0=fc.p_slope_eq_0, forward_p_slope1=fc.p_slope_eq_1,
                   frac_composition_var_within_culture=fc.frac_within_culture,
                   m1_tau_hat=m1.sd_var, m1_tau_upper95=m1.tau_var_upper95_bayes,
                   m1_lr=m1.lr_vs_M0, m1_p_boot=m1.p_bootstrap,
                   m1_loco_skill=m1.loco_skill_vs_M0,
                   m1_loco_better_worse=f"{int(m1.loco_cultures_better)}/{int(m1.loco_cultures_worse)}",
                   m2_lr=m2.lr_vs_M0, m2_p_boot=m2.p_bootstrap, m2_loco_skill=m2.loco_skill_vs_M0,
                   n_variants_in_design=int(rates.in_design.sum()),
                   n_resolvable=int(rates.resolvable.sum()),
                   count_implied_sd_variant_rates=p1.true_sd_variant_rates,
                   power_today=p1.detection_rate,
                   s12_implied_sd_variant_rates=p12.true_sd_variant_rates,
                   power_today_if_s12_true=p12.detection_rate,
                   forward_slope_s12=fw.loc["s12_global_rate", "slope_k"],
                   forward_ci_lo_s12=fw.loc["s12_global_rate", "ci95_lo"],
                   forward_ci_hi_s12=fw.loc["s12_global_rate", "ci95_hi"],
                   noise_multiplier_for_80pct=needed_multiplier(pw, "with_culture_effect"),
                   noise_multiplier_for_80pct_no_culture=needed_multiplier(pw, "without_culture_effect"))
        for k in s.index:
            if k.startswith("sensitivity:"):
                row[f"p_{k.split(':')[1]}"] = s.loc[k, "p_asymptotic"]
        rows.append(row)
    tab = pd.DataFrame(rows)
    CMP.mkdir(parents=True, exist_ok=True)
    tab.round(4).to_csv(CMP / "community_unmixing_environments.csv", index=False)
    meta = forward_meta(tab)
    meta.round(4).to_csv(CMP / "community_unmixing_forward_meta.csv", index=False)
    for r in meta.itertuples():
        print(f"[s15d] pooled forward slope ({r.tfmn4_representative}, {r.n_environments} envs): "
              f"{r.pooled_slope:.2f} [{r.ci95_lo:.2f}, {r.ci95_hi:.2f}]  p(0)={r.p_slope_eq_0:.3f} "
              f"p(1)={r.p_slope_eq_1:.3f}  I2={r.i2:.2f}")
    figure(tab, meta)
    print(f"[s15d] wrote {len(tab)} environments -> outputs_lims/comparison/{{,figures/}}community_unmixing_environments.{{csv,png}}")
    return tab


def figure(tab, meta):
    sys.path.insert(0, str(SCRIPTS))
    os.environ.setdefault("TFMN4_DATASET", "wgs")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.transforms import blended_transform_factory
    from s14c_segmented_figures import _STYLE, SURFACE, INK, INK2, MUTED, GRID, BASELINE, BLUE, ORANGE

    with plt.rc_context(_STYLE):
        t = tab.iloc[::-1].reset_index(drop=True)
        n = len(t)
        yy = np.arange(n) + 1.0                     # environments; y = 0 is the pooled row
        fig, ax = plt.subplots(1, 4, figsize=(17.5, 0.55 * n + 3.4), sharey=True)
        a, b, c, d = ax

        # a: forward check, with the pooled slope over the independent environments
        a.axvline(0, color=BASELINE, lw=1); a.axvline(1, color=INK, lw=1.4, ls="--")
        a.errorbar(t.forward_slope, yy, xerr=[t.forward_slope - t.forward_ci_lo,
                                              t.forward_ci_hi - t.forward_slope],
                   fmt="o", color=BLUE, ms=6, lw=2, capsize=0)
        pm = meta[meta.tfmn4_representative == "TFMN4_methoxybenzoate_ACN3788_amplicon"].iloc[0]
        a.errorbar([pm.pooled_slope], [0], xerr=[[pm.pooled_slope - pm.ci95_lo], [pm.ci95_hi - pm.pooled_slope]],
                   fmt="D", color=INK, ms=7, lw=2.5, capsize=0)
        a.set_yticks(np.r_[0, yy], [f"pooled ({int(pm.n_environments)} independent)"] + list(t.environment))
        a.get_yticklabels()[0].set_fontweight("bold")
        a.set_xlabel("slope of μ on composition × count-derived rate\n(95% CI; dashed = expected 1)")
        a.set_title("a  Forward check", loc="left")

        # b: variant spread: community-data bound vs the spread implied by the trajectories
        b.hlines(yy, 0, t.m1_tau_upper95, color=BLUE, lw=2.5, label="community data: 95% upper bound")
        b.scatter(t.m1_tau_hat, yy, s=40, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3,
                  label="community data: REML estimate")
        b.scatter(t.count_implied_sd_variant_rates, yy, marker="D", s=40, facecolor="none",
                  edgecolor=ORANGE, linewidth=1.6, zorder=4, label="implied by read trajectories")
        b.set_xlabel("SD of variant growth rates [1/h]")
        b.legend(loc="upper right", fontsize=8, frameon=False)
        b.set_title("b  How different are the variants?", loc="left")

        # c: held-out skill, bootstrap p in a right-hand column
        c.axvline(0, color=INK, lw=1.2)
        c.scatter(t.m1_loco_skill, yy, s=46, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3)
        lo, hi = float(t.m1_loco_skill.min()), float(t.m1_loco_skill.max())
        c.set_xlim(min(lo, -0.1) - 0.05, max(hi, 0.05) + 0.35 * (max(hi, 0.05) - min(lo, -0.1)))
        tr = blended_transform_factory(c.transAxes, c.transData)
        c.text(0.98, n + 0.9, "bootstrap p", transform=tr, ha="right", va="center", fontsize=8,
               color=INK2, fontweight="bold")
        for y_, p in zip(yy, t.m1_p_boot):
            c.text(0.98, y_, f"{p:.2f}", transform=tr, ha="right", va="center", fontsize=8, color=INK2)
        c.set_xlabel("held-out skill of variant rates vs composition-blind\n(1 − MSE ratio)")
        c.set_title("c  Predicting held-out cultures", loc="left")

        # d: precision needed, the two configurations offset so neither hides the other
        for col, colr, mk, lab, dy in (("noise_multiplier_for_80pct", BLUE, "o", "with culture effect (primary)", 0.14),
                                       ("noise_multiplier_for_80pct_no_culture", ORANGE, "D", "without culture effect", -0.14)):
            v = t[col].to_numpy(float)
            ok = np.isfinite(v)
            d.scatter(v[ok], yy[ok] + dy, marker=mk, s=44, color=colr, edgecolor=SURFACE, linewidth=1,
                      zorder=3, label=lab)
            d.scatter(np.full((~ok).sum(), 0.04), yy[~ok] + dy, marker="<", s=44, color=colr, zorder=3)
        d.set_xscale("log")
        d.set_xlim(1.3, 0.03)
        xt = [1, 0.5, 0.25, 0.1, 0.05]
        d.set_xticks(xt, [f"×{v:g}" for v in xt]); d.minorticks_off()
        d.set_xlabel("community-rate noise needed for 80% power\n(× today's; ◀ = not reached at ×0.05)")
        d.legend(loc="upper left", fontsize=8, frameon=False)
        d.set_title("d  Precision needed to unmix", loc="left")
        for x_ in ax:
            x_.grid(axis="y", visible=False)
            x_.axhline(0.5, color=GRID, lw=1)
        a.set_ylim(-0.7, n + 1.6)                   # headroom row for the keys
        fig.suptitle("Community unmixing across environments: can community growth reveal "
                     "per-variant growth rates?", x=0.01, ha="left", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        (CMP / "figures").mkdir(exist_ok=True)
        fig.savefig(CMP / "figures" / "community_unmixing_environments.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args()
    if not a.compare_only:
        run_all()
    compare()

"""
run_all - Execute the full TFMN4 relative-fitness pipeline in order.

Usage:
    ~/Documents/py_venv/bin/python scripts/run_all.py

Stages:
  s01 prepare data            s05 allele drift-gated effects   s09  cross-sample bridge
  s02 OD time axis            s06 per-sample figures           s09b partial pooling
  s03 per-sample growth       s07 growth-matrix figure         s10  graded allele table
  s04 growth matrix           s08 OD bulk rate (mu_bulk)       s11  falsification figures
  ... s12 global fit, s14 two-phase fit, and the COMPLEMENTARY s15 community unmixing
  (per-variant rates from community growth x composition; s15b power, s15c figure)
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import s01_prepare_data
import s02_time_axis
import s03_estimate_growth
import s04_growth_matrix
import s05_allele_effects
import s08_od_bulk_rate
import s09_bridge_meta
import s09b_partial_pooling
import s10_allele_effects_graded
import s12_global_growth_fit
import s12b_growth_rate_error
import s12c_growth_forest_all
import s14_segmented_growth
import s14b_segmented_summary
import s14c_segmented_figures
import s14d_model_comparison
import s14e_fit_error
import s15_community_unmixing
import s15b_unmixing_power
import s15c_unmixing_figures
import s06_figures
import s07_growth_matrix_figure
import s11_falsification_figures


def main():
    line = "-" * 70
    print("=" * 70)
    # --- per-sample relative fitness ---
    s01_prepare_data.main(); print(line)
    s02_time_axis.main(); print(line)
    s03_estimate_growth.main(); print(line)
    s04_growth_matrix.main(); print(line)
    s05_allele_effects.main(); print(line)
    # --- cross-sample variant-level integration + OD anchor ---
    s08_od_bulk_rate.main(); print(line)
    s09_bridge_meta.main(); print(line)
    s09b_partial_pooling.main(); print(line)
    s10_allele_effects_graded.main(); print(line)
    # --- global static-rate optimization (assumption-laden absolute rates) + error ---
    s12_global_growth_fit.main(); print(line)
    s12b_growth_rate_error.main(); print(line)
    # --- complementary two-phase (breakpoint) per-variant regression (does NOT
    #     replace s03/s12; offered alongside them) + its summary rollups ---
    s14_segmented_growth.main(); print(line)
    s14b_segmented_summary.main(); print(line)
    # --- 1-var (s03) vs 4-var (s14) head-to-head comparison (tables always; its
    #     own figures are best-effort inside main) ---
    s14d_model_comparison.main(); print(line)
    # --- focused fit-error comparison (1-var vs 4-var) ---
    s14e_fit_error.main(); print(line)
    # --- COMPLEMENTARY community unmixing: per-variant rates from community growth x
    #     composition (does not use the frequency trajectories) + its power analysis ---
    s15_community_unmixing.main(); print(line)
    s15b_unmixing_power.main(); print(line)
    # --- figures (non-essential) ---
    try:
        s06_figures.main()
        s07_growth_matrix_figure.main()
        s11_falsification_figures.main()
        s12c_growth_forest_all.main()
        s14_segmented_growth.make_figure()
        s14c_segmented_figures.main()
        s15c_unmixing_figures.main()
    except Exception as e:
        print(f"[figures] skipped ({type(e).__name__}: {e})")
    print("=" * 70)
    o = str(C.OUT.relative_to(C.ROOT))
    print("DONE. Headlines:" if o == "outputs" else f"DONE. Headlines (paths below are under {o}/):")
    print("  outputs/growth_matrix_selection_per_cycle.csv  (per-sample, per-variant)")
    print("  outputs/variant_bridged_relative.csv           (cross-sample variant effects)")
    print("  outputs/allele_growth_advantage.csv            (graded allele table + OD-clock)")
    print("  outputs/global_variant_growth_rates.csv        (global static per-variant rate + error)")
    print("  outputs/segmented_growth_rates.csv             (complementary two-phase breakpoint fit)")
    print("  outputs/segmented_{model_selection,sample_summary,allele_effects}.csv  (segmented rollups)")
    print("  outputs/model_comparison_{summary,by_trajectory}.csv                   (1-var vs 4-var)")
    print("  outputs/model_fit_error{,_by_trajectory}.csv                           (1-var vs 4-var fit error)")
    print("  outputs/figures/segmented_{overview,parameters,gallery,allele}.png     (segmented figures)")
    print("  outputs/figures/model_comparison{,_blindspot}.png                      (1-var vs 4-var figures)")
    print("  outputs/figures/model_fit_error.png                                    (1-var vs 4-var fit error)")
    print("  outputs/community_unmixing_{rates,summary,forward,...}.csv              (community unmixing, s15)")
    print("  outputs/figures/community_unmixing.png                                 (community unmixing figure)")
    print("  outputs/intermediate/od_bulk_condition_summary.csv  (the one absolute OD/h rate)")


if __name__ == "__main__":
    main()

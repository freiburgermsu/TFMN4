#!/usr/bin/env python
"""make_brief_figures.py -- the charts and numbers of the December 2026 TFMN4 / verAB brief deck.

Same look as the salterns, EmilyKin and codiffusion_bioreactor brief decks (prFBA palette, Carlito charts on the
deck's paper colour; style block copied from salterns/presentation/brief_2026-12/make_brief_figures.py). Every
number the deck prints is computed here from the repository's result files and written to figure_data.json,
which make_brief_pptx.py reads; re-running both scripts after an upstream result changes updates the text and
the charts together. The library composition is read from the LIMS mirror (lims_mirror.backup.db, git-ignored)
when it is present, and otherwise from the copy cached in figure_data.json.

  ~/Documents/py_venv/bin/python presentation/brief_2026-12/make_brief_figures.py   (from the repository root)
  -> presentation/brief_2026-12/F_*.png, figure_data.json

Categorical colours are the salterns deck's teal, orange, navy and grey (checked there for colour-blind
separation); magnitude uses one-hue teal ramps and polarity an orange-grey-teal diverging pair.
"""
import glob
import json
import os
import re
import sqlite3

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(ROOT)
LB = "outputs_lims/barcode"
CMP = "outputs_lims/comparison"
MAN = json.load(open("lims_data/manifest.json"))
ENV = {d["name"]: d for d in MAN["barcode_datasets"]}

for _f in glob.glob("/usr/share/fonts/truetype/crosextra/Carlito-*.ttf"):
    font_manager.fontManager.addfont(_f)

TEAL, ORANGE, NAVY, GREY = "#028090", "#E8871A", "#2E3F8F", "#9AA6AB"
DEEP, DARK, SLATE, GRID, PAPER = "#05343D", "#10292E", "#5B7179", "#DCE6E6", "#FAFCFC"
plt.rcParams.update({
    "font.family": "Carlito", "font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
    "legend.fontsize": 19, "axes.edgecolor": SLATE, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": DARK,
    "text.color": DARK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1.0, "axes.axisbelow": True, "figure.dpi": 120, "savefig.dpi": 120, "savefig.facecolor": PAPER,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER,
})
DIVERGE = LinearSegmentedColormap.from_list("div", [ORANGE, "#F3F5F5", TEAL])

# the six independent environments, in a fixed display order (TFMN4 = the amplicon run)
SHORT = {
    "TFMN4_methoxybenzoate_ACN3788_amplicon": "TFMN4 · 4MXB",
    "TFMN7_methoxybenzoate_ACN3788_amplicon": "TFMN7 · 4MXB",
    "TFMN7_guaiacol_ACN3788_amplicon": "TFMN7 · guaiacol",
    "TFMN7_guaiacol_ACN3882_amplicon": "TFMN7 · guaiacol (ACN3882)",
    "TFMN7_isovanillate_ACN3788_amplicon": "TFMN7 · isovanillate",
    "TFMN7_veratrate_ACN3788_amplicon": "TFMN7 · veratrate",
}
ORDER = list(SHORT)
FD = {}


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", name)


def env_out(name):
    return ENV[name]["out"]


def rnd(v, nd=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


# ----------------------------------------------------------------------------------------- the library
def numbers_library():
    db = "lims_mirror.backup.db"
    cached = {}
    if os.path.exists(os.path.join(HERE, "figure_data.json")):
        cached = json.load(open(os.path.join(HERE, "figure_data.json"))).get("library", {})
    if not os.path.exists(db):
        FD["library"] = cached
        print("library: LIMS mirror absent, using the cached numbers")
        return
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = list(c.execute("select Feature_type, Feature_name, AI_generated from Library_candidates "
                          "where deleted=0 and Library='verABLib_large'"))
    va = [r for r in rows if r[0] == "verA"]
    vb = [r for r in rows if r[0] == "verB"]
    rieske = sum(1 for r in va if "rieske" in str(r[1]).lower() or "2fe-2s" in str(r[1]).lower())
    reduct = sum(1 for r in vb if "reductase" in str(r[1]).lower())
    vanod = sum(1 for r in vb if "vanillate o-demethylase" in str(r[1]).lower())
    taxa = set()
    for r in va:
        m = re.search(r"taxID:(\d+)", str(r[1]))
        if m:
            taxa.add(m.group(1))
    desc = dict(c.execute("select Name, Description from Transformation_libraries where deleted=0"))
    hosts = [r for r in c.execute("select Name, Genotype from Strains where deleted=0 and Name like 'ACN37%' "
                                  "and Genotype like '%ver%'")]
    FD["library"] = dict(n_verA=len(va), n_verA_ai=sum(1 for r in va if str(r[2]) == "1"), n_verA_rieske=rieske,
                         n_verA_taxa=len(taxa), n_verB=len(vb), n_verB_reductase=reduct,
                         n_verB_vanillate_od=vanod, large_desc=desc.get("verABLib_large", ""),
                         n_host_ver_deletions=len(hosts),
                         host_example=hosts[0][1][:60] if hosts else "")


# ----------------------------------------------------------------------------------------- the design
def fig_od_timeline():
    od = pd.read_csv("lims_data/od/TFMN4_methoxybenzoate_ACN3788_amplicon.csv")
    od = od[od.Microtiter_plate_well == "B4"].copy()
    od["dt"] = pd.to_datetime(od.datetime)
    od["h"] = (od.dt - od.dt.min()).dt.total_seconds() / 3600
    od["net"] = (od.od - od.background).clip(lower=0.003)
    od = od[pd.to_numeric(od.reading, errors="coerce").notna() & (od.transfer >= 1)]
    od["h"] = od.h - od.h.min()
    amp = ENV["TFMN4_methoxybenzoate_ACN3788_amplicon"]["transfers"]
    wgs = ENV["TFMN4_methoxybenzoate_ACN3788_wgs"]["transfers"]
    fig, ax = plt.subplots(figsize=(15, 6.6))
    for t, g in od.groupby("transfer"):
        g = g.sort_values("h")
        ax.plot(g.h, g.net, color=TEAL, lw=2.4)
        end = g.iloc[-1]
        if t in amp:
            ax.plot(end.h, end.net * 1.5, marker="v", ms=15, color=NAVY if t in wgs else ORANGE,
                    markeredgecolor=PAPER, markeredgewidth=1.5, zorder=5)
        if t <= 14:
            ax.text(g.h.iloc[0] + 2, 1.25, f"T{t}", fontsize=16, color=SLATE)
    ax.set_yscale("log")
    ax.set_ylim(0.004, 1.9)
    ax.set_xlim(-3, od.h.max() + 5)
    ax.set_xlabel("hours since transfer 1 (well B4)")
    ax.set_ylabel("net OD₆₀₀ (log)")
    ax.legend(handles=[Line2D([], [], color=TEAL, lw=2.4, label="within-cycle growth curve"),
                       Line2D([], [], marker="v", ls="", ms=14, color=NAVY, label="sequenced: WGS + amplicon"),
                       Line2D([], [], marker="v", ls="", ms=14, color=ORANGE, label="sequenced: amplicon only")],
              loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.38))
    save(fig, "F_od.png")
    es = pd.read_csv(f"{CMP}/environment_summary_barcode.csv").set_index("dataset")
    FD["design"] = dict(
        hours_per_transfer=[float(es.hours_per_transfer.min()), float(es.hours_per_transfer.max())],
        gen_per_cycle=[float(es.generations_per_cycle.min()), float(es.generations_per_cycle.max())],
        tau_exp=[float(es.tau_exp_median_h.min()), float(es.tau_exp_median_h.max())],
        n_od_transfers_tfmn4=int(od.transfer.nunique()), amp_transfers=amp, wgs_transfers=wgs)


def numbers_data():
    bc = pd.read_csv("SeqCenter_2026-05-26_QUO1022807_exp2_extracted_barcodes.csv")
    d4 = pd.read_csv("outputs/intermediate/barcode_4transfer_long.csv")
    dep = d4.groupby(["Sample", "Transfer"]).Count.sum()
    es = pd.read_csv(f"{CMP}/environment_summary_barcode.csv").set_index("dataset")
    FD["data"] = dict(
        wgs_samples_file=int(bc.Sample.nunique()), wgs_cultures=int(d4.Sample.nunique()),
        wgs_variants=int(d4.Candidate.nunique()), wgs_verA=int(d4.verA.nunique()), wgs_verB=int(d4.verB.nunique()),
        wgs_depth=[int(dep.min()), int(np.median(dep)), int(dep.max())],
        envs={k: dict(n_cultures=int(r.n_cultures), transfers=r.transfers, depth=int(r.median_depth),
                      n_variants=int(r.n_variants), rich_first=float(r.richness_first_median),
                      rich_last=float(r.richness_last_median), mu=float(r.mu_bulk_median_per_h),
                      n_estimable=int(r.n_estimable), top_winner=r.top_winner_verA,
                      top_winner_wins=int(r.top_winner_verA_wins), s_p05=float(r.s_per_gen_p05),
                      s_med=float(r.s_per_gen_median), s_p95=float(r.s_per_gen_p95),
                      global_r2=float(r.global_fit_freq_R2), rate_min=float(r.global_rate_min),
                      rate_max=float(r.global_rate_max), n_testable=int(r.n_breakpoint_testable),
                      n_adopted=int(r.n_two_phase_adopted), loocv=rnd(r.loocv_ratio_elbow_learned),
                      loocv_better=str(r.loocv_4var_better_elbow_learned))
              for k, r in es.iterrows()})
    cn = sorted(MAN["copy_number_datasets"], key=lambda d: d["name"])
    FD["data"]["copy_number_envs"] = [d["name"] for d in cn]


# ----------------------------------------------------------------------------------------- the sweeps
def fig_sweeps():
    name = "TFMN4_methoxybenzoate_ACN3788_amplicon_excl_A183"
    d = pd.read_csv(f"{env_out(name)}/intermediate/barcode_4transfer_long.csv")
    d["f"] = d.Count / d.groupby(["Sample", "Transfer"]).Count.transform("sum")
    T = sorted(d.Transfer.unique())
    one = "TFMN4.exp2.ACN3788.concX_largeLib_SpeI.1"
    s = d[d.Sample == one].pivot_table(index="Candidate", columns="Transfer", values="f", fill_value=0)
    s = s.reindex(columns=T, fill_value=0)
    top = s[T[-1]].sort_values(ascending=False).index[:3]
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.4), gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.34))
    a, b, c = ax
    stack = [s.loc[v].to_numpy() for v in top] + [1 - s.loc[top].sum().to_numpy()]
    a.stackplot(T, stack, colors=[TEAL, ORANGE, NAVY, "#D6DDDF"], edgecolor=PAPER, linewidth=1.5,
                labels=list(top) + ["all others"])
    a.set_xlim(T[0], T[-1]); a.set_ylim(0, 1)
    a.set_xticks(T)
    a.set_xlabel("transfer"); a.set_ylabel("share of reads")
    a.set_title("one culture (well B4)", fontsize=20, loc="left", color=SLATE)
    a.legend(loc="upper left", fontsize=16, frameon=False)
    dom = d.groupby(["Sample", "Transfer"]).f.max().unstack()
    rich = d[d.Count > 0].groupby(["Sample", "Transfer"]).Candidate.nunique().unstack()
    for _, row in dom.iterrows():
        b.plot(T, row.reindex(T).to_numpy(), color=GREY, lw=1.6, alpha=0.8)
    b.plot(T, dom.median().reindex(T).to_numpy(), color=TEAL, lw=4, marker="o", ms=9)
    b.set_ylim(0, 1); b.set_xticks(T); b.set_xlabel("transfer"); b.set_ylabel("top variant's share")
    b.set_title("all 11 cultures (median in teal)", fontsize=20, loc="left", color=SLATE)
    for _, row in rich.iterrows():
        c.plot(T, row.reindex(T).to_numpy(), color=GREY, lw=1.6, alpha=0.8)
    c.plot(T, rich.median().reindex(T).to_numpy(), color=TEAL, lw=4, marker="o", ms=9)
    c.set_yscale("log"); c.set_xticks(T); c.set_xlabel("transfer"); c.set_ylabel("variants detected (log)")
    c.set_title("richness", fontsize=20, loc="left", color=SLATE)
    save(fig, "F_sweeps.png")
    FD["sweeps"] = dict(dataset=name, culture=one.replace("TFMN4.exp2.ACN3788.", ""), top=list(top),
                        top_final=[round(float(s.loc[v, T[-1]]), 3) for v in top],
                        dom_median=[round(float(dom.median()[T[0]]), 3), round(float(dom.median()[T[-1]]), 3)],
                        rich_median=[float(rich.median()[T[0]]), float(rich.median()[T[-1]])],
                        transfers=[int(t) for t in T])
    # WGS selection-coefficient range (the README's headline numbers)
    sc = pd.read_csv("outputs/selection_coefficients_long.csv")
    est = sc[sc.estimable]
    hi = est.sort_values("s_per_cycle").iloc[-1]
    clean = est[est.quality.isin(["high", "good"])].sort_values("s_per_cycle").iloc[-1]
    FD["wgs_s"] = dict(n_estimable=int(len(est)), s_min=round(float(est.s_per_cycle.min()), 2),
                       s_max=round(float(est.s_per_cycle.max()), 2), top=hi.Candidate,
                       clean_top=clean.Candidate, clean_s=round(float(clean.s_per_cycle), 2),
                       clean_f=[round(float(clean.freq_T3), 3), round(float(clean.freq_T13), 2)],
                       clean_r2=round(float(clean.r2_per_cycle), 2),
                       frac_nonmonotone=round(1 - float(est[est.n_obs_timepoints == 4].monotonic.mean()), 2))


# ----------------------------------------------------------------------------------------- community rate
def fig_mubulk():
    rows = []
    for name in ORDER:
        b = pd.read_csv(f"{env_out(name)}/intermediate/od_bulk_rate.csv")
        b = b[b.reliable]
        ref = ENV[name]["reliable_od"]
        first = min(ENV[name]["transfers"])
        for r in b.itertuples():
            kind = "reference" if r.transfer in ref else ("first sequenced" if r.transfer == first else "other")
            rows.append((SHORT[name], r.transfer, r.mu_bulk_per_h, kind))
    for tag, path in (("B4 · pyruvate", "outputs_amplicon_pyruvate"), ("B4 · 4MXB", "outputs_amplicon_4MXB")):
        b = pd.read_csv(f"{path}/intermediate/od_bulk_rate.csv").drop_duplicates("transfer")
        b = b[b.reliable]
        for r in b.itertuples():
            rows.append((tag, r.transfer, r.mu_bulk_per_h, "reference" if r.transfer != min(b.transfer) else "other"))
    t = pd.DataFrame(rows, columns=["env", "transfer", "mu", "kind"])
    labels = [SHORT[n] for n in ORDER] + ["B4 · 4MXB", "B4 · pyruvate"]
    fig, ax = plt.subplots(figsize=(15, 6.8))
    rng = np.random.default_rng(1)
    col = {"first sequenced": GREY, "other": TEAL, "reference": NAVY}
    for i, lab in enumerate(labels[::-1]):
        g = t[t.env == lab]
        for kind, gg in g.groupby("kind"):
            ax.scatter(gg.mu, i + rng.uniform(-0.18, 0.18, len(gg)), s=90, color=col[kind],
                       edgecolor=PAPER, linewidth=1.2, zorder=3)
    ax.set_yticks(range(len(labels)), labels[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("community exponential-phase rate μ (1/h), one point per culture × transfer")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=12, color=col[k], label=lab) for k, lab in
                       (("first sequenced", "first sequenced transfer"), ("other", "other transfers"),
                        ("reference", "reference (last two) transfers"))],
              loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.45, -0.32))
    save(fig, "F_mu.png")
    es = pd.read_csv(f"{CMP}/environment_summary_barcode.csv").set_index("dataset")
    t7 = t[t.env.str.startswith("TFMN7") & (t.kind == "first sequenced")]
    pyr = pd.read_csv("outputs_amplicon_pyruvate/intermediate/od_bulk_condition_summary.csv").iloc[0]
    mx = pd.read_csv("outputs_amplicon_4MXB/intermediate/od_bulk_condition_summary.csv").iloc[0]
    FD["mu"] = dict(env_median=[float(es.loc[ORDER, "mu_bulk_median_per_h"].min()),
                                float(es.loc[ORDER, "mu_bulk_median_per_h"].max())],
                    tfmn7_t1=[round(float(t7.mu.min()), 2), round(float(t7.mu.max()), 2)],
                    pyruvate=float(pyr["median"]), b4_4mxb=float(mx["median"]),
                    ratio=round(float(pyr["median"]) / float(mx["median"]), 1))


# ----------------------------------------------------------------------------------------- alleles
def fig_alleles():
    a = pd.read_csv(f"{CMP}/wgs_vs_amplicon_TFMN4_alleles.csv")
    sel = a.sort_values("wgs_4T_percentile", ascending=False).head(8)
    sel = pd.concat([sel, a[a.verA == "A81"]]).drop_duplicates("verA")
    sel = sel.sort_values("wgs_4T_percentile")
    fig, ax = plt.subplots(figsize=(15, 6.6))
    y = np.arange(len(sel))
    for yi, r in zip(y, sel.itertuples()):
        ax.plot([r.wgs_4T_percentile * 100, r.amp_4T_percentile * 100, r.amp_allT_percentile * 100], [yi] * 3,
                color=GRID, lw=3, zorder=1)
    ax.scatter(sel.wgs_4T_percentile * 100, y, s=170, color=NAVY, zorder=3, label="WGS, 4 transfers",
               edgecolor=PAPER, linewidth=1.4)
    ax.scatter(sel.amp_4T_percentile * 100, y, s=170, color=ORANGE, zorder=3, label="amplicon, same 4 transfers",
               edgecolor=PAPER, linewidth=1.4)
    ax.scatter(sel.amp_allT_percentile * 100, y, s=170, color=TEAL, zorder=3, label="amplicon, all 8 transfers",
               edgecolor=PAPER, linewidth=1.4)
    ax.axvline(50, color=SLATE, lw=1.5, ls="--")
    ax.set_yticks(y, sel.verA)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("percentile of the verA marginal effect among all verA alleles (50 = median allele)")
    ax.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.45, -0.36))
    save(fig, "F_alleles.png")
    g = a.set_index("verA")
    av = pd.read_csv("outputs/allele_effects_verA.csv").set_index("allele")
    ss = pd.read_csv("outputs/sample_summary.csv")
    FD["alleles"] = dict(
        pct={k: [round(float(g.loc[k, c]) * 100) for c in ("wgs_4T_percentile", "amp_4T_percentile",
                                                            "amp_allT_percentile")] for k in ("A90", "A78", "A81")},
        a90=[round(float(av.loc["A90", "marginal_s_per_cycle"]), 3), bool(av.loc["A90", "robust_selection"])],
        a78=[round(float(av.loc["A78", "marginal_s_per_cycle"]), 3), bool(av.loc["A78", "robust_selection"])],
        a81_wins=int(av.loc["A81", "sweep_wins"]), a81_robust=bool(av.loc["A81", "robust_selection"]),
        n_cultures=int(len(ss)))
    st = pd.read_csv(f"{CMP}/wgs_vs_amplicon_TFMN4_stats.csv", index_col=0)["value"]
    FD["assay"] = dict(freq_r=round(float(st["freq_pearson_log"]), 2),
                       dominant=round(float(st["dominant_variant_agreement"]), 2),
                       wgs_seen=round(float(st["frac_wgs_variants_seen_in_amplicon"]), 2),
                       slope_same=round(float(st["slope_spearman_same_4T"]), 2),
                       slope_4v8=round(float(st["slope_spearman_amp4T_vs_amp8T"]), 2),
                       n_est=[int(st["n_estimable_wgs"]), int(st["n_estimable_amp8"])])


# ----------------------------------------------------------------------------------------- s12
def fig_s12():
    g = pd.read_csv("outputs/global_variant_growth_rates.csv")
    g = g[g.has_slope_info].sort_values("r_global_per_h", ascending=False).head(15).iloc[::-1]
    mu = pd.read_csv("outputs/intermediate/od_bulk_rate.csv")
    mu_bar = float(mu[mu.reliable & mu.transfer.isin([6, 13])].mu_bulk_per_h.median())
    fig, ax = plt.subplots(figsize=(15, 6.8))
    y = np.arange(len(g))
    pinned = g.identifiability.eq("data-pinned").to_numpy()
    ax.axvline(mu_bar, color=SLATE, lw=1.5, ls="--")
    for yi, r, p in zip(y, g.itertuples(), pinned):
        ax.plot([r.ci_boot_lo, r.ci_boot_hi], [yi, yi], color=TEAL if p else GREY, lw=4, solid_capstyle="round")
    ax.scatter(g.r_global_per_h, y, s=150, color=[TEAL if p else GREY for p in pinned], zorder=3,
               edgecolor=PAPER, linewidth=1.4)
    ax.set_yticks(y, g.Candidate, fontsize=17)
    ax.grid(axis="y", visible=False)
    ax.text(mu_bar, len(g) - 0.2, f"  community mean μ {mu_bar:.2f}/h", color=SLATE, fontsize=17, va="bottom")
    ax.set_xlabel("global static growth rate (1/h) ± bootstrap 95 % CI, top 15 variants with slope information")
    hand = [Line2D([], [], marker="o", ls="", ms=12, color=GREY, label="mixed / anchor- or prior-driven")]
    if pinned.any():
        hand.insert(0, Line2D([], [], marker="o", ls="", ms=12, color=TEAL, label="data-pinned"))
    else:
        hand[0].set_label("all 15 mixed or anchor/prior-driven (none data-pinned)")
    ax.legend(handles=hand, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.45, -0.17))
    ax.set_ylim(-0.7, len(g) + 0.6)
    save(fig, "F_s12.png")
    a = pd.read_csv("outputs/global_variant_growth_rates.csv")
    FD["s12"] = dict(mu_bar=round(mu_bar, 3), n_rates=int(len(a)), rate_range=[float(a.r_global_per_h.min()),
                     float(a.r_global_per_h.max())], se_laplace=round(float(a.se_laplace.median()), 3),
                     se_boot=round(float(a.se_boot.median()), 3),
                     loso=round(float(a.loso_heterogeneity_sd.median()), 3),
                     ident={k: int(v) for k, v in a.identifiability.value_counts().items()},
                     r2=float(pd.read_csv(f"{CMP}/environment_summary_barcode.csv").set_index("dataset")
                              .loc["TFMN4_methoxybenzoate_ACN3788_wgs", "global_fit_freq_R2"]))


# ----------------------------------------------------------------------------------------- two-phase
def fig_segmented():
    seg = pd.read_csv("outputs/segmented_growth_rates.csv")
    ad = seg[seg.model_selected == "two_phase"].sort_values("abs_rate_change", ascending=False).head(3)
    d4 = pd.read_csv("outputs/intermediate/barcode_4transfer_long.csv")
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.0), sharey=True, gridspec_kw=dict(wspace=0.12))
    for a_, r in zip(ax, ad.itertuples()):
        sub = d4[d4.Sample == r.Sample]
        cnt = sub.pivot_table(index="Candidate", columns="Transfer", values="Count", aggfunc="sum", fill_value=0)
        L = np.log(cnt.to_numpy(float) + 0.5)
        clr = pd.DataFrame(L - L.mean(axis=0, keepdims=True), index=cnt.index, columns=cnt.columns)
        x = np.array(cnt.columns, float)
        yv = clr.loc[r.Candidate].to_numpy()
        w = cnt.loc[r.Candidate].to_numpy(float) + 0.5
        p = np.polyfit(x, yv, 1, w=np.sqrt(w))
        xs = np.linspace(x.min(), x.max(), 100)
        a_.plot(xs, np.polyval(p, xs), color=GREY, lw=3, ls="--", label="one rate (1-var)")
        bp = r.breakpoint_transfer
        two = r.logA_init + r.r_init_per_cycle * (xs - x.min()) + (r.r_final_per_cycle - r.r_init_per_cycle) * \
            np.clip(xs - bp, 0, None)
        a_.plot(xs, two, color=TEAL, lw=4, label="two phases (4-var)")
        a_.scatter(x, yv, s=150, color=DEEP, zorder=4, edgecolor=PAPER, linewidth=1.4)
        a_.axvline(bp, color=ORANGE, lw=2, ls=":")
        a_.set_title(f"{r.Candidate} · {r.Sample.replace('TFMN4.exp2.ACN3788.', '').replace('_', ' ')[:24]}",
                     fontsize=16, loc="left", color=SLATE)
        a_.set_xticks(x); a_.set_xlabel("transfer")
    ax[0].set_ylabel("centred log-ratio of reads")
    ax[0].legend(loc="upper left", fontsize=16, frameon=False)
    save(fig, "F_segmented.png")
    es = FD["data"]["envs"]
    ad_all = seg[seg.model_selected == "two_phase"]
    FD["seg"] = dict(n_testable=int(seg.breakpoint_testable.sum()), n_adopted=int(len(ad_all)),
                     n_held=int((seg.breakpoint_testable & (seg.unconstrained_direction == "decelerating")
                                 & (seg.model_selected != "two_phase")).sum()),
                     r2=[round(float(ad_all.r2_constant.median()), 2), round(float(ad_all.r2_two_phase.median()), 2)],
                     wgs_loocv=[es["TFMN4_methoxybenzoate_ACN3788_wgs"]["loocv"],
                                es["TFMN4_methoxybenzoate_ACN3788_wgs"]["loocv_better"]],
                     amp_loocv=[es["TFMN4_methoxybenzoate_ACN3788_amplicon"]["loocv"],
                                es["TFMN4_methoxybenzoate_ACN3788_amplicon"]["loocv_better"]],
                     examples=list(ad.Candidate))
    al = pd.read_csv("outputs/segmented_allele_effects.csv")
    b26 = al[(al.allele == "B26")]
    if len(b26):
        FD["seg"]["b26"] = [int(b26.n_accelerating.iloc[0]), int(b26.n_testable.iloc[0])]


# ----------------------------------------------------------------------------------------- copy number
def fig_copynumber():
    g = pd.read_csv("outputs_copynumber/dgoA_growth_rates.csv")
    g = g[g.tier == "reliable"].sort_values("rate_per_transfer").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(15, 8.2))
    y = np.arange(len(g))
    amp = g.call.eq("amplifying").to_numpy()
    ax.axvline(0, color=SLATE, lw=1.5)
    for yi, r, a_ in zip(y, g.itertuples(), amp):
        ax.plot([r.ci95_lo, r.ci95_hi], [yi, yi], color=ORANGE if a_ else GREY, lw=3.5, solid_capstyle="round")
    ax.scatter(g.rate_per_transfer, y, s=110, color=[ORANGE if a else TEAL for a in amp], zorder=3,
               edgecolor=PAPER, linewidth=1.2)
    ax.set_yticks(y, [lin.replace("TFMN1.", "").replace("TFMN4.exp1.", "") for lin in g.lineage], fontsize=15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("dgoA copy-number change, ln(copies) per transfer ± 95 % CI (lineages with ≥ 4 transfers)")
    top = g[amp]
    for r in top.itertuples():
        ax.annotate(f"{r.lineage}: +{r.rate_per_transfer:.3f}/transfer, q = {r.q_value:.3f}",
                    (r.ci95_hi, list(g.lineage).index(r.lineage)), xytext=(10, -4), textcoords="offset points",
                    fontsize=17, color=DARK, va="center")
    save(fig, "F_copynumber.png")
    seg = pd.read_csv("outputs_copynumber/dgoA_segmented.csv") if os.path.exists("outputs_copynumber/dgoA_segmented.csv") else None
    cn = pd.read_csv(f"{CMP}/environment_summary_copy_number.csv").set_index("environment")
    pgi = g[amp].iloc[0]
    FD["cn"] = dict(n_lineages=int(len(pd.read_csv("outputs_copynumber/dgoA_growth_rates.csv"))),
                    n_reliable=int(len(g)), n_amplifying=int(amp.sum()),
                    pgi=[pgi.lineage, round(float(pgi.rate_per_transfer), 3), round(float(pgi.se), 3),
                         round(float(pgi.q_value), 3), int(pgi.n_transfers)],
                    envs={k: dict(n=int(r.n_lineages), amp=int(r.n_amplifying_fdr), lose=int(r.n_losing_fdr),
                                  testable=int(r.n_breakpoint_testable), adopted=int(r.n_two_phase_adopted),
                                  decel=int(r.n_decelerating), top=str(r.top_amplifier))
                          for k, r in cn.iterrows()})


# ----------------------------------------------------------------------------------------- environments
def fig_environments():
    es = pd.read_csv(f"{CMP}/environment_summary_barcode.csv").set_index("dataset").loc[ORDER]
    es = es.sort_values("richness_last_median")
    labs = [SHORT[k] for k in es.index]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    a, b = ax
    y = np.arange(len(es))
    for yi, r in zip(y, es.itertuples()):
        a.annotate("", xy=(r.richness_last_median, yi), xytext=(r.richness_first_median, yi),
                   arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=3, mutation_scale=26))
    a.scatter(es.richness_first_median, y, s=140, color=GREY, zorder=3, label="first transfer")
    a.scatter(es.richness_last_median, y, s=140, color=TEAL, zorder=3, label="last transfer")
    a.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200, 500, 1000]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_yticks(y, labs)
    a.grid(axis="y", visible=False)
    a.set_xlabel("variants detected per culture (median, log)")
    a.legend(loc="lower right", frameon=False, fontsize=17)
    a.set_title("richness collapse", fontsize=20, loc="left", color=SLATE)
    for yi, r in zip(y, es.itertuples()):
        b.plot([r.s_per_gen_p05, r.s_per_gen_p95], [yi, yi], color=TEAL, lw=5, solid_capstyle="round")
        b.scatter([r.s_per_gen_median], [yi], s=150, color=DEEP, zorder=3)
    b.axvline(0, color=SLATE, lw=1.5)
    b.grid(axis="y", visible=False)
    b.set_xlabel("s per generation (5–95 %, median)")
    b.set_title("spread of relative growth rates", fontsize=20, loc="left", color=SLATE)
    save(fig, "F_environments.png")


def fig_concordance():
    c = pd.read_csv(f"{CMP}/allele_concordance.csv")
    lab = {v.replace(" · ACN3788", ""): None for v in pd.concat([c.env_a, c.env_b])}
    names = sorted(set(pd.concat([c.env_a, c.env_b])))
    order = ["TFMN4 · 4MXB · ACN3788", "TFMN7 · 4MXB · ACN3788", "TFMN7 · guaiacol · ACN3788",
             "TFMN7 · guaiacol · ACN3882", "TFMN7 · isovanillate · ACN3788", "TFMN7 · veratrate · ACN3788"]
    order = [o for o in order if o in names]
    M = pd.DataFrame(np.nan, index=order, columns=order)
    for r in c.itertuples():
        if r.env_a in order and r.env_b in order:
            M.loc[r.env_a, r.env_b] = M.loc[r.env_b, r.env_a] = r.spearman
    short = [o.replace(" · ACN3788", "").replace("guaiacol · ACN3882", "guaiacol (ACN3882)") for o in order]
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    mask = np.tril(np.ones_like(M, bool))
    V = np.where(mask, np.nan, M.to_numpy())[:-1, 1:]          # upper triangle only
    im = ax.imshow(V, cmap=DIVERGE, vmin=-0.4, vmax=0.4)
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            if not np.isnan(V[i, j]):
                ax.text(j, i, f"{V[i, j]:+.2f}", ha="center", va="center", fontsize=20, color=DARK)
    # vertical, centred labels: a slanted right-aligned label reads as belonging to the column on its left
    ax.set_xticks(range(V.shape[1]), short[1:], rotation=90, ha="center", fontsize=18)
    ax.set_yticks(range(V.shape[0]), short[:-1], fontsize=18)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("Spearman of verA + verB allele effects", fontsize=18)
    cb.ax.tick_params(labelsize=16)
    save(fig, "F_concordance.png")
    FD["conc"] = dict(rho=[round(float(c.spearman.min()), 2), round(float(c.spearman.max()), 2)],
                      rho_median=round(float(c.spearman.median()), 2),
                      mxb=round(float(c[(c.env_a == order[0]) & (c.env_b == order[1])].spearman.iloc[0]), 2),
                      gua=round(float(c[(c.env_a == "TFMN7 · guaiacol · ACN3788")
                                        & (c.env_b == "TFMN7 · guaiacol · ACN3882")].spearman.iloc[0]), 2),
                      n_pairs=int(len(c)))


# ----------------------------------------------------------------------------------------- quality flags
def numbers_flags():
    d = pd.read_csv(f"{env_out('TFMN4_methoxybenzoate_ACN3788_amplicon')}/intermediate/barcode_4transfer_long.csv")
    d["f"] = d.Count / d.groupby(["Sample", "Transfer"]).Count.transform("sum")
    a = d[d.verA == "A183"].groupby(["Sample", "Transfer"]).f.sum().unstack(fill_value=0)
    a = a.reindex(sorted(d.Sample.unique()), fill_value=0)
    early = [t for t in a.columns if t <= 8]
    nd = pd.read_csv("lims_data/inventory/barcode_nodna_controls.csv")
    nd = nd.sort_values("reads", ascending=False).iloc[0]
    FD["flags"] = dict(a183_t10=[round(float(a[10].min()) * 100), round(float(a[10].max()) * 100)],
                       a183_t13=[round(float(a[13].min()) * 100), round(float(a[13].max()) * 100)],
                       a183_early_max=round(float(a[early].to_numpy().max()) * 100, 2),
                       n_cultures=int(len(a)), nodna=[nd.culture, int(nd.transfer), int(nd.reads),
                                                      str(nd.top_variants).split(":")[0]])


# ----------------------------------------------------------------------------------------- unmixing
def fig_unmix():
    t = pd.read_csv(f"{CMP}/community_unmixing_environments.csv").set_index("dataset")
    meta = pd.read_csv(f"{CMP}/community_unmixing_forward_meta.csv")
    pm = meta[meta.tfmn4_representative == "TFMN4_methoxybenzoate_ACN3788_amplicon"].iloc[0]
    rows = ["lims_" + k for k in ORDER]
    t = t.loc[rows]
    labs = [SHORT[k[5:]] for k in rows]
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    a, b = ax
    y = np.arange(len(t))[::-1] + 1
    a.axvline(0, color=GREY, lw=1.5); a.axvline(1, color=DARK, lw=2, ls="--")
    for yi, r in zip(y, t.itertuples()):
        a.plot([r.forward_ci_lo, r.forward_ci_hi], [yi, yi], color=TEAL, lw=4, solid_capstyle="round")
        a.plot([r.forward_ci_lo_s12, r.forward_ci_hi_s12], [yi - 0.25, yi - 0.25], color=ORANGE, lw=4,
               solid_capstyle="round")
    a.scatter(t.forward_slope, y, s=150, color=TEAL, zorder=3, label="rates from read trajectories")
    a.scatter(t.forward_slope_s12, y - 0.25, s=120, color=ORANGE, zorder=3, label="s12 global rates")
    a.plot([pm.ci95_lo, pm.ci95_hi], [0, 0], color=DEEP, lw=5)
    a.scatter([pm.pooled_slope], [0], marker="D", s=170, color=DEEP, zorder=3)
    a.set_yticks(list(y) + [0], labs + ["pooled (trajectory rates)"])
    a.get_yticklabels()[-1].set_fontweight("bold")
    a.grid(axis="y", visible=False)
    a.set_xlabel("slope of μ on composition × rate (expected 1)")
    a.legend(loc="lower right", frameon=False, fontsize=16)
    a.set_title("forward check", fontsize=20, loc="left", color=SLATE)
    for yi, r in zip(y, t.itertuples()):
        b.plot([r.composition_sd_predicted, r.noise_sd_per_cell], [yi, yi], color=GRID, lw=4, zorder=1)
    b.scatter(t.composition_sd_predicted, y, s=150, color=TEAL, zorder=3, label="spread composition predicts")
    b.scatter(t.noise_sd_per_cell, y, s=150, marker="D", color=ORANGE, zorder=3, label="measurement noise per cell")
    b.set_xscale("log")
    b.set_xlabel("SD of μ across cultures (1/h, log)")
    b.grid(axis="y", visible=False)
    b.legend(loc="lower right", frameon=False, fontsize=16)
    b.set_title("signal budget", fontsize=20, loc="left", color=SLATE)
    for yi, r in zip(y, t.itertuples()):
        b.text(r.noise_sd_per_cell * 1.15, yi, f"power {r.power_today:.0%}", fontsize=15, color=SLATE, va="center")
    save(fig, "F_unmix.png")
    allt = pd.read_csv(f"{CMP}/community_unmixing_environments.csv")
    FD["unmix"] = dict(
        n_env=int(len(allt)), n_indep=int(pm.n_environments),
        comp_sd=[float(t.composition_sd_predicted.min()), float(t.composition_sd_predicted.max())],
        noise=[float(t.noise_sd_per_cell.min()), float(t.noise_sd_per_cell.max())],
        pooled=[round(float(pm.pooled_slope), 2), round(float(pm.ci95_lo), 2), round(float(pm.ci95_hi), 2),
                round(float(pm.p_slope_eq_1), 2), round(float(pm.p_slope_eq_0), 2)],
        p_boot_min=round(float(allt.m1_p_boot.min()), 2),
        upper=[float(allt.m1_tau_upper95.min()), float(allt.m1_tau_upper95.max())],
        implied=[float(allt.count_implied_sd_variant_rates.min()), float(allt.count_implied_sd_variant_rates.max())],
        s12_implied=[float(allt.s12_implied_sd_variant_rates.min()), float(allt.s12_implied_sd_variant_rates.max())],
        power=[float(allt.power_today.min()), float(allt.power_today.max())],
        power_s12_hi=[float(allt.set_index("dataset").loc[["lims_TFMN4_methoxybenzoate_ACN3788_amplicon",
                                                           "lims_TFMN7_methoxybenzoate_ACN3788_amplicon"],
                                                          "power_today_if_s12_true"].min()),
                      float(allt.power_today_if_s12_true.max())],
        need=[float(allt.noise_multiplier_for_80pct.min()), float(allt.noise_multiplier_for_80pct.max())],
        n_not_reached=int(allt.noise_multiplier_for_80pct.isna().sum()),
        resolvable=[int(allt.n_resolvable.min()), int(allt.n_resolvable.max())],
        s12_excl1=int((allt.forward_ci_hi_s12 < 1).sum()),
        loco_max=round(float(allt.m1_loco_skill.max()), 2),
        indep_need=[float(t.noise_multiplier_for_80pct.min()), float(t.noise_multiplier_for_80pct.max())],
        indep_reached=[SHORT[k[5:]] for k, v in t.noise_multiplier_for_80pct.items() if not np.isnan(v)],
        indep_not_reached=[SHORT[k[5:]] for k, v in t.noise_multiplier_for_80pct.items() if np.isnan(v)],
        indep_power=[float(t.power_today.min()), float(t.power_today.max())])


def numbers_joint():
    j = pd.read_csv("outputs_joint_4MXB/joint_variant_growth_rates_4MXB.csv")
    both = j[j.evidence_tier == "both-deep"]
    FD["joint"] = dict(n=int(len(j)), n_both=int(len(both)),
                       n_amp_only=int((j.evidence_tier == "amplicon-B4-only").sum()),
                       n_wgs_only=int((j.evidence_tier == "WGS-only").sum()),
                       se_ratio=round(float(both.se_reduction_ratio.median()), 2),
                       ess=round(float(both.ESS_fold_vs_wgs.median()), 2),
                       b_amp_max=round(float(j.r_sensitivity_to_b_amp.abs().max()), 4))


def main():
    numbers_library()
    fig_od_timeline()
    numbers_data()
    fig_sweeps()
    fig_mubulk()
    fig_alleles()
    fig_s12()
    fig_segmented()
    fig_copynumber()
    fig_environments()
    fig_concordance()
    numbers_flags()
    fig_unmix()
    numbers_joint()
    json.dump(FD, open(os.path.join(HERE, "figure_data.json"), "w"), indent=1, default=str)
    print("wrote figure_data.json")


if __name__ == "__main__":
    main()

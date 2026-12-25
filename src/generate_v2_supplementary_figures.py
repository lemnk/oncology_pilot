"""
Generate Supplementary Figures S1-S3 in strict Nature Portfolio print style:
  - 180 mm (7.09 in) width, 600 DPI PNG + vector PDF.
  - Lowercase bold panel letters outside axes; no suptitles or callout boxes.
  - Muted colorblind-safe palette with grayscale-distinct marker shapes.
"""
import os
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")
ART_DIR = os.environ.get("FIGURE_MIRROR_DIR", "")
os.makedirs(FIG_DIR, exist_ok=True)

NAVY  = "#26466D"
RUST  = "#B6493B"
TEAL  = "#2A7B76"
OCHRE = "#B88635"
PLUM  = "#5E4FA2"
GRAY  = "#767D86"
LGRAY = "#C4C9D0"
BLACK = "#1F2328"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": BLACK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def panel_label(ax, letter, x=-0.16, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="bottom", ha="left", color=BLACK)


def save_both(fig, stem):
    png_p = os.path.join(FIG_DIR, f"{stem}.png")
    pdf_p = os.path.join(FIG_DIR, f"{stem}.pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    if ART_DIR:
        os.makedirs(ART_DIR, exist_ok=True)
        shutil.copy2(png_p, os.path.join(ART_DIR, f"{stem}.png"))
    plt.close(fig)
    print(f"Saved {stem}.png (600 DPI) and {stem}.pdf")


def build_figS1():
    df_tr = pd.read_csv(f"{RES_DIR}/v2_nlp_truncation_ablation.csv")
    df_dc = pd.read_csv(f"{RES_DIR}/v2_discrete_vs_continuous_conceptsisc.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.09, 5.10))
    plt.subplots_adjust(hspace=0.44, wspace=0.32)

    # a: Head-512 vs Tail-512 vs Full-Report hospital accuracy across 10 cancers
    ax = axes[0, 0]
    x = np.arange(len(df_tr))
    w = 0.26
    ax.bar(x - w, df_tr["head512_site_acc"] * 100, width=w, color=NAVY, label=f"Head-512 ({df_tr['head512_site_acc'].mean()*100:.1f}%)")
    ax.bar(x,     df_tr["tail512_site_acc"] * 100, width=w, color=OCHRE, label=f"Tail-512 ({df_tr['tail512_site_acc'].mean()*100:.1f}%)")
    ax.bar(x + w, df_tr["full_site_acc"] * 100,    width=w, color=RUST, label=f"Full ({df_tr['full_site_acc'].mean()*100:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_tr["cancer"].values, rotation=40, ha="right")
    ax.set_ylim(78, 108)
    ax.set_yticks([80, 85, 90, 95, 100])
    ax.set_ylabel("Submitting hospital accuracy (%)")
    ax.legend(loc="upper center", ncol=3, handlelength=0.8, handletextpad=0.25, columnspacing=0.6, fontsize=5.7)
    panel_label(ax, "a", x=-0.22, y=1.04)

    # b: Head-512 vs Tail-512 vs Full-Report unseen-hospital OS C-index
    ax = axes[0, 1]
    ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.plot(x, df_tr["full_unseen_os_c"], "o-", color=TEAL, lw=1.0, ms=3.5, label=f"Full ({df_tr['full_unseen_os_c'].mean():.3f})")
    ax.plot(x, df_tr["head512_unseen_os_c"], "s--", color=NAVY, lw=0.9, ms=3.2, label=f"Head-512 ({df_tr['head512_unseen_os_c'].mean():.3f})")
    ax.plot(x, df_tr["tail512_unseen_os_c"], "^:", color=RUST, lw=0.9, ms=3.4, label=f"Tail-512 ({df_tr['tail512_unseen_os_c'].mean():.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(df_tr["cancer"].values, rotation=40, ha="right")
    ax.set_ylim(0.39, 0.72)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7])
    ax.set_ylabel("Unseen-hospital OS C-index")
    ax.legend(loc="lower left", handlelength=1.4, handletextpad=0.35, labelspacing=0.2, fontsize=6.1)
    panel_label(ax, "b", x=-0.22, y=1.04)

    # c: Hard-discretized vs Continuous ConceptSISC hospital accuracy (OS & DSS)
    ax = axes[1, 0]
    os_df = df_dc[df_dc["endpoint"] == "OS"].reset_index(drop=True)
    dss_df = df_dc[df_dc["endpoint"] == "DSS"].reset_index(drop=True)
    xc = np.arange(len(os_df))
    w2 = 0.34
    ax.bar(xc - w2 / 2, os_df["cont_concept_site_acc"] * 100, width=w2, color=OCHRE,
           label=f"Continuous concepts ({os_df['cont_concept_site_acc'].mean()*100:.1f}%)")
    ax.bar(xc + w2 / 2, os_df["disc_concept_site_acc"] * 100, width=w2, color=TEAL,
           label=f"Hard-discretized ({os_df['disc_concept_site_acc'].mean()*100:.1f}%)")
    ax.axhline(25.7, color=GRAY, ls="--", lw=0.7, label="5-field CAP baseline (25.7%)")
    ax.set_xticks(xc)
    ax.set_xticklabels(os_df["cancer"].values, rotation=35, ha="right")
    ax.set_ylim(0, 68)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel("Hospital probe accuracy (%)")
    ax.legend(loc="upper right", handlelength=1.1, handletextpad=0.35, labelspacing=0.2, fontsize=5.9)
    panel_label(ax, "c", x=-0.22, y=1.04)

    # d: Hard-discretized vs Continuous ConceptSISC DSS & OS C-index
    ax = axes[1, 1]
    y = np.arange(len(dss_df))
    dy = 0.16
    ax.axvline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.hlines(y + dy, dss_df["direct_c"], dss_df["disc_conceptsisc_c"], color=LGRAY, lw=1.0, zorder=2)
    ax.scatter(dss_df["direct_c"], y + dy, facecolors="white", edgecolors=TEAL, marker="s", s=20, linewidths=0.9,
               label=f"Direct DSS ({dss_df['direct_c'].mean():.3f})", zorder=3)
    ax.scatter(dss_df["cont_conceptsisc_c"], y + dy, color=OCHRE, marker="^", s=20,
               label=f"Cont. CS DSS ({dss_df['cont_conceptsisc_c'].mean():.3f})", zorder=4)
    ax.scatter(dss_df["disc_conceptsisc_c"], y + dy, color=TEAL, marker="s", s=22,
               label=f"Disc. CS DSS ({dss_df['disc_conceptsisc_c'].mean():.3f})", zorder=5)

    ax.hlines(y - dy, os_df["direct_c"], os_df["disc_conceptsisc_c"], color=LGRAY, lw=1.0, zorder=2)
    ax.scatter(os_df["direct_c"], y - dy, facecolors="white", edgecolors=NAVY, marker="o", s=20, linewidths=0.9,
               label=f"Direct OS ({os_df['direct_c'].mean():.3f})", zorder=3)
    ax.scatter(os_df["disc_conceptsisc_c"], y - dy, color=NAVY, marker="o", s=22,
               label=f"Disc. CS OS ({os_df['disc_conceptsisc_c'].mean():.3f})", zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels(dss_df["cancer"].values)
    ax.set_xlim(0.40, 0.81)
    ax.set_ylim(-0.6, 8.2)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Unseen-hospital C-index")
    ax.legend(loc="upper center", ncol=2, handletextpad=0.25, columnspacing=0.6, labelspacing=0.18, fontsize=5.5)
    panel_label(ax, "d", x=-0.22, y=1.04)

    save_both(fig, "figS1_nlp_truncation_and_discrete_cbm")


def build_figS2():
    df_cp = pd.read_csv(f"{RES_DIR}/v2_censoring_proof_and_strata_audit.csv")
    df_cal = pd.read_csv(f"{RES_DIR}/v2_cptac3_calibration_ibs_dca_stability.csv")
    dca = np.load(f"{RES_DIR}/v2_dca_curves.npz", allow_pickle=True)

    fig, axes = plt.subplots(2, 2, figsize=(7.09, 5.15))
    plt.subplots_adjust(hspace=0.44, wspace=0.34)

    # a: Site censoring-hazard vs mortality-hazard Spearman rho
    ax = axes[0, 0]
    s = df_cp.sort_values("site_cens_mort_rho", ascending=True).reset_index(drop=True)
    y = np.arange(len(s))
    ax.axvline(0.0, color=BLACK, lw=0.6)
    colors = [RUST if v < 0 else TEAL for v in s["site_cens_mort_rho"].values]
    ax.hlines(y, 0.0, s["site_cens_mort_rho"].values, color=LGRAY, lw=1.2, zorder=2)
    ax.scatter(s["site_cens_mort_rho"].values, y, color=colors, marker="o", s=24, edgecolors=BLACK, linewidths=0.4, zorder=4)
    for i, (rho, p) in enumerate(zip(s["site_cens_mort_rho"].values, s["site_cens_mort_p"].values)):
        star = "*" if p < 0.05 else ""
        if rho < 0:
            ax.text(rho - 0.03, i, f"{rho:.2f}{star}", va="center", ha="right", fontsize=6.2, color=BLACK)
        else:
            ax.text(rho + 0.03, i, f"{rho:+.2f}", va="center", ha="left", fontsize=6.2, color=BLACK)
    ax.set_yticks(y)
    ax.set_yticklabels(s["cancer"].values)
    ax.set_xlim(-0.92, 0.30)
    ax.set_xticks([-0.8, -0.4, 0.0, 0.2])
    ax.set_xlabel("Site censoring vs. mortality Spearman $\\rho$")
    panel_label(ax, "a", x=-0.25, y=1.04)

    # b: Within-stage reverse-Cox censoring leakage |C_cens - 0.5|
    ax = axes[0, 1]
    wdf = df_cp.sort_values("within_stage_cens_leak_std", ascending=True).reset_index(drop=True)
    yw = np.arange(len(wdf))
    ax.hlines(yw, wdf["within_stage_cens_leak_sisc"], wdf["within_stage_cens_leak_std"], color=LGRAY, lw=1.1, zorder=2)
    ax.scatter(wdf["within_stage_cens_leak_std"], yw, facecolors="white", edgecolors=RUST, marker="o", s=24, linewidths=0.9,
               label=f"Standard Cox ({wdf['within_stage_cens_leak_std'].mean():.3f})", zorder=4)
    ax.scatter(wdf["within_stage_cens_leak_sisc"], yw, color=NAVY, marker="D", s=22,
               label=f"SISC-Cox ({wdf['within_stage_cens_leak_sisc'].mean():.3f})", zorder=5)
    ax.set_yticks(yw)
    ax.set_yticklabels(wdf["cancer"].values)
    ax.set_xlim(0.0, 0.22)
    ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax.set_xlabel("Within-stage censoring leakage $|C_{\\mathrm{cens}} - 0.5|$")
    ax.legend(loc="center right", handletextpad=0.3, labelspacing=0.22, fontsize=6.2)
    panel_label(ax, "b", x=-0.25, y=1.04)

    # c: External CPTAC-3 IPCW Integrated Brier Score across 5 cancers
    ax = axes[1, 0]
    cancers = ["GBM", "PAAD", "HNSC", "LUAD", "LUSC"]
    x = np.arange(len(cancers))
    w = 0.20
    models = [
        ("Std_Cox", "Std Cox", RUST),
        ("SISC_Cox", "SISC-Cox", OCHRE),
        ("ChronoDistill", "ChronoDistill", TEAL),
        ("Clinical_Only", "Clinical only", NAVY),
    ]
    for idx, (mkey, mlbl, mcol) in enumerate(models):
        vals = [df_cal[(df_cal["cancer"] == c) & (df_cal["model"] == mkey)]["ibs"].values[0] for c in cancers]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=mcol, label=f"{mlbl} ({np.mean(vals):.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(cancers)
    ax.set_ylim(0.0, 0.37)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.axhline(0.25, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.set_ylabel("External CPTAC-3 IPCW-IBS (lower better)")
    ax.legend(loc="upper right", ncol=2, handlelength=0.9, handletextpad=0.3, columnspacing=0.6, labelspacing=0.2, fontsize=5.8)
    panel_label(ax, "c", x=-0.24, y=1.04)

    # d: Mean 5-cancer CPTAC-3 Decision Curve Analysis (DCA)
    ax = axes[1, 1]
    thr = dca["thresholds"] * 100.0
    def mean_nb(suffix):
        arr = np.vstack([dca[f"{c}_{suffix}"] for c in cancers])
        return arr.mean(axis=0)

    ax.axhline(0.0, color=GRAY, ls=":", lw=0.7, label="Treat none")
    ax.plot(thr, mean_nb("all_nb"), "--", color=GRAY, lw=0.9, label="Treat all")
    ax.plot(thr, mean_nb("Std_Cox_nb"), "o-", color=RUST, lw=1.0, ms=3.2, label="Std Cox (UNI2-h)")
    ax.plot(thr, mean_nb("SISC_Cox_nb"), "s--", color=OCHRE, lw=0.9, ms=3.0, label="SISC-Cox (UNI2-h)")
    ax.plot(thr, mean_nb("ChronoDistill_nb"), "D-", color=TEAL, lw=1.1, ms=3.3, label="ChronoDistill (UNI2-h)")
    ax.plot(thr, mean_nb("Clinical_Only_nb"), "^:", color=NAVY, lw=1.0, ms=3.2, label="Clinical only")
    ax.set_xlim(8, 52)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_ylim(-0.08, 0.36)
    ax.set_xlabel("2-year risk threshold probability (%)")
    ax.set_ylabel("Mean 5-cancer net benefit")
    ax.legend(loc="upper right", handlelength=1.3, handletextpad=0.35, labelspacing=0.18, fontsize=5.9)
    panel_label(ax, "d", x=-0.24, y=1.04)

    save_both(fig, "figS2_censoring_proof_and_calibration_dca")


def build_figS3():
    df_meta = pd.read_csv(f"{RES_DIR}/v2_cptac3_10k_bootstrap_and_dl_meta.csv")
    df_util = pd.read_csv(f"{RES_DIR}/v2_cptac3_clinical_utility_and_teacher_audit.csv")
    abmil_path = f"{RES_DIR}/v2_abmil_full_wsi_benchmark.csv"
    has_abmil = os.path.exists(abmil_path)

    if has_abmil:
        fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
        plt.subplots_adjust(wspace=0.38)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.80), gridspec_kw={"width_ratios": [1.15, 1.0]})
        plt.subplots_adjust(wspace=0.36)

    # a: DerSimonian-Laird forest plot (ChronoDistill vs Std Cox, X_mean)
    ax = axes[0]
    sub = df_meta[(df_meta["pooling"] == "X_mean") & (df_meta["comparison"] == "chrono_vs_std")].copy()
    order = ["GBM", "PAAD", "HNSC", "LUAD", "LUSC", "5-Cancer_DerSimonianLaird_RE"]
    labels = ["GBM", "PAAD", "HNSC", "LUAD", "LUSC", "DL pooled\n(P=0.0087, I2=0%)"]
    sub = sub.set_index("scope").loc[order].reset_index()
    y = np.arange(len(sub))[::-1]
    ax.axvline(0.0, color=GRAY, ls="--", lw=0.6, zorder=1)
    for i, row in sub.iterrows():
        yi = y[i]
        is_pool = (row["scope"] == "5-Cancer_DerSimonianLaird_RE")
        col = TEAL if is_pool else NAVY
        mk = "D" if is_pool else "o"
        ms = 28 if is_pool else 20
        ax.hlines(yi, row["ci_lo"], row["ci_hi"], color=col, lw=1.6 if is_pool else 1.0, zorder=3)
        ax.scatter([row["delta_c"]], [yi], color=col, marker=mk, s=ms, edgecolors=BLACK, linewidths=0.4, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.09, 0.145)
    ax.set_xticks([-0.05, 0.00, 0.05, 0.10])
    ax.set_xlabel("External CPTAC-3 $\\Delta C$ (ChronoDistill $-$ Std)")
    panel_label(ax, "a", x=-0.34, y=1.04)

    # b: Incremental clinical utility on CPTAC-3
    ax = axes[1]
    cancers = df_util["cancer"].values
    x = np.arange(len(cancers))
    w = 0.26
    ax.bar(x - w, df_util["c_clin_only"], width=w, color=GRAY, label=f"Clin ({df_util['c_clin_only'].mean():.3f})")
    ax.bar(x,     df_util["c_clin_plus_std_wsi"], width=w, color=RUST, label=f"Clin+Std ({df_util['c_clin_plus_std_wsi'].mean():.3f})")
    ax.bar(x + w, df_util["c_clin_plus_chrono_wsi"], width=w, color=TEAL, label=f"Clin+Chrono ({df_util['c_clin_plus_chrono_wsi'].mean():.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(cancers, rotation=35, ha="right")
    ax.set_ylim(0.48, 0.79)
    ax.set_yticks([0.50, 0.60, 0.70])
    ax.set_ylabel("CPTAC-3 OS C-index")
    ax.legend(loc="upper left", handlelength=0.9, handletextpad=0.3, labelspacing=0.2, fontsize=5.8)
    panel_label(ax, "b", x=-0.24, y=1.04)

    # c: Gated-ABMIL vs Mean-Pool UNI2-h (when available)
    if has_abmil:
        ax = axes[2]
        dfa = pd.read_csv(abmil_path).merge(df_util[["cancer", "c_std_wsi", "c_chrono_wsi"]], on="cancer", how="left")
        xc = np.arange(len(dfa))
        w3 = 0.25
        ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
        ax.bar(xc - w3, dfa["c_std_wsi"], width=w3, color=LGRAY, edgecolor=BLACK, linewidth=0.4,
               label=f"Mean Std ({dfa['c_std_wsi'].mean():.3f})")
        ax.bar(xc,      dfa["cptac_abmil_std_c"], width=w3, color=RUST,
               label=f"ABMIL Std ({dfa['cptac_abmil_std_c'].mean():.3f})")
        ax.bar(xc + w3, dfa["cptac_abmil_chrono_c"], width=w3, color=TEAL,
               label=f"ABMIL Chrono ({dfa['cptac_abmil_chrono_c'].mean():.3f})")
        ax.set_xticks(xc)
        ax.set_xticklabels(dfa["cancer"].values)
        ax.set_ylim(0.42, 0.72)
        ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
        ax.set_ylabel("CPTAC-3 OS C-index")
        ax.legend(loc="upper left", handlelength=0.9, handletextpad=0.3, labelspacing=0.2, fontsize=5.7)
        panel_label(ax, "c", x=-0.26, y=1.04)

    save_both(fig, "figS3_abmil_and_incremental_clinical_utility")


if __name__ == "__main__":
    build_figS1()
    build_figS2()
    build_figS3()

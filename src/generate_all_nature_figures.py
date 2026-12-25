"""
Generate Figures 1–4 in strict Nature Portfolio / npj Digital Medicine print style:
  - Exact 180 mm (7.09 in) double-column width, 600 DPI PNG + vector PDF.
  - Lowercase bold panel letters (a, b, c, d) placed outside axes; no suptitles,
    no editorial subplot titles, no pastel callout boxes, no slogan arrows.
  - Muted colorblind-safe print palette with distinct open/filled marker shapes
    for full grayscale legibility.
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")
ART_DIR = os.environ.get("FIGURE_MIRROR_DIR", "")
os.makedirs(FIG_DIR, exist_ok=True)

# Muted print-calibrated palette (colorblind-safe + grayscale-distinct with markers)
NAVY   = "#26466D"
RUST   = "#B6493B"
TEAL   = "#2A7B76"
OCHRE  = "#B88635"
PLUM   = "#5E4FA2"
GRAY   = "#767D86"
LGRAY  = "#C4C9D0"
BLACK  = "#1F2328"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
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


def build_fig1():
    df_exp_a = pd.read_csv(f"{RES_DIR}/exp_a_tss_censoring_audit.csv")
    df_fp = pd.read_csv(f"{RES_DIR}/step1_audit1_site_fingerprinting.csv")
    df_gat_os = pd.read_csv(f"{RES_DIR}/step1_clean_GatorTron_OS.csv")
    df_med_os = pd.read_csv(f"{RES_DIR}/step1_clean_MedGemma_OS.csv")
    df_gat_dss = pd.read_csv(f"{RES_DIR}/step1_clean_GatorTron_DSS.csv")
    df_cap = pd.read_csv(f"{RES_DIR}/step1_act3_clean_vs_cap.csv")
    df_senmo = pd.read_csv(f"{RES_DIR}/step1_senmo_leakage_audit.csv")
    df_clean_rna = pd.read_csv(f"{RES_DIR}/v2_clean_rna_site_probe.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.09, 5.35))
    plt.subplots_adjust(hspace=0.42, wspace=0.34)

    # a: Hospital classification accuracy across representations (Cleveland dot-stem)
    ax = axes[0, 0]
    items = [
        ("Clean 281-gene RNA", df_clean_rna["clean_rna_site_acc"].mean() * 100, TEAL, "v"),
        ("CAP clinical schema (5-d)", df_cap["CAPSiteAcc"].mean() * 100, TEAL, "D"),
        ("SeNMo (leaked OS, 48-d)", df_fp["SeNMo_Acc"].mean() * 100, GRAY, "s"),
        ("Sparse UNI WSI (1,024-d)", df_fp["UNI_Acc"].mean() * 100, NAVY, "^"),
        ("Filtered regex text (16-d)", df_cap["RepSiteAcc"].mean() * 100, OCHRE, "o"),
        ("GatorTron report (1,024-d)", df_fp["GatorTron_Acc"].mean() * 100, RUST, "o"),
        ("MedGemma report (2,560-d)", df_fp["MedGemma_Acc"].mean() * 100, RUST, "s"),
        ("Raw report TF-IDF", 97.5, RUST, "D"),
    ]
    y = np.arange(len(items))
    vals = [it[1] for it in items]
    ax.axvline(10.0, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.hlines(y, 0, vals, color=LGRAY, lw=1.0, zorder=2)
    for i, (lbl, v, col, mk) in enumerate(items):
        ax.scatter([v], [i], color=col, marker=mk, s=22, zorder=4, linewidths=0.5, edgecolors=BLACK)
        ax.text(v + 2.0, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.5, color=BLACK)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Submitting hospital accuracy (%)")
    panel_label(ax, "a", x=-0.44, y=1.04)

    # b: Random vs unseen-hospital concordance drop across 10 cancers
    ax = axes[0, 1]
    cancers = df_gat_os["cancer"].values
    x = np.arange(len(cancers))
    w = 0.25
    d_gos = (df_gat_os["Rand_Pool"] - df_gat_os["Std_Pool"]).values
    d_mos = (df_med_os["Rand_Pool"] - df_med_os["Std_Pool"]).values
    d_gds = (df_gat_dss["Rand_Pool"] - df_gat_dss["Std_Pool"]).values
    ax.axhline(0.0, color=BLACK, lw=0.5)
    ax.bar(x - w, d_gos, width=w, color=NAVY, edgecolor="none", label="GatorTron OS")
    ax.bar(x,     d_mos, width=w, color=RUST, edgecolor="none", label="MedGemma OS")
    ax.bar(x + w, d_gds, width=w, color=OCHRE, edgecolor="none", label="GatorTron DSS")
    ax.set_xticks(x)
    ax.set_xticklabels(cancers, rotation=40, ha="right")
    ax.set_ylim(-0.025, 0.172)
    ax.set_yticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax.set_ylabel("C-index drop (unseen site)")
    ax.legend(loc="upper right", ncol=1, handlelength=1.0, handletextpad=0.35, labelspacing=0.2, fontsize=6.3)
    panel_label(ax, "b", x=-0.26, y=1.04)

    # c: Pure hospital-ID Cox random-CV C-index (zero tumor features)
    ax = axes[1, 0]
    ea = df_exp_a.sort_values("TSS_only_RandomCV_Cidx", ascending=True).reset_index(drop=True)
    yc = np.arange(len(ea))
    cvals = ea["TSS_only_RandomCV_Cidx"].values
    ax.axvline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.hlines(yc, 0.50, cvals, color=LGRAY, lw=1.1, zorder=2)
    ax.scatter(cvals, yc, color=NAVY, marker="o", s=22, zorder=4, edgecolors=BLACK, linewidths=0.4)
    for i, (v, pv) in enumerate(zip(cvals, ea["cens_kw_p"].values)):
        ptxt = f"P={pv:.0e}" if pv < 0.01 else f"P={pv:.2f}"
        ax.text(v + 0.004, i, f"{v:.3f} ({ptxt})", va="center", ha="left", fontsize=6.2, color=BLACK)
    ax.set_yticks(yc)
    ax.set_yticklabels(ea["cancer"].values)
    ax.set_xlim(0.48, 0.692)
    ax.set_xticks([0.50, 0.55, 0.60, 0.65])
    ax.set_xlabel("Hospital-ID-only random-CV C-index")
    panel_label(ax, "c", x=-0.26, y=1.04)

    # d: SeNMo pan-cancer pretraining endpoint audit across 10 cancers
    ax = axes[1, 1]
    m_s = df_senmo.merge(df_cap[["cancer", "CAP_Schema_SISC"]], on="cancer").sort_values("DSS", ascending=False).reset_index(drop=True)
    xs = np.arange(len(m_s))
    ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.plot(xs, m_s["DSS"], "o-", color=RUST, lw=1.0, ms=3.6, label="SeNMo DSS")
    ax.plot(xs, m_s["OS"], "s-", color=NAVY, lw=1.0, ms=3.3, label="SeNMo OS")
    ax.plot(xs, m_s["PFS"], "^--", color=OCHRE, lw=0.9, ms=3.5, label="SeNMo PFS")
    ax.plot(xs, m_s["CAP_Schema_SISC"], "D:", color=TEAL, lw=0.9, ms=3.2, fillstyle="none", label="CAP schema OS")
    ax.set_xticks(xs)
    ax.set_xticklabels(m_s["cancer"].values, rotation=40, ha="right")
    ax.set_ylim(0.44, 0.93)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("Unseen-hospital C-index")
    ax.legend(loc="upper right", handlelength=1.4, handletextpad=0.4, labelspacing=0.22, fontsize=6.3)
    panel_label(ax, "d", x=-0.26, y=1.04)

    save_both(fig, "fig1_four_shortcut_audit")


def build_fig2():
    df_fp = pd.read_csv(f"{RES_DIR}/step1_audit1_site_fingerprinting.csv")
    df_gat_os = pd.read_csv(f"{RES_DIR}/step1_clean_GatorTron_OS.csv")
    df_med_os = pd.read_csv(f"{RES_DIR}/step1_clean_MedGemma_OS.csv")
    df_gat_dss = pd.read_csv(f"{RES_DIR}/step1_clean_GatorTron_DSS.csv")
    df_cap = pd.read_csv(f"{RES_DIR}/step1_act3_clean_vs_cap.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.85))
    plt.subplots_adjust(wspace=0.34)

    # a: Paired comparison on unseen-hospital GatorTron DSS
    ax = axes[0]
    dss = df_gat_dss.sort_values("SISC_Pool", ascending=True).reset_index(drop=True)
    y = np.arange(len(dss))
    ax.axvline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.hlines(y, dss["Std_Pool"], dss["SISC_Pool"], color=LGRAY, lw=1.2, zorder=2)
    ax.scatter(dss["IPCW_Pool"], y, color=GRAY, marker="x", s=20, linewidths=0.8,
               label=f"IPCW Cox ({dss['IPCW_Pool'].mean():.3f})", zorder=3)
    ax.scatter(dss["Std_Pool"], y, facecolors="white", edgecolors=RUST, marker="o", s=24, linewidths=0.9,
               label=f"Standard Cox ({dss['Std_Pool'].mean():.3f})", zorder=4)
    ax.scatter(dss["SISC_Pool"], y, color=NAVY, marker="D", s=22,
               label=f"SISC-Cox ({dss['SISC_Pool'].mean():.3f})", zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(dss["cancer"].values)
    ax.set_xlim(0.42, 0.78)
    ax.set_xticks([0.45, 0.55, 0.65, 0.75])
    ax.set_xlabel("Unseen-hospital DSS C-index")
    ax.legend(loc="lower right", handletextpad=0.3, labelspacing=0.24, fontsize=6.4)
    panel_label(ax, "a", x=-0.25, y=1.04)

    # b: Hospital classification accuracy vs unseen-hospital OS C-index
    ax = axes[1]
    pts = [
        ("MedGemma (Std)", df_fp["MedGemma_Acc"].mean() * 100, df_med_os["Std_Pool"].mean(), RUST, "s", (4, -12), "left"),
        ("GatorTron (Std)", df_fp["GatorTron_Acc"].mean() * 100, df_gat_os["Std_Pool"].mean(), RUST, "o", (7, -2), "left"),
        ("GatorTron (SISC-Cox)", df_fp["GatorTron_Acc"].mean() * 100, df_gat_os["SISC_Pool"].mean(), OCHRE, "D", (7, 4), "left"),
        ("Filtered text + age (SISC)", df_cap["RepSiteAcc"].mean() * 100, df_cap["CleanRep+Age_SISC"].mean(), NAVY, "^", (-6, 5), "right"),
        ("CAP 5-field schema (SISC)", df_cap["CAPSiteAcc"].mean() * 100, df_cap["CAP_Schema_SISC"].mean(), TEAL, "D", (-7, -4), "right"),
    ]
    ax.plot([92.1, 45.5, 25.7], [0.560, 0.589, 0.646], color=LGRAY, ls="--", lw=0.8, zorder=1)
    for lbl, xp, yp, col, mk, (dx, dy), ha in pts:
        ax.scatter([xp], [yp], color=col, marker=mk, s=34, zorder=4, edgecolors=BLACK, linewidths=0.5)
        ax.annotate(f"{lbl} ({yp:.3f})", xy=(xp, yp), xytext=(dx, dy),
                    textcoords="offset points", fontsize=6.3, color=BLACK, ha=ha)
    ax.set_xlim(104, 16)
    ax.set_ylim(0.530, 0.664)
    ax.set_xticks([100, 80, 60, 40, 20])
    ax.set_xlabel("Submitting hospital accuracy (%)")
    ax.set_ylabel("Mean 10-cancer unseen-site OS C-index")
    panel_label(ax, "b", x=-0.22, y=1.04)

    save_both(fig, "fig2_sisc_and_concept_bottleneck")


def build_fig3():
    df_os = pd.read_csv(f"{RES_DIR}/step2_part1a_conceptsisc_OS.csv").sort_values("Gator_CS", ascending=True).reset_index(drop=True)
    df_dss = pd.read_csv(f"{RES_DIR}/step2_part1a_conceptsisc_DSS.csv").set_index("cancer").loc[df_os["cancer"]].reset_index()
    df_ext = pd.read_csv(f"{RES_DIR}/step2_part1b_external_validation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.95), gridspec_kw={"width_ratios": [1.0, 1.15]})
    plt.subplots_adjust(wspace=0.34)

    # a: ConceptSISC vs Direct GatorTron (unseen hospitals, zero test-time table)
    ax = axes[0]
    y = np.arange(len(df_os))
    dy = 0.16
    ax.axvline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.hlines(y + dy, df_os["Gator_Dir"], df_os["Gator_CS"], color=LGRAY, lw=1.1, zorder=2)
    ax.scatter(df_os["Gator_Dir"], y + dy, facecolors="white", edgecolors=NAVY, marker="o", s=22, linewidths=0.9,
               label=f"Direct OS ({df_os['Gator_Dir'].mean():.3f})", zorder=3)
    ax.scatter(df_os["Gator_CS"], y + dy, color=NAVY, marker="o", s=24,
               label=f"ConceptSISC OS ({df_os['Gator_CS'].mean():.3f})", zorder=4)

    ax.hlines(y - dy, df_dss["Gator_Dir"], df_dss["Gator_CS"], color=LGRAY, lw=1.1, zorder=2)
    ax.scatter(df_dss["Gator_Dir"], y - dy, facecolors="white", edgecolors=TEAL, marker="s", s=20, linewidths=0.9,
               label=f"Direct DSS ({df_dss['Gator_Dir'].mean():.3f})", zorder=3)
    ax.scatter(df_dss["Gator_CS"], y - dy, color=TEAL, marker="s", s=22,
               label=f"ConceptSISC DSS ({df_dss['Gator_CS'].mean():.3f})", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(df_os["cancer"].values)
    ax.set_xlim(0.39, 0.83)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Unseen-hospital C-index")
    ax.legend(loc="lower right", handletextpad=0.3, labelspacing=0.22, fontsize=6.1)
    panel_label(ax, "a", x=-0.27, y=1.04)

    # b: External multi-consortium transcriptomic validation (N = 3,277)
    ax = axes[1]
    ex = df_ext.copy()
    short_lbls = [
        "BRCA (METABRIC)", "LUAD (CPTAC-3)", "LUAD (OncoSG)", "LUSC (CPTAC-3)",
        "KIRC (CPTAC-3)", "UCEC (CPTAC-3)", "PAAD (CPTAC-3)", "GBM (CPTAC-3)",
    ]
    x = np.arange(len(ex))
    w = 0.25
    ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.bar(x - w, ex["SeNMo_Leaked_TCGA"], width=w, color=RUST, edgecolor="none",
           label=f"SeNMo TCGA ({ex['SeNMo_Leaked_TCGA'].mean():.3f})")
    ax.bar(x,     ex["RNA_TCGA_Unseen"], width=w, color=NAVY, edgecolor="none",
           label=f"281-gene TCGA unseen ({ex['RNA_TCGA_Unseen'].mean():.3f})")
    ax.bar(x + w, ex["Ext_Std"], width=w, color=TEAL, edgecolor="none",
           label=f"281-gene external ({ex['Ext_Std'].mean():.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, rotation=35, ha="right", fontsize=6.4)
    ax.set_ylim(0.45, 0.93)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_ylabel("Overall survival C-index")
    ax.legend(loc="upper right", handlelength=1.1, handletextpad=0.4, labelspacing=0.22, fontsize=6.2)
    panel_label(ax, "b", x=-0.19, y=1.04)

    save_both(fig, "fig3_conceptsisc_and_external_validation")


def build_fig4():
    df_ext = pd.read_csv(os.path.join(RES_DIR, "step3_uni2h_5cancer_external_ablations.csv"))

    internal_rows = [
        ("GBM",  0.5870, 0.5772),
        ("PAAD", 0.6031, 0.5391),
        ("HNSC", 0.5935, 0.5445),
        ("LUAD", 0.6083, 0.5848),
        ("LUSC", 0.5776, 0.5277),
    ]
    virchow_gbm_site = 86.84
    virchow_gbm_rand = 0.5916
    virchow_gbm_unseen = 0.5464

    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.65), gridspec_kw={"width_ratios": [1.0, 1.05, 1.15]})
    plt.subplots_adjust(wspace=0.38)

    # a: Sparse (~28-patch) vs full-WSI (~10k-patch) hospital accuracy on exact overlap
    ax = axes[0]
    cancers = df_ext["cancer"].tolist()
    xa = np.arange(len(cancers) + 1)
    wa = 0.34
    hb_vals = np.append(df_ext["site_probe_honeybee_uni_overlap"].values * 100.0,
                        df_ext["site_probe_honeybee_uni_overlap"].mean() * 100.0)
    u2_vals = np.append(df_ext["site_probe_uni2h_overlap"].values * 100.0,
                        df_ext["site_probe_uni2h_overlap"].mean() * 100.0)

    ax.bar(xa - wa / 2, hb_vals, wa, color=LGRAY, edgecolor=BLACK, linewidth=0.4, label="Sparse UNI (~28 tiles)")
    ax.bar(xa + wa / 2, u2_vals, wa, color=RUST, edgecolor=BLACK, linewidth=0.4, label="Full-WSI UNI2-h")
    ax.scatter([0 + wa / 2], [virchow_gbm_site], marker="D", s=20, color=OCHRE,
               edgecolors=BLACK, linewidths=0.5, zorder=5, label="Full-WSI Virchow2")
    ax.axvline(len(cancers) - 0.5, color=LGRAY, ls=":", lw=0.7)
    ax.set_xticks(xa)
    ax.set_xticklabels(cancers + ["Mean"], rotation=38, ha="right")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Hospital accuracy (%)")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.0, handletextpad=0.35, labelspacing=0.18)
    panel_label(ax, "a", x=-0.28, y=1.04)

    # b: Internal TCGA random vs unseen-hospital OS C-index
    ax = axes[1]
    lbl_b = [r[0] for r in internal_rows] + ["Mean", "GBM (V2)"]
    rb = [r[1] for r in internal_rows] + [np.mean([r[1] for r in internal_rows]), virchow_gbm_rand]
    ub = [r[2] for r in internal_rows] + [np.mean([r[2] for r in internal_rows]), virchow_gbm_unseen]
    xb = np.arange(len(lbl_b))
    ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.axvline(4.5, color=LGRAY, ls=":", lw=0.7)
    ax.axvline(5.5, color=LGRAY, ls=":", lw=0.7)
    for i in range(len(lbl_b)):
        ax.plot([xb[i], xb[i]], [ub[i], rb[i]], color=LGRAY, lw=1.1, zorder=2)
    ax.scatter(xb, rb, facecolors="white", edgecolors=NAVY, marker="o", s=20, linewidths=0.9, zorder=4, label="Random CV")
    ax.scatter(xb, ub, color=RUST, marker="s", s=18, zorder=4, label="Unseen-site CV")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbl_b, rotation=38, ha="right", fontsize=6.5)
    ax.set_ylim(0.49, 0.652)
    ax.set_yticks([0.50, 0.54, 0.58, 0.62])
    ax.set_ylabel("TCGA OS C-index")
    ax.legend(loc="upper right", fontsize=5.9, handletextpad=0.3, labelspacing=0.18)
    panel_label(ax, "b", x=-0.27, y=1.04)

    # c: External CPTAC-3 zero-shot OS C-index (N = 509, 250 deaths, H&E only)
    ax = axes[2]
    xc = np.arange(len(cancers) + 1)
    wc = 0.25
    std_c = np.append(df_ext["ext_std"].values, df_ext["ext_std"].mean())
    sisc_c = np.append(df_ext["ext_sisc"].values, df_ext["ext_sisc"].mean())
    chr_c = np.append(df_ext["ext_chrono_clin"].values, df_ext["ext_chrono_clin"].mean())

    ax.axhline(0.50, color=GRAY, ls="--", lw=0.6, zorder=1)
    ax.axvline(len(cancers) - 0.5, color=LGRAY, ls=":", lw=0.7)
    ax.bar(xc - wc, std_c, wc, color=LGRAY, edgecolor=BLACK, linewidth=0.4, label="Standard Cox")
    ax.bar(xc,      sisc_c, wc, color=NAVY, edgecolor=BLACK, linewidth=0.4, label="SISC-Cox")
    ax.bar(xc + wc, chr_c, wc, color=TEAL, edgecolor=BLACK, linewidth=0.4, label="ChronoDistill")
    ax.set_xticks(xc)
    ax.set_xticklabels(cancers + ["Mean"], rotation=38, ha="right")
    ax.set_ylim(0.44, 0.678)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
    ax.set_ylabel("External CPTAC-3 OS C-index")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.0, handletextpad=0.35, labelspacing=0.18)
    panel_label(ax, "c", x=-0.25, y=1.04)

    save_both(fig, "fig4_full_wsi_uni2h_virchow2_cptac3")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()

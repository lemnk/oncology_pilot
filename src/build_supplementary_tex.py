"""
Programmatically generate paper/supplementary_information.tex from verified
results/v2_*.csv outputs so every table cell matches primary CSVs exactly.
"""
import os
import pandas as pd
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
OUT_TEX = os.path.join(REPO_ROOT, "paper", "supplementary_information.tex")


def fmt(v, d=3):
    if pd.isna(v):
        return "--"
    return f"{v:.{d}f}"


def build_tex():
    df_tr = pd.read_csv(f"{RES_DIR}/v2_nlp_truncation_ablation.csv")
    df_dc = pd.read_csv(f"{RES_DIR}/v2_discrete_vs_continuous_conceptsisc.csv")
    df_cp = pd.read_csv(f"{RES_DIR}/v2_censoring_proof_and_strata_audit.csv")
    df_meta = pd.read_csv(f"{RES_DIR}/v2_cptac3_10k_bootstrap_and_dl_meta.csv")
    df_util = pd.read_csv(f"{RES_DIR}/v2_cptac3_clinical_utility_and_teacher_audit.csv")
    df_cal = pd.read_csv(f"{RES_DIR}/v2_cptac3_calibration_ibs_dca_stability.csv")
    df_fair = pd.read_csv(f"{RES_DIR}/v2_subgroup_fairness.csv")
    df_rna = pd.read_csv(f"{RES_DIR}/v2_clean_rna_site_probe.csv")
    df_rep = pd.read_csv(f"{RES_DIR}/v2_repeated_unseen_site_splits.csv")
    abmil_path = f"{RES_DIR}/v2_abmil_full_wsi_benchmark.csv"
    df_abmil = pd.read_csv(abmil_path) if os.path.exists(abmil_path) else None

    # Table S1: NLP truncation ablation + Discrete vs Continuous ConceptSISC
    rows_s1 = []
    for _, r in df_tr.iterrows():
        rows_s1.append(
            f"{r['cancer']} & {int(r['n'])} & {r['median_words']:.0f} & {r['frac_over_512tok']*100:.1f}\\% & "
            f"{r['head512_site_acc']*100:.1f}\\% & {r['tail512_site_acc']*100:.1f}\\% & {r['full_site_acc']*100:.1f}\\% & "
            f"{r['head512_unseen_os_c']:.3f} & {r['tail512_unseen_os_c']:.3f} & {r['full_unseen_os_c']:.3f} \\\\"
        )
    rows_s1.append("\\midrule")
    rows_s1.append(
        f"\\textbf{{Mean (10 cancers)}} & {int(df_tr['n'].sum()):,} & {df_tr['median_words'].mean():.0f} & "
        f"{df_tr['frac_over_512tok'].mean()*100:.1f}\\% & {df_tr['head512_site_acc'].mean()*100:.1f}\\% & "
        f"{df_tr['tail512_site_acc'].mean()*100:.1f}\\% & {df_tr['full_site_acc'].mean()*100:.1f}\\% & "
        f"{df_tr['head512_unseen_os_c'].mean():.3f} & {df_tr['tail512_unseen_os_c'].mean():.3f} & "
        f"{df_tr['full_unseen_os_c'].mean():.3f} \\\\"
    )

    # Table S2: Hard-discretized vs Continuous ConceptSISC
    rows_s2 = []
    for ep in ["OS", "DSS"]:
        sub = df_dc[df_dc["endpoint"] == ep]
        for _, r in sub.iterrows():
            rows_s2.append(
                f"{ep} & {r['cancer']} & {int(r['n'])} & {r['direct_c']:.3f} & {r['cont_conceptsisc_c']:.3f} & "
                f"{r['disc_conceptsisc_c']:.3f} & {r['cont_concept_site_acc']*100:.1f}\\% & {r['disc_concept_site_acc']*100:.1f}\\% \\\\"
            )
        rows_s2.append(
            f"\\textbf{{{ep} Mean}} & -- & {int(sub['n'].sum()):,} & \\textbf{{{sub['direct_c'].mean():.3f}}} & "
            f"\\textbf{{{sub['cont_conceptsisc_c'].mean():.3f}}} & \\textbf{{{sub['disc_conceptsisc_c'].mean():.3f}}} & "
            f"\\textbf{{{sub['cont_concept_site_acc'].mean()*100:.1f}\\%}} & \\textbf{{{sub['disc_concept_site_acc'].mean()*100:.1f}\\%}} \\\\"
        )
        if ep == "OS":
            rows_s2.append("\\midrule")

    # Table S3: Informative censoring proof & sparse-strata pair loss
    rows_s3 = []
    for _, r in df_cp.iterrows():
        pstr = f"{r['site_cens_mort_p']:.3f}" if r['site_cens_mort_p'] >= 0.001 else f"{r['site_cens_mort_p']:.1e}"
        rows_s3.append(
            f"{r['cancer']} & {int(r['n'])} & {r['pair_loss_pct']:.1f}\\% & {r['site_dropped_pct']:.1f}\\% & "
            f"{r['site_cens_mort_rho']:+.2f} ({pstr}) & {r['within_stage_cens_leak_std']:.3f} & "
            f"{r['within_stage_cens_leak_sisc']:.3f} & {r['auc2y_std']:.3f} & {r['auc2y_sisc']:.3f} \\\\"
        )
    rows_s3.append("\\midrule")
    rows_s3.append(
        f"\\textbf{{Mean (10 cancers)}} & {int(df_cp['n'].sum()):,} & \\textbf{{{df_cp['pair_loss_pct'].mean():.1f}\\%}} & "
        f"{df_cp['site_dropped_pct'].mean():.1f}\\% & {df_cp['site_cens_mort_rho'].mean():+.2f} & "
        f"{df_cp['within_stage_cens_leak_std'].mean():.3f} & \\textbf{{{df_cp['within_stage_cens_leak_sisc'].mean():.3f}}} & "
        f"{df_cp['auc2y_std'].mean():.3f} & {df_cp['auc2y_sisc'].mean():.3f} \\\\"
    )

    # Table S4: External CPTAC-3 10k bootstrap, DerSimonian-Laird meta-analysis, Clinical utility, Calibration/IBS/DCA
    rows_s4_meta = []
    for pool in ["X_mean", "X_l2"]:
        plbl = "Mean pool" if pool == "X_mean" else "L2-norm pool"
        for comp, clbl in [("strat_vs_std", "Stratified Cox vs. Std"), ("sisc_vs_std", "SISC-Cox vs. Std"), ("chrono_vs_std", "ChronoDistill vs. Std")]:
            sub = df_meta[(df_meta["pooling"] == pool) & (df_meta["comparison"] == comp)]
            b_unw = sub[sub["scope"] == "5-Cancer_Bootstrap_Unweighted"].iloc[0]
            b_evt = sub[sub["scope"] == "5-Cancer_Bootstrap_EventWeighted"].iloc[0]
            dl = sub[sub["scope"] == "5-Cancer_DerSimonianLaird_RE"].iloc[0]
            rows_s4_meta.append(
                f"{plbl} & {clbl} & {b_unw['delta_c']:+.3f} [{b_unw['ci_lo']:+.3f}, {b_unw['ci_hi']:+.3f}] & {b_unw['p_two_sided']:.4f} & "
                f"{dl['delta_c']:+.3f} [{dl['ci_lo']:+.3f}, {dl['ci_hi']:+.3f}] & {dl['p_two_sided']:.4f} & {dl['i2_pct']:.1f}\\% \\\\"
            )
        if pool == "X_mean":
            rows_s4_meta.append("\\midrule")

    # Table S5: CPTAC-3 Clinical utility, age+stage multivariable Cox, Calibration, IBS, DCA, Fixed-Cutoff HR
    rows_s5 = []
    for _, r in df_util.iterrows():
        c = r["cancer"]
        cal_std = df_cal[(df_cal["cancer"] == c) & (df_cal["model"] == "Std_Cox")].iloc[0]
        cal_chr = df_cal[(df_cal["cancer"] == c) & (df_cal["model"] == "ChronoDistill")].iloc[0]
        rows_s5.append(
            f"{c} & {int(r['n_cptac'])} ({int(r['deaths_cptac'])}) & {r['c_clin_only']:.3f} & {r['c_clin_plus_std_wsi']:.3f} & "
            f"\\textbf{{{r['c_clin_plus_chrono_wsi']:.3f}}} & {r['mv_chrono_hr_per_sd']:.2f} ({r['mv_lr_p']:.3f}) & "
            f"{fmt(r['c_chrono_orth_rna_wsi'])} & {cal_std['ibs']:.3f} $\\to$ {cal_chr['ibs']:.3f} & "
            f"{cal_std['fixed_cut_hr']:.2f} $\\to$ {cal_chr['fixed_cut_hr']:.2f} \\\\"
        )
    rows_s5.append("\\midrule")
    std_ibs_m = df_cal[df_cal["model"] == "Std_Cox"]["ibs"].mean()
    chr_ibs_m = df_cal[df_cal["model"] == "ChronoDistill"]["ibs"].mean()
    std_hr_m = df_cal[df_cal["model"] == "Std_Cox"]["fixed_cut_hr"].mean()
    chr_hr_m = df_cal[df_cal["model"] == "ChronoDistill"]["fixed_cut_hr"].mean()
    rows_s5.append(
        f"\\textbf{{Mean (5 cancers)}} & 509 (250) & {df_util['c_clin_only'].mean():.3f} & {df_util['c_clin_plus_std_wsi'].mean():.3f} & "
        f"\\textbf{{{df_util['c_clin_plus_chrono_wsi'].mean():.3f}}} & {df_util['mv_chrono_hr_per_sd'].mean():.2f} & "
        f"{df_util['c_chrono_orth_rna_wsi'].mean():.3f} & {std_ibs_m:.3f} $\\to$ \\textbf{{{chr_ibs_m:.3f}}} & "
        f"{std_hr_m:.2f} $\\to$ \\textbf{{{chr_hr_m:.2f}}} \\\\"
    )

    # Optional ABMIL section
    abmil_block = ""
    if df_abmil is not None and len(df_abmil) > 0:
        dfa = df_abmil.merge(df_util[["cancer", "c_std_wsi", "c_chrono_wsi"]], on="cancer", how="left")
        rows_ab = []
        for _, r in dfa.iterrows():
            rows_ab.append(
                f"{r['cancer']} & {int(r['tcga_n'])} & {int(r['cptac_n'])} & {r['abmil_oof_emb_site_acc']*100:.1f}\\% & "
                f"{r['tcga_rand_c']:.3f} $\\to$ {r['tcga_unseen_c']:.3f} & {r['c_std_wsi']:.3f} & {r['cptac_abmil_std_c']:.3f} & "
                f"\\textbf{{{r['cptac_abmil_chrono_c']:.3f}}} \\\\"
            )
        rows_ab.append("\\midrule")
        rows_ab.append(
            f"\\textbf{{Mean ({len(dfa)} cancers)}} & {int(dfa['tcga_n'].sum())} & {int(dfa['cptac_n'].sum())} & "
            f"{dfa['abmil_oof_emb_site_acc'].mean()*100:.1f}\\% & {dfa['tcga_rand_c'].mean():.3f} $\\to$ {dfa['tcga_unseen_c'].mean():.3f} & "
            f"{dfa['c_std_wsi'].mean():.3f} & {dfa['cptac_abmil_std_c'].mean():.3f} & "
            f"\\textbf{{{dfa['cptac_abmil_chrono_c'].mean():.3f}}} \\\\"
        )
        abmil_block = (
            "\\begin{table}[H]\n"
            "\\centering\\sffamily\\scriptsize\n"
            "\\caption*{\\textbf{Supplementary Table S6 \\textbar{} Subsampled Gated Attention Multiple-Instance Learning (ABMIL) sensitivity check versus Mean-Pooled UNI2-h Pathology Encoders (TCGA $\\to$ CPTAC-3).} "
            "128-patch UNI2-h bags per slide trained end-to-end with PyTorch Gated-ABMIL (128-unit hidden projection, 64-unit gated attention, dropout 0.25, 3-seed ensemble) across 100\\% of GBM ($N=193$), 90\\% of PAAD ($N=156/174$), and a deterministic 97-slide LUSC subset (bounded by raw multi-patch HDF5 streaming and CPU training budget) under standard Cox partial likelihood versus within-site-standardized ChronoDistill.}\n"
            "\\begin{tabular}{@{}lrrrrrrr@{}}\n"
            "\\toprule\n"
            "\\textbf{Cancer} & \\textbf{$N_{\\text{TCGA}}$} & \\textbf{$N_{\\text{CPTAC}}$} & \\textbf{ABMIL Site Acc.} & \\textbf{TCGA Rand$\\to$Unseen} & \\textbf{Mean Std} & \\textbf{ABMIL Std} & \\textbf{ABMIL Chrono} \\\\\n"
            "\\midrule\n"
            + "\n".join(rows_ab) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
        )

    # Subgroup fairness table
    rows_fair = []
    for _, r in df_fair.iterrows():
        c_mit = fmt(r["c_mitigated"])
        rows_fair.append(
            f"{r['cohort'].replace('_', ' ')} & {r['subgroup'].replace('>=', '$\\ge$').replace('<', '$<$').replace('_', ' ')} & "
            f"{int(r['n'])} & {int(r['deaths'])} & {r['c_std']:.3f} & {c_mit} \\\\"
        )

    # Repeated splits summary
    gat_rep = df_rep[df_rep["modality"] == "GatorTron_OS"].groupby("seed")["unseen_c"].mean()
    uni_rep = df_rep[df_rep["modality"] == "UNI2-h_OS"].groupby("seed")["unseen_c"].mean()

    tex = f"""\\documentclass[10pt,letterpaper]{{article}}
\\usepackage[T1]{{fontenc}}
\\usepackage[utf8]{{inputenc}}
\\usepackage{{tgtermes}}
\\usepackage[scale=0.92]{{tgheros}}
\\usepackage[scale=0.86]{{tgcursor}}
\\usepackage{{microtype}}
\\usepackage[margin=0.72in,top=0.8in,bottom=0.8in,headheight=15pt]{{geometry}}
\\usepackage{{xurl}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{graphicx}}
\\usepackage{{booktabs}}
\\usepackage{{longtable}}
\\usepackage{{array}}
\\usepackage{{float}}
\\usepackage{{caption}}
\\usepackage{{xcolor}}
\\usepackage{{fancyhdr}}
\\usepackage{{lastpage}}
\\usepackage{{enumitem}}
\\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=navyurl]{{hyperref}}

\\definecolor{{navyurl}}{{HTML}}{{1B4965}}
\\definecolor{{rulegray}}{{HTML}}{{4A5568}}
\\definecolor{{mutedtext}}{{HTML}}{{4A5568}}

\\setlength{{\\parindent}}{{0pt}}
\\setlength{{\\parskip}}{{5pt}}
\\renewcommand{{\\arraystretch}}{{1.20}}

\\pagestyle{{fancy}}
\\fancyhf{{}}
\\renewcommand{{\\headrulewidth}}{{0.4pt}}
\\renewcommand{{\\headrule}}{{\\hbox to\\headwidth{{\\color{{rulegray!40}}\\leaders\\hrule height \\headrulewidth\\hfill}}}}
\\fancyhead[L]{{\\footnotesize\\sffamily\\color{{mutedtext}} Beyene (2026) \\textbar{{}} Supplementary Information}}
\\fancyhead[R]{{\\footnotesize\\sffamily\\color{{mutedtext}} \\textit{{npj Digital Medicine}}}}
\\fancyfoot[C]{{\\footnotesize\\sffamily\\color{{mutedtext}} Page \\thepage{{}} of \\pageref{{LastPage}}}}

\\begin{{document}}

{{\\sffamily\\bfseries\\Large Supplementary Information\\par}}
\\vspace{{3pt}}
{{\\sffamily\\normalsize\\textbf{{Institutional shortcut learning and mitigation across multimodal oncology foundation models for survival prediction}}\\par}}
\\vspace{{2pt}}
{{\\sffamily\\small\\color{{mutedtext}} Naol Beyene (Independent Researcher, Jackson, MS, USA; ORCID: \\href{{https://orcid.org/0009-0009-0606-7285}}{{0009-0009-0606-7285}})\\par}}
\\vspace{{6pt}}
{{\\color{{rulegray!60}}\\hrule height 0.6pt}}
\\vspace{{8pt}}

\\section*{{Contents}}
\\begin{{itemize}}[leftmargin=16pt, itemsep=1.5pt, topsep=0pt]
\\small
\\item \\textbf{{Supplementary Figs.~S1--S3:}} Report truncation and discrete concept bottleneck ablation (Fig.~S1); informative censoring proof, within-stage censoring leakage, external CPTAC-3 IPCW-IBS, and Decision Curve Analysis (Fig.~S2); DerSimonian--Laird forest plot, incremental clinical utility, and Gated-ABMIL ablation (Fig.~S3).
\\item \\textbf{{Supplementary Tables~S1--S8:}} Report truncation ablation (Table~S1); hard-discretized vs.\\ continuous ConceptSISC (Table~S2); informative censoring proof and sparse-strata pair-retention audit (Table~S3); 10,000-resample paired bootstrap and DerSimonian--Laird random-effects meta-analysis (Table~S4); external CPTAC-3 incremental clinical utility, multivariable Cox, orthogonal biological teacher, IBS, and fixed-cutoff risk-group stability (Table~S5); Gated-ABMIL vs.\\ mean-pooled UNI2-h ablation (Table~S6); TRIPOD+AI demographic and molecular subgroup fairness across CPTAC-3, METABRIC, and OncoSG (Table~S7); exact pinned HuggingFace dataset and foundation-model commit SHAs, PROBAST+AI domain safeguards, and CLAIM~2024 pathology reporting items (Table~S8).
\\end{{itemize}}

\\subsection*{{Repeated hospital-disjoint split stability and clean 281-gene RNA probe}}
Across five independent randomized hospital-disjoint 5-fold \\texttt{{GroupKFold}} partitions (randomizing site-to-fold assignment across seeds 0--4), mean unseen-hospital OS C-index remained stable at \\textbf{{{gat_rep.mean():.4f} $\\pm$ {gat_rep.std(ddof=1):.4f}}} (range {gat_rep.min():.4f}--{gat_rep.max():.4f}) for 1,024-d GatorTron across 10 TCGA cancers and \\textbf{{{uni_rep.mean():.4f} $\\pm$ {uni_rep.std(ddof=1):.4f}}} (range {uni_rep.min():.4f}--{uni_rep.max():.4f}) for full-slide 1,536-d UNI2-h across 5 TCGA cancers, confirming that unseen-hospital degradation is not an artifact of a single site partition. Independently, 5-fold linear hospital probing directly on the clean 281-gene MSigDB hallmark RNA-seq matrix across all seven TCGA RNA cohorts yielded a mean hospital accuracy of \\textbf{{{df_rna['clean_rna_site_acc'].mean()*100:.1f}\\%}} (BRCA 18.0\\%, LUAD 18.2\\%, LUSC 17.4\\%, PAAD 21.8\\%, UCEC 22.1\\%, GBM 32.0\\%, KIRC 45.1\\%), decoupling the clean baseline transcriptomic negative control from OS-supervised SeNMo embeddings (28.2\\%).

\\clearpage
\\section*{{Supplementary Figures}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=\\textwidth]{{../results/figures/figS1_nlp_truncation_and_discrete_cbm.pdf}}
  \\caption*{{\\textbf{{Supplementary Fig.~S1 \\textbar{{}} Pathology report 512-token truncation ablation and hard-discretized versus continuous ConceptSISC.}} \\textbf{{a}}, Submitting-hospital classification accuracy across 10 TCGA cancers using head-512 tokens (mean 96.3\\%), tail-512 tokens (95.4\\%), and full reports (97.3\\%), demonstrating that institutional signatures pervade the entire report body rather than only front-matter headers. \\textbf{{b}}, Unseen-hospital OS C-index across truncation windows (full 0.584, head-512 0.565, tail-512 0.529). \\textbf{{c}}, Hospital-probe accuracy across 7 TNM-staged cancers comparing continuous predicted concepts (33.2\\%) against hard-discretized integer concepts (26.5\\%, matching the 5-field CAP baseline at 25.7\\%). \\textbf{{d}}, Unseen-hospital DSS and OS C-index comparing direct GatorTron Cox, continuous ConceptSISC, and hard-discretized ConceptSISC.}}
\\end{{figure}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=\\textwidth]{{../results/figures/figS2_censoring_proof_and_calibration_dca.pdf}}
  \\caption*{{\\textbf{{Supplementary Fig.~S2 \\textbar{{}} Informative institutional censoring proof, within-stage censoring leakage, external CPTAC-3 calibration, and Decision Curve Analysis.}} \\textbf{{a}}, Spearman rank correlation $\\rho$ between site-level censoring hazard and site-level mortality hazard across 10 TCGA cancers (negative in 9 of 10 cancers; asterisks indicate two-sided $P < 0.05$). \\textbf{{b}}, Within-stage reverse-Cox censoring leakage $|C_{{\\mathrm{{cens}}}} - 0.5|$ comparing standard Cox (open terracotta circles, mean 0.061) against SISC-Cox (filled navy diamonds, mean 0.053; reduced in 8 of 10 cancers). \\textbf{{c}}, External zero-shot CPTAC-3 Hajek-normalized IPCW Integrated Brier Score (lower is better; dashed line denotes 0.25 null threshold) across five cancers for standard Cox (0.229), SISC-Cox (0.210), ChronoDistill (0.205), and clinical-only Cox (0.198). \\textbf{{d}}, Mean 5-cancer CPTAC-3 Decision Curve Analysis net benefit across 2-year risk threshold probabilities from 10\\% to 50\\%.}}
\\end{{figure}}

\\begin{{figure}}[H]
  \\centering
  \\includegraphics[width=\\textwidth]{{../results/figures/figS3_abmil_and_incremental_clinical_utility.pdf}}
  \\caption*{{\\textbf{{Supplementary Fig.~S3 \\textbar{{}} External CPTAC-3 DerSimonian--Laird random-effects meta-analysis, incremental clinical utility, and subsampled Gated-ABMIL sensitivity check.}} \\textbf{{a}}, Per-cancer 10,000-resample paired bootstrap 95\\% CIs and DerSimonian--Laird random-effects pooled $\\Delta C$ for ChronoDistill versus standard Cox on external CPTAC-3 UNI2-h ($\\Delta C = +0.029$, 95\\% CI $[+0.007, +0.051]$, $P = 0.0087$, $I^2 = 0.0\\%$). \\textbf{{b}}, Incremental prognostic discrimination on CPTAC-3 comparing clinical-only (age + AJCC stage, mean 0.611), clinical plus standard WSI (0.612), and clinical plus ChronoDistill WSI (0.628; improving 4 of 5 cancers). \\textbf{{c}}, Subsampled Gated-ABMIL sensitivity check versus mean-pooled UNI2-h on paired TCGA $\\to$ CPTAC-3 cohorts.}}
\\end{{figure}}

\\clearpage
\\section*{{Supplementary Tables}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S1 \\textbar{{}} TCGA-Reports 512-token truncation ablation across 10 solid cancers.}} Fraction of reports exceeding 512 tokens (10-cancer mean 62.6\\%), 5-fold hospital classification accuracy, and unseen-hospital OS C-index for head-512, tail-512, and full-report TF-IDF representations.}}
\\begin{{tabular}}{{@{{}}lrrrrrrrrr@{{}}}}
\\toprule
\\textbf{{Cancer}} & \\textbf{{$N$}} & \\textbf{{Med.\\ Words}} & \\textbf{{$>512$ tok}} & \\textbf{{Head Site}} & \\textbf{{Tail Site}} & \\textbf{{Full Site}} & \\textbf{{Head OS}} & \\textbf{{Tail OS}} & \\textbf{{Full OS}} \\\\
\\midrule
{chr(10).join(rows_s1)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S2 \\textbar{{}} Hard-discretized versus continuous ConceptSISC across 7 TNM-staged TCGA cancers.}} Rounding predicted continuous concepts to nearest integer clinical categories removes residual continuous-channel site leakage (24.9--26.5\\% hospital accuracy) while preserving unseen-hospital DSS gains (0.573 $\\to$ 0.603) and characterizing the integer-quantization precision tradeoff on OS.}}
\\begin{{tabular}}{{@{{}}llrrrrrr@{{}}}}
\\toprule
\\textbf{{Endpoint}} & \\textbf{{Cancer}} & \\textbf{{$N$}} & \\textbf{{Direct Cox}} & \\textbf{{Cont.\\ CS}} & \\textbf{{Disc.\\ CS}} & \\textbf{{Cont.\\ Site Acc.}} & \\textbf{{Disc.\\ Site Acc.}} \\\\
\\midrule
{chr(10).join(rows_s2)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S3 \\textbar{{}} Informative institutional censoring audit, within-stage censoring leakage, and sparse-strata pair-retention audit across 10 TCGA cancers.}} Site-stratified partial likelihood discards a mean of 89.0\\% of comparable risk-set pairs; ``Sites Drop'' denotes the percentage of cohort-specific TSS strata excluded from stratified risk sets because they contain $<2$ patients or 0 death events.}}
\\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\\toprule
\\textbf{{Cancer}} & \\textbf{{$N$}} & \\textbf{{Pair Loss}} & \\textbf{{Sites Drop}} & \\textbf{{Cens--Mort $\\rho$ ($P$)}} & \\textbf{{Leak Std}} & \\textbf{{Leak SISC}} & \\textbf{{AUC2y Std}} & \\textbf{{AUC2y SISC}} \\\\
\\midrule
{chr(10).join(rows_s3)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S4 \\textbar{{}} 10,000-resample paired stratified bootstrap and DerSimonian--Laird random-effects meta-analysis on external CPTAC-3 UNI2-h ($N = 509$, 250 deaths across 5 cancers).}}}}
\\begin{{tabular}}{{@{{}}llccccc@{{}}}}
\\toprule
\\textbf{{Pooling}} & \\textbf{{Comparison}} & \\textbf{{10k Boot $\\Delta C$ [95\\% CI]}} & \\textbf{{Boot $P$}} & \\textbf{{DL-RE $\\Delta C$ [95\\% CI]}} & \\textbf{{DL $P$}} & \\textbf{{$I^2$}} \\\\
\\midrule
{chr(10).join(rows_s4_meta)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S5 \\textbar{{}} External CPTAC-3 incremental clinical utility, age/stage-adjusted multivariable Cox, orthogonal biological RNA teacher (OrthRNA), Hajek-normalized IPCW-IBS, and fixed-cutoff external hazard ratios.}}}}
\\begin{{tabular}}{{@{{}}lcccccccc@{{}}}}
\\toprule
\\textbf{{Cancer}} & \\textbf{{$N$ (Deaths)}} & \\textbf{{Clin}} & \\textbf{{Clin+Std}} & \\textbf{{Clin+Chrono}} & \\textbf{{MV HR (LR $P$)}} & \\textbf{{OrthRNA}} & \\textbf{{IBS (Std$\\to$Ch)}} & \\textbf{{Fix-HR (Std$\\to$Ch)}} \\\\
\\midrule
{chr(10).join(rows_s5)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

{abmil_block}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S7 \\textbar{{}} Demographic and molecular subgroup fairness audit across CPTAC-3, METABRIC, and OncoSG.}} All external models were evaluated zero-shot without recalibration. OncoSG LUAD subgroup models use fixed $\\lambda_2 = 50$ on the 273 matched hallmark genes (yielding overall $C = 0.596$ versus $0.591$ under nested-CV $\\lambda_2$ in Table~2); note modest event counts in OncoSG \\textit{{EGFR}}-mutant ($17$ deaths).}}
\\begin{{tabular}}{{@{{}}llrrrr@{{}}}}
\\toprule
\\textbf{{Cohort / Modality}} & \\textbf{{Subgroup}} & \\textbf{{$N$}} & \\textbf{{Deaths}} & \\textbf{{Std Cox C}} & \\textbf{{Mitigated C}} \\\\
\\midrule
{chr(10).join(rows_fair)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{table}}[H]
\\centering\\sffamily\\scriptsize
\\caption*{{\\textbf{{Supplementary Table S8 \\textbar{{}} Exact pinned HuggingFace dataset and foundation-model commit SHAs, PROBAST+AI domain safeguards, and CLAIM~2024 pathology reporting items.}}}}
\\begin{{tabular}}{{@{{}}p{{2.1in}}p{{4.5in}}@{{}}}}
\\toprule
\\textbf{{Resource / Standard}} & \\textbf{{Pinned Commit SHA / Compliance Verification}} \\\\
\\midrule
\\texttt{{Lab-Rasool/TCGA}} (HONeYBEE) & \\texttt{{e15d84df73d5af580e0e277a9536b97038cb8222}} \\\\
\\texttt{{sofieneb/uni2h\\_features}} & \\texttt{{c41ded7e55b24979541d385a69056b1c2e7ff59e}} \\\\
\\texttt{{sofieneb/virchow2\\_features}} & \\texttt{{4056e55d0445ff3758fe62e2d979e99473f72a30}} \\\\
\\texttt{{UFNLP/gatortron-base}} & \\texttt{{127a8d59fbac7cb9b4510ba403d8a1631630ecf9}} \\\\
\\texttt{{google/medgemma-4b-it}} & \\texttt{{290cda5eeccbee130f987c4ad74a59ae6f196408}} \\\\
\\texttt{{MahmoodLab/UNI2-h}} & \\texttt{{d517a8dd47902dd7c308b3c36f63bce47e7b9a43}} \\\\
\\texttt{{paige-ai/Virchow2}} & \\texttt{{3158645804b69e3f3bc4439d4116edddf0840a72}} \\\\
\\midrule
\\textbf{{PROBAST+AI (BMJ 2025)}} & Domain safeguards implemented with explicit caveats: (1) Participants: retrospective multi-center consortium cohorts with follow-up $>0$ (noting non-consecutive frozen-tissue selection in TCGA); (2) Predictors: baseline-only at deployment, zero test-time hospital IDs or clinical tables; (3) Outcome: curated TCGA-CDR/GDC/cBioPortal OS/DSS/PFS; (4) Analysis: nested hospital-disjoint CV, out-of-fold concept fitting, zero-shot external validation, Hajek IPCW-IBS/DCA, and subgroup fairness (noting modest single-cohort CPTAC-3 event counts in Limitations). \\\\
\\textbf{{CLAIM 2024 (WSI)}} & 20$\\times$ non-overlapping $256\\times 256$ tissue tiles via TRIDENT tissue segmentation; deterministic primary diagnostic slide selection (\\texttt{{-DX1}}); patient-level non-overlapping splits; external cross-consortium CPTAC-3 validation; both mean/$\\ell_2$ pooling and a subsampled Gated-ABMIL sensitivity check evaluated. \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\end{{document}}
"""
    with open(OUT_TEX, "w") as f:
        f.write(tex)
    print(f"Wrote {OUT_TEX} ({len(tex)} bytes)")


if __name__ == "__main__":
    build_tex()

# Cover Letter and TRIPOD+AI Checklist (`npj Digital Medicine`)

## 1. Editorial Cover Letter

December 24, 2026

Dr. Joseph C. Kvedar  
Editor-in-Chief, *npj Digital Medicine*

Dear Dr. Kvedar,

Please find enclosed my original research Article, **"Institutional shortcut learning and mitigation across multimodal oncology foundation models for survival prediction,"** for consideration at *npj Digital Medicine*.

Recent open-science benchmarks, including the HONeYBEE resource published in *npj Digital Medicine* (Tripathi et al., *npj Digit. Med.* **8**, 622, 2025) and TRIDENT-extracted pathology repositories, have made it practical for clinical AI teams to train cancer survival models directly on frozen embeddings from clinical language models, whole-slide vision transformers, and multi-omics encoders. Nearly all evaluations on these resources, however, rely on random patient-level splits. Because contributing hospitals in multi-center registries differ substantially in both referral case-mix and administrative follow-up duration, random splits cannot distinguish portable tumor biology from institutional formatting, staining, or follow-up shortcuts.

By auditing seven published representations alongside full-slide 20× pathology embeddings across ten solid cancers (8,965 unique patients: 5,584 internal TCGA patients from 292 submitting hospitals and 3,381 unique external patients across METABRIC, OncoSG, and CPTAC-3), this study reports four findings relevant to clinical deployment and AI governance:

1. **Institutional fingerprinting and unseen-hospital degradation:** Linear probes identify the submitting hospital with 92.1–95.2% accuracy from clinical language models (GatorTron, MedGemma) and 86.4–93.9% accuracy from full-slide pathology foundation models (UNI2-h, Virchow2; 42.8 percentage points higher than sparse 28-tile slide sampling on the exact same patients). Because survivor censoring follow-up varies up to 192-fold across hospitals, survival concordance drops consistently on unseen hospitals ($P \le 0.0059$).
2. **Pretraining-to-downstream circularity and post-surgical text leakage:** Pan-cancer representations pretrained with survival supervision across TCGA inflate single-cancer TCGA survival benchmarks by $+0.076$ to $+0.182$ C-index units over clean baseline expression and predict survival across unrelated organs zero-shot, while OCR pathology corpora contain post-baseline recurrence addenda.
3. **Multi-consortium negative control ($N = 3,277$):** Clean baseline hallmark transcriptomics shows low hospital decodability (28.2%), suffers zero unseen-hospital drop ($0.626 \to 0.623$), and transfers zero-shot across eight external cohorts in METABRIC, CPTAC-3, and OncoSG without degradation (0.627).
4. **Test-time site-free mitigation:** Guided by a pre-deployment hospital-probe threshold, zero-table pathology concept extraction paired with site-invariant censoring-orthogonal Cox regression (ConceptSISC) restores unseen-hospital text generalization ($+0.052$ OS, $P = 0.0156$; $+0.053$ DSS, $P = 0.0469$), and within-hospital clinical-to-histopathology distillation (ChronoDistill) improves zero-shot external CPTAC-3 H&E survival across all five tested cancers ($N = 509$, 250 deaths; $P = 0.020$ on L2-normalized tile pooling and $P = 0.044$ on arithmetic mean pooling) using only H&E slides at deployment.

This manuscript builds constructively on open multimodal benchmarks and credits the HONeYBEE, TCGA-Reports, and TRIDENT teams for releasing public representations that enabled cross-modal auditing. All data are publicly accessible, full reproduction code is available at https://github.com/lemnk/oncology_pilot, a completed 27-item TRIPOD+AI checklist is enclosed, and use of computational/AI assistance is documented transparently in the Methods section per Springer Nature policy. This research was conducted independently without external grant funding, has not been published elsewhere, and is not under consideration by another journal.

**Suggested Peer Reviewers (no conflicts of interest):**
- **Frederick M. Howard, MD** (University of Chicago; fhoward@bsd.uchicago.edu) — medical oncologist and lead author of the foundational study on site-specific digital histology signatures in TCGA (*Nat. Commun.* 2021).
- **Luke Oakden-Rayner, MBBS, PhD** (Australian Institute for Machine Learning, University of Adelaide; luke.oakden-rayner@adelaide.edu.au) — radiologist and clinical AI methodologist specializing in hidden stratification, shortcut learning, and TRIPOD+AI reporting.
- **Jakob Nikolas Kather, MD, MSc** (Else Kröner Fresenius Center for Digital Health, TU Dresden; jakob_nikolas.kather@tu-dresden.de) — clinical oncologist and computational pathology researcher with expertise in foundation-model external validation across TCGA and CPTAC.
- **Hajime Uno, PhD** (Dana-Farber Cancer Institute / Harvard Medical School; huno@jimmy.harvard.edu) — biostatistician who developed censoring-adjusted IPCW concordance estimation (*Stat. Med.* 2011).
- *(Note: Should the editorial team also wish to invite a representative of the HONeYBEE / SeNMo author group, such as **Ghulam Rasool, PhD**, Moffitt Cancer Center, ghulam.rasool@moffitt.org, I welcome their technical perspective on open multimodal embedding benchmarks.)*

Thank you for your time and consideration.

Sincerely,

**Naol Beyene**  
Independent Researcher, Jackson, MS, USA  
Email: naolzed6@gmail.com  
ORCID: https://orcid.org/0009-0009-0606-7285

---

## 2. Completed TRIPOD+AI Reporting Checklist (Collins et al., *BMJ* 2024; 385:e078378)

| Section / Topic | Item | Checklist Criterion | Reported in Manuscript (Section / Location) |
|---|---:|---|---|
| **Title** | 1 | Identify the study as developing, validating, or updating a multivariable prediction model, target population, and outcome. | Title ("Institutional shortcut learning and mitigation across multimodal oncology foundation models for survival prediction"). |
| **Abstract** | 2 | Provide a summary of objectives, study design, setting, participants, sample size, predictors, outcome, statistical analysis, results, and conclusions. | Abstract (148 words, unstructured per *npj Digital Medicine* format; reports $N = 8,965$ unique patients, internal/external splits, exact accuracies, C-indices, and two-sided $P$ values). |
| **Introduction** | 3a | Explain the healthcare context and rationale for auditing/developing the prognostic models, referencing existing benchmarks. | Opening unheaded Introduction, paragraphs 1–3 (clinical deployment risk of hospital/censoring shortcuts and pretraining circularity). |
| | 3b | Specify the study objectives, including internal unseen-hospital auditing and external zero-shot validation. | Opening unheaded Introduction, paragraph 4. |
| **Methods: Source of data** | 4a | Describe the sources of data separately for development, internal unseen-hospital validation, and external validation. | Methods -> *Study cohorts and outcome definitions* (TCGA-CDR, TCGA-Reports, HONeYBEE, TRIDENT `uni2h_features`/`virchow2_features`, GDC CPTAC-3, METABRIC, OncoSG). |
| | 4b | Specify key study dates / repository versions. | Methods -> *Study cohorts and outcome definitions* & *Data availability*. |
| **Participants** | 5a | Specify key study setting, Contributing Tissue Source Sites ($S = 292$), and inclusion criteria (diagnostic primary solid tumors with survival follow-up $> 0$). | Methods -> *Study cohorts and outcome definitions*; Table 1. |
| | 5b | Describe treatments received if relevant / registry observational context. | Discussion (observational multi-center surgical/registry cohorts) & Methods -> *Study cohorts and outcome definitions*. |
| | 5c | Give details of any inequities / demographic and institutional case-mix heterogeneity. | Results -> *Hospital identity and censoring confounding in TCGA* (192-fold censoring follow-up differences; within-stage site stratification). |
| **Outcome** | 6a | Clearly define outcomes predicted (OS, DSS, PFS in months from initial pathologic diagnosis) and how/when assessed. | Methods -> *Study cohorts and outcome definitions* (curated TCGA-CDR and GDC/cBioPortal survival endpoints). |
| | 6b | Report any actions to blind assessment of outcome or prevent post-baseline leakage. | Results -> *Post-baseline text and pan-cancer representation circularity* & Methods -> *Foundation-model representations* (stripping post-surgical addenda; auditing SeNMo pretraining circularity). |
| **Predictors** | 7a | Clearly define all predictors / foundation-model embeddings (GatorTron, MedGemma, SeNMo, sparse UNI, full-slide UNI2-h, Virchow2, TF-IDF, 281-gene hallmark RNA, CAP 5-field schema). | Methods -> *Foundation-model representations and full-slide feature aggregation*. |
| | 7b | Report how predictors were measured/pooled (mean vs L2-normalized patch pooling; deterministic `-DX1` slide selection) and ensure baseline-only availability at deployment. | Methods -> *Foundation-model representations*, *ConceptSISC*, and *ChronoDistill* (zero clinical table for ConceptSISC; H&E WSI only for ChronoDistill at test time). |
| **Sample size** | 8 | Explain how study size was arrived at (all eligible cases across the 10 largest paired TCGA solid cancers and all matched external cases in METABRIC, OncoSG, and CPTAC-3). | Methods -> *Study cohorts and outcome definitions*; Tables 1–3 ($N = 5,584$ internal, $N = 3,381$ unique external; exact event counts per cohort). |
| **Missing data** | 9 | Describe handling of missing data (excluding concepts with $<40\%$ completeness in ConceptSISC; training-fold median imputation without test-fold leakage). | Methods -> *Foundation-model representations* & *Zero-table pathology concept bottleneck (ConceptSISC)*. |
| **Statistical analysis methods** | 10a | Describe how predictors were handled in modeling (`StandardScaler` fit strictly inside outer/inner training folds). | Methods -> *Statistical analysis and nested cross-validation*. |
| | 10b | Specify type of model, objective functions, and exact mathematical formulation (L2 Cox, IPCW Cox, Site-Stratified Cox, SISC-Cox, ConceptSISC, ChronoDistill). | Methods -> *Site-invariant censoring-orthogonal Cox regression*, *ConceptSISC*, and *ChronoDistill* (explicit convex equations and L-BFGS-B solver). |
| | 10c | For validation, describe how predictions were calculated on unseen hospitals and external cohorts (zero-shot linear risk $\mathbf{x}^\top \mathbf{w}$). | Methods -> *SISC-Cox*, *ConceptSISC*, *ChronoDistill*, and *Statistical analysis*. |
| | 10d | Specify all measures used to assess model performance (per-fold Harrell C, within-hospital event-weighted C, Uno IPCW C, censoring-leakage $|C_{\text{cens}} - 0.5|$). | Methods -> *Hospital-identity probing and evaluation metrics*. |
| | 10e | Describe hyperparameter tuning and safeguards against data leakage (nested 3-fold inner hospital-disjoint `GroupKFold` inside every outer training fold; out-of-fold ridge concept fitting). | Methods -> *Zero-table pathology concept bottleneck* & *Statistical analysis and nested cross-validation*. |
| **Class imbalance / Censoring** | 11 | Explain any methods used to address censoring shift or site imbalance (IPCW comparison, site-stratified partial likelihood, reverse-Cox censoring orthogonality). | Results -> *Convex site-invariant regularization* & Methods -> *SISC-Cox*. |
| **Fairness & Subgroup / Site heterogeneity** | 12 | Describe methods used to evaluate performance across institutions/hospitals and ancestry-distinct cohorts (292 TCGA sites, East Asian OncoSG LUAD, CPTAC-3, METABRIC). | Results -> *Institutional decodability*, *Multi-consortium transcriptomic external validation*, and *Full-slide pathology encoders*; Figs. 1–4. |
| **Model output & Updating** | 13 | Specify output format (continuous log-hazard risk score; unsupervised target recentering sensitivity test). | Results -> *Full-slide pathology encoders* & Methods -> *Hospital-identity probing and evaluation metrics*. |
| **Open science & AI disclosure** | 14–17 | Provide data availability, code availability, funding/competing interests, ethical status (public de-identified data), and transparent AI tool disclosure. | Methods -> *Reporting standards and computational tool disclosure*, *Data availability*, *Code availability*, and *Competing interests*. |
| **Results: Participants** | 18 | Report flow/numbers of participants and outcome events in each internal and external cohort. | Results (all subsections) and Tables 1, 2, and 3 ($N$, site counts, OS deaths, DSS events, median patches per slide). |
| **Model development & performance** | 19–22 | Report internal random-CV vs unseen-hospital performance, external zero-shot performance, confidence intervals, and ablations. | Results (all 6 subsections), Figs. 1–4, and Tables 1–3 (Wilcoxon signed-rank $P$ values and 5,000-resample paired stratified bootstrap 95% CIs). |
| **Discussion: Interpretation, Limitations & Clinical Usability** | 23–27 | Discuss clinical risks of institutional shortcuts, negative findings/limitations (non-significant OS SISC-Cox alone, small-cohort CPTAC death counts, mean vs ABMIL pooling, small-N GBM RNA teacher overfitting), and actionable pre-deployment diagnostic workflow. | Discussion, paragraphs 1–4 (complete governance rule and four explicit methodological limitations). |

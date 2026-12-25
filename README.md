# Institutional Shortcut Learning and Mitigation Across Multimodal Oncology Foundation Models

Reproducible codebase and manuscript files accompanying:

> **Institutional shortcut learning and mitigation across multimodal oncology foundation models for survival prediction**  
> **Naol Beyene** (Independent Researcher, Jackson, MS, USA · ORCID: [0009-0009-0606-7285](https://orcid.org/0009-0009-0606-7285))

## Overview

This repository audits institutional fingerprinting, administrative censoring confounding, post-baseline text leakage, and pan-cancer pretraining circularity across ten TCGA solid cancers ($N = 5,584$ patients across 292 Tissue Source Sites) and validates three convex, test-time site-free mitigation methods (**SISC-Cox**, **ConceptSISC**, and **ChronoDistill**) across 3,381 unique external patients from **CPTAC-3**, **METABRIC**, and **OncoSG** ($N = 3,277$ external transcriptomic evaluations across eight cohort pairs; $N = 509$ external full-slide 20$\times$ UNI2-h and Virchow2 histopathology evaluations across five CPTAC-3 cohorts).

## Repository Structure

```text
oncology_pilot/
├── src/
│   ├── sisc_cox.py                                    # Convex survival solvers (Std, IPCW, Stratified, SISC-Cox, ChronoDistill) + metrics
│   ├── fetch_tcga_clinical.py                         # Fetch & harmonize 10-cancer TCGA-CDR clinical/survival table
│   ├── prepare_honeybee_cache.py                      # Align HONeYBEE (GatorTron, MedGemma, SeNMo, sparse UNI) at patient level
│   ├── run_gate3_pilot.py                             # 10-cancer hospital-ID & censoring follow-up audit (TCGA)
│   ├── run_step1_multifoundation.py                   # Multi-representation hospital-ID linear probes & SeNMo circularity audit
│   ├── run_step1_clean_benchmark.py                   # 10-cancer random vs unseen-hospital survival benchmark (GatorTron, MedGemma)
│   ├── test_concept_bottleneck.py                     # Baseline regex vs CAP 5-field clinical schema audit
│   ├── run_part1a_conceptsisc.py                      # Zero-table ConceptSISC pathology report bottleneck (OS & DSS)
│   ├── run_part1b_external_validation.py              # 8-pair zero-shot external validation on 281-gene hallmark RNA (N=3,277)
│   ├── stream_wsi_features.py                         # Resumable streaming & tile pooling for full-WSI UNI2-h and Virchow2 (.h5)
│   ├── run_step3_full_wsi_benchmark.py                # Full-WSI hospital probe, internal collapse, SISC-Cox & ChronoDistill
│   ├── run_step3_external_bootstrap_and_ablations.py  # 5-cancer CPTAC-3 teacher/pooling ablations & paired bootstrap
│   ├── run_v2_comprehensive_upgrades.py               # v2 audits: truncation, discrete CBM, censoring proof, 10k boot/DL-meta, IBS/DCA, fairness
│   ├── stream_abmil_bags.py                           # Stream 256-patch float16 UNI2-h bags for end-to-end Gated-ABMIL
│   ├── run_v2_abmil_benchmark.py                      # PyTorch Gated-ABMIL vs ChronoDistill ablation (TCGA -> CPTAC-3)
│   ├── generate_all_nature_figures.py                 # Render Figures 1-4 at 600 DPI PNG + vector PDF (180 mm Nature style)
│   ├── generate_v2_supplementary_figures.py           # Render Supplementary Figures S1-S3 at 600 DPI PNG + vector PDF
│   └── build_supplementary_tex.py                     # Programmatically build paper/supplementary_information.tex from CSVs
├── results/                                           # Verified CSV outputs and Figures 1-4 + Supplementary Figs S1-S3
├── paper/
│   ├── manuscript_npj_digital_medicine.pdf            # Typeset submission manuscript with embedded vector figures & Tables 1-3
│   ├── manuscript_npj_digital_medicine.tex            # LaTeX source for manuscript
│   ├── manuscript_npj_digital_medicine.md             # Markdown manuscript source
│   ├── supplementary_information.pdf                  # Supplementary Information (Figs S1-S3, Tables S1-S8, PROBAST+AI, CLAIM 2024)
│   ├── supplementary_information.tex                  # LaTeX source for Supplementary Information
│   ├── cover_letter_npj_digital_medicine.pdf          # Editorial cover letter (.pdf + .tex)
│   ├── apc_waiver_request_npj_digital_medicine.pdf    # Formal Day-1 APC waiver request letter (.pdf + .tex)
│   ├── tripod_ai_checklist.pdf                        # Completed 27-item TRIPOD+AI checklist (.pdf + .tex)
│   └── submission_cover_letter_and_tripod_ai.md       # Combined Markdown cover letter & TRIPOD+AI checklist
├── requirements.txt
└── LICENSE
```

## Environment Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproducing All Analyses and Figures

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. Internal 10-cancer TCGA hospital-ID, censoring, SeNMo circularity & SISC-Cox audits
.venv/bin/python -u src/fetch_tcga_clinical.py
.venv/bin/python -u src/prepare_honeybee_cache.py
.venv/bin/python -u src/run_gate3_pilot.py
.venv/bin/python -u src/run_step1_multifoundation.py
.venv/bin/python -u src/run_step1_clean_benchmark.py
.venv/bin/python -u src/test_concept_bottleneck.py

# 2. Zero-table ConceptSISC & 8-cohort external transcriptomic validation (N = 3,277)
.venv/bin/python -u src/run_part1a_conceptsisc.py
.venv/bin/python -u src/run_part1b_external_validation.py

# 3. Full-slide 20x UNI2-h and Virchow2 streaming & external CPTAC-3 validation (N = 509)
# Requires a free HuggingFace read token after accepting non-commercial dataset terms on
# sofieneb/uni2h_features and sofieneb/virchow2_features.
export HF_TOKEN="<your_huggingface_read_token>"
.venv/bin/python -u src/stream_wsi_features.py --model uni2h --domains CPTAC TCGA --cancers GBM PAAD HNSC LUAD LUSC
.venv/bin/python -u src/stream_wsi_features.py --model virchow2 --domains CPTAC TCGA --cancers GBM
.venv/bin/python -u src/run_step3_full_wsi_benchmark.py --model uni2h --cancers GBM PAAD HNSC LUAD LUSC
.venv/bin/python -u src/run_step3_full_wsi_benchmark.py --model virchow2 --cancers GBM
.venv/bin/python -u src/run_step3_external_bootstrap_and_ablations.py

# 4. v2 hardening upgrades (truncation, discrete CBM, censoring proof, 10k boot/DL-meta, IBS/DCA, Gated-ABMIL)
.venv/bin/python -u src/run_v2_comprehensive_upgrades.py
.venv/bin/python -u src/stream_abmil_bags.py --domains CPTAC TCGA --cancers GBM PAAD
OMP_NUM_THREADS=4 .venv/bin/python -u src/run_v2_abmil_benchmark.py --cancers GBM PAAD

# 5. Regenerate Figures 1-4 and Supplementary Figures S1-S3 (600 DPI PNG + vector PDF)
.venv/bin/python -u src/generate_all_nature_figures.py
.venv/bin/python -u src/generate_v2_supplementary_figures.py
.venv/bin/python -u src/build_supplementary_tex.py
```

## Recompiling Submission PDFs

```bash
cd paper
pdflatex manuscript_npj_digital_medicine.tex && pdflatex manuscript_npj_digital_medicine.tex
pdflatex supplementary_information.tex && pdflatex supplementary_information.tex
pdflatex cover_letter_npj_digital_medicine.tex && pdflatex cover_letter_npj_digital_medicine.tex
pdflatex apc_waiver_request_npj_digital_medicine.tex && pdflatex apc_waiver_request_npj_digital_medicine.tex
pdflatex tripod_ai_checklist.tex && pdflatex tripod_ai_checklist.tex
```

## License

Code in this repository is released under the [MIT License](LICENSE). Underlying public datasets remain subject to TCGA/GDC, CPTAC/TCIA, METABRIC, OncoSG, and MahmoodLab UNI2-h (CC BY-NC-ND 4.0) data-use terms.

import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""
Act 3 Verification: Hospital-Invariant Pathology Concept Bottleneck (PathConcept-SISC)
extracted STRICTLY from raw TCGA-Reports text (zero clinical-table peeking!)
vs. Frozen HONeYBEE Foundation Embeddings (GatorTron-Base 1024-d, MedGemma 2560-d)
on identical Unseen-Hospital (GroupKFold by TSS) splits across all 10 TCGA cancers!

Also decomposes concepts strictly by clinical chronology:
  - Tier A (Pre-Op / Biopsy-Available Microscopic Concepts):
      grade, necrosis, lymphovascular invasion (LVI), perineural invasion (PNI),
      poorly differentiated / high-grade keywords, mitotic activity, invasion depth descriptors
  - Tier B (Post-Op Surgical Staging Concepts):
      parsed pT (1-4), parsed pN (0-3), parsed pM (0-1), positive/examined lymph-node ratio,
      surgical margin positivity, maximal tumor size (cm)
"""
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, f1_score

from sisc_cox import (
    harrell_cindex,
    within_site_cindex,
    uno_ipcw_cindex,
    censoring_leakage_cindex,
    fit_cox_standard,
    fit_cox_stratified,
    fit_sisc_cox,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")

# ---------------------------------------------------------------------------
# Deterministic, Hospital-Invariant Clinical Concept Extractor (from raw report text ONLY)
# ---------------------------------------------------------------------------

RE_PT = re.compile(r"\b(?:y?p|c)?t([1-4])[a-d]?\b", re.I)
RE_PN = re.compile(r"\b(?:y?p|c)?n([0-3])[a-c]?\b", re.I)
RE_PM = re.compile(r"\b(?:y?p|c)?m([01])[a-c]?\b", re.I)
RE_STAGE_ROMAN = re.compile(r"\bstage\s+(iv|iii|ii|i)\b", re.I)
RE_GRADE = re.compile(r"\b(?:grade|fuhrman\s+grade|nottingham\s+grade|who\s+grade|figo\s+grade)\s*[:\-]?\s*([1-4]|iv|iii|ii|i)\b", re.I)
RE_HIGH_GRADE = re.compile(r"\b(poorly\s+differentiated|high[\s\-]grade|undifferentiated|anaplastic|grade\s*3|grade\s*iii|grade\s*4|grade\s*iv)\b", re.I)
RE_LOW_GRADE = re.compile(r"\b(well[\s\-]differentiated|low[\s\-]grade|grade\s*1|grade\s*i\b)\b", re.I)
RE_NECROSIS_POS = re.compile(r"\b(necrosis\s*[:\-]?\s*present|extensive\s+necrosis|tumor\s+necrosis|coagulative\s+necrosis|central\s+necrosis)\b", re.I)
RE_NECROSIS_NEG = re.compile(r"\b(no\s+(?:tumor\s+)?necrosis|necrosis\s*[:\-]?\s*(?:absent|none|not\s+identified))\b", re.I)
RE_LVI_POS = re.compile(r"\b((?:lymphovascular|vascular|angio[\s\-]?lymphatic)\s+invasion\s*[:\-]?\s*(?:present|identified|positive|seen)|present\s+lymphovascular)\b", re.I)
RE_LVI_NEG = re.compile(r"\b(no\s+(?:lymphovascular|vascular)\s+invasion|(?:lymphovascular|vascular)\s+invasion\s*[:\-]?\s*(?:absent|not\s+identified|negative|none))\b", re.I)
RE_PNI_POS = re.compile(r"\b(perineural\s+invasion\s*[:\-]?\s*(?:present|identified|positive|seen))\b", re.I)
RE_MARGIN_POS = re.compile(r"\b((?:surgical|resection)?\s*margins?\s*(?:are|is|:)?\s*(?:positive|involved)|positive\s+(?:surgical\s+)?margin|tumor\s+at\s+(?:the\s+)?margin)\b", re.I)
RE_MARGIN_NEG = re.compile(r"\b((?:surgical|resection)?\s*margins?\s*(?:are|is|:)?\s*(?:negative|free|uninvolved|clear)|free\s+of\s+tumor|negative\s+for\s+malignancy\s+at\s+margin)\b", re.I)
RE_NODE_FRAC = re.compile(r"\b(\d{1,2})\s*(?:/|of)\s*(\d{1,2})\s*(?:regional\s+)?(?:lymph\s+)?nodes?\b", re.I)
RE_NODE_POS_TXT = re.compile(r"\b(metastatic\s+(?:carcinoma|adenocarcinoma|tumor)\s+in\s+\d+|positive\s+lymph\s+nodes?|nodal\s+metastas|metastasis\s+to\s+lymph\s+node)\b", re.I)
RE_NODE_NEG_TXT = re.compile(r"\b(no\s+metastatic|negative\s+for\s+(?:metastatic|tumor)\s*\(\s*0\s*/|0\s*/\s*\d+\s*(?:lymph\s+)?nodes?|lymph\s+nodes?\s*[:\-]?\s*negative)\b", re.I)
RE_SIZE_CM = re.compile(r"\b(\d{1,2}(?:\.\d{1,2})?)\s*cm\b", re.I)
RE_METASTASIS = re.compile(r"\b(distant\s+metastas|metastatic\s+to\s+(?:liver|lung|bone|brain|omentum|peritoneum)|peritoneal\s+carcinomatosis|omental\s+metastas)\b", re.I)
RE_EXTRACAPSULAR = re.compile(r"\b(extracapsular\s+extension|extranodal\s+extension|extraprostatic\s+extension|serosal\s+involvement|capsular\s+invasion|vascular\s+tumor\s+thrombus|renal\s+vein\s+invasion)\b", re.I)

ROMAN_MAP = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}


def extract_concepts(text):
    t = str(text)
    # --- Tier A: Microscopic / Biopsy-Available Morphology Concepts ---
    grades = [ROMAN_MAP[m.group(1).lower()] for m in RE_GRADE.finditer(t) if m.group(1).lower() in ROMAN_MAP]
    grade_val = float(max(grades)) if grades else np.nan
    high_grade = 1.0 if RE_HIGH_GRADE.search(t) else 0.0
    low_grade = 1.0 if RE_LOW_GRADE.search(t) else 0.0
    if np.isnan(grade_val):
        grade_val = 3.0 if high_grade else (1.0 if low_grade else 2.0)

    nec_pos = 1.0 if (RE_NECROSIS_POS.search(t) and not RE_NECROSIS_NEG.search(t)) else 0.0
    lvi_pos = 1.0 if (RE_LVI_POS.search(t) and not RE_LVI_NEG.search(t)) else 0.0
    lvi_neg = 1.0 if RE_LVI_NEG.search(t) else 0.0
    pni_pos = 1.0 if RE_PNI_POS.search(t) else 0.0
    micro = [grade_val, high_grade, low_grade, nec_pos, lvi_pos, lvi_neg, pni_pos]

    # --- Tier B: Post-Surgical Macroscopic Staging Concepts ---
    pts = [int(m.group(1)) for m in RE_PT.finditer(t)]
    pt_val = float(max(pts)) if pts else 0.0
    has_pt = 1.0 if pts else 0.0

    pns = [int(m.group(1)) for m in RE_PN.finditer(t)]
    pn_val = float(max(pns)) if pns else 0.0
    has_pn = 1.0 if pns else 0.0

    pms = [int(m.group(1)) for m in RE_PM.finditer(t)]
    pm_val = float(max(pms)) if pms else 0.0

    stages = [ROMAN_MAP[m.group(1).lower()] for m in RE_STAGE_ROMAN.finditer(t) if m.group(1).lower() in ROMAN_MAP]
    stage_val = float(max(stages)) if stages else 0.0
    has_stage = 1.0 if stages else 0.0

    node_ratios = []
    node_pos_cnt = 0.0
    for m in RE_NODE_FRAC.finditer(t):
        a, b = int(m.group(1)), int(m.group(2))
        if 0 <= a <= b and b > 0 and b <= 99:
            node_ratios.append(a / float(b))
            node_pos_cnt = max(node_pos_cnt, float(a))
    node_ratio = float(max(node_ratios)) if node_ratios else 0.0
    node_pos_flag = 1.0 if (node_pos_cnt > 0 or pn_val > 0 or RE_NODE_POS_TXT.search(t)) else 0.0
    node_neg_flag = 1.0 if (RE_NODE_NEG_TXT.search(t) and node_pos_cnt == 0 and pn_val == 0) else 0.0

    marg_pos = 1.0 if RE_MARGIN_POS.search(t) else 0.0
    marg_neg = 1.0 if RE_MARGIN_NEG.search(t) else 0.0

    sizes = [float(m.group(1)) for m in RE_SIZE_CM.finditer(t) if 0.2 <= float(m.group(1)) <= 30.0]
    log_size = float(np.log1p(max(sizes))) if sizes else 0.0

    dist_met = 1.0 if (pm_val > 0 or RE_METASTASIS.search(t)) else 0.0
    extra_ext = 1.0 if RE_EXTRACAPSULAR.search(t) else 0.0

    postop = [
        pt_val, has_pt, pn_val, has_pn, pm_val, stage_val, has_stage,
        node_ratio, np.log1p(node_pos_cnt), node_pos_flag, node_neg_flag,
        marg_pos, marg_neg, log_size, dist_met, extra_ext
    ]
    return micro, postop


def main():
    meta = pd.read_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv")
    reps = pd.read_csv(f"{DATA_DIR}/TCGA_Reports.csv")
    id_col = [c for c in reps.columns if "patient" in c.lower() or "id" in c.lower() or "filename" in c.lower()][0]
    txt_col = [c for c in reps.columns if "text" in c.lower() or "report" in c.lower()][0]
    reps["patient_id"] = reps[id_col].astype(str).str.slice(0, 12)
    reps["report_text"] = reps[txt_col].fillna("").astype(str)
    reps = reps.drop_duplicates(subset=["patient_id"])[["patient_id", "report_text"]]

    df = meta.merge(reps, on="patient_id", how="inner")
    df["OS_MONTHS"] = pd.to_numeric(df["OS_MONTHS"], errors="coerce")
    df = df[df["OS_MONTHS"].gt(0) & df["OS_STATUS"].notna() & df["tss"].notna()].reset_index(drop=True)
    df["event"] = df["OS_STATUS"].astype(str).str.startswith("1").astype(int)

    # Extract hospital-invariant concepts strictly from raw report text
    micro_list, postop_list = [], []
    for txt in df["report_text"].values:
        m, p = extract_concepts(txt)
        micro_list.append(m)
        postop_list.append(p)
    X_micro = np.array(micro_list, dtype=float)
    X_post = np.array(postop_list, dtype=float)
    X_all = np.hstack([X_micro, X_post])

    # Load GatorTron & MedGemma OS results already computed in step1_clean_*.csv for exact comparison
    df_gat = pd.read_csv(f"{RES_DIR}/step1_clean_GatorTron_OS.csv").set_index("cancer")
    df_med = pd.read_csv(f"{RES_DIR}/step1_clean_MedGemma_OS.csv").set_index("cancer")

    rows = []
    for cancer, sub in df.groupby("cancer"):
        idx = sub.index.values
        t = sub["OS_MONTHS"].values.astype(float)
        e = sub["event"].values.astype(int)
        s = sub["tss"].values

        # 1. Check Hospital-ID fingerprinting accuracy from Concept Bottleneck (vs 92-95% for GatorTron/MedGemma!)
        vc = pd.Series(s).value_counts()
        keep = set(vc[vc >= 12].index)
        km = np.array([x in keep for x in s], dtype=bool)
        site_acc = np.nan
        if len(keep) >= 3 and km.sum() >= 40:
            X_s = X_all[idx[km]]
            y_s = s[km]
            preds = np.empty_like(y_s)
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(X_s, y_s):
                sc = StandardScaler()
                clf = LogisticRegression(C=1.0, max_iter=300)
                clf.fit(sc.fit_transform(X_s[tr]), y_s[tr])
                preds[va] = clf.predict(sc.transform(X_s[va]))
            site_acc = accuracy_score(y_s, preds)

        # 2. Evaluate Random CV vs Unseen-Hospital GroupKFold on:
        #    (a) Micro-Only (Pre-Op Biopsy concepts)
        #    (b) All Concepts (Micro + Post-Op) with Pooled Cox
        #    (c) All Concepts (Micro + Post-Op) with SISC-Cox (Site-Stratified + Site-Var + Cens-Orth)
        def run_cv(X_mat, mode="group", solver="sisc"):
            if mode == "random":
                splits = []
                for seed in (42, 100, 2026):
                    splits.extend(list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X_mat, e)))
            else:
                splits = list(GroupKFold(min(5, len(np.unique(s)))).split(X_mat, e, groups=s))
            cp, cw, cu, cl = [], [], [], []
            for tr, va in splits:
                if e[va].sum() < 2 or e[tr].sum() < 5:
                    continue
                sc = StandardScaler()
                Xtr, Xva = sc.fit_transform(X_mat[tr]), sc.transform(X_mat[va])
                if solver == "std":
                    w = fit_cox_standard(Xtr, t[tr], e[tr], l2=2.0)
                elif solver == "strat":
                    w = fit_cox_stratified(Xtr, t[tr], e[tr], s[tr], l2=2.0)
                else:
                    w = fit_sisc_cox(Xtr, t[tr], e[tr], s[tr], l2=2.0, lam_site=5.0, lam_cens=5.0)
                r = Xva @ w
                cp.append(harrell_cindex(t[va], r, e[va]))
                cw.append(within_site_cindex(t[va], r, e[va], s[va]))
                cu.append(uno_ipcw_cindex(t[tr], e[tr], t[va], r, e[va]))
                cl.append(censoring_leakage_cindex(t[va], r, e[va])[1])
            return float(np.nanmean(cp)), float(np.nanmean(cw)), float(np.nanmean(cu)), float(np.nanmean(cl))

        micro_g, micro_w, _, _ = run_cv(X_micro[idx], "group", "sisc")
        all_rand, _, _, _ = run_cv(X_all[idx], "random", "std")
        all_std_g, all_std_w, all_std_u, all_std_l = run_cv(X_all[idx], "group", "std")
        all_sisc_g, all_sisc_w, all_sisc_u, all_sisc_l = run_cv(X_all[idx], "group", "sisc")

        rows.append({
            "cancer": cancer, "N": len(idx),
            "Concept_SiteAcc": round(site_acc, 3) if not np.isnan(site_acc) else np.nan,
            "Gator_Unseen": round(float(df_gat.loc[cancer, "Std_Pool"]), 4),
            "MedG_Unseen": round(float(df_med.loc[cancer, "Std_Pool"]), 4),
            "Micro_Only_Unseen": round(micro_g, 4),
            "Concept_Rand": round(all_rand, 4),
            "Concept_Std_Unseen": round(all_std_g, 4),
            "Concept_SISC_Unseen": round(all_sisc_g, 4),
            "Concept_SISC_Within": round(all_sisc_w, 4),
            "Concept_SISC_Leak": round(all_sisc_l, 4),
            "Gain_vs_Gator": round(all_sisc_g - float(df_gat.loc[cancer, "Std_Pool"]), 4),
            "Gain_vs_MedG": round(all_sisc_g - float(df_med.loc[cancer, "Std_Pool"]), 4),
        })

    res = pd.DataFrame(rows)
    print("\n" + "=" * 120)
    print("ACT 3 RESULTS: PATHCONCEPT-SISC (23 HOSPITAL-INVARIANT REPORT CONCEPTS) VS FROZEN GATORTRON (1024-d) & MEDGEMMA (2560-d)")
    print("=" * 120)
    print(res.to_string(index=False))

    d_g = res["Gain_vs_Gator"].values
    d_m = res["Gain_vs_MedG"].values
    p_g = stats.wilcoxon(d_g).pvalue
    p_m = stats.wilcoxon(d_m).pvalue
    print("\n=== HEADLINE STATISTICAL COMPARISON (10 CANCERS, UNSEEN HOSPITALS) ===")
    print(f"Hospital-ID Leakage Accuracy:   MedGemma=95.2% | GatorTron=92.1% | PathConcept-SISC={res['Concept_SiteAcc'].mean()*100:.1f}%")
    print(f"Random -> Unseen Collapse:      MedGemma=-0.0589 | GatorTron=-0.0546 | PathConcept-SISC={res['Concept_SISC_Unseen'].mean() - res['Concept_Rand'].mean():+.4f}")
    print(f"Unseen-Hospital Pooled C-index: MedGemma={res['MedG_Unseen'].mean():.4f} | GatorTron={res['Gator_Unseen'].mean():.4f} | Micro-Only(PreOp)={res['Micro_Only_Unseen'].mean():.4f} | PathConcept-SISC={res['Concept_SISC_Unseen'].mean():.4f}")
    print(f"PathConcept-SISC vs GatorTron:  Delta={d_g.mean():+.4f} | Wins={(d_g>0).sum()}/10 | Wilcoxon p={p_g:.4f}")
    print(f"PathConcept-SISC vs MedGemma:   Delta={d_m.mean():+.4f} | Wins={(d_m>0).sum()}/10 | Wilcoxon p={p_m:.4f}")
    print(f"Censoring Leakage |C_cens-0.5|: MedGemma={df_med['Std_Leak'].mean():.4f} | GatorTron={df_gat['Std_Leak'].mean():.4f} | PathConcept-SISC={res['Concept_SISC_Leak'].mean():.4f}")
    res.to_csv(f"{RES_DIR}/step1_act3_concept_bottleneck.csv", index=False)


if __name__ == "__main__":
    main()

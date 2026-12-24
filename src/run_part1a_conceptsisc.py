"""
Part 1A: Apple-to-Apple Train-Hospital Supervised Concept Bottleneck (ConceptSISC).

ZERO clinical-table inputs at test time!
On unseen held-out hospitals (5-fold GroupKFold by TSS), compares:
  1. Direct Frozen Foundation Embeddings -> Pooled Cox (GatorTron 1024-d, MedGemma 2560-d, TF-IDF)
  2. Direct Frozen Foundation Embeddings -> SISC-Cox
  3. ConceptSISC (Ours):
     - Stage 1 (strictly on training hospitals): Learn concept extractors mapping
       (a) GatorTron, (b) MedGemma, or (c) Raw Report TF-IDF -> [pT, pN, pM, Stage, Grade]
     - Stage 2 (strictly on training hospitals): Fit SISC-Cox on cross-fitted predicted concepts
     - Test time (unseen hospitals): Input is STRICTLY the report text / LLM embedding!
       Zero clinical table, zero patient Age, zero hospital ID.
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score

from sisc_cox import (
    harrell_cindex,
    within_site_cindex,
    uno_ipcw_cindex,
    censoring_leakage_cindex,
    fit_cox_standard,
    fit_sisc_cox,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")


def parse_ord(val, prefix):
    s = str(val).upper()
    for d in ("4", "3", "2", "1", "0"):
        if prefix + d in s:
            return float(d)
    return np.nan


def parse_stage(val):
    s = str(val).upper()
    if "IV" in s:
        return 4.0
    if "III" in s:
        return 3.0
    if "II" in s:
        return 2.0
    if "I" in s and s != "NAN":
        return 1.0
    return np.nan


def parse_grade(val):
    s = str(val).upper()
    for g, num in [("G4", 4.0), ("G3", 3.0), ("G2", 2.0), ("G1", 1.0), ("HIGH", 3.0), ("LOW", 1.0)]:
        if g in s:
            return num
    return np.nan


def extract_concept_targets(df):
    """Ground-truth concept targets used ONLY inside training folds (NEVER at test time!)."""
    return np.column_stack([
        np.array([parse_stage(v) for v in df["AJCC_PATHOLOGIC_TUMOR_STAGE"]]),
        np.array([parse_ord(v, "T") for v in df["PATH_T_STAGE"]]),
        np.array([parse_ord(v, "N") for v in df["PATH_N_STAGE"]]),
        np.array([parse_ord(v, "M") for v in df["PATH_M_STAGE"]]),
        np.array([parse_grade(v) for v in df["GRADE"]]),
    ])


def fit_predict_concepts(X_tr, Y_tr, X_va, alpha=100.0):
    """Train Ridge concept heads strictly on non-null training-hospital rows."""
    n_va = X_va.shape[0]
    preds_tr = np.zeros((X_tr.shape[0], Y_tr.shape[1]), dtype=float)
    preds_va = np.zeros((n_va, Y_tr.shape[1]), dtype=float)
    valid_cols = []
    for j in range(Y_tr.shape[1]):
        m = np.isfinite(Y_tr[:, j])
        if m.sum() < 25 or np.std(Y_tr[m, j]) < 1e-4:
            continue
        reg = Ridge(alpha=alpha)
        reg.fit(X_tr[m], Y_tr[m, j])
        preds_tr[:, j] = reg.predict(X_tr)
        preds_va[:, j] = reg.predict(X_va)
        valid_cols.append(j)
    if not valid_cols:
        return None, None
    return preds_tr[:, valid_cols], preds_va[:, valid_cols]


def main():
    meta = pd.read_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv")
    npz = np.load(f"{DATA_DIR}/aligned_10cancer_honeybee.npz")
    reps = pd.read_csv(f"{DATA_DIR}/TCGA_Reports.csv")
    id_col = [c for c in reps.columns if "patient" in c.lower() or "id" in c.lower() or "filename" in c.lower()][0]
    txt_col = [c for c in reps.columns if "text" in c.lower() or "report" in c.lower()][0]
    reps["patient_id"] = reps[id_col].astype(str).str.slice(0, 12)
    reps["report_text"] = reps[txt_col].fillna("").astype(str)
    reps = reps.drop_duplicates(subset=["patient_id"])[["patient_id", "report_text"]]

    pid_to_row = {p: i for i, p in enumerate(meta["patient_id"].values)}
    df = meta.merge(reps, on="patient_id", how="inner")
    df = df[df["has_gatortron"] & df["has_medgemma"] & df["tss"].notna()].reset_index(drop=True)
    emb_rows = np.array([pid_to_row[p] for p in df["patient_id"].values])
    X_gat_full = npz["X_gator"][emb_rows]
    X_med_full = npz["X_medg"][emb_rows]
    Y_concepts_full = extract_concept_targets(df)

    for ep in ["OS", "DSS"]:
        t_all = pd.to_numeric(df[f"{ep}_MONTHS"], errors="coerce")
        e_all = df[f"{ep}_STATUS"].astype(str).str.startswith("1").astype(int)
        valid_ep = t_all.notna() & t_all.gt(0) & df[f"{ep}_STATUS"].notna()

        rows = []
        for cancer in sorted(df["cancer"].unique()):
            m = valid_ep & (df["cancer"] == cancer)
            idx = np.where(m.values)[0]
            if len(idx) < 80 or e_all.values[idx].sum() < 20:
                continue
            Y_c = Y_concepts_full[idx]
            # Require at least one staging/grading concept available in >=40 training cases
            if not any(np.isfinite(Y_c[:, j]).sum() >= 50 and np.nanstd(Y_c[:, j]) > 1e-4 for j in range(Y_c.shape[1])):
                continue

            t = t_all.values[idx].astype(float)
            e = e_all.values[idx].astype(int)
            s = df["tss"].values[idx]
            texts = df["report_text"].values[idx]
            Xg = X_gat_full[idx]
            Xm = X_med_full[idx]

            gkf = GroupKFold(n_splits=min(5, len(np.unique(s))))
            res_folds = {k: [] for k in [
                "Gator_Direct", "MedG_Direct", "TFIDF_Direct",
                "Gator_ConceptSISC", "MedG_ConceptSISC", "TFIDF_ConceptSISC",
                "Gator_Direct_W", "Gator_ConceptSISC_W",
                "MedG_Direct_W", "MedG_ConceptSISC_W",
                "TFIDF_Direct_W", "TFIDF_ConceptSISC_W",
                "Gator_Concept_R2", "TFIDF_Concept_R2",
            ]}
            oof_c_gat = np.zeros((len(idx), Y_c.shape[1]))
            oof_c_tf = np.zeros((len(idx), Y_c.shape[1]))
            n_valid_c = 0

            for tr, va in gkf.split(idx, e, groups=s):
                if e[va].sum() < 2 or e[tr].sum() < 5:
                    continue

                # 1. GatorTron (full 1024-d, zero PCA loss)
                scg = StandardScaler()
                Xg_tr, Xg_va = scg.fit_transform(Xg[tr]), scg.transform(Xg[va])
                r_g_dir = Xg_va @ fit_cox_standard(Xg_tr, t[tr], e[tr], l2=200.0)

                # 2. MedGemma (full 2560-d, zero PCA loss)
                scm = StandardScaler()
                Xm_tr, Xm_va = scm.fit_transform(Xm[tr]), scm.transform(Xm[va])
                r_m_dir = Xm_va @ fit_cox_standard(Xm_tr, t[tr], e[tr], l2=500.0)

                # 3. Raw Report TF-IDF (3000 features)
                vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                Xt_tr = vec.fit_transform(texts[tr]).toarray()
                Xt_va = vec.transform(texts[va]).toarray()
                sct = StandardScaler()
                Xt_tr_s, Xt_va_s = sct.fit_transform(Xt_tr), sct.transform(Xt_va)
                r_t_dir = Xt_va_s @ fit_cox_standard(Xt_tr_s, t[tr], e[tr], l2=500.0)

                # 4. ConceptSISC (2-stage strictly cross-fitted inside training hospitals!)
                def run_concept_sisc(Xtr_in, Xva_in, ridge_a):
                    # Cross-fit predicted concepts on training hospitals to avoid overfitting stage-2 Cox
                    in_gkf = GroupKFold(n_splits=min(3, len(np.unique(s[tr]))))
                    # Identify valid concept columns on tr
                    vcols = [j for j in range(Y_c.shape[1]) if np.isfinite(Y_c[tr, j]).sum() >= 30 and np.nanstd(Y_c[tr, j]) > 1e-4]
                    if not vcols:
                        return None, None, np.nan
                    Ytr_sub = Y_c[tr][:, vcols]
                    C_oof = np.zeros((len(tr), len(vcols)), dtype=float)
                    for itr, iva in in_gkf.split(Xtr_in, e[tr], groups=s[tr]):
                        for jj in range(len(vcols)):
                            mm = np.isfinite(Ytr_sub[itr, jj])
                            if mm.sum() < 15 or np.std(Ytr_sub[itr, jj][mm]) < 1e-4:
                                C_oof[iva, jj] = np.nanmean(Ytr_sub[itr, jj])
                            else:
                                reg = Ridge(alpha=ridge_a).fit(Xtr_in[itr][mm], Ytr_sub[itr, jj][mm])
                                C_oof[iva, jj] = reg.predict(Xtr_in[iva])
                    # Fit full-train concept extractors -> predict unseen test hospitals
                    C_va = np.zeros((len(va), len(vcols)), dtype=float)
                    corrs = []
                    for jj in range(len(vcols)):
                        mm = np.isfinite(Ytr_sub[:, jj])
                        reg = Ridge(alpha=ridge_a).fit(Xtr_in[mm], Ytr_sub[mm, jj])
                        C_va[:, jj] = reg.predict(Xva_in)
                        m_va = np.isfinite(Y_c[va, vcols[jj]])
                        if m_va.sum() >= 10 and np.std(Y_c[va, vcols[jj]][m_va]) > 1e-4:
                            corrs.append(np.corrcoef(C_va[m_va, jj], Y_c[va, vcols[jj]][m_va])[0, 1])

                    sc_c = StandardScaler()
                    Ctr_s = sc_c.fit_transform(C_oof)
                    Cva_s = sc_c.transform(C_va)
                    w_cs = fit_sisc_cox(Ctr_s, t[tr], e[tr], s[tr], l2=2.0, lam_site=5.0, lam_cens=5.0)
                    return Cva_s @ w_cs, C_va, float(np.nanmean(corrs)) if corrs else np.nan

                r_g_cs, Cva_g, corr_g = run_concept_sisc(Xg_tr, Xg_va, ridge_a=300.0)
                r_m_cs, _, _ = run_concept_sisc(Xm_tr, Xm_va, ridge_a=800.0)
                r_t_cs, Cva_t, corr_t = run_concept_sisc(Xt_tr_s, Xt_va_s, ridge_a=1500.0)
                if r_g_cs is None:
                    continue
                if Cva_g.shape[1] > 0:
                    n_valid_c = Cva_g.shape[1]
                    oof_c_gat[va, :n_valid_c] = Cva_g
                    oof_c_tf[va, :n_valid_c] = Cva_t

                res_folds["Gator_Direct"].append(harrell_cindex(t[va], r_g_dir, e[va]))
                res_folds["MedG_Direct"].append(harrell_cindex(t[va], r_m_dir, e[va]))
                res_folds["TFIDF_Direct"].append(harrell_cindex(t[va], r_t_dir, e[va]))
                res_folds["Gator_ConceptSISC"].append(harrell_cindex(t[va], r_g_cs, e[va]))
                res_folds["MedG_ConceptSISC"].append(harrell_cindex(t[va], r_m_cs, e[va]))
                res_folds["TFIDF_ConceptSISC"].append(harrell_cindex(t[va], r_t_cs, e[va]))
                res_folds["Gator_Direct_W"].append(within_site_cindex(t[va], r_g_dir, e[va], s[va]))
                res_folds["Gator_ConceptSISC_W"].append(within_site_cindex(t[va], r_g_cs, e[va], s[va]))
                res_folds["MedG_Direct_W"].append(within_site_cindex(t[va], r_m_dir, e[va], s[va]))
                res_folds["MedG_ConceptSISC_W"].append(within_site_cindex(t[va], r_m_cs, e[va], s[va]))
                res_folds["TFIDF_Direct_W"].append(within_site_cindex(t[va], r_t_dir, e[va], s[va]))
                res_folds["TFIDF_ConceptSISC_W"].append(within_site_cindex(t[va], r_t_cs, e[va], s[va]))
                res_folds["Gator_Concept_R2"].append(corr_g)
                res_folds["TFIDF_Concept_R2"].append(corr_t)

            # Check Hospital-ID fingerprinting accuracy of the OOF predicted concepts!
            vc = pd.Series(s).value_counts()
            keep = set(vc[vc >= 12].index)
            km = np.array([x in keep for x in s], dtype=bool)
            cs_site_acc = np.nan
            if len(keep) >= 3 and km.sum() >= 40 and n_valid_c > 0:
                Xc_s, ys = oof_c_gat[km, :n_valid_c], s[km]
                preds = np.empty_like(ys)
                for tr_s, va_s in StratifiedKFold(5, shuffle=True, random_state=42).split(Xc_s, ys):
                    sc_s = StandardScaler()
                    clf = LogisticRegression(C=1.0, max_iter=300).fit(sc_s.fit_transform(Xc_s[tr_s]), ys[tr_s])
                    preds[va_s] = clf.predict(sc_s.transform(Xc_s[va_s]))
                cs_site_acc = accuracy_score(ys, preds)

            rows.append({
                "cancer": cancer, "N": len(idx), "n_concepts": n_valid_c,
                "Concept_r_Gator": round(float(np.nanmean(res_folds["Gator_Concept_R2"])), 3),
                "Concept_r_TFIDF": round(float(np.nanmean(res_folds["TFIDF_Concept_R2"])), 3),
                "PredConcept_SiteAcc": round(cs_site_acc, 3) if not np.isnan(cs_site_acc) else np.nan,
                "Gator_Dir": round(float(np.nanmean(res_folds["Gator_Direct"])), 4),
                "Gator_CS": round(float(np.nanmean(res_folds["Gator_ConceptSISC"])), 4),
                "MedG_Dir": round(float(np.nanmean(res_folds["MedG_Direct"])), 4),
                "MedG_CS": round(float(np.nanmean(res_folds["MedG_ConceptSISC"])), 4),
                "TFIDF_Dir": round(float(np.nanmean(res_folds["TFIDF_Direct"])), 4),
                "TFIDF_CS": round(float(np.nanmean(res_folds["TFIDF_ConceptSISC"])), 4),
                "Gator_Dir_W": round(float(np.nanmean(res_folds["Gator_Direct_W"])), 4),
                "Gator_CS_W": round(float(np.nanmean(res_folds["Gator_ConceptSISC_W"])), 4),
                "TFIDF_Dir_W": round(float(np.nanmean(res_folds["TFIDF_Direct_W"])), 4),
                "TFIDF_CS_W": round(float(np.nanmean(res_folds["TFIDF_ConceptSISC_W"])), 4),
            })

        res_df = pd.DataFrame(rows)
        res_df.to_csv(f"{RES_DIR}/step2_part1a_conceptsisc_{ep}.csv", index=False)
        print(f"\n{'='*118}")
        print(f"PART 1A RESULTS ({ep}): APPLE-TO-APPLE CONCEPTSISC (ZERO TEST-TIME CLINICAL TABLE!) ON UNSEEN HOSPITALS")
        print(f"{'='*118}")
        print(res_df.to_string(index=False))
        print(f"\n--- PAIRED SUMMARY ({ep}, N_cancers={len(res_df)}) ---")
        print(f"  Predicted Concept Hospital-ID Acc (vs 92-97% raw): {res_df['PredConcept_SiteAcc'].mean()*100:.1f}%")
        for tag, c_dir, c_cs in [("GatorTron", "Gator_Dir", "Gator_CS"), ("MedGemma ", "MedG_Dir", "MedG_CS"), ("TF-IDF   ", "TFIDF_Dir", "TFIDF_CS")]:
            d = res_df[c_cs] - res_df[c_dir]
            p = stats.wilcoxon(d).pvalue if len(d) >= 5 else np.nan
            print(f"  {tag}: Direct={res_df[c_dir].mean():.4f} -> ConceptSISC={res_df[c_cs].mean():.4f} | Delta={d.mean():+.4f} | Wins={(d>0).sum()}/{len(d)} | Wilcoxon p={p:.4f}")


if __name__ == "__main__":
    main()

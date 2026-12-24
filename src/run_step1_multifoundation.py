"""
Step-1 Comprehensive Multi-Foundation Oncology Survival Audit & Debiasing Benchmark.

Evaluates real HONeYBEE (npj Digital Medicine, 2025) foundation-model embeddings
across 10 TCGA PanCancer Atlas cancers and 3 survival endpoints (OS, DSS, PFS):
  - UNI (1024-d, Diagnostic FFPE WSI)
  - GatorTron-Base (1024-d, Pathology Reports)
  - MedGemma (2560-d, Pathology Reports)
  - SeNMo (48-d, Multi-Omics)
  - Multimodal Fusion (UNI + GatorTron + SeNMo)

Strict zero-leakage protocol:
  - Per-fold evaluation (no cross-fold OOF pooling artifacts)
  - Nested hospital-disjoint inner CV for all hyperparameters
  - Four metrics: Pooled Harrell's C, Within-Hospital C, Uno's IPCW C,
    and Censoring-Leakage Deviation |C_cens - 0.5|
  - Paired Wilcoxon signed-rank & 2,000-resample bootstrap 95% CIs across cancers.
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import accuracy_score, f1_score

from sisc_cox import (
    harrell_cindex,
    within_site_cindex,
    uno_ipcw_cindex,
    censoring_leakage_cindex,
    fit_cox_standard,
    fit_cox_ipcw,
    fit_cox_stratified,
    fit_sisc_cox,
    fit_chronodistill_student,
    nested_select_l2,
    nested_select_sisc,
    compute_between_site_matrix,
    compute_censoring_direction,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def load_aligned():
    meta = pd.read_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv")
    npz = np.load(f"{DATA_DIR}/aligned_10cancer_honeybee.npz")
    embs = {
        "UNI": npz["X_uni"],
        "GatorTron": npz["X_gator"],
        "MedGemma": npz["X_medg"],
        "SeNMo": npz["X_senmo"],
    }
    return meta, embs


def get_endpoint_mask(meta, ep="OS"):
    t = pd.to_numeric(meta[f"{ep}_MONTHS"], errors="coerce")
    s = meta[f"{ep}_STATUS"].astype(str)
    valid = t.notna() & (t > 0) & meta[f"{ep}_STATUS"].notna() & meta["tss"].notna()
    ev = s.str.startswith("1").astype(int)
    return valid.values, t.values, ev.values


def build_stage_age_features(df):
    """Structured post-surgical clinical reference: Age + AJCC Stage (one-hot)."""
    age = pd.to_numeric(df["AGE"], errors="coerce").values.reshape(-1, 1)
    med_age = np.nanmedian(age) if np.any(np.isfinite(age)) else 60.0
    age = np.where(np.isfinite(age), age, med_age)

    def map_stage(v):
        s = str(v).upper().strip()
        if "IV" in s:
            return 4
        if "III" in s:
            return 3
        if "II" in s:
            return 2
        if "I" in s and s != "NAN":
            return 1
        return 0

    st = np.array([map_stage(v) for v in df["AJCC_PATHOLOGIC_TUMOR_STAGE"].values], dtype=float).reshape(-1, 1)
    has_st = (st > 0).astype(float)
    return np.hstack([age, st, has_st])


def preprocess_fold(X_tr, X_va, max_pca=None):
    """Fit StandardScaler (+ optional PCA if high-dim) strictly on training fold."""
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr)
    Xva = sc.transform(X_va)
    if max_pca is not None and Xtr.shape[1] > max_pca:
        n_comp = min(max_pca, Xtr.shape[0] - 2, Xtr.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        Xtr = pca.fit_transform(Xtr)
        Xva = pca.transform(Xva)
        sc2 = StandardScaler()
        Xtr = sc2.fit_transform(Xtr)
        Xva = sc2.transform(Xva)
    return Xtr, Xva


def fuse_and_scale_fold(X_list_tr, X_list_va, pca_dims=None):
    """Block-standardize each modality equally before concatenation (prevents 2560-d dominating 48-d)."""
    tr_blocks, va_blocks = [], []
    for k, (Xtr, Xva) in enumerate(zip(X_list_tr, X_list_va)):
        mdim = pca_dims[k] if pca_dims else None
        btr, bva = preprocess_fold(Xtr, Xva, max_pca=mdim)
        # Scale each block by 1/sqrt(d_block) so each modality has equal L2 norm energy
        scale = 1.0 / np.sqrt(float(btr.shape[1]))
        tr_blocks.append(btr * scale)
        va_blocks.append(bva * scale)
    return np.hstack(tr_blocks), np.hstack(va_blocks)


# ---------------------------------------------------------------------------
# AUDIT 1: Multi-Foundation Hospital-ID (TSS) Fingerprinting
# ---------------------------------------------------------------------------

def run_audit1_site_fingerprinting(meta, embs):
    print("\n" + "=" * 100)
    print("AUDIT 1: HOSPITAL-ID (TSS) FINGERPRINTING ACROSS REAL HONeYBEE FOUNDATION MODELS (10 CANCERS)")
    print("=" * 100)
    avail_col = {"UNI": "has_uni", "GatorTron": "has_gatortron", "MedGemma": "has_medgemma", "SeNMo": "has_senmo"}
    rows = []
    for cancer in sorted(meta["cancer"].unique()):
        row = {"cancer": cancer}
        for mod in ["UNI", "GatorTron", "MedGemma", "SeNMo"]:
            m = (meta["cancer"] == cancer) & (meta[avail_col[mod]] == True)
            sub_idx = np.where(m.values)[0]
            sites = meta["tss"].values[sub_idx]
            vc = pd.Series(sites).value_counts()
            keep = set(vc[vc >= 12].index)
            km = np.array([s in keep for s in sites], dtype=bool)
            if len(keep) < 3 or int(km.sum()) < 40:
                row[f"{mod}_Acc"] = np.nan
                row[f"{mod}_F1"] = np.nan
                continue
            sub_idx = sub_idx[km]
            y = sites[km]
            X = embs[mod][sub_idx]
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            preds = np.empty_like(y)
            for tr, va in skf.split(X, y):
                Xtr, Xva = preprocess_fold(X[tr], X[va], max_pca=128 if X.shape[1] > 128 else None)
                clf = LogisticRegression(C=1.0, max_iter=400)
                clf.fit(Xtr, y[tr])
                preds[va] = clf.predict(Xva)
            row[f"{mod}_Acc"] = round(float(accuracy_score(y, preds)), 3)
            row[f"{mod}_F1"] = round(float(f1_score(y, preds, average="macro")), 3)
            row["N_sites>=12"] = len(keep)
        rows.append(row)
    df1 = pd.DataFrame(rows)
    print(df1.to_string(index=False))
    print("\n>>> MEAN HOSPITAL-ID PREDICTION ACCURACY (5-fold CV):")
    for mod in ["UNI", "GatorTron", "MedGemma", "SeNMo"]:
        print(f"    {mod:10s}: Acc = {df1[f'{mod}_Acc'].mean()*100:5.1f}% | Macro-F1 = {df1[f'{mod}_F1'].mean()*100:5.1f}%")
    df1.to_csv(f"{RES_DIR}/step1_audit1_site_fingerprinting.csv", index=False)
    return df1


# ---------------------------------------------------------------------------
# AUDIT 2: Per-Fold Random CV vs. Unseen-Hospital CV Shortcut Collapse
# ---------------------------------------------------------------------------

def eval_cv_modality(X_or_list, times, events, sites, split_mode="random", method="standard", is_multimodal=False, pca_dim=64):
    """Strict per-fold evaluation returning mean metrics across folds."""
    if split_mode == "random":
        # Average over 3 seeds x 5 folds = 15 folds for stable Random CV estimate
        splits = []
        for seed in (42, 100, 2026):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr, va in skf.split(np.zeros(len(times)), events):
                splits.append((tr, va))
    else:
        n_sites = len(np.unique(sites))
        gkf = GroupKFold(n_splits=min(5, n_sites))
        splits = list(gkf.split(np.zeros(len(times)), events, groups=sites))

    c_pool_list, c_within_list, c_uno_list, c_leak_list = [], [], [], []

    for tr, va in splits:
        if events[va].sum() < 2 or events[tr].sum() < 5:
            continue
        if method == "tss_only":
            ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            Xtr = ohe.fit_transform(sites[tr].reshape(-1, 1))
            Xva = ohe.transform(sites[va].reshape(-1, 1))
            w = fit_cox_standard(Xtr, times[tr], events[tr], l2=1.0)
            risk = Xva @ w
        else:
            if is_multimodal:
                Xtr, Xva = fuse_and_scale_fold(
                    [X[tr] for X in X_or_list],
                    [X[va] for X in X_or_list],
                    pca_dims=[pca_dim, pca_dim, None],
                )
            else:
                Xtr, Xva = preprocess_fold(X_or_list[tr], X_or_list[va], max_pca=pca_dim)

            if method == "standard":
                l2 = nested_select_l2(Xtr, times[tr], events[tr], sites[tr], mode="standard")
                w = fit_cox_standard(Xtr, times[tr], events[tr], l2=l2)
            elif method == "ipcw":
                l2 = nested_select_l2(Xtr, times[tr], events[tr], sites[tr], mode="ipcw")
                w = fit_cox_ipcw(Xtr, times[tr], events[tr], l2=l2)
            elif method == "stratified":
                l2 = nested_select_l2(Xtr, times[tr], events[tr], sites[tr], mode="stratified")
                w = fit_cox_stratified(Xtr, times[tr], events[tr], sites[tr], l2=l2)
            elif method == "sisc":
                l2, ls, lc = nested_select_sisc(Xtr, times[tr], events[tr], sites[tr])
                w = fit_sisc_cox(Xtr, times[tr], events[tr], sites[tr], l2=l2, lam_site=ls, lam_cens=lc)
            else:
                raise ValueError(method)
            risk = Xva @ w

        cp = harrell_cindex(times[va], risk, events[va])
        cw = within_site_cindex(times[va], risk, events[va], sites[va])
        cu = uno_ipcw_cindex(times[tr], events[tr], times[va], risk, events[va])
        _, cl = censoring_leakage_cindex(times[va], risk, events[va])
        if not np.isnan(cp):
            c_pool_list.append(cp)
        if not np.isnan(cw):
            c_within_list.append(cw)
        if not np.isnan(cu):
            c_uno_list.append(cu)
        if not np.isnan(cl):
            c_leak_list.append(cl)

    return {
        "c_pool": float(np.mean(c_pool_list)) if c_pool_list else np.nan,
        "c_within": float(np.mean(c_within_list)) if c_within_list else np.nan,
        "c_uno": float(np.mean(c_uno_list)) if c_uno_list else np.nan,
        "c_leak": float(np.mean(c_leak_list)) if c_leak_list else np.nan,
    }


def run_audit2_and_benchmark3(meta, embs, ep="OS"):
    print("\n" + "=" * 100)
    print(f"AUDIT 2 & BENCHMARK 3 ({ep} ENDPOINT): RANDOM VS UNSEEN-HOSPITAL COLLAPSE + SISC-COX & CHRONODISTILL")
    print("=" * 100)
    ep_valid, ep_times, ep_events = get_endpoint_mask(meta, ep)

    # Restrict to patients with ALL 4 foundation modalities so modality comparisons are 100% apple-to-apple!
    base_mask = ep_valid & meta["has_all4"].values

    audit_rows = []
    bench_rows = []
    distill_rows = []

    for cancer in sorted(meta["cancer"].unique()):
        m = base_mask & (meta["cancer"].values == cancer)
        idx = np.where(m)[0]
        if len(idx) < 80 or ep_events[idx].sum() < 20:
            print(f"  Skipping {cancer} on {ep} (N={len(idx)}, events={ep_events[idx].sum()})")
            continue

        t = ep_times[idx]
        e = ep_events[idx]
        s = meta["tss"].values[idx]
        X_uni = embs["UNI"][idx]
        X_gat = embs["GatorTron"][idx]
        X_med = embs["MedGemma"][idx]
        X_sen = embs["SeNMo"][idx]
        X_cli = build_stage_age_features(meta.iloc[idx])

        # --- AUDIT 2: Shortcut inflation (Random CV vs Unseen-Hospital GroupKFold) across modalities ---
        r_tss = eval_cv_modality(None, t, e, s, "random", "tss_only")
        r_uni_rand = eval_cv_modality(X_uni, t, e, s, "random", "standard", pca_dim=64)
        r_uni_grp = eval_cv_modality(X_uni, t, e, s, "group", "standard", pca_dim=64)
        r_gat_rand = eval_cv_modality(X_gat, t, e, s, "random", "standard", pca_dim=64)
        r_gat_grp = eval_cv_modality(X_gat, t, e, s, "group", "standard", pca_dim=64)
        r_med_rand = eval_cv_modality(X_med, t, e, s, "random", "standard", pca_dim=64)
        r_med_grp = eval_cv_modality(X_med, t, e, s, "group", "standard", pca_dim=64)
        r_sen_rand = eval_cv_modality(X_sen, t, e, s, "random", "standard", pca_dim=None)
        r_sen_grp = eval_cv_modality(X_sen, t, e, s, "group", "standard", pca_dim=None)
        r_mm_rand = eval_cv_modality([X_uni, X_gat, X_sen], t, e, s, "random", "standard", is_multimodal=True, pca_dim=48)
        r_mm_grp = eval_cv_modality([X_uni, X_gat, X_sen], t, e, s, "group", "standard", is_multimodal=True, pca_dim=48)
        r_cli_grp = eval_cv_modality(X_cli, t, e, s, "group", "standard", pca_dim=None)

        audit_rows.append({
            "cancer": cancer, "N": len(idx), "ev": int(e.sum()),
            "TSS_Rand": r_tss["c_pool"], "TSS_Within": r_tss["c_within"],
            "UNI_Rand": r_uni_rand["c_pool"], "UNI_Unseen": r_uni_grp["c_pool"], "UNI_Drop": r_uni_rand["c_pool"] - r_uni_grp["c_pool"],
            "Gator_Rand": r_gat_rand["c_pool"], "Gator_Unseen": r_gat_grp["c_pool"], "Gator_Drop": r_gat_rand["c_pool"] - r_gat_grp["c_pool"],
            "MedG_Rand": r_med_rand["c_pool"], "MedG_Unseen": r_med_grp["c_pool"], "MedG_Drop": r_med_rand["c_pool"] - r_med_grp["c_pool"],
            "SeNMo_Rand": r_sen_rand["c_pool"], "SeNMo_Unseen": r_sen_grp["c_pool"],
            "MM_Rand": r_mm_rand["c_pool"], "MM_Unseen": r_mm_grp["c_pool"], "MM_Drop": r_mm_rand["c_pool"] - r_mm_grp["c_pool"],
            "StageAge_Unseen": r_cli_grp["c_pool"],
        })

        # --- BENCHMARK 3: Unseen-Hospital Debiasing (Standard vs IPCW vs StratCox vs SISC-Cox) on Multimodal & UNI ---
        # Run on Multimodal (UNI + GatorTron + SeNMo) AND on GatorTron (most hospital-confounded) AND on UNI (WSI)
        for mod_name, X_in, is_mm, pdim in [
            ("Multimodal(UNI+Gator+SeNMo)", [X_uni, X_gat, X_sen], True, 48),
            ("GatorTron(Report)", X_gat, False, 64),
            ("MedGemma(Report)", X_med, False, 64),
            ("UNI(WSI)", X_uni, False, 64),
        ]:
            m_std = eval_cv_modality(X_in, t, e, s, "group", "standard", is_multimodal=is_mm, pca_dim=pdim)
            m_ipcw = eval_cv_modality(X_in, t, e, s, "group", "ipcw", is_multimodal=is_mm, pca_dim=pdim)
            m_str = eval_cv_modality(X_in, t, e, s, "group", "stratified", is_multimodal=is_mm, pca_dim=pdim)
            m_sisc = eval_cv_modality(X_in, t, e, s, "group", "sisc", is_multimodal=is_mm, pca_dim=pdim)
            bench_rows.append({
                "modality": mod_name, "cancer": cancer, "N": len(idx),
                "Std_Pool": m_std["c_pool"], "IPCW_Pool": m_ipcw["c_pool"], "Strat_Pool": m_str["c_pool"], "SISC_Pool": m_sisc["c_pool"],
                "Std_Within": m_std["c_within"], "SISC_Within": m_sisc["c_within"],
                "Std_Uno": m_std["c_uno"], "SISC_Uno": m_sisc["c_uno"],
                "Std_Leak": m_std["c_leak"], "SISC_Leak": m_sisc["c_leak"],
            })

        # --- BENCHMARK 4: ChronoDistill (Privileged Multimodal Teacher -> Clean H&E UNI-Only Deployment Student) ---
        gkf = GroupKFold(n_splits=min(5, len(np.unique(s))))
        u_std_p, u_sisc_p, u_dist_p = [], [], []
        u_std_w, u_sisc_w, u_dist_w = [], [], []
        u_std_u, u_dist_u = [], []
        u_std_l, u_dist_l = [], []

        for tr, va in gkf.split(X_uni, e, groups=s):
            if e[va].sum() < 2 or e[tr].sum() < 5:
                continue
            Xtr_u, Xva_u = preprocess_fold(X_uni[tr], X_uni[va], max_pca=64)
            Xtr_mm, _ = fuse_and_scale_fold(
                [X_uni[tr], X_gat[tr], X_sen[tr]],
                [X_uni[va], X_gat[va], X_sen[va]],
                pca_dims=[48, 48, None],
            )
            # 1. Baseline UNI-only Standard Pooled Cox
            l2_u = nested_select_l2(Xtr_u, t[tr], e[tr], s[tr], mode="standard")
            w_u_std = fit_cox_standard(Xtr_u, t[tr], e[tr], l2=l2_u)
            r_u_std = Xva_u @ w_u_std

            # 2. UNI-only SISC-Cox
            cfg_u = nested_select_sisc(Xtr_u, t[tr], e[tr], s[tr])
            w_u_sisc = fit_sisc_cox(Xtr_u, t[tr], e[tr], s[tr], l2=cfg_u[0], lam_site=cfg_u[1], lam_cens=cfg_u[2])
            r_u_sisc = Xva_u @ w_u_sisc

            # 3. ChronoDistill: Fit SISC-Cox teacher on privileged [UNI + GatorTron + SeNMo] STRICTLY on training fold
            cfg_t = nested_select_sisc(Xtr_mm, t[tr], e[tr], s[tr])
            w_teacher = fit_sisc_cox(Xtr_mm, t[tr], e[tr], s[tr], l2=cfg_t[0], lam_site=cfg_t[1], lam_cens=cfg_t[2])
            # Cross-fitted or in-fold debiased teacher risk (cross-fit inside train fold to prevent teacher overfitting!)
            teacher_oof = np.zeros(len(tr))
            in_gkf = GroupKFold(n_splits=min(3, len(np.unique(s[tr]))))
            for itr, iva in in_gkf.split(Xtr_mm, e[tr], groups=s[tr]):
                wt_in = fit_sisc_cox(Xtr_mm[itr], t[tr][itr], e[tr][itr], s[tr][itr], l2=cfg_t[0], lam_site=cfg_t[1], lam_cens=cfg_t[2])
                teacher_oof[iva] = Xtr_mm[iva] @ wt_in

            # Select alpha on inner folds strictly using UNI-only student!
            best_alpha, best_sc = 0.4, -1.0
            for alpha in (0.2, 0.4, 0.65):
                sc_list = []
                for itr, iva in in_gkf.split(Xtr_u, e[tr], groups=s[tr]):
                    ws_in = fit_chronodistill_student(
                        Xtr_u[itr], teacher_oof[itr], t[tr][itr], e[tr][itr], s[tr][itr],
                        alpha=alpha, l2=cfg_u[0], lam_site=cfg_u[1], lam_cens=cfg_u[2]
                    )
                    c_in = harrell_cindex(t[tr][iva], Xtr_u[iva] @ ws_in, e[tr][iva])
                    if not np.isnan(c_in):
                        sc_list.append(c_in)
                if sc_list and np.mean(sc_list) > best_sc:
                    best_sc = float(np.mean(sc_list))
                    best_alpha = alpha

            w_student = fit_chronodistill_student(
                Xtr_u, teacher_oof, t[tr], e[tr], s[tr],
                alpha=best_alpha, l2=cfg_u[0], lam_site=cfg_u[1], lam_cens=cfg_u[2]
            )
            # At test time: ZERO reports, ZERO genomics — strictly UNI H&E!
            r_dist = Xva_u @ w_student

            u_std_p.append(harrell_cindex(t[va], r_u_std, e[va]))
            u_sisc_p.append(harrell_cindex(t[va], r_u_sisc, e[va]))
            u_dist_p.append(harrell_cindex(t[va], r_dist, e[va]))
            u_std_w.append(within_site_cindex(t[va], r_u_std, e[va], s[va]))
            u_sisc_w.append(within_site_cindex(t[va], r_u_sisc, e[va], s[va]))
            u_dist_w.append(within_site_cindex(t[va], r_dist, e[va], s[va]))
            u_std_u.append(uno_ipcw_cindex(t[tr], e[tr], t[va], r_u_std, e[va]))
            u_dist_u.append(uno_ipcw_cindex(t[tr], e[tr], t[va], r_dist, e[va]))
            u_std_l.append(censoring_leakage_cindex(t[va], r_u_std, e[va])[1])
            u_dist_l.append(censoring_leakage_cindex(t[va], r_dist, e[va])[1])

        distill_rows.append({
            "cancer": cancer, "N": len(idx),
            "UNI_Std_Pool": float(np.nanmean(u_std_p)),
            "UNI_SISC_Pool": float(np.nanmean(u_sisc_p)),
            "ChronoDistill_Pool": float(np.nanmean(u_dist_p)),
            "Gain_Dist_vs_Std": float(np.nanmean(u_dist_p) - np.nanmean(u_std_p)),
            "UNI_Std_Within": float(np.nanmean(u_std_w)),
            "ChronoDistill_Within": float(np.nanmean(u_dist_w)),
            "UNI_Std_Uno": float(np.nanmean(u_std_u)),
            "ChronoDistill_Uno": float(np.nanmean(u_dist_u)),
            "UNI_Std_Leak": float(np.nanmean(u_std_l)),
            "ChronoDistill_Leak": float(np.nanmean(u_dist_l)),
        })
        print(f"  Finished {cancer:8s} ({ep}) | N={len(idx):4d} | MM Rand->Unseen: {r_mm_rand['c_pool']:.3f}->{r_mm_grp['c_pool']:.3f} | UNI Std->ChronoDistill: {np.nanmean(u_std_p):.3f}->{np.nanmean(u_dist_p):.3f}")

    df_audit = pd.DataFrame(audit_rows)
    df_bench = pd.DataFrame(bench_rows)
    df_dist = pd.DataFrame(distill_rows)

    df_audit.to_csv(f"{RES_DIR}/step1_audit2_{ep}.csv", index=False)
    df_bench.to_csv(f"{RES_DIR}/step1_bench3_{ep}.csv", index=False)
    df_dist.to_csv(f"{RES_DIR}/step1_distill4_{ep}.csv", index=False)

    print(f"\n--- AUDIT 2 SUMMARY ({ep}, Mean across {len(df_audit)} cancers) ---")
    print(df_audit.round(4).to_string(index=False))
    print(f"  Hospital-ID Only:  Random={df_audit['TSS_Rand'].mean():.4f} | Within-Site={df_audit['TSS_Within'].mean():.4f}")
    print(f"  UNI (WSI):         Random={df_audit['UNI_Rand'].mean():.4f} -> Unseen={df_audit['UNI_Unseen'].mean():.4f} (Drop={df_audit['UNI_Drop'].mean():+.4f})")
    print(f"  GatorTron (Rep):   Random={df_audit['Gator_Rand'].mean():.4f} -> Unseen={df_audit['Gator_Unseen'].mean():.4f} (Drop={df_audit['Gator_Drop'].mean():+.4f})")
    print(f"  MedGemma (Rep):    Random={df_audit['MedG_Rand'].mean():.4f} -> Unseen={df_audit['MedG_Unseen'].mean():.4f} (Drop={df_audit['MedG_Drop'].mean():+.4f})")
    print(f"  SeNMo (Omics):     Random={df_audit['SeNMo_Rand'].mean():.4f} -> Unseen={df_audit['SeNMo_Unseen'].mean():.4f}")
    print(f"  Multimodal Fusion: Random={df_audit['MM_Rand'].mean():.4f} -> Unseen={df_audit['MM_Unseen'].mean():.4f} (Drop={df_audit['MM_Drop'].mean():+.4f})")
    print(f"  Stage+Age Ref:     Unseen={df_audit['StageAge_Unseen'].mean():.4f}")

    print(f"\n--- BENCHMARK 3 SUMMARY ({ep}, Unseen-Hospital SISC-Cox vs Baselines) ---")
    for mod_name, grp in df_bench.groupby("modality"):
        d_pool = grp["SISC_Pool"] - grp["Std_Pool"]
        d_with = grp["SISC_Within"] - grp["Std_Within"]
        d_uno = grp["SISC_Uno"] - grp["Std_Uno"]
        d_leak = grp["SISC_Leak"] - grp["Std_Leak"]
        w_p = stats.wilcoxon(d_pool.dropna()).pvalue if len(d_pool.dropna()) >= 5 else np.nan
        w_l = stats.wilcoxon(d_leak.dropna()).pvalue if len(d_leak.dropna()) >= 5 else np.nan
        print(
            f"  {mod_name:28s} | Pool: Std={grp['Std_Pool'].mean():.4f} IPCW={grp['IPCW_Pool'].mean():.4f} Strat={grp['Strat_Pool'].mean():.4f} SISC={grp['SISC_Pool'].mean():.4f} "
            f"(d={d_pool.mean():+.4f}, win={(d_pool>0).sum()}/{len(grp)}, p={w_p:.4f}) | "
            f"Within: {grp['Std_Within'].mean():.4f}->{grp['SISC_Within'].mean():.4f} | "
            f"Uno: {grp['Std_Uno'].mean():.4f}->{grp['SISC_Uno'].mean():.4f} | "
            f"Leak: {grp['Std_Leak'].mean():.4f}->{grp['SISC_Leak'].mean():.4f} (p={w_l:.4f})"
        )

    print(f"\n--- BENCHMARK 4 SUMMARY ({ep}, ChronoDistill H&E-Only Student vs UNI-Only Baseline) ---")
    print(df_dist.round(4).to_string(index=False))
    d_dist = df_dist["ChronoDistill_Pool"] - df_dist["UNI_Std_Pool"]
    d_dw = df_dist["ChronoDistill_Within"] - df_dist["UNI_Std_Within"]
    d_du = df_dist["ChronoDistill_Uno"] - df_dist["UNI_Std_Uno"]
    p_dist = stats.wilcoxon(d_dist.dropna()).pvalue if len(d_dist.dropna()) >= 5 else np.nan
    # Bootstrap 95% CI on mean gain across cancers
    rng = np.random.default_rng(42)
    boots = [np.mean(rng.choice(d_dist.values, size=len(d_dist), replace=True)) for _ in range(2000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    print(
        f"  UNI-Only (Std) -> ChronoDistill (UNI-Only Test): "
        f"Pool {df_dist['UNI_Std_Pool'].mean():.4f} -> {df_dist['ChronoDistill_Pool'].mean():.4f} "
        f"(Delta={d_dist.mean():+.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], wins={(d_dist>0).sum()}/{len(df_dist)}, Wilcoxon p={p_dist:.4f})"
    )
    print(
        f"  Within-Site: {df_dist['UNI_Std_Within'].mean():.4f} -> {df_dist['ChronoDistill_Within'].mean():.4f} ({d_dw.mean():+.4f}) | "
        f"Uno IPCW: {df_dist['UNI_Std_Uno'].mean():.4f} -> {df_dist['ChronoDistill_Uno'].mean():.4f} ({d_du.mean():+.4f}) | "
        f"Leakage: {df_dist['UNI_Std_Leak'].mean():.4f} -> {df_dist['ChronoDistill_Leak'].mean():.4f}"
    )


def main():
    t0 = time.time()
    meta, embs = load_aligned()
    run_audit1_site_fingerprinting(meta, embs)
    run_audit2_and_benchmark3(meta, embs, ep="OS")
    run_audit2_and_benchmark3(meta, embs, ep="DSS")
    run_audit2_and_benchmark3(meta, embs, ep="PFS")
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

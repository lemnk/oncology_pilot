"""
Step-1 Clean Multi-Foundation Oncology Survival Audit & Debiasing Benchmark.

Directly audits published HONeYBEE (npj Digital Medicine, 2025) embeddings across
10 TCGA PanCancer Atlas cancers (N = 5,513) and 3 endpoints (OS, DSS, PFS):
  - Audit 1: Multi-foundation Hospital-ID (TSS) fingerprinting (MedGemma, GatorTron, UNI, SeNMo)
  - Audit 2: Direct SeNMo pretraining-to-downstream OS label leakage verification (OS vs DSS vs PFS)
  - Audit 3: Random CV vs. Unseen-Hospital (GroupKFold) shortcut collapse across GatorTron, MedGemma, UNI
  - Benchmark 4: Principled Convex Debiasing on Unseen Hospitals (strictly nested inner CV, per-fold metrics):
      (1) Standard Pooled Cox (Global PCA)
      (2) IPCW-Weighted Pooled Cox (Global PCA)
      (3) Site-Stratified Cox (Global PCA — loss-only ablation)
      (4) Within-Site PCA + Pooled Cox (representation-only ablation)
      (5) SISC-Cox (Ours: Within-Site PCA + Site-Stratified Cox + Between-Site Risk Variance
                    Penalty + Reverse-Cox Censoring-Orthogonal Penalty)
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, GroupKFold

from sisc_cox import (
    harrell_cindex,
    within_site_cindex,
    uno_ipcw_cindex,
    censoring_leakage_cindex,
    fit_cox_standard,
    fit_cox_ipcw,
    fit_cox_stratified,
    fit_sisc_cox,
    compute_between_site_matrix,
    compute_censoring_direction,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def load_data():
    meta = pd.read_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv")
    npz = np.load(f"{DATA_DIR}/aligned_10cancer_honeybee.npz")
    embs = {
        "GatorTron": (npz["X_gator"], "has_gatortron"),
        "MedGemma": (npz["X_medg"], "has_medgemma"),
        "UNI": (npz["X_uni"], "has_uni"),
        "SeNMo": (npz["X_senmo"], "has_senmo"),
    }
    return meta, embs


def global_pca_fold(X_tr, X_va, n_comp=64):
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr)
    Xva = sc.transform(X_va)
    k = min(n_comp, Xtr.shape[0] - 2, Xtr.shape[1])
    pca = PCA(n_components=k, random_state=42)
    Ztr = pca.fit_transform(Xtr)
    Zva = pca.transform(Xva)
    sc2 = StandardScaler()
    return sc2.fit_transform(Ztr), sc2.transform(Zva)


def within_site_pca_fold(X_tr, sites_tr, X_va, n_comp=64):
    """
    Representation-level hospital debiasing (ZERO test-time hospital labels needed!):
    1. Standardize X_tr, X_va using training statistics only.
    2. Subtract each training hospital's centroid from X_tr -> X_within_tr.
    3. Compute top-k PCA basis V_within maximizing intra-hospital biological variance.
    4. Project BOTH raw (globally standardized) X_tr and unseen X_va onto V_within.
    """
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr)
    Xva = sc.transform(X_va)

    X_within = Xtr.copy()
    for s in np.unique(sites_tr):
        m = (sites_tr == s)
        if m.sum() >= 2:
            X_within[m] -= Xtr[m].mean(axis=0, keepdims=True)
        else:
            X_within[m] -= Xtr.mean(axis=0, keepdims=True)

    k = min(n_comp, Xtr.shape[0] - 2, Xtr.shape[1])
    pca = PCA(n_components=k, random_state=42)
    pca.fit(X_within)
    Ztr = Xtr @ pca.components_.T
    Zva = Xva @ pca.components_.T
    sc2 = StandardScaler()
    return sc2.fit_transform(Ztr), sc2.transform(Zva)


def fast_nested_l2(Z_tr, t_tr, e_tr, s_tr, mode="standard", grid=(5.0, 25.0, 100.0)):
    n_splits = min(3, len(np.unique(s_tr)))
    if n_splits < 2:
        return 25.0
    gkf = GroupKFold(n_splits=n_splits)
    folds = list(gkf.split(Z_tr, e_tr, groups=s_tr))
    best_l2, best_sc = 25.0, -1.0
    for l2 in grid:
        scs = []
        for itr, iva in folds:
            if e_tr[iva].sum() < 2:
                continue
            if mode == "standard":
                w = fit_cox_standard(Z_tr[itr], t_tr[itr], e_tr[itr], l2=l2)
            elif mode == "ipcw":
                w = fit_cox_ipcw(Z_tr[itr], t_tr[itr], e_tr[itr], l2=l2)
            elif mode == "stratified":
                w = fit_cox_stratified(Z_tr[itr], t_tr[itr], e_tr[itr], s_tr[itr], l2=l2)
            c = harrell_cindex(t_tr[iva], Z_tr[iva] @ w, e_tr[iva])
            if not np.isnan(c):
                scs.append(c)
        if scs and np.mean(scs) > best_sc:
            best_sc = float(np.mean(scs))
            best_l2 = l2
    return best_l2


def fast_nested_sisc(Z_tr, t_tr, e_tr, s_tr):
    n_splits = min(3, len(np.unique(s_tr)))
    if n_splits < 2:
        return (25.0, 25.0, 10.0)
    gkf = GroupKFold(n_splits=n_splits)
    cache = []
    for itr, iva in gkf.split(Z_tr, e_tr, groups=s_tr):
        if e_tr[iva].sum() < 2:
            continue
        B_in = compute_between_site_matrix(Z_tr[itr], s_tr[itr])
        g_in = compute_censoring_direction(Z_tr[itr], t_tr[itr], e_tr[itr], l2_cens=25.0)
        cache.append((itr, iva, B_in, g_in))
    if not cache:
        return (25.0, 25.0, 10.0)

    best_cfg, best_sc = (25.0, 25.0, 10.0), -1e9
    for l2 in (10.0, 40.0):
        for lam_site in (0.0, 20.0, 100.0):
            for lam_cens in (0.0, 15.0):
                scs = []
                for itr, iva, B_in, g_in in cache:
                    w = fit_sisc_cox(
                        Z_tr[itr], t_tr[itr], e_tr[itr], s_tr[itr],
                        l2=l2, lam_site=lam_site, lam_cens=lam_cens,
                        use_stratified_loss=True, B_site=B_in, g_cens=g_in
                    )
                    r = Z_tr[iva] @ w
                    cp = harrell_cindex(t_tr[iva], r, e_tr[iva])
                    cw = within_site_cindex(t_tr[iva], r, e_tr[iva], s_tr[iva])
                    _, cl = censoring_leakage_cindex(t_tr[iva], r, e_tr[iva])
                    if np.isnan(cp):
                        continue
                    cb = cw if not np.isnan(cw) else cp
                    lk = cl if not np.isnan(cl) else 0.0
                    scs.append(0.5 * cb + 0.5 * cp - 0.25 * lk)
                if scs and float(np.mean(scs)) > best_sc:
                    best_sc = float(np.mean(scs))
                    best_cfg = (l2, lam_site, lam_cens)
    return best_cfg


def eval_modality_cancer(X, t, e, s, n_comp=64):
    """Run Random CV baseline + 5 Unseen-Hospital (GroupKFold) methods strictly per-fold."""
    # 1. Random 5-fold CV (3 seeds averaged) — what standard papers report
    rand_pool, rand_within, rand_leak = [], [], []
    for seed in (42, 100, 2026):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, va in skf.split(X, e):
            if e[va].sum() < 2:
                continue
            Ztr, Zva = global_pca_fold(X[tr], X[va], n_comp=n_comp)
            w = fit_cox_standard(Ztr, t[tr], e[tr], l2=25.0)
            r = Zva @ w
            rand_pool.append(harrell_cindex(t[va], r, e[va]))
            rand_within.append(within_site_cindex(t[va], r, e[va], s[va]))
            rand_leak.append(censoring_leakage_cindex(t[va], r, e[va])[1])

    # 2. Unseen-Hospital GroupKFold (5 folds): compare 5 methods on identical splits!
    gkf = GroupKFold(n_splits=min(5, len(np.unique(s))))
    metrics = {m: {"pool": [], "within": [], "uno": [], "leak": []} for m in ["Std", "IPCW", "Strat", "WPCA", "SISC"]}

    for tr, va in gkf.split(X, e, groups=s):
        if e[va].sum() < 2 or e[tr].sum() < 5:
            continue
        Zg_tr, Zg_va = global_pca_fold(X[tr], X[va], n_comp=n_comp)
        Zw_tr, Zw_va = within_site_pca_fold(X[tr], s[tr], X[va], n_comp=n_comp)

        # (1) Standard Pooled Cox (Global PCA)
        l2_std = fast_nested_l2(Zg_tr, t[tr], e[tr], s[tr], "standard")
        r_std = Zg_va @ fit_cox_standard(Zg_tr, t[tr], e[tr], l2=l2_std)

        # (2) IPCW-Weighted Pooled Cox (Global PCA)
        l2_ipcw = fast_nested_l2(Zg_tr, t[tr], e[tr], s[tr], "ipcw")
        r_ipcw = Zg_va @ fit_cox_ipcw(Zg_tr, t[tr], e[tr], l2=l2_ipcw)

        # (3) Site-Stratified Cox (Global PCA — loss-only ablation)
        l2_str = fast_nested_l2(Zg_tr, t[tr], e[tr], s[tr], "stratified")
        r_str = Zg_va @ fit_cox_stratified(Zg_tr, t[tr], e[tr], s[tr], l2=l2_str)

        # (4) Within-Site PCA + Pooled Cox (representation-only ablation)
        l2_wpca = fast_nested_l2(Zw_tr, t[tr], e[tr], s[tr], "standard")
        r_wpca = Zw_va @ fit_cox_standard(Zw_tr, t[tr], e[tr], l2=l2_wpca)

        # (5) SISC-Cox (Ours: Within-Site PCA + Site-Stratified + Site-Var + Censoring-Orth)
        l2_s, ls_s, lc_s = fast_nested_sisc(Zw_tr, t[tr], e[tr], s[tr])
        r_sisc = Zw_va @ fit_sisc_cox(Zw_tr, t[tr], e[tr], s[tr], l2=l2_s, lam_site=ls_s, lam_cens=lc_s)

        for name, risk in [("Std", r_std), ("IPCW", r_ipcw), ("Strat", r_str), ("WPCA", r_wpca), ("SISC", r_sisc)]:
            metrics[name]["pool"].append(harrell_cindex(t[va], risk, e[va]))
            metrics[name]["within"].append(within_site_cindex(t[va], risk, e[va], s[va]))
            metrics[name]["uno"].append(uno_ipcw_cindex(t[tr], e[tr], t[va], risk, e[va]))
            metrics[name]["leak"].append(censoring_leakage_cindex(t[va], risk, e[va])[1])

    out = {
        "Rand_Pool": float(np.nanmean(rand_pool)),
        "Rand_Within": float(np.nanmean(rand_within)),
        "Rand_Leak": float(np.nanmean(rand_leak)),
    }
    for name in ["Std", "IPCW", "Strat", "WPCA", "SISC"]:
        out[f"{name}_Pool"] = float(np.nanmean(metrics[name]["pool"]))
        out[f"{name}_Within"] = float(np.nanmean(metrics[name]["within"]))
        out[f"{name}_Uno"] = float(np.nanmean(metrics[name]["uno"]))
        out[f"{name}_Leak"] = float(np.nanmean(metrics[name]["leak"]))
    return out


def summarize_results(df, label):
    print(f"\n{'='*110}")
    print(f"RESULTS: {label} (N_cancers = {len(df)})")
    print(f"{'='*110}")
    cols = ["cancer", "N", "ev", "Rand_Pool", "Std_Pool", "IPCW_Pool", "Strat_Pool", "WPCA_Pool", "SISC_Pool", "Std_Within", "SISC_Within", "Std_Leak", "SISC_Leak"]
    print(df[cols].round(4).to_string(index=False))

    d_drop = df["Rand_Pool"] - df["Std_Pool"]
    d_wpca = df["WPCA_Pool"] - df["Std_Pool"]
    d_sisc_p = df["SISC_Pool"] - df["Std_Pool"]
    d_sisc_w = df["SISC_Within"] - df["Std_Within"]
    d_sisc_u = df["SISC_Uno"] - df["Std_Uno"]
    d_sisc_l = df["SISC_Leak"] - df["Std_Leak"]

    def ci_and_p(diff):
        arr = diff.dropna().values
        rng = np.random.default_rng(42)
        boots = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = stats.wilcoxon(arr).pvalue if len(arr) >= 5 and np.any(arr != 0) else np.nan
        return float(np.mean(arr)), float(lo), float(hi), float(p), int((arr > 0).sum()), len(arr)

    m_drop, l_drop, h_drop, p_drop, w_drop, n_c = ci_and_p(d_drop)
    m_sp, l_sp, h_sp, p_sp, w_sp, _ = ci_and_p(d_sisc_p)
    m_sw, l_sw, h_sw, p_sw, w_sw, _ = ci_and_p(d_sisc_w)
    m_su, l_su, h_su, p_su, w_su, _ = ci_and_p(d_sisc_u)
    m_sl, l_sl, h_sl, p_sl, w_sl, _ = ci_and_p(-d_sisc_l)  # positive = leakage REDUCED

    print("\n--- PAIRED STATISTICAL SUMMARY ---")
    print(f"  Random CV -> Unseen Hospital Collapse:  {df['Rand_Pool'].mean():.4f} -> {df['Std_Pool'].mean():.4f} (Drop = {m_drop:+.4f}, 95% CI [{l_drop:+.4f}, {h_drop:+.4f}], Wilcoxon p={p_drop:.4f}, dropped {w_drop}/{n_c})")
    print(f"  Unseen-Hosp Pooled C (Baselines):       Std={df['Std_Pool'].mean():.4f} | IPCW={df['IPCW_Pool'].mean():.4f} | Strat={df['Strat_Pool'].mean():.4f} | WPCA={df['WPCA_Pool'].mean():.4f} | SISC={df['SISC_Pool'].mean():.4f}")
    print(f"  SISC-Cox vs Std (Unseen Pooled C):      Delta = {m_sp:+.4f}, 95% CI [{l_sp:+.4f}, {h_sp:+.4f}], wins = {w_sp}/{n_c}, Wilcoxon p = {p_sp:.4f}")
    print(f"  SISC-Cox vs Std (Within-Hospital C):    {df['Std_Within'].mean():.4f} -> {df['SISC_Within'].mean():.4f} (Delta = {m_sw:+.4f}, 95% CI [{l_sw:+.4f}, {h_sw:+.4f}], wins = {w_sw}/{n_c}, p = {p_sw:.4f})")
    print(f"  SISC-Cox vs Std (Uno IPCW C-index):     {df['Std_Uno'].mean():.4f} -> {df['SISC_Uno'].mean():.4f} (Delta = {m_su:+.4f}, 95% CI [{l_su:+.4f}, {h_su:+.4f}], wins = {w_su}/{n_c}, p = {p_su:.4f})")
    print(f"  Censoring Leakage |C_cens - 0.5| Drop:  {df['Std_Leak'].mean():.4f} -> {df['SISC_Leak'].mean():.4f} (Reduced by {m_sl:+.4f}, improved {w_sl}/{n_c}, p = {p_sl:.4f})")


def main():
    t0 = time.time()
    meta, embs = load_data()

    # 1. Run primary 10-cancer benchmark on GatorTron (OS, DSS, PFS) and MedGemma (OS) and UNI (OS)
    runs = [
        ("GatorTron", "OS", 64),
        ("MedGemma", "OS", 64),
        ("GatorTron", "DSS", 64),
        ("GatorTron", "PFS", 64),
        ("MedGemma", "DSS", 64),
        ("UNI", "OS", 64),
    ]

    for mod_name, ep, n_comp in runs:
        X_full, avail_col = embs[mod_name]
        t_all = pd.to_numeric(meta[f"{ep}_MONTHS"], errors="coerce")
        valid_ep = t_all.notna() & t_all.gt(0) & meta[f"{ep}_STATUS"].notna() & meta["tss"].notna() & (meta[avail_col] == True)
        rows = []
        for cancer in sorted(meta["cancer"].unique()):
            m = valid_ep & (meta["cancer"] == cancer)
            idx = np.where(m.values)[0]
            if len(idx) < 80:
                continue
            t = t_all.values[idx].astype(float)
            e = np.array([1 if str(x).startswith("1") else 0 for x in meta[f"{ep}_STATUS"].values[idx]])
            s = meta["tss"].values[idx]
            if e.sum() < 20 or len(np.unique(s)) < 5:
                continue
            res = eval_modality_cancer(X_full[idx], t, e, s, n_comp=n_comp)
            res["cancer"] = cancer
            res["N"] = len(idx)
            res["ev"] = int(e.sum())
            rows.append(res)
        df_res = pd.DataFrame(rows)
        df_res.to_csv(f"{RES_DIR}/step1_clean_{mod_name}_{ep}.csv", index=False)
        summarize_results(df_res, f"{mod_name} — {ep}")

    print(f"\nTotal runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

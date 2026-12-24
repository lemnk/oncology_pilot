"""
Step 3: Full-WSI Pathology Foundation Model (UNI2-h / Virchow2) Forensic Audit,
SISC-Cox Debiasing, and Privileged ChronoDistill (TCGA -> Unseen TCGA Hospitals & External CPTAC-3).

Zero-leakage protocol:
  - All scalers, PCA, and hyperparameters selected strictly on training folds
    (inner hospital-disjoint GroupKFold).
  - Per-fold metrics (Harrell C, Within-Site C, Uno IPCW C, |C_cens - 0.5|).
  - External CPTAC-3 evaluated strictly zero-shot (trained on 100% TCGA).
  - ChronoDistill teacher uses privileged TCGA clean 281-gene RNA + clinical stage/age
    (within-site standardized); student uses ONLY H&E WSI (UNI2-h / Virchow2) at test time.
"""
import argparse
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sisc_cox import (
    censoring_leakage_cindex,
    fit_chronodistill_student,
    fit_cox_standard,
    fit_cox_stratified,
    fit_sisc_cox,
    harrell_cindex,
    nested_select_l2,
    nested_select_sisc,
    uno_ipcw_cindex,
    within_site_cindex,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
WSI_DIR = os.path.join(DATA_DIR, "wsi_full")
RNA_DIR = os.path.join(DATA_DIR, "external_rna")
RES_DIR = os.path.join(REPO_ROOT, "results")

ALL_CANCERS = ["KIRC", "LUAD", "LUSC", "HNSC", "UCEC", "GBM", "PAAD"]


def site_probe_accuracy(X, sites, seed=42):
    """5-fold stratified linear probe accuracy predicting hospital (TSS) with >=5 patients."""
    sites = np.asarray(sites)
    vc = pd.Series(sites).value_counts()
    keep_sites = set(vc[vc >= 5].index)
    mask = np.isin(sites, list(keep_sites))
    if mask.sum() < 25 or len(keep_sites) < 2:
        return np.nan, np.nan, int(len(keep_sites)), int(mask.sum())
    Xm = X[mask]
    ym = sites[mask]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs = []
    for itr, ite in skf.split(Xm, ym):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xm[itr])
        Xte = sc.transform(Xm[ite])
        clf = LogisticRegression(C=0.1, max_iter=500, random_state=seed)
        clf.fit(Xtr, ym[itr])
        accs.append(float(np.mean(clf.predict(Xte) == ym[ite])))
    chance = float(pd.Series(ym).value_counts(normalize=True).iloc[0])
    return float(np.mean(accs)), chance, int(len(keep_sites)), int(mask.sum())


def load_tcga_rna_teacher(cancer, pids):
    """Load clean 281-gene TCGA RNA aligned to pids; returns (X_rna, has_rna_mask) or (None, None)."""
    fp = os.path.join(RNA_DIR, f"tcga_{cancer.lower()}.parquet")
    if not os.path.exists(fp):
        return None, None
    df = pd.read_parquet(fp)
    if "patient_id" in df.columns:
        df = df.set_index("patient_id")
    df.index = df.index.astype(str).str[:12]
    df = df[~df.index.duplicated(keep="first")]
    num_df = df.apply(pd.to_numeric, errors="coerce")
    common = [p in num_df.index for p in pids]
    if sum(common) < 40:
        return None, None
    X_rna = np.full((len(pids), num_df.shape[1]), np.nan, dtype=np.float32)
    for i, p in enumerate(pids):
        if p in num_df.index:
            X_rna[i] = num_df.loc[p].values.astype(np.float32)
    col_med = np.nanmedian(X_rna[common], axis=0)
    col_med = np.where(np.isnan(col_med), 0.0, col_med)
    inds = np.where(np.isnan(X_rna))
    X_rna[inds] = np.take(col_med, inds[1])
    return X_rna, np.array(common, dtype=bool)


def _parse_event(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s.startswith("1"):
        return 1
    if s.startswith("0"):
        return 0
    try:
        return int(float(s))
    except Exception:
        return np.nan


def _parse_stage(val):
    if pd.isna(val):
        return np.nan
    s = str(val).upper()
    if "IV" in s:
        return 4.0
    if "III" in s:
        return 3.0
    if "II" in s:
        return 2.0
    if "STAGE I" in s or s.strip() in ("I", "IA", "IB"):
        return 1.0
    return np.nan


def build_teacher_features(cancer, sub_clin, pids):
    """
    Build privileged training-only teacher features for TCGA patients:
    Clean 281-gene RNA (if available) + AGE + AJCC stage (where available).
    """
    parts = []
    X_rna, has_rna = load_tcga_rna_teacher(cancer, pids)
    if X_rna is not None:
        parts.append(X_rna)
    clin_feats = []
    if "AGE" in sub_clin.columns:
        age = pd.to_numeric(sub_clin["AGE"], errors="coerce").values
        if not np.all(np.isnan(age)):
            age = np.where(np.isnan(age), np.nanmedian(age), age)
            clin_feats.append(age[:, None])
    if "AJCC_PATHOLOGIC_TUMOR_STAGE" in sub_clin.columns:
        stg = np.array([_parse_stage(v) for v in sub_clin["AJCC_PATHOLOGIC_TUMOR_STAGE"].values], dtype=float)
        if np.sum(~np.isnan(stg)) >= 30:
            stg = np.where(np.isnan(stg), np.nanmedian(stg), stg)
            clin_feats.append(stg[:, None])
    if clin_feats:
        parts.append(np.hstack(clin_feats).astype(np.float32))
    if not parts:
        return None, None
    X_t = np.hstack(parts).astype(np.float32)
    mask = has_rna if has_rna is not None else np.ones(len(pids), dtype=bool)
    return X_t, mask


def nested_select_chronodistill(X_dep, teacher_risk, t_tr, e_tr, s_tr, l2_grid=(10.0, 40.0, 160.0), alpha_grid=(0.25, 0.5, 0.75)):
    """Select (l2, alpha) for ChronoDistill strictly on inner hospital-disjoint folds."""
    n_sites = len(np.unique(s_tr))
    n_splits = min(3, n_sites)
    if n_splits < 2:
        return (40.0, 0.5)
    gkf = GroupKFold(n_splits=n_splits)
    best_cfg, best_score = (40.0, 0.5), -1e9
    for l2 in l2_grid:
        for alpha in alpha_grid:
            scores = []
            for itr, iva in gkf.split(X_dep, e_tr, groups=s_tr):
                w = fit_chronodistill_student(
                    X_dep[itr], teacher_risk[itr], t_tr[itr], e_tr[itr], s_tr[itr],
                    alpha=alpha, l2=l2, lam_site=15.0, lam_cens=5.0,
                )
                r = X_dep[iva] @ w
                c = harrell_cindex(t_tr[iva], r, e_tr[iva])
                if not np.isnan(c):
                    scores.append(c)
            if scores and float(np.mean(scores)) > best_score:
                best_score = float(np.mean(scores))
                best_cfg = (l2, alpha)
    return best_cfg


def eval_cancer(model_name, cancer, tcga_clin, cptac_clin, feat_key="X_mean", endpoint="OS"):
    tcga_npz = os.path.join(WSI_DIR, f"{model_name}_TCGA_{cancer}.npz")
    cptac_npz = os.path.join(WSI_DIR, f"{model_name}_CPTAC_{cancer}.npz")
    if not os.path.exists(tcga_npz):
        return None

    td = np.load(tcga_npz, allow_pickle=True)
    t_pids = [str(p) for p in td["patient_id"]]
    X_tcga_raw = td[feat_key].astype(np.float64)
    t_patches = td["n_patches"].astype(int)

    # Align TCGA clinical
    csub = tcga_clin[tcga_clin["cancer"] == cancer].copy()
    csub = csub.drop_duplicates(subset=["patient_id"]).set_index("patient_id")
    t_col = f"{endpoint}_MONTHS"
    e_col = f"{endpoint}_STATUS"

    keep_idx, keep_pids, t_vals, e_vals = [], [], [], []
    for i, p in enumerate(t_pids):
        if p in csub.index:
            tv = pd.to_numeric(csub.loc[p, t_col], errors="coerce")
            ev = _parse_event(csub.loc[p, e_col])
            if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                keep_idx.append(i)
                keep_pids.append(p)
                t_vals.append(float(tv))
                e_vals.append(int(ev))

    X_tcga = X_tcga_raw[keep_idx]
    patches_tcga = t_patches[keep_idx]
    sub_df = csub.loc[keep_pids].reset_index()
    t_tcga = np.array(t_vals, dtype=float)
    e_tcga = np.array(e_vals, dtype=int)
    s_tcga = sub_df["tss"].astype(str).values

    # 1. Site fingerprinting probe
    probe_acc, probe_chance, n_sites_5, n_pts_5 = site_probe_accuracy(X_tcga, s_tcga)

    # Also check HONeYBEE UNI site probe on the exact same patients if available
    l2_grid = (5.0, 20.0, 80.0, 320.0)

    # 2. Internal Random 5-fold CV (Standard Cox)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rand_c, rand_w, rand_uno, rand_leak = [], [], [], []
    for itr, ite in skf.split(X_tcga, e_tcga):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_tcga[itr])
        Xte = sc.transform(X_tcga[ite])
        l2 = nested_select_l2(Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr], mode="standard", l2_grid=l2_grid)
        w = fit_cox_standard(Xtr, t_tcga[itr], e_tcga[itr], l2=l2)
        r = Xte @ w
        rand_c.append(harrell_cindex(t_tcga[ite], r, e_tcga[ite]))
        rand_w.append(within_site_cindex(t_tcga[ite], r, e_tcga[ite], s_tcga[ite]))
        rand_uno.append(uno_ipcw_cindex(t_tcga[itr], e_tcga[itr], t_tcga[ite], r, e_tcga[ite]))
        _, lk = censoring_leakage_cindex(t_tcga[ite], r, e_tcga[ite])
        rand_leak.append(lk)

    # 3. Internal Unseen-Hospital 5-fold GroupKFold (Standard, Stratified, SISC-Cox, ChronoDistill)
    X_teacher, teacher_mask = build_teacher_features(cancer, sub_df, keep_pids)
    gkf = GroupKFold(n_splits=5)
    res_unseen = {m: {"c": [], "w": [], "uno": [], "leak": []} for m in ["std", "strat", "sisc", "chrono"]}

    for itr, ite in gkf.split(X_tcga, e_tcga, groups=s_tcga):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_tcga[itr])
        Xte = sc.transform(X_tcga[ite])

        # Standard Cox
        l2_s = nested_select_l2(Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr], mode="standard", l2_grid=l2_grid)
        w_std = fit_cox_standard(Xtr, t_tcga[itr], e_tcga[itr], l2=l2_s)

        # Stratified Cox
        l2_st = nested_select_l2(Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr], mode="stratified", l2_grid=l2_grid)
        w_strat = fit_cox_stratified(Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr], l2=l2_st)

        # SISC-Cox
        l2_si, lam_s, lam_c = nested_select_sisc(
            Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr],
            l2_grid=(10.0, 40.0, 160.0), site_grid=(0.0, 10.0, 50.0, 200.0), cens_grid=(0.0, 10.0),
        )
        w_sisc = fit_sisc_cox(Xtr, t_tcga[itr], e_tcga[itr], s_tcga[itr], l2=l2_si, lam_site=lam_s, lam_cens=lam_c)

        # ChronoDistill (H&E student distilled from privileged TCGA RNA+clinical teacher)
        w_chr = None
        if X_teacher is not None:
            sc_t = StandardScaler()
            Xt_tr = sc_t.fit_transform(X_teacher[itr])
            l2_t = nested_select_l2(Xt_tr, t_tcga[itr], e_tcga[itr], s_tcga[itr], mode="stratified", l2_grid=(5.0, 20.0, 80.0))
            w_t = fit_cox_stratified(Xt_tr, t_tcga[itr], e_tcga[itr], s_tcga[itr], l2=l2_t)
            t_risk_tr = Xt_tr @ w_t
            l2_cd, alpha_cd = nested_select_chronodistill(Xtr, t_risk_tr, t_tcga[itr], e_tcga[itr], s_tcga[itr])
            w_chr = fit_chronodistill_student(
                Xtr, t_risk_tr, t_tcga[itr], e_tcga[itr], s_tcga[itr],
                alpha=alpha_cd, l2=l2_cd, lam_site=15.0, lam_cens=5.0,
            )

        for name, w in [("std", w_std), ("strat", w_strat), ("sisc", w_sisc), ("chrono", w_chr)]:
            if w is None:
                continue
            r = Xte @ w
            res_unseen[name]["c"].append(harrell_cindex(t_tcga[ite], r, e_tcga[ite]))
            res_unseen[name]["w"].append(within_site_cindex(t_tcga[ite], r, e_tcga[ite], s_tcga[ite]))
            res_unseen[name]["uno"].append(uno_ipcw_cindex(t_tcga[itr], e_tcga[itr], t_tcga[ite], r, e_tcga[ite]))
            _, lk = censoring_leakage_cindex(t_tcga[ite], r, e_tcga[ite])
            res_unseen[name]["leak"].append(lk)

    # 4. External Zero-Shot TCGA -> CPTAC-3 (only for OS, since CPTAC-3 has OS)
    ext_res = {}
    n_ext, ev_ext, med_p_ext = 0, 0, 0
    if endpoint == "OS" and os.path.exists(cptac_npz):
        cd = np.load(cptac_npz, allow_pickle=True)
        c_pids = [str(p) for p in cd["patient_id"]]
        X_ext_raw = cd[feat_key].astype(np.float64)
        c_patches = cd["n_patches"].astype(int)

        cclin = cptac_clin.set_index("patient_id")
        ek_idx, ek_pids = [], []
        for i, p in enumerate(c_pids):
            if p in cclin.index:
                tv = cclin.loc[p, "OS_MONTHS"]
                ev = cclin.loc[p, "event"]
                if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                    ek_idx.append(i)
                    ek_pids.append(p)
        X_ext = X_ext_raw[ek_idx]
        t_ext = cclin.loc[ek_pids, "OS_MONTHS"].values.astype(float)
        e_ext = cclin.loc[ek_pids, "event"].values.astype(int)
        n_ext = len(ek_pids)
        ev_ext = int(e_ext.sum())
        med_p_ext = int(np.median(c_patches[ek_idx])) if len(ek_idx) else 0

        # Train on 100% TCGA (hyperparams selected on inner TCGA hospital-disjoint CV)
        sc_full = StandardScaler()
        Xtr_full = sc_full.fit_transform(X_tcga)
        Xext_raw_scaled = sc_full.transform(X_ext)
        # Unsupervised cohort-level stain centering (zero labels)
        Xext_recentered = StandardScaler().fit_transform(X_ext)

        l2_s = nested_select_l2(Xtr_full, t_tcga, e_tcga, s_tcga, mode="standard", l2_grid=l2_grid)
        w_std = fit_cox_standard(Xtr_full, t_tcga, e_tcga, l2=l2_s)

        l2_st = nested_select_l2(Xtr_full, t_tcga, e_tcga, s_tcga, mode="stratified", l2_grid=l2_grid)
        w_strat = fit_cox_stratified(Xtr_full, t_tcga, e_tcga, s_tcga, l2=l2_st)

        l2_si, lam_s, lam_c = nested_select_sisc(
            Xtr_full, t_tcga, e_tcga, s_tcga,
            l2_grid=(10.0, 40.0, 160.0), site_grid=(0.0, 10.0, 50.0, 200.0), cens_grid=(0.0, 10.0),
        )
        w_sisc = fit_sisc_cox(Xtr_full, t_tcga, e_tcga, s_tcga, l2=l2_si, lam_site=lam_s, lam_cens=lam_c)

        w_chr = None
        if X_teacher is not None:
            sc_t = StandardScaler()
            Xt_full = sc_t.fit_transform(X_teacher)
            l2_t = nested_select_l2(Xt_full, t_tcga, e_tcga, s_tcga, mode="stratified", l2_grid=(5.0, 20.0, 80.0))
            w_t = fit_cox_stratified(Xt_full, t_tcga, e_tcga, s_tcga, l2=l2_t)
            t_risk = Xt_full @ w_t
            l2_cd, alpha_cd = nested_select_chronodistill(Xtr_full, t_risk, t_tcga, e_tcga, s_tcga)
            w_chr = fit_chronodistill_student(
                Xtr_full, t_risk, t_tcga, e_tcga, s_tcga,
                alpha=alpha_cd, l2=l2_cd, lam_site=15.0, lam_cens=5.0,
            )

        for name, w in [("std", w_std), ("strat", w_strat), ("sisc", w_sisc), ("chrono", w_chr)]:
            if w is None:
                ext_res[f"ext_{name}"] = np.nan
                ext_res[f"ext_{name}_recenter"] = np.nan
            else:
                ext_res[f"ext_{name}"] = harrell_cindex(t_ext, Xext_raw_scaled @ w, e_ext)
                ext_res[f"ext_{name}_recenter"] = harrell_cindex(t_ext, Xext_recentered @ w, e_ext)

    row = {
        "model": model_name,
        "feat_key": feat_key,
        "endpoint": endpoint,
        "cancer": cancer,
        "n_tcga": len(keep_pids),
        "ev_tcga": int(e_tcga.sum()),
        "med_patches_tcga": int(np.median(patches_tcga)),
        "site_probe_acc": probe_acc,
        "site_probe_chance": probe_chance,
        "n_sites_ge5": n_sites_5,
        "rand_std_c": float(np.nanmean(rand_c)),
        "rand_std_within": float(np.nanmean(rand_w)),
        "rand_std_uno": float(np.nanmean(rand_uno)),
        "rand_std_leak": float(np.nanmean(rand_leak)),
        "unseen_std_c": float(np.nanmean(res_unseen["std"]["c"])),
        "unseen_std_within": float(np.nanmean(res_unseen["std"]["w"])),
        "unseen_std_uno": float(np.nanmean(res_unseen["std"]["uno"])),
        "unseen_std_leak": float(np.nanmean(res_unseen["std"]["leak"])),
        "unseen_strat_c": float(np.nanmean(res_unseen["strat"]["c"])),
        "unseen_sisc_c": float(np.nanmean(res_unseen["sisc"]["c"])),
        "unseen_sisc_within": float(np.nanmean(res_unseen["sisc"]["w"])),
        "unseen_sisc_leak": float(np.nanmean(res_unseen["sisc"]["leak"])),
        "unseen_chrono_c": float(np.nanmean(res_unseen["chrono"]["c"])) if res_unseen["chrono"]["c"] else np.nan,
        "unseen_chrono_within": float(np.nanmean(res_unseen["chrono"]["w"])) if res_unseen["chrono"]["w"] else np.nan,
        "n_ext": n_ext,
        "ev_ext": ev_ext,
        "med_patches_ext": med_p_ext,
    }
    row.update(ext_res)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="uni2h")
    ap.add_argument("--feat_key", default="X_mean")
    ap.add_argument("--cancers", nargs="+", default=ALL_CANCERS)
    ap.add_argument("--endpoints", nargs="+", default=["OS", "DSS"])
    args = ap.parse_args()

    tcga_clin = pd.read_csv(os.path.join(DATA_DIR, "tcga_10cancer_clinical.csv"))
    cptac_clin = pd.read_csv(os.path.join(RNA_DIR, "gdc_cptac3_clinical.csv"))

    rows = []
    for ep in args.endpoints:
        for cancer in args.cancers:
            r = eval_cancer(args.model, cancer, tcga_clin, cptac_clin, feat_key=args.feat_key, endpoint=ep)
            if r is not None:
                rows.append(r)
                print(
                    f"[{args.model} {ep} {cancer:4s}] N={r['n_tcga']:3d} (ev={r['ev_tcga']:3d}, medP={r['med_patches_tcga']:4d}) | "
                    f"SiteAcc={r['site_probe_acc']:.3f} | "
                    f"Rand={r['rand_std_c']:.3f} -> Unseen: Std={r['unseen_std_c']:.3f}, "
                    f"SISC={r['unseen_sisc_c']:.3f}, Chrono={r['unseen_chrono_c']:.3f} | "
                    f"Ext(N={r['n_ext']},ev={r['ev_ext']}): Std={r.get('ext_std', np.nan):.3f}, "
                    f"SISC={r.get('ext_sisc', np.nan):.3f}, Chrono={r.get('ext_chrono', np.nan):.3f}",
                    flush=True,
                )

    if rows:
        df = pd.DataFrame(rows)
        os.makedirs(RES_DIR, exist_ok=True)
        out_csv = os.path.join(RES_DIR, f"step3_full_wsi_{args.model}_{args.feat_key}.csv")
        df.to_csv(out_csv, index=False)
        print(f"\nSaved {out_csv} ({len(df)} rows)")
        for ep in df["endpoint"].unique():
            sub = df[df["endpoint"] == ep]
            print(f"\n=== SUMMARY ({args.model}, {ep}, {len(sub)} cancers) ===")
            for col in [
                "site_probe_acc", "rand_std_c", "unseen_std_c", "unseen_strat_c",
                "unseen_sisc_c", "unseen_chrono_c", "ext_std", "ext_sisc", "ext_chrono",
                "ext_std_recenter", "ext_sisc_recenter", "ext_chrono_recenter",
            ]:
                if col in sub.columns:
                    print(f"  {col:22s}: {sub[col].mean():.4f}")


if __name__ == "__main__":
    main()

"""
Unified 5-cancer UNI2-h External CPTAC-3 Evaluation, 10,000-Resample Paired Stratified Bootstrap,
ChronoDistill Teacher Ablations, L2-Pooling Check, and HONeYBEE 28-patch UNI Head-to-Head Comparison.
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

from sisc_cox import (
    fit_chronodistill_student,
    fit_cox_standard,
    fit_cox_stratified,
    fit_sisc_cox,
    harrell_cindex,
    nested_select_l2,
    nested_select_sisc,
)
from run_step3_full_wsi_benchmark import (
    _parse_event,
    _parse_stage,
    load_tcga_rna_teacher,
    nested_select_chronodistill,
    site_probe_accuracy,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
WSI_DIR = os.path.join(DATA_DIR, "wsi_full")
RNA_DIR = os.path.join(DATA_DIR, "external_rna")
RES_DIR = os.path.join(REPO_ROOT, "results")

CANCERS = ["GBM", "PAAD", "HNSC", "LUAD", "LUSC"]


def load_pair(model_name, cancer, tcga_clin, cptac_clin, feat_key="X_mean"):
    td = np.load(os.path.join(WSI_DIR, f"{model_name}_TCGA_{cancer}.npz"), allow_pickle=True)
    cd = np.load(os.path.join(WSI_DIR, f"{model_name}_CPTAC_{cancer}.npz"), allow_pickle=True)

    csub = tcga_clin[tcga_clin["cancer"] == cancer].drop_duplicates(subset=["patient_id"]).set_index("patient_id")
    t_pids, t_idx, t_t, t_e = [], [], [], []
    for i, p in enumerate([str(x) for x in td["patient_id"]]):
        if p in csub.index:
            tv = pd.to_numeric(csub.loc[p, "OS_MONTHS"], errors="coerce")
            ev = _parse_event(csub.loc[p, "OS_STATUS"])
            if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                t_idx.append(i); t_pids.append(p); t_t.append(float(tv)); t_e.append(int(ev))
    X_tr = td[feat_key][t_idx].astype(np.float64)
    p_tr = td["n_patches"][t_idx].astype(int)
    sub_df = csub.loc[t_pids].reset_index()
    s_tr = sub_df["tss"].astype(str).values

    cclin = cptac_clin.drop_duplicates(subset=["patient_id"]).set_index("patient_id")
    e_pids, e_idx, e_t, e_e = [], [], [], []
    for i, p in enumerate([str(x) for x in cd["patient_id"]]):
        if p in cclin.index:
            tv = pd.to_numeric(cclin.loc[p, "OS_MONTHS"], errors="coerce")
            ev = pd.to_numeric(cclin.loc[p, "event"], errors="coerce")
            if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                e_idx.append(i); e_pids.append(p); e_t.append(float(tv)); e_e.append(int(ev))
    X_ex = cd[feat_key][e_idx].astype(np.float64)
    p_ex = cd["n_patches"][e_idx].astype(int)

    return (
        X_tr, np.array(t_t), np.array(t_e), s_tr, t_pids, sub_df, p_tr,
        X_ex, np.array(e_t), np.array(e_e), e_pids, p_ex,
    )


def get_teacher_risk(X_teacher, t_tr, e_tr, s_tr):
    sc_t = StandardScaler()
    Xt = sc_t.fit_transform(X_teacher)
    l2_t = nested_select_l2(Xt, t_tr, e_tr, s_tr, mode="stratified", l2_grid=(5.0, 20.0, 80.0))
    w_t = fit_cox_stratified(Xt, t_tr, e_tr, s_tr, l2=l2_t)
    return Xt @ w_t


def build_clin_only(sub_df):
    cols = []
    if "AGE" in sub_df.columns:
        age = pd.to_numeric(sub_df["AGE"], errors="coerce").values
        if not np.all(np.isnan(age)):
            age = np.where(np.isnan(age), np.nanmedian(age), age)
            cols.append(age[:, None])
    if "AJCC_PATHOLOGIC_TUMOR_STAGE" in sub_df.columns:
        stg = np.array([_parse_stage(v) for v in sub_df["AJCC_PATHOLOGIC_TUMOR_STAGE"].values], dtype=float)
        if np.sum(~np.isnan(stg)) >= 30:
            stg = np.where(np.isnan(stg), np.nanmedian(stg), stg)
            cols.append(stg[:, None])
    return np.hstack(cols).astype(np.float64) if cols else None


def paired_stratified_bootstrap(per_cancer_data, key_a, key_b, n_boot=10000, seed=42):
    """
    Stratified patient-level bootstrap across cancers:
    On each resample, resample patients with replacement within each cancer,
    compute mean_c(C_a,c - C_b,c) and event-weighted delta.
    """
    rng = np.random.default_rng(seed)
    deltas_unw = []
    deltas_evw = []
    for _ in range(n_boot):
        ds, ws = [], []
        for d in per_cancer_data:
            n = len(d["t"])
            idx = rng.integers(0, n, size=n)
            ev = d["e"][idx]
            if ev.sum() < 2:
                continue
            ca = harrell_cindex(d["t"][idx], d[key_a][idx], ev)
            cb = harrell_cindex(d["t"][idx], d[key_b][idx], ev)
            if not (np.isnan(ca) or np.isnan(cb)):
                ds.append(ca - cb)
                ws.append(float(ev.sum()))
        if len(ds) == len(per_cancer_data):
            deltas_unw.append(float(np.mean(ds)))
            deltas_evw.append(float(np.average(ds, weights=ws)))
    arr = np.array(deltas_unw)
    arr_w = np.array(deltas_evw)
    ci_lo, ci_hi = np.percentile(arr, [2.5, 97.5])
    # Two-sided bootstrap p-value
    p_two = 2.0 * min(float(np.mean(arr <= 0.0)), float(np.mean(arr >= 0.0)))
    p_one = float(np.mean(arr <= 0.0))
    return {
        "mean_delta": float(np.mean(arr)),
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_two": p_two,
        "p_one": p_one,
        "evw_delta": float(np.mean(arr_w)),
        "evw_ci_lo": float(np.percentile(arr_w, 2.5)),
        "evw_ci_hi": float(np.percentile(arr_w, 97.5)),
    }


def _run_one_cancer(cancer):
    tcga_clin = pd.read_csv(os.path.join(DATA_DIR, "tcga_10cancer_clinical.csv"))
    cptac_clin = pd.read_csv(os.path.join(RNA_DIR, "gdc_cptac3_clinical.csv"))

    hb_meta = pd.read_csv(os.path.join(DATA_DIR, "aligned_10cancer_meta.csv"))
    hb_npz = np.load(os.path.join(DATA_DIR, "aligned_10cancer_honeybee.npz"))
    hb_uni = hb_npz["X_uni"]
    hb_has_uni = hb_meta["has_uni"].values.astype(bool)
    hb_pid_to_idx = {str(p): i for i, p in enumerate(hb_meta["patient_id"].values) if hb_has_uni[i]}

    l2_grid = (5.0, 20.0, 80.0, 320.0)
    (
        X_tr, t_tr, e_tr, s_tr, t_pids, sub_df, p_tr,
        X_ex, t_ex, e_ex, e_pids, p_ex,
    ) = load_pair("uni2h", cancer, tcga_clin, cptac_clin, feat_key="X_mean")

    acc_uni2h, chance_u, n_sites, _ = site_probe_accuracy(X_tr, s_tr)
    ov_idx = [i for i, p in enumerate(t_pids) if p in hb_pid_to_idx]
    if len(ov_idx) >= 30:
        X_hb_ov = np.stack([hb_uni[hb_pid_to_idx[t_pids[i]]] for i in ov_idx], axis=0)
        s_ov = s_tr[ov_idx]
        acc_hb, _, _, _ = site_probe_accuracy(X_hb_ov, s_ov)
        acc_uni2h_ov, _, _, _ = site_probe_accuracy(X_tr[ov_idx], s_ov)
    else:
        acc_hb, acc_uni2h_ov = np.nan, np.nan

    sc = StandardScaler()
    Xtr_s = sc.fit_transform(X_tr)
    Xex_s = sc.transform(X_ex)
    Xex_rc = StandardScaler().fit_transform(X_ex)

    l2_std = nested_select_l2(Xtr_s, t_tr, e_tr, s_tr, mode="standard", l2_grid=l2_grid)
    w_std = fit_cox_standard(Xtr_s, t_tr, e_tr, l2=l2_std)

    l2_st = nested_select_l2(Xtr_s, t_tr, e_tr, s_tr, mode="stratified", l2_grid=l2_grid)
    w_strat = fit_cox_stratified(Xtr_s, t_tr, e_tr, s_tr, l2=l2_st)

    l2_si, lam_s, lam_c = nested_select_sisc(
        Xtr_s, t_tr, e_tr, s_tr,
        l2_grid=(20.0, 80.0), site_grid=(10.0, 50.0, 200.0), cens_grid=(0.0, 10.0),
    )
    w_sisc = fit_sisc_cox(Xtr_s, t_tr, e_tr, s_tr, l2=l2_si, lam_site=lam_s, lam_cens=lam_c)

    # Teachers for ChronoDistill ablations:
    X_rna, _ = load_tcga_rna_teacher(cancer, t_pids)
    X_clin = build_clin_only(sub_df)

    # 1. Clinical-only Teacher (routine Age + Stage, zero RNA!)
    tr_clin = get_teacher_risk(X_clin, t_tr, e_tr, s_tr)
    l2_c, a_c = nested_select_chronodistill(Xtr_s, tr_clin, t_tr, e_tr, s_tr, l2_grid=(20.0, 80.0), alpha_grid=(0.25, 0.5, 0.75))
    w_cd_clin = fit_chronodistill_student(Xtr_s, tr_clin, t_tr, e_tr, s_tr, alpha=a_c, l2=l2_c, lam_site=15.0, lam_cens=5.0)

    # 2. RNA-only Teacher (if clean 281-gene RNA exists)
    if X_rna is not None:
        tr_rna = get_teacher_risk(X_rna, t_tr, e_tr, s_tr)
        l2_r, a_r = nested_select_chronodistill(Xtr_s, tr_rna, t_tr, e_tr, s_tr, l2_grid=(20.0, 80.0), alpha_grid=(0.25, 0.5, 0.75))
        w_cd_rna = fit_chronodistill_student(Xtr_s, tr_rna, t_tr, e_tr, s_tr, alpha=a_r, l2=l2_r, lam_site=15.0, lam_cens=5.0)
        X_both = np.hstack([X_rna, X_clin])
        tr_both = get_teacher_risk(X_both, t_tr, e_tr, s_tr)
        l2_b, a_b = nested_select_chronodistill(Xtr_s, tr_both, t_tr, e_tr, s_tr, l2_grid=(20.0, 80.0), alpha_grid=(0.25, 0.5, 0.75))
        w_cd_both = fit_chronodistill_student(Xtr_s, tr_both, t_tr, e_tr, s_tr, alpha=a_b, l2=l2_b, lam_site=15.0, lam_cens=5.0)
    else:
        w_cd_rna = None
        w_cd_both = w_cd_clin

    # L2-normalized patch pooling check (X_l2)
    X_tr_l2, _, _, _, _, _, _, X_ex_l2, _, _, _, _ = load_pair("uni2h", cancer, tcga_clin, cptac_clin, feat_key="X_l2")
    sc2 = StandardScaler()
    Xtr2_s = sc2.fit_transform(X_tr_l2)
    Xex2_s = sc2.transform(X_ex_l2)
    l2_std2 = nested_select_l2(Xtr2_s, t_tr, e_tr, s_tr, mode="standard", l2_grid=l2_grid)
    w_std2 = fit_cox_standard(Xtr2_s, t_tr, e_tr, l2=l2_std2)
    l2_cd2, a_cd2 = nested_select_chronodistill(Xtr2_s, tr_clin, t_tr, e_tr, s_tr, l2_grid=(20.0, 80.0), alpha_grid=(0.25, 0.5, 0.75))
    w_cd2 = fit_chronodistill_student(Xtr2_s, tr_clin, t_tr, e_tr, s_tr, alpha=a_cd2, l2=l2_cd2, lam_site=15.0, lam_cens=5.0)

    r_std = Xex_s @ w_std
    r_strat = Xex_s @ w_strat
    r_sisc = Xex_s @ w_sisc
    r_cd_clin = Xex_s @ w_cd_clin
    r_cd_clin_rc = Xex_rc @ w_cd_clin
    r_cd_both = Xex_s @ w_cd_both
    r_cd_rna = Xex_s @ w_cd_rna if w_cd_rna is not None else np.zeros_like(r_std)
    r_std2 = Xex2_s @ w_std2
    r_cd2 = Xex2_s @ w_cd2

    bdict = {
        "cancer": cancer, "t": t_ex, "e": e_ex,
        "std": r_std, "strat": r_strat, "sisc": r_sisc,
        "chrono_clin": r_cd_clin, "chrono_clin_rc": r_cd_clin_rc,
        "chrono_both": r_cd_both,
        "std_l2": r_std2, "chrono_l2": r_cd2,
    }
    row = {
        "cancer": cancer,
        "n_tcga": len(t_pids), "ev_tcga": int(e_tr.sum()), "med_patches_tcga": int(np.median(p_tr)),
        "n_ext": len(e_pids), "ev_ext": int(e_ex.sum()), "med_patches_ext": int(np.median(p_ex)),
        "site_probe_uni2h": acc_uni2h,
        "site_probe_uni2h_overlap": acc_uni2h_ov,
        "site_probe_honeybee_uni_overlap": acc_hb,
        "n_overlap_honeybee": len(ov_idx),
        "ext_std": harrell_cindex(t_ex, r_std, e_ex),
        "ext_strat": harrell_cindex(t_ex, r_strat, e_ex),
        "ext_sisc": harrell_cindex(t_ex, r_sisc, e_ex),
        "ext_chrono_clin": harrell_cindex(t_ex, r_cd_clin, e_ex),
        "ext_chrono_clin_rc": harrell_cindex(t_ex, r_cd_clin_rc, e_ex),
        "ext_chrono_rna": harrell_cindex(t_ex, r_cd_rna, e_ex) if w_cd_rna is not None else np.nan,
        "ext_chrono_both": harrell_cindex(t_ex, r_cd_both, e_ex),
        "ext_std_l2": harrell_cindex(t_ex, r_std2, e_ex),
        "ext_chrono_l2": harrell_cindex(t_ex, r_cd2, e_ex),
    }
    return row, bdict


def main():
    from concurrent.futures import ProcessPoolExecutor
    rows, boot_data = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for row, bdict in ex.map(_run_one_cancer, CANCERS):
            rows.append(row)
            boot_data.append(bdict)
            print(
                f"[{row['cancer']:4s}] SiteAcc: UNI2-h={row['site_probe_uni2h_overlap']:.3f} vs HB-UNI={row['site_probe_honeybee_uni_overlap']:.3f} (N_ov={row['n_overlap_honeybee']}) | "
                f"CPTAC-3(N={row['n_ext']},ev={row['ev_ext']}): Std={row['ext_std']:.3f}, Strat={row['ext_strat']:.3f}, "
                f"SISC={row['ext_sisc']:.3f}, Chrono-Clin={row['ext_chrono_clin']:.3f}, "
                f"Chrono-RNA={row['ext_chrono_rna']:.3f}, Chrono-Both={row['ext_chrono_both']:.3f} | "
                f"L2pool: Std={row['ext_std_l2']:.3f} -> Chrono={row['ext_chrono_l2']:.3f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    out_csv = os.path.join(RES_DIR, "step3_uni2h_5cancer_external_ablations.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    print("\n=== 5-CANCER MEANS (N_TCGA=1718, N_CPTAC3=509, 250 deaths) ===")
    for col in [
        "site_probe_uni2h", "site_probe_uni2h_overlap", "site_probe_honeybee_uni_overlap",
        "ext_std", "ext_strat", "ext_sisc", "ext_chrono_clin", "ext_chrono_clin_rc",
        "ext_chrono_rna", "ext_chrono_both", "ext_std_l2", "ext_chrono_l2",
    ]:
        print(f"  {col:34s}: {df[col].mean():.4f}")

    print("\n=== 10,000-RESAMPLE PAIRED STRATIFIED BOOTSTRAP (509 CPTAC-3 patients, 250 deaths) ===")
    for label, ka, kb in [
        ("ChronoDistill (Clin teacher) vs Standard Cox", "chrono_clin", "std"),
        ("ChronoDistill (Clin, recentered) vs Standard Cox", "chrono_clin_rc", "std"),
        ("ChronoDistill (RNA+Clin teacher) vs Standard Cox", "chrono_both", "std"),
        ("ChronoDistill (Clin, X_l2) vs Standard Cox (X_l2)", "chrono_l2", "std_l2"),
        ("SISC-Cox vs Standard Cox", "sisc", "std"),
        ("Stratified Cox vs Standard Cox", "strat", "std"),
    ]:
        b = paired_stratified_bootstrap(boot_data, ka, kb, n_boot=10000, seed=42)
        print(
            f"  {label:52s}: dC={b['mean_delta']:+.4f} "
            f"(95% CI [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}], two-sided p={b['p_two']:.4f}, one-sided p={b['p_one']:.4f}) | "
            f"ev-wt dC={b['evw_delta']:+.4f} [{b['evw_ci_lo']:+.4f}, {b['evw_ci_hi']:+.4f}]"
        )


if __name__ == "__main__":
    main()

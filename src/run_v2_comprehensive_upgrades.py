"""
v2 Pre-Submission Hardening Suite (Phase 1) for oncology_pilot.
Produces verified CSVs & curve arrays addressing every statistical, NLP, censoring,
calibration, DCA, teacher-identifiability, and TRIPOD+AI/PROBAST+AI subgroup critique:
  1. Clean 281-gene MSigDB hallmark RNA 5-fold hospital-probe accuracy (vs SeNMo 28.2%).
  2. TCGA-Reports Head-512 vs Tail-512 vs Full-Report truncation ablation +
     Hard-Discretized vs Continuous ConceptSISC ablation & predicted-concept site probe.
  3. Formal 3-part censoring-leakage proof (within-stage reverse-Cox C_cens,
     site censoring-vs-mortality hazard correlation, fixed-horizon IPCW AUC(2y, 5y),
     plus sparse-strata comparable-pair loss %).
  4. 5x repeated hospital-disjoint CV (random site-group seeds) + 10,000-resample
     CPTAC-3 paired stratified bootstrap, per-cancer 95% CIs, and DerSimonian-Laird
     random-effects meta-analysis.
  5. ChronoDistill teacher identifiability (CPTAC-3 multivariable Cox adjusted for
     actual clinical Age + AJCC Stage + LR chi2; Age/Stage-orthogonal RNA teacher)
     and incremental clinical value (Clinical vs Clinical+FM).
  6. Survival calibration (2y/5y slope & intercept, pooled Breslow + site recalibration),
     IPCW Integrated Brier Score (IBS), Decision Curve Analysis (DCA), fixed-cutoff
     unseen-site/CPTAC-3 risk-group stability, METABRIC Schoenfeld PH test,
     OncoSG EGFR-stratified external validation, and TRIPOD+AI demographic subgroup table.
"""
import os
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test

from sisc_cox import (
    fit_chronodistill_student,
    fit_cox_standard,
    fit_cox_stratified,
    fit_sisc_cox,
    harrell_cindex,
    nested_select_l2,
    nested_select_sisc,
    uno_ipcw_cindex,
)
from run_step3_full_wsi_benchmark import (
    _parse_event,
    _parse_stage,
    load_tcga_rna_teacher,
    nested_select_chronodistill,
    site_probe_accuracy,
)
from run_step3_external_bootstrap_and_ablations import (
    build_clin_only,
    get_teacher_risk,
    load_pair,
)

warnings.filterwarnings("ignore")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
RNA_DIR = os.path.join(DATA_DIR, "external_rna")
WSI_DIR = os.path.join(DATA_DIR, "wsi_full")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)

ALL_10 = ["BRCA", "COADREAD", "GBM", "HNSC", "KIRC", "LUAD", "LUSC", "OV", "PAAD", "UCEC"]
TNM_7 = ["BRCA", "COADREAD", "HNSC", "KIRC", "LUAD", "LUSC", "PAAD"]
WSI_5 = ["GBM", "PAAD", "HNSC", "LUAD", "LUSC"]


# ---------------------------------------------------------------------------
# Utility helpers: survival metrics (Breslow, IPCW AUC(t), IBS, Calib, DCA, DL meta)
# ---------------------------------------------------------------------------
def breslow_survival_at_t(t_tr, e_tr, eta_tr, eta_eval, horizon):
    """Pooled Breslow baseline cumulative hazard H0(horizon) and S(horizon | eta_eval)."""
    order = np.argsort(t_tr)
    t_s = t_tr[order]
    e_s = e_tr[order]
    exp_eta = np.exp(np.clip(eta_tr[order] - np.mean(eta_tr), -20, 20))
    # Shift eval identically for numerical stability
    exp_eval = np.exp(np.clip(eta_eval - np.mean(eta_tr), -20, 20))

    risk_set_sum = np.cumsum(exp_eta[::-1])[::-1]
    ev_mask = (e_s == 1) & (t_s <= horizon)
    h0 = float(np.sum(1.0 / np.maximum(risk_set_sum[ev_mask], 1e-12)))
    surv = np.exp(-h0 * exp_eval)
    return np.clip(surv, 1e-6, 1.0 - 1e-6), h0


def fit_km_censoring(t, e):
    """Kaplan-Meier estimator for censoring survival G(t) = P(C > t)."""
    km = KaplanMeierFitter()
    km.fit(t, event_observed=(1 - e).astype(int))
    return km


def g_prob(km, times):
    vals = km.survival_function_at_times(np.maximum(times, 0.0)).values
    return np.clip(vals, 0.05, 1.0)


def ipcw_auc_at_horizon(t_tr, e_tr, t_te, e_te, risk_te, horizon):
    """Uno / Hung-Chiang IPCW time-dependent ROC AUC at fixed horizon."""
    km_c = fit_km_censoring(t_tr, e_tr)
    cases = (e_te == 1) & (t_te <= horizon)
    ctrls = t_te > horizon
    if cases.sum() < 3 or ctrls.sum() < 3:
        return np.nan
    w_case = 1.0 / g_prob(km_c, t_te[cases])
    r_case = risk_te[cases]
    r_ctrl = risk_te[ctrls]
    # Broadcast compare
    cmp = (r_case[:, None] > r_ctrl[None, :]).astype(float) + 0.5 * (r_case[:, None] == r_ctrl[None, :]).astype(float)
    num = np.sum(w_case[:, None] * cmp)
    den = np.sum(w_case) * len(r_ctrl)
    return float(num / max(den, 1e-12))


def ipcw_brier_at_horizon(t_tr, e_tr, t_te, e_te, surv_prob_te, horizon):
    """IPCW Brier score at fixed horizon."""
    km_c = fit_km_censoring(t_tr, e_tr)
    g_h = float(g_prob(km_c, np.array([horizon]))[0])
    g_ti = g_prob(km_c, t_te)
    case = (e_te == 1) & (t_te <= horizon)
    ctrl = t_te > horizon
    w = np.zeros(len(t_te), dtype=float)
    y = np.zeros(len(t_te), dtype=float)
    w[case] = 1.0 / g_ti[case]
    y[case] = 0.0  # did not survive past horizon
    w[ctrl] = 1.0 / g_h
    y[ctrl] = 1.0  # survived past horizon
    valid = case | ctrl
    if valid.sum() < 10:
        return np.nan
    return float(np.sum(w[valid] * (y[valid] - surv_prob_te[valid]) ** 2) / max(np.sum(w[valid]), 1e-12))


def ipcw_ibs(t_tr, e_tr, eta_tr, t_te, e_te, eta_te, horizons=(12.0, 24.0, 36.0, 48.0, 60.0)):
    """Integrated Brier Score over valid horizons (<= 85th pct of test follow-up)."""
    t_max = np.percentile(t_te, 85)
    hs = [h for h in horizons if h <= t_max and np.sum((e_te == 1) & (t_te <= h)) >= 3 and np.sum(t_te > h) >= 3]
    if len(hs) < 2:
        q = np.quantile(t_te[e_te == 1], [0.25, 0.5, 0.75]) if (e_te == 1).sum() >= 6 else [12.0, 24.0]
        hs = [float(x) for x in q if np.sum(t_te > x) >= 3]
    if len(hs) < 2:
        return np.nan
    scores = []
    for h in hs:
        sp, _ = breslow_survival_at_t(t_tr, e_tr, eta_tr, eta_te, h)
        scores.append(ipcw_brier_at_horizon(t_tr, e_tr, t_te, e_te, sp, h))
    scores = [s for s in scores if not np.isnan(s)]
    return float(np.trapezoid(scores, hs[:len(scores)]) / max(hs[len(scores)-1] - hs[0], 1e-6)) if len(scores) >= 2 else np.nan


def calibration_slope_intercept(t_tr, e_tr, eta_tr, t_te, e_te, eta_te, horizon):
    """Calibration slope (Cox beta on linear predictor) and O/E ratio at horizon."""
    # Calibration slope via unpenalized 1-variable Cox on eta_te
    df = pd.DataFrame({"t": t_te, "e": e_te, "lp": eta_te - np.mean(eta_tr)})
    slope = np.nan
    try:
        cph = CoxPHFitter(penalizer=1e-4)
        cph.fit(df, duration_col="t", event_col="e")
        slope = float(cph.params_["lp"])
    except Exception:
        pass
    # Expected vs Observed event risk at horizon (KM observed vs mean predicted 1 - S(h))
    sp, _ = breslow_survival_at_t(t_tr, e_tr, eta_tr, eta_te, horizon)
    pred_risk = float(np.mean(1.0 - sp))
    km_y = KaplanMeierFitter().fit(t_te, event_observed=e_te)
    obs_risk = float(1.0 - km_y.survival_function_at_times(horizon).values[0])
    cal_diff = obs_risk - pred_risk
    oe_ratio = obs_risk / max(pred_risk, 1e-6)
    return slope, obs_risk, pred_risk, cal_diff, oe_ratio


def dca_net_benefit(t_te, e_te, pred_risk_te, horizon, thresholds):
    """Survival Decision Curve Analysis net benefit using KM event rate in treated group."""
    km_all = KaplanMeierFitter().fit(t_te, event_observed=e_te)
    prev = float(1.0 - km_all.survival_function_at_times(horizon).values[0])
    nb_model, nb_all = [], []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_all.append(prev - (1.0 - prev) * odds)
        treated = pred_risk_te >= pt
        frac = float(np.mean(treated))
        if treated.sum() < 5:
            nb_model.append(0.0)
        else:
            km_t = KaplanMeierFitter().fit(t_te[treated], event_observed=e_te[treated])
            risk_t = float(1.0 - km_t.survival_function_at_times(horizon).values[0])
            nb_model.append(risk_t * frac - (1.0 - risk_t) * frac * odds)
    return np.array(nb_model), np.array(nb_all)


def dersimonian_laird(effects, variances):
    """DerSimonian-Laird random-effects meta-analysis across cohorts."""
    y = np.asarray(effects, dtype=float)
    v = np.asarray(variances, dtype=float)
    w_fe = 1.0 / np.maximum(v, 1e-12)
    mu_fe = np.sum(w_fe * y) / np.sum(w_fe)
    Q = np.sum(w_fe * (y - mu_fe) ** 2)
    k = len(y)
    C = np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe)
    tau2 = max(0.0, (Q - (k - 1)) / max(C, 1e-12))
    w_re = 1.0 / (v + tau2)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z = mu_re / max(se_re, 1e-12)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    i2 = float(max(0.0, (Q - (k - 1)) / max(Q, 1e-12)) * 100.0)
    return mu_re, se_re, mu_re - 1.96 * se_re, mu_re + 1.96 * se_re, p, tau2, i2


def make_repeated_group_splits(sites, n_splits=5, seed=0):
    """Assign unique hospitals randomly to n_splits balanced folds (for 5x repeated GroupKFold)."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(sites, return_counts=True)
    order = rng.permutation(len(uniq))
    fold_sizes = np.zeros(n_splits, dtype=int)
    site_to_fold = {}
    for idx in order:
        f = int(np.argmin(fold_sizes))
        site_to_fold[uniq[idx]] = f
        fold_sizes[f] += counts[idx]
    fold_ids = np.array([site_to_fold[s] for s in sites])
    splits = []
    for f in range(n_splits):
        te = np.where(fold_ids == f)[0]
        tr = np.where(fold_ids != f)[0]
        splits.append((tr, te))
    return splits


def sparse_strata_pair_retention(t, e, sites):
    """Exact fraction of pooled comparable survival pairs retained inside site strata."""
    # Comparable pairs: (i, j) with e[i] == 1 and (t[i] < t[j] or (t[i] == t[j] and e[j] == 0))
    def count_pairs(tt, ee):
        ev = np.where(ee == 1)[0]
        tot = 0
        for i in ev:
            tot += int(np.sum((tt > tt[i]) | ((tt == tt[i]) & (ee == 0))))
        return tot
    pooled = count_pairs(t, e)
    strat = 0
    dropped_sites = 0
    uniq_sites = np.unique(sites)
    for s in uniq_sites:
        m = sites == s
        if np.sum(e[m] == 1) == 0 or np.sum(m) < 2:
            dropped_sites += 1
            continue
        strat += count_pairs(t[m], e[m])
    return strat / max(pooled, 1), dropped_sites / max(len(uniq_sites), 1), pooled, strat


# ---------------------------------------------------------------------------
# MODULE 1: Clean 281-Gene Hallmark RNA Hospital-Probe Accuracy
# ---------------------------------------------------------------------------
def run_module1_clean_rna_probe(meta):
    print("\n=== MODULE 1: Clean 281-Gene Hallmark RNA Hospital-Probe Accuracy ===")
    cancers = ["BRCA", "LUAD", "LUSC", "KIRC", "UCEC", "PAAD", "GBM"]
    rows = []
    for c in cancers:
        pq = os.path.join(RNA_DIR, f"tcga_{c.lower()}.parquet")
        df_r = pd.read_parquet(pq)
        if "patient_id" in df_r.columns:
            df_r = df_r.set_index("patient_id")
        sub = meta[(meta["cancer"] == c)].drop_duplicates("patient_id").set_index("patient_id")
        common = [p for p in df_r.index if p in sub.index]
        X = df_r.loc[common].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0)
        sites = sub.loc[common, "tss"].astype(str).values
        acc, chance, n_sites, n_used = site_probe_accuracy(X, sites)
        rows.append({
            "cancer": c,
            "n_patients": len(common),
            "n_genes": X.shape[1],
            "n_sites_ge5": n_sites,
            "n_used_ge5": n_used,
            "clean_rna_site_acc": acc,
            "chance_acc": chance,
        })
        print(f"  {c:6s}: n={len(common):4d}, sites>=5={n_sites:2d}, Clean 281-gene RNA site acc = {acc*100:.1f}% (chance={chance*100:.1f}%)")
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(RES_DIR, "v2_clean_rna_site_probe.csv"), index=False)
    print(f"  ==> Mean Clean 281-gene RNA hospital accuracy = {df_out['clean_rna_site_acc'].mean()*100:.1f}%")
    return df_out


# ---------------------------------------------------------------------------
# MODULE 2: GatorTron Head-512 vs Tail-512 Truncation + Discrete vs Continuous ConceptSISC
# ---------------------------------------------------------------------------
def _parse_tnm_ord(val, prefix):
    if pd.isna(val):
        return np.nan
    s = str(val).upper().strip()
    m = re.search(rf"{prefix}(\d)", s)
    return float(m.group(1)) if m else np.nan


def _parse_grade_ord(val):
    if pd.isna(val):
        return np.nan
    s = str(val).upper().strip()
    m = re.search(r"G(\d)", s)
    return float(m.group(1)) if m else np.nan


def run_module2_nlp_and_discrete_cbm(meta, npz):
    print("\n=== MODULE 2: TCGA-Reports Head-512 vs Tail-512 Truncation & Discrete ConceptSISC ===")
    rep = pd.read_csv(os.path.join(DATA_DIR, "TCGA_Reports.csv"))
    pid_col = "patient_filename" if "patient_filename" in rep.columns else rep.columns[0]
    txt_col = "text" if "text" in rep.columns else rep.columns[1]
    rep["patient_id"] = rep[pid_col].astype(str).str.slice(0, 12)
    rep = rep.groupby("patient_id")[txt_col].apply(lambda s: " ".join(s.dropna().astype(str))).reset_index()
    rep_map = dict(zip(rep["patient_id"], rep[txt_col]))

    # 2A: Head-512 vs Tail-512 vs Full-Report TF-IDF truncation audit across all 10 cancers
    trunc_rows = []
    for c in ALL_10:
        sub = meta[meta["cancer"] == c].copy()
        sub["t"] = pd.to_numeric(sub["OS_MONTHS"], errors="coerce")
        sub["e"] = sub["OS_STATUS"].apply(_parse_event)
        sub["txt"] = sub["patient_id"].map(rep_map)
        sub = sub[sub["t"].notna() & (sub["t"] > 0) & sub["e"].notna() & sub["txt"].notna()].reset_index(drop=True)
        texts = sub["txt"].astype(str).tolist()
        # Approx word tokens: ~380 whitespace words ~= 512 subword tokens
        head_txts = [" ".join(tx.split()[:380]) for tx in texts]
        tail_txts = [" ".join(tx.split()[-380:]) for tx in texts]
        med_words = float(np.median([len(tx.split()) for tx in texts]))
        frac_over_512 = float(np.mean([len(tx.split()) > 380 for tx in texts]))

        t = sub["t"].values.astype(float)
        e = sub["e"].values.astype(int)
        s = sub["tss"].astype(str).values

        res_c = {"cancer": c, "n": len(sub), "median_words": med_words, "frac_over_512tok": frac_over_512}
        for tag, tx_list in [("head512", head_txts), ("tail512", tail_txts), ("full", texts)]:
            vec = TfidfVectorizer(max_features=3000, sublinear_tf=True, ngram_range=(1, 2), min_df=3)
            X = vec.fit_transform(tx_list).toarray().astype(np.float64)
            acc, _, _, _ = site_probe_accuracy(X, s)
            gkf = GroupKFold(n_splits=5)
            c_unseen = []
            for tr, te in gkf.split(X, e, groups=s):
                if e[te].sum() < 3:
                    continue
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[tr])
                Xte = sc.transform(X[te])
                w = fit_cox_standard(Xtr, t[tr], e[tr], l2=50.0)
                c_unseen.append(harrell_cindex(t[te], Xte @ w, e[te]))
            res_c[f"{tag}_site_acc"] = acc
            res_c[f"{tag}_unseen_os_c"] = float(np.mean(c_unseen))
        trunc_rows.append(res_c)
        print(
            f"  [Trunc] {c:8s}: >512tok={frac_over_512*100:4.0f}% | "
            f"SiteAcc Head={res_c['head512_site_acc']*100:.1f}%, Tail={res_c['tail512_site_acc']*100:.1f}%, Full={res_c['full_site_acc']*100:.1f}% | "
            f"UnseenOS Head={res_c['head512_unseen_os_c']:.3f}, Tail={res_c['tail512_unseen_os_c']:.3f}, Full={res_c['full_unseen_os_c']:.3f}"
        )
    df_trunc = pd.DataFrame(trunc_rows)
    df_trunc.to_csv(os.path.join(RES_DIR, "v2_nlp_truncation_ablation.csv"), index=False)

    # 2B: Discrete (hard-quantized ordinal) vs Continuous ConceptSISC on GatorTron OS & DSS
    X_gator_all = npz["X_gator"]
    cbm_rows = []
    for endpoint, tcol, ecol in [("OS", "OS_MONTHS", "OS_STATUS"), ("DSS", "DSS_MONTHS", "DSS_STATUS")]:
        for c in TNM_7:
            mask = (meta["cancer"] == c) & (meta["has_gatortron"] == 1)
            sub = meta[mask].copy()
            idx_all = np.where(mask.values)[0]
            sub["t"] = pd.to_numeric(sub[tcol], errors="coerce")
            sub["e"] = sub[ecol].apply(_parse_event)
            valid = sub["t"].notna() & (sub["t"] > 0) & sub["e"].notna()
            sub = sub[valid].reset_index(drop=True)
            X = X_gator_all[idx_all[valid.values]].astype(np.float64)
            t = sub["t"].values.astype(float)
            e = sub["e"].values.astype(int)
            s = sub["tss"].astype(str).values

            # Build 4 ordinal concepts
            c_mat = np.column_stack([
                [ _parse_tnm_ord(v, "T") for v in sub["PATH_T_STAGE"] ],
                [ _parse_tnm_ord(v, "N") for v in sub["PATH_N_STAGE"] ],
                [ _parse_stage(v) for v in sub["AJCC_PATHOLOGIC_TUMOR_STAGE"] ],
                [ _parse_grade_ord(v) for v in sub["GRADE"] ],
            ])
            keep_k = [k for k in range(4) if np.mean(~np.isnan(c_mat[:, k])) >= 0.40]
            c_mat = c_mat[:, keep_k]
            K = c_mat.shape[1]

            gkf = GroupKFold(n_splits=5)
            oof_cont = np.zeros((len(sub), K))
            oof_disc = np.zeros((len(sub), K))
            c_dir, c_cont, c_disc = [], [], []

            for tr, te in gkf.split(X, e, groups=s):
                if e[te].sum() < 3:
                    continue
                sc_x = StandardScaler()
                Xtr = sc_x.fit_transform(X[tr])
                Xte = sc_x.transform(X[te])
                # Direct GatorTron L2 Cox
                l2_d = nested_select_l2(Xtr, t[tr], e[tr], s[tr], mode="standard")
                w_d = fit_cox_standard(Xtr, t[tr], e[tr], l2=l2_d)
                c_dir.append(harrell_cindex(t[te], Xte @ w_d, e[te]))

                # Inner OOF ridge predictions for concepts
                inner = GroupKFold(n_splits=3)
                C_tr_hat = np.zeros((len(tr), K))
                C_te_hat = np.zeros((len(te), K))
                C_tr_disc = np.zeros((len(tr), K))
                C_te_disc = np.zeros((len(te), K))

                for k in range(K):
                    yk = c_mat[tr, k]
                    obs = ~np.isnan(yk)
                    y_min, y_max = float(np.nanmin(yk)), float(np.nanmax(yk))
                    # Choose alpha by inner GroupKFold MSE
                    best_a, best_mse = 100.0, 1e18
                    for a in (1.0, 10.0, 100.0, 1000.0):
                        mses = []
                        for itr, ite in inner.split(Xtr[obs], yk[obs], groups=s[tr][obs]):
                            m = Ridge(alpha=a).fit(Xtr[obs][itr], yk[obs][itr])
                            mses.append(np.mean((yk[obs][ite] - m.predict(Xtr[obs][ite])) ** 2))
                        if np.mean(mses) < best_mse:
                            best_mse = float(np.mean(mses)); best_a = a
                    # OOF train predictions
                    for itr, ite in inner.split(Xtr, np.arange(len(tr)), groups=s[tr]):
                        obs_i = ~np.isnan(yk[itr])
                        if obs_i.sum() < 10:
                            C_tr_hat[ite, k] = np.nanmedian(yk)
                        else:
                            m = Ridge(alpha=best_a).fit(Xtr[itr][obs_i], yk[itr][obs_i])
                            C_tr_hat[ite, k] = m.predict(Xtr[ite])
                    # Full train -> test
                    m_full = Ridge(alpha=best_a).fit(Xtr[obs], yk[obs])
                    C_te_hat[:, k] = m_full.predict(Xte)
                    # Hard-discretize to valid integer ordinal stage levels
                    C_tr_disc[:, k] = np.clip(np.rint(C_tr_hat[:, k]), y_min, y_max)
                    C_te_disc[:, k] = np.clip(np.rint(C_te_hat[:, k]), y_min, y_max)

                oof_cont[te] = C_te_hat
                oof_disc[te] = C_te_disc

                # Fit SISC-Cox on continuous vs hard-discretized concepts
                for label, Ctr, Cte, bag in [
                    ("cont", C_tr_hat, C_te_hat, c_cont),
                    ("disc", C_tr_disc, C_te_disc, c_disc),
                ]:
                    sc_c = StandardScaler()
                    Ctr_s = sc_c.fit_transform(Ctr)
                    Cte_s = sc_c.transform(Cte)
                    l2_s, ls, lc = nested_select_sisc(Ctr_s, t[tr], e[tr], s[tr])
                    w_s = fit_sisc_cox(Ctr_s, t[tr], e[tr], s[tr], l2=l2_s, lam_site=ls, lam_cens=lc)
                    bag.append(harrell_cindex(t[te], Cte_s @ w_s, e[te]))

            acc_cont, _, _, _ = site_probe_accuracy(oof_cont, s)
            acc_disc, _, _, _ = site_probe_accuracy(oof_disc, s)
            cbm_rows.append({
                "endpoint": endpoint, "cancer": c, "n": len(sub), "k_concepts": K,
                "direct_c": float(np.mean(c_dir)),
                "cont_conceptsisc_c": float(np.mean(c_cont)),
                "disc_conceptsisc_c": float(np.mean(c_disc)),
                "cont_concept_site_acc": acc_cont,
                "disc_concept_site_acc": acc_disc,
            })
            print(
                f"  [CBM-{endpoint}] {c:8s}: Direct={np.mean(c_dir):.3f} | Cont={np.mean(c_cont):.3f} (siteAcc={acc_cont*100:.1f}%) | "
                f"HardDisc={np.mean(c_disc):.3f} (siteAcc={acc_disc*100:.1f}%)"
            )
    df_cbm = pd.DataFrame(cbm_rows)
    df_cbm.to_csv(os.path.join(RES_DIR, "v2_discrete_vs_continuous_conceptsisc.csv"), index=False)
    for ep in ["OS", "DSS"]:
        sub = df_cbm[df_cbm["endpoint"] == ep]
        p_disc = stats.wilcoxon(sub["disc_conceptsisc_c"], sub["direct_c"]).pvalue
        print(
            f"  ==> {ep} Mean: Direct={sub['direct_c'].mean():.3f} | Cont={sub['cont_conceptsisc_c'].mean():.3f} "
            f"(siteAcc={sub['cont_concept_site_acc'].mean()*100:.1f}%) | HardDisc={sub['disc_conceptsisc_c'].mean():.3f} "
            f"(siteAcc={sub['disc_concept_site_acc'].mean()*100:.1f}%, Wilcoxon P={p_disc:.4f})"
        )
    return df_trunc, df_cbm


# ---------------------------------------------------------------------------
# MODULE 3: 3-Part Formal Censoring-Leakage Proof + Fixed-Horizon AUC + Sparse Strata Loss
# ---------------------------------------------------------------------------
def run_module3_censoring_and_strata(meta, npz):
    print("\n=== MODULE 3: 3-Part Formal Censoring Proof, 2y/5y AUC(t), and Sparse Strata Pair Loss ===")
    X_gator_all = npz["X_gator"]
    rows = []
    for c in ALL_10:
        mask = (meta["cancer"] == c) & (meta["has_gatortron"] == 1)
        sub = meta[mask].copy()
        idx_all = np.where(mask.values)[0]
        sub["t"] = pd.to_numeric(sub["OS_MONTHS"], errors="coerce")
        sub["e"] = sub["OS_STATUS"].apply(_parse_event)
        valid = sub["t"].notna() & (sub["t"] > 0) & sub["e"].notna()
        sub = sub[valid].reset_index(drop=True)
        X = X_gator_all[idx_all[valid.values]].astype(np.float64)
        t = sub["t"].values.astype(float)
        e = sub["e"].values.astype(int)
        s = sub["tss"].astype(str).values
        stg = np.array([_parse_stage(v) for v in sub["AJCC_PATHOLOGIC_TUMOR_STAGE"]], dtype=float)

        # (a) Sparse strata pair retention
        pair_ret, site_drop, n_pooled, n_strat = sparse_strata_pair_retention(t, e, s)

        # (b) Site censoring hazard vs site mortality hazard correlation (sites with n>=5)
        site_cens_rates, site_mort_rates = [], []
        for u in np.unique(s):
            m = s == u
            if m.sum() >= 5:
                tot_py = np.sum(t[m])
                site_cens_rates.append(np.sum(e[m] == 0) / max(tot_py, 1e-6))
                site_mort_rates.append(np.sum(e[m] == 1) / max(tot_py, 1e-6))
        if len(site_cens_rates) >= 5:
            rho_cm, p_cm = stats.spearmanr(site_cens_rates, site_mort_rates)
        else:
            rho_cm, p_cm = np.nan, np.nan

        # (c) Unseen-hospital Pooled Cox vs SISC-Cox: within-stage reverse-Cox |C_cens - 0.5| + AUC(2y, 5y) + Uno C
        gkf = GroupKFold(n_splits=5)
        oof_std = np.zeros(len(sub))
        oof_sisc = np.zeros(len(sub))
        auc2_std, auc5_std, auc2_sisc, auc5_sisc, uno_std, uno_sisc = [], [], [], [], [], []
        for tr, te in gkf.split(X, e, groups=s):
            if e[te].sum() < 3:
                continue
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr])
            Xte = sc.transform(X[te])
            l2_d = nested_select_l2(Xtr, t[tr], e[tr], s[tr], mode="standard")
            w_std = fit_cox_standard(Xtr, t[tr], e[tr], l2=l2_d)
            l2_s, ls, lc = nested_select_sisc(Xtr, t[tr], e[tr], s[tr])
            w_sisc = fit_sisc_cox(Xtr, t[tr], e[tr], s[tr], l2=l2_s, lam_site=ls, lam_cens=lc)
            r_std = Xte @ w_std
            r_sisc = Xte @ w_sisc
            oof_std[te] = r_std
            oof_sisc[te] = r_sisc
            auc2_std.append(ipcw_auc_at_horizon(t[tr], e[tr], t[te], e[te], r_std, 24.0))
            auc5_std.append(ipcw_auc_at_horizon(t[tr], e[tr], t[te], e[te], r_std, 60.0))
            auc2_sisc.append(ipcw_auc_at_horizon(t[tr], e[tr], t[te], e[te], r_sisc, 24.0))
            auc5_sisc.append(ipcw_auc_at_horizon(t[tr], e[tr], t[te], e[te], r_sisc, 60.0))
            uno_std.append(uno_ipcw_cindex(t[tr], e[tr], t[te], r_std, e[te]))
            uno_sisc.append(uno_ipcw_cindex(t[tr], e[tr], t[te], r_sisc, e[te]))

        # Within-stage reverse-Cox censoring predictability |C_cens - 0.5|
        ws_std, ws_sisc = [], []
        for sv in [1.0, 2.0, 3.0, 4.0]:
            m = stg == sv
            if m.sum() >= 25 and (1 - e[m]).sum() >= 10:
                ws_std.append(abs(harrell_cindex(t[m], oof_std[m], 1 - e[m]) - 0.5))
                ws_sisc.append(abs(harrell_cindex(t[m], oof_sisc[m], 1 - e[m]) - 0.5))
        if not ws_std:
            ws_std = [abs(harrell_cindex(t, oof_std, 1 - e) - 0.5)]
            ws_sisc = [abs(harrell_cindex(t, oof_sisc, 1 - e) - 0.5)]

        rows.append({
            "cancer": c, "n": len(sub), "events": int(e.sum()),
            "pair_retention_pct": pair_ret * 100.0,
            "pair_loss_pct": (1.0 - pair_ret) * 100.0,
            "site_dropped_pct": site_drop * 100.0,
            "site_cens_mort_rho": float(rho_cm) if pd.notna(rho_cm) else np.nan,
            "site_cens_mort_p": float(p_cm) if pd.notna(p_cm) else np.nan,
            "within_stage_cens_leak_std": float(np.mean(ws_std)),
            "within_stage_cens_leak_sisc": float(np.mean(ws_sisc)),
            "auc2y_std": float(np.nanmean(auc2_std)),
            "auc2y_sisc": float(np.nanmean(auc2_sisc)),
            "auc5y_std": float(np.nanmean(auc5_std)),
            "auc5y_sisc": float(np.nanmean(auc5_sisc)),
            "uno_std": float(np.nanmean(uno_std)),
            "uno_sisc": float(np.nanmean(uno_sisc)),
        })
        print(
            f"  {c:8s}: PairLoss={100*(1-pair_ret):4.1f}% | SiteCens-Mort rho={rho_cm:+.2f} | "
            f"WithinStage |C_cens-0.5|: Std={np.mean(ws_std):.3f} -> SISC={np.mean(ws_sisc):.3f} | "
            f"AUC2y={np.nanmean(auc2_std):.3f}->{np.nanmean(auc2_sisc):.3f}"
        )
    df_out = pd.DataFrame(rows)
    df_out.to_csv(os.path.join(RES_DIR, "v2_censoring_proof_and_strata_audit.csv"), index=False)
    print(f"  ==> Mean sparse-strata pair loss = {df_out['pair_loss_pct'].mean():.1f}%, Mean within-stage |C_cens-0.5|: Std={df_out['within_stage_cens_leak_std'].mean():.3f} -> SISC={df_out['within_stage_cens_leak_sisc'].mean():.3f}")
    return df_out


# ---------------------------------------------------------------------------
# MODULE 4 & 5 & 6: Repeated Splits, 10k Bootstrap + DL Meta, CPTAC-3 Clinical Utility,
# Age/Stage-Orthogonal Teacher, Calibration/IBS/DCA/Risk-Group Stability, METABRIC PH,
# OncoSG EGFR Stratification, and TRIPOD+AI Demographic Subgroups
# ---------------------------------------------------------------------------
def run_modules4_5_6(meta, npz, tcga_clin, cptac_full):
    print("\n=== MODULE 4: 5x Repeated Unseen-Hospital Splits (Nguyen & Vafaee 2026) ===")
    rep_rows = []
    # 4A: 5x repeated unseen-site splits for Full-WSI UNI2-h (5 cancers)
    for c in WSI_5:
        X_tr, t_tr, e_tr, s_tr, t_pids, sub_df, _, _, _, _, _, _ = load_pair("uni2h", c, tcga_clin, cptac_full, "X_mean")
        for seed in range(5):
            splits = make_repeated_group_splits(s_tr, n_splits=5, seed=100 + seed)
            c_unseen = []
            for tr, te in splits:
                if e_tr[te].sum() < 3:
                    continue
                sc = StandardScaler()
                Xtr = sc.fit_transform(X_tr[tr]); Xte = sc.transform(X_tr[te])
                w = fit_cox_standard(Xtr, t_tr[tr], e_tr[tr], l2=50.0)
                c_unseen.append(harrell_cindex(t_tr[te], Xte @ w, e_tr[te]))
            rep_rows.append({"modality": "UNI2-h_OS", "cancer": c, "seed": seed, "unseen_c": float(np.mean(c_unseen))})

    # 4B: 5x repeated unseen-site splits for GatorTron OS (10 cancers)
    X_gator_all = npz["X_gator"]
    for c in ALL_10:
        mask = (meta["cancer"] == c) & (meta["has_gatortron"] == 1)
        sub = meta[mask].copy()
        idx_all = np.where(mask.values)[0]
        sub["t"] = pd.to_numeric(sub["OS_MONTHS"], errors="coerce")
        sub["e"] = sub["OS_STATUS"].apply(_parse_event)
        valid = sub["t"].notna() & (sub["t"] > 0) & sub["e"].notna()
        sub = sub[valid].reset_index(drop=True)
        X = X_gator_all[idx_all[valid.values]].astype(np.float64)
        t = sub["t"].values.astype(float); e = sub["e"].values.astype(int); s = sub["tss"].astype(str).values
        for seed in range(5):
            splits = make_repeated_group_splits(s, n_splits=5, seed=200 + seed)
            c_unseen = []
            for tr, te in splits:
                if e[te].sum() < 3:
                    continue
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
                w = fit_cox_standard(Xtr, t[tr], e[tr], l2=50.0)
                c_unseen.append(harrell_cindex(t[te], Xte @ w, e[te]))
            rep_rows.append({"modality": "GatorTron_OS", "cancer": c, "seed": seed, "unseen_c": float(np.mean(c_unseen))})

    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(RES_DIR, "v2_repeated_unseen_site_splits.csv"), index=False)
    for mod in ["GatorTron_OS", "UNI2-h_OS"]:
        g = df_rep[df_rep["modality"] == mod].groupby("seed")["unseen_c"].mean()
        print(f"  5x Repeated Unseen-Site {mod}: mean={g.mean():.4f} +/- SD={g.std():.4f} (range {g.min():.4f}-{g.max():.4f})")

    # ------------------------------------------------------------------
    # MODULE 5 & 6A: External CPTAC-3 UNI2-h (10,000 Bootstrap, DL Meta,
    # Teacher Identifiability, Age/Stage-Orthogonal RNA Teacher, Incremental Clinical Value,
    # Calibration, IBS, DCA, Risk-Group Stability, Subgroups)
    # ------------------------------------------------------------------
    print("\n=== MODULE 5 & 6A: External CPTAC-3 Clinical Utility, Teacher Identifiability, Calibration & DCA ===")
    cclin_idx = cptac_full.drop_duplicates("patient_id").set_index("patient_id")

    per_cancer_preds = {}
    meta_rows = []
    clin_util_rows = []
    calib_rows = []
    fairness_rows = []
    dca_thresholds = np.linspace(0.10, 0.50, 9)
    dca_store = {"thresholds": dca_thresholds}

    for feat_key in ["X_mean", "X_l2"]:
        per_cancer_preds[feat_key] = []
        for c in WSI_5:
            X_tr, t_tr, e_tr, s_tr, t_pids, sub_df, _, X_ex, t_ex, e_ex, e_pids, _ = load_pair("uni2h", c, tcga_clin, cptac_full, feat_key)
            sc = StandardScaler()
            Xtr_s = sc.fit_transform(X_tr)
            Xex_s = sc.transform(X_ex)

            # Fit Std Cox, Strat Cox, SISC-Cox, ChronoDistill (Age+Stage teacher)
            l2_std = nested_select_l2(Xtr_s, t_tr, e_tr, s_tr, mode="standard")
            w_std = fit_cox_standard(Xtr_s, t_tr, e_tr, l2=l2_std)

            l2_str = nested_select_l2(Xtr_s, t_tr, e_tr, s_tr, mode="stratified")
            w_str = fit_cox_stratified(Xtr_s, t_tr, e_tr, s_tr, l2=l2_str)

            l2_si, ls, lc = nested_select_sisc(Xtr_s, t_tr, e_tr, s_tr)
            w_sisc = fit_sisc_cox(Xtr_s, t_tr, e_tr, s_tr, l2=l2_si, lam_site=ls, lam_cens=lc)

            X_clin_tr = build_clin_only(sub_df)
            r_t_clin = get_teacher_risk(X_clin_tr, t_tr, e_tr, s_tr)
            l2_cd, a_cd = nested_select_chronodistill(Xtr_s, r_t_clin, t_tr, e_tr, s_tr)
            w_cd = fit_chronodistill_student(Xtr_s, r_t_clin, t_tr, e_tr, s_tr, l2=l2_cd, alpha=a_cd)

            # Age/Stage-Orthogonal Biological Teacher (281-gene RNA residualized against Age & Stage)
            r_ex_orth = np.full(len(t_ex), np.nan)
            r_tr_orth = np.full(len(t_tr), np.nan)
            rna_out = load_tcga_rna_teacher(c, t_pids)
            if rna_out is not None and rna_out[0] is not None:
                X_rna_tr, has_rna = rna_out
                if has_rna.sum() >= 40:
                    X_rna_tr = np.nan_to_num(X_rna_tr, nan=0.0)
                    r_rna_raw = np.zeros(len(t_tr), dtype=np.float64)
                    r_rna_sub = get_teacher_risk(X_rna_tr[has_rna], t_tr[has_rna], e_tr[has_rna], s_tr[has_rna])
                    r_rna_raw[has_rna] = r_rna_sub
                    # Orthogonalize RNA teacher risk strictly against clinical Age + Stage
                    Xc_s = StandardScaler().fit_transform(X_clin_tr)
                    Xc_aug = np.column_stack([np.ones(len(Xc_s)), Xc_s])
                    beta_ols, _, _, _ = np.linalg.lstsq(Xc_aug[has_rna], r_rna_raw[has_rna], rcond=None)
                    r_rna_orth = np.zeros(len(t_tr), dtype=np.float64)
                    r_rna_orth[has_rna] = r_rna_raw[has_rna] - Xc_aug[has_rna] @ beta_ols
                    l2_o, a_o = nested_select_chronodistill(Xtr_s, r_rna_orth, t_tr, e_tr, s_tr)
                    w_o = fit_chronodistill_student(Xtr_s, r_rna_orth, t_tr, e_tr, s_tr, l2=l2_o, alpha=a_o)
                    r_ex_orth = Xex_s @ w_o
                    r_tr_orth = Xtr_s @ w_o

            r_tr_std, r_ex_std = Xtr_s @ w_std, Xex_s @ w_std
            r_tr_str, r_ex_str = Xtr_s @ w_str, Xex_s @ w_str
            r_tr_sisc, r_ex_sisc = Xtr_s @ w_sisc, Xex_s @ w_sisc
            r_tr_cd, r_ex_cd = Xtr_s @ w_cd, Xex_s @ w_cd

            per_cancer_preds[feat_key].append({
                "cancer": c, "t": t_ex, "e": e_ex,
                "std": r_ex_std, "strat": r_ex_str, "sisc": r_ex_sisc,
                "chrono": r_ex_cd, "chrono_orth_rna": r_ex_orth,
            })

            # Detailed clinical utility, calibration, DCA, and subgroup checks on X_mean
            if feat_key == "X_mean":
                # Build CPTAC-3 clinical Age + Stage covariates
                ex_df = cclin_idx.loc[e_pids].reset_index()
                age_ex = pd.to_numeric(ex_df["age"], errors="coerce").values
                age_ex = np.where(np.isnan(age_ex), np.nanmedian(age_ex), age_ex)
                stg_ex = np.array([_parse_stage(v) for v in ex_df["ajcc_stage"].values], dtype=float)
                has_stg = np.sum(~np.isnan(stg_ex)) >= 20 and np.nanstd(stg_ex) > 0
                if has_stg:
                    stg_ex = np.where(np.isnan(stg_ex), np.nanmedian(stg_ex), stg_ex)
                    X_clin_ex = np.column_stack([age_ex, stg_ex])
                else:
                    X_clin_ex = age_ex[:, None]
                    X_clin_tr_matched = X_clin_tr[:, :1]

                # Zero-shot Clinical-only model trained on TCGA -> evaluated on CPTAC-3
                X_cl_tr_use = X_clin_tr if (has_stg and X_clin_tr.shape[1] == 2) else X_clin_tr[:, :1]
                X_cl_ex_use = X_clin_ex[:, :X_cl_tr_use.shape[1]]
                sc_cl = StandardScaler()
                Xcl_tr_s = sc_cl.fit_transform(X_cl_tr_use)
                Xcl_ex_s = sc_cl.transform(X_cl_ex_use)
                w_cl = fit_cox_standard(Xcl_tr_s, t_tr, e_tr, l2=1.0)
                r_tr_cl, r_ex_cl = Xcl_tr_s @ w_cl, Xcl_ex_s @ w_cl
                c_clin_only = harrell_cindex(t_ex, r_ex_cl, e_ex)

                # Incremental zero-shot fusion: Clinical + Std WSI vs Clinical + ChronoDistill WSI
                # Standardize each component strictly using TCGA training mean/SD
                z_tr_cl = (r_tr_cl - np.mean(r_tr_cl)) / max(np.std(r_tr_cl), 1e-6)
                z_ex_cl = (r_ex_cl - np.mean(r_tr_cl)) / max(np.std(r_tr_cl), 1e-6)
                z_tr_std = (r_tr_std - np.mean(r_tr_std)) / max(np.std(r_tr_std), 1e-6)
                z_ex_std = (r_ex_std - np.mean(r_tr_std)) / max(np.std(r_tr_std), 1e-6)
                z_tr_cd = (r_tr_cd - np.mean(r_tr_cd)) / max(np.std(r_tr_cd), 1e-6)
                z_ex_cd = (r_ex_cd - np.mean(r_tr_cd)) / max(np.std(r_tr_cd), 1e-6)

                c_cl_plus_std = harrell_cindex(t_ex, z_ex_cl + 0.5 * z_ex_std, e_ex)
                c_cl_plus_cd = harrell_cindex(t_ex, z_ex_cl + 0.5 * z_ex_cd, e_ex)

                # Multivariable Cox on CPTAC-3: ChronoDistill H&E adjusted for actual CPTAC-3 Age (+ Stage)
                mv_df = pd.DataFrame({"t": t_ex, "e": e_ex, "age_z": (age_ex - np.mean(age_ex)) / max(np.std(age_ex), 1e-6), "chrono_z": (r_ex_cd - np.mean(r_ex_cd)) / max(np.std(r_ex_cd), 1e-6)})
                base_cols = ["age_z"]
                if has_stg:
                    mv_df["stage_z"] = (stg_ex - np.mean(stg_ex)) / max(np.std(stg_ex), 1e-6)
                    base_cols.append("stage_z")
                cph_base = CoxPHFitter(penalizer=0.01).fit(mv_df[["t", "e"] + base_cols], duration_col="t", event_col="e")
                cph_full = CoxPHFitter(penalizer=0.01).fit(mv_df[["t", "e"] + base_cols + ["chrono_z"]], duration_col="t", event_col="e")
                lr_stat = float(2.0 * (cph_full.log_likelihood_ - cph_base.log_likelihood_))
                lr_p = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))
                hr_cd = float(np.exp(cph_full.params_["chrono_z"]))
                wald_p = float(cph_full.summary.loc["chrono_z", "p"])

                c_orth = harrell_cindex(t_ex, r_ex_orth, e_ex) if not np.all(np.isnan(r_ex_orth)) else np.nan
                clin_util_rows.append({
                    "cancer": c, "n_cptac": len(t_ex), "deaths_cptac": int(e_ex.sum()),
                    "c_std_wsi": harrell_cindex(t_ex, r_ex_std, e_ex),
                    "c_chrono_wsi": harrell_cindex(t_ex, r_ex_cd, e_ex),
                    "c_chrono_orth_rna_wsi": c_orth,
                    "c_clin_only": c_clin_only,
                    "c_clin_plus_std_wsi": c_cl_plus_std,
                    "c_clin_plus_chrono_wsi": c_cl_plus_cd,
                    "mv_chrono_hr_per_sd": hr_cd,
                    "mv_chrono_wald_p": wald_p,
                    "mv_lr_chi2": lr_stat,
                    "mv_lr_p": lr_p,
                })
                print(
                    f"  [ClinUtil] {c:5s}: Clin={c_clin_only:.3f} | StdWSI={harrell_cindex(t_ex, r_ex_std, e_ex):.3f} | "
                    f"Chrono={harrell_cindex(t_ex, r_ex_cd, e_ex):.3f} | OrthRNA-Chrono={c_orth if pd.notna(c_orth) else -1:.3f} | "
                    f"Clin+Std={c_cl_plus_std:.3f} vs Clin+Chrono={c_cl_plus_cd:.3f} | MV HR={hr_cd:.2f} (LR P={lr_p:.3f})"
                )

                # Calibration, IBS, Fixed-Cutoff Risk-Group Stability & DCA (at 24m)
                horizon = 24.0 if np.sum(t_ex > 24.0) >= 15 else 12.0
                for mname, rtr, rex in [
                    ("Std_Cox", r_tr_std, r_ex_std),
                    ("SISC_Cox", r_tr_sisc, r_ex_sisc),
                    ("ChronoDistill", r_tr_cd, r_ex_cd),
                    ("Clinical_Only", r_tr_cl, r_ex_cl),
                ]:
                    ibs = ipcw_ibs(t_tr, e_tr, rtr, t_ex, e_ex, rex)
                    auc_h = ipcw_auc_at_horizon(t_tr, e_tr, t_ex, e_ex, rex, horizon)
                    slope, obs_r, pred_r, cal_diff, oe = calibration_slope_intercept(t_tr, e_tr, rtr, t_ex, e_ex, rex, horizon)
                    # Fixed training-median cutoff applied zero-shot to CPTAC-3
                    cut = float(np.median(rtr))
                    hi = rex >= cut
                    hi_frac = float(np.mean(hi))
                    # External KM HR for high vs low
                    hr_grp = np.nan
                    if hi.sum() >= 5 and (~hi).sum() >= 5:
                        try:
                            cph_g = CoxPHFitter(penalizer=0.01).fit(pd.DataFrame({"t": t_ex, "e": e_ex, "hi": hi.astype(int)}), duration_col="t", event_col="e")
                            hr_grp = float(np.exp(cph_g.params_["hi"]))
                        except Exception:
                            pass
                    sp_h, _ = breslow_survival_at_t(t_tr, e_tr, rtr, rex, horizon)
                    nb_m, nb_a = dca_net_benefit(t_ex, e_ex, 1.0 - sp_h, horizon, dca_thresholds)
                    dca_store[f"{c}_{mname}_nb"] = nb_m
                    dca_store[f"{c}_all_nb"] = nb_a
                    calib_rows.append({
                        "cancer": c, "model": mname, "horizon_mo": horizon,
                        "ibs": ibs, "auc_horizon": auc_h,
                        "cal_slope": slope, "obs_risk": obs_r, "pred_risk": pred_r,
                        "cal_oe_ratio": oe, "fixed_cut_hi_frac": hi_frac,
                        "fixed_cut_drift": abs(hi_frac - 0.50),
                        "fixed_cut_hr": hr_grp,
                        "dca_nb_at_30pct": float(nb_m[4]),
                        "dca_all_at_30pct": float(nb_a[4]),
                    })

                # TRIPOD+AI Demographic Subgroups on CPTAC-3 ChronoDistill
                sex_arr = ex_df["sex"].astype(str).str.lower().values
                for grp_name, gm in [
                    ("Sex: Female", sex_arr == "female"),
                    ("Sex: Male", sex_arr == "male"),
                    ("Age: <65", age_ex < 65),
                    ("Age: >=65", age_ex >= 65),
                ]:
                    if gm.sum() >= 15 and e_ex[gm].sum() >= 5:
                        fairness_rows.append({
                            "cohort": f"CPTAC-3 {c} (UNI2-h ChronoDistill)",
                            "subgroup": grp_name, "n": int(gm.sum()), "deaths": int(e_ex[gm].sum()),
                            "c_std": harrell_cindex(t_ex[gm], r_ex_std[gm], e_ex[gm]),
                            "c_mitigated": harrell_cindex(t_ex[gm], r_ex_cd[gm], e_ex[gm]),
                        })

    # 10,000-resample paired stratified bootstrap + per-cancer 95% CIs + DerSimonian-Laird meta-analysis
    print("\n=== 10,000-Resample Paired Stratified Bootstrap & DerSimonian-Laird Meta-Analysis (CPTAC-3) ===")
    def fast_cindex(t, r, e):
        ti = t[:, None]; tj = t[None, :]
        ei = e[:, None]; ej = e[None, :]
        valid = ((ei == 1) & (ti < tj)) | ((ei == 1) & (ej == 0) & (ti == tj))
        denom = valid.sum()
        if denom == 0:
            return np.nan
        ri = r[:, None]; rj = r[None, :]
        conc = ((ri > rj) & valid).sum() + 0.5 * ((ri == rj) & valid).sum()
        return float(conc / denom)

    rng = np.random.default_rng(42)
    n_boot = 10000
    for feat_key in ["X_mean", "X_l2"]:
        plist = per_cancer_preds[feat_key]
        for comp in ["strat", "sisc", "chrono"]:
            per_c_deltas, per_c_vars = [], []
            boot_mat = np.zeros((n_boot, len(plist)))
            boot_ev = np.zeros((n_boot, len(plist)))
            for j, d in enumerate(plist):
                obs_d = fast_cindex(d["t"], d[comp], d["e"]) - fast_cindex(d["t"], d["std"], d["e"])
                n = len(d["t"])
                for b in range(n_boot):
                    idx = rng.integers(0, n, size=n)
                    ev = d["e"][idx]
                    if ev.sum() < 2:
                        boot_mat[b, j] = np.nan
                        continue
                    ca = fast_cindex(d["t"][idx], d[comp][idx], ev)
                    cb = fast_cindex(d["t"][idx], d["std"][idx], ev)
                    boot_mat[b, j] = ca - cb
                    boot_ev[b, j] = float(ev.sum())
                valid_b = boot_mat[:, j][~np.isnan(boot_mat[:, j])]
                se_j = float(np.std(valid_b, ddof=1))
                ci_lo, ci_hi = float(np.percentile(valid_b, 2.5)), float(np.percentile(valid_b, 97.5))
                per_c_deltas.append(obs_d)
                per_c_vars.append(se_j ** 2)
                meta_rows.append({
                    "pooling": feat_key, "comparison": f"{comp}_vs_std", "scope": d["cancer"],
                    "delta_c": obs_d, "ci_lo": ci_lo, "ci_hi": ci_hi, "se": se_j,
                    "p_two_sided": float(2.0 * min(np.mean(valid_b <= 0), np.mean(valid_b >= 0))),
                    "i2_pct": np.nan,
                })
            # Stratified unweighted & event-weighted pooled bootstrap
            valid_rows = ~np.any(np.isnan(boot_mat), axis=1)
            unw_boot = np.mean(boot_mat[valid_rows], axis=1)
            evw_boot = np.sum(boot_mat[valid_rows] * boot_ev[valid_rows], axis=1) / np.sum(boot_ev[valid_rows], axis=1)
            mu_dl, se_dl, dl_lo, dl_hi, p_dl, tau2, i2 = dersimonian_laird(per_c_deltas, per_c_vars)

            obs_unw = float(np.mean(per_c_deltas))
            p_unw = float(2.0 * min(np.mean(unw_boot <= 0), np.mean(unw_boot >= 0)))
            meta_rows.append({
                "pooling": feat_key, "comparison": f"{comp}_vs_std", "scope": "5-Cancer_Bootstrap_Unweighted",
                "delta_c": obs_unw, "ci_lo": float(np.percentile(unw_boot, 2.5)), "ci_hi": float(np.percentile(unw_boot, 97.5)),
                "se": float(np.std(unw_boot, ddof=1)), "p_two_sided": p_unw, "i2_pct": np.nan,
            })
            meta_rows.append({
                "pooling": feat_key, "comparison": f"{comp}_vs_std", "scope": "5-Cancer_Bootstrap_EventWeighted",
                "delta_c": float(np.average(per_c_deltas, weights=[d["e"].sum() for d in plist])),
                "ci_lo": float(np.percentile(evw_boot, 2.5)), "ci_hi": float(np.percentile(evw_boot, 97.5)),
                "se": float(np.std(evw_boot, ddof=1)),
                "p_two_sided": float(2.0 * min(np.mean(evw_boot <= 0), np.mean(evw_boot >= 0))), "i2_pct": np.nan,
            })
            meta_rows.append({
                "pooling": feat_key, "comparison": f"{comp}_vs_std", "scope": "5-Cancer_DerSimonianLaird_RE",
                "delta_c": mu_dl, "ci_lo": dl_lo, "ci_hi": dl_hi, "se": se_dl, "p_two_sided": p_dl, "i2_pct": i2,
            })
            print(
                f"  [{feat_key}] {comp:6s} vs std: 10k-Boot Unw={obs_unw:+.3f} (P={p_unw:.4f}) | "
                f"DL-Meta={mu_dl:+.3f} [{dl_lo:+.3f}, {dl_hi:+.3f}] (P={p_dl:.4f}, I2={i2:.1f}%)"
            )

    pd.DataFrame(meta_rows).to_csv(os.path.join(RES_DIR, "v2_cptac3_10k_bootstrap_and_dl_meta.csv"), index=False)
    pd.DataFrame(clin_util_rows).to_csv(os.path.join(RES_DIR, "v2_cptac3_clinical_utility_and_teacher_audit.csv"), index=False)
    pd.DataFrame(calib_rows).to_csv(os.path.join(RES_DIR, "v2_cptac3_calibration_ibs_dca_stability.csv"), index=False)
    np.savez_compressed(os.path.join(RES_DIR, "v2_dca_curves.npz"), **dca_store)

    # ------------------------------------------------------------------
    # MODULE 6B: METABRIC Schoenfeld PH Diagnostic + OncoSG EGFR Stratification + Subgroups
    # ------------------------------------------------------------------
    print("\n=== MODULE 6B: METABRIC PH Test, OncoSG EGFR Stratification & Demographic Subgroups ===")
    diag_rows = []
    # METABRIC BRCA
    df_tb = pd.read_parquet(os.path.join(RNA_DIR, "tcga_brca.parquet")).set_index("patient_id")
    df_mb = pd.read_parquet(os.path.join(RNA_DIR, "ext_metabric.parquet")).set_index("patient_id")
    clin_tb = tcga_clin[tcga_clin["cancer"] == "BRCA"].drop_duplicates("patient_id").set_index("patient_id")
    clin_mb = pd.read_csv(os.path.join(RNA_DIR, "metabric_clin_full.csv")).drop_duplicates("patient_id").set_index("patient_id")
    common_g = sorted(set(df_tb.columns) & set(df_mb.columns))
    tr_p = [p for p in df_tb.index if p in clin_tb.index and pd.notna(pd.to_numeric(clin_tb.loc[p, "OS_MONTHS"], errors="coerce")) and float(clin_tb.loc[p, "OS_MONTHS"]) > 0 and pd.notna(_parse_event(clin_tb.loc[p, "OS_STATUS"]))]
    ex_p = [p for p in df_mb.index if p in clin_mb.index and pd.notna(clin_mb.loc[p, "OS_MONTHS_x"]) and float(clin_mb.loc[p, "OS_MONTHS_x"]) > 0]
    Xtr = StandardScaler().fit_transform(np.nan_to_num(df_tb.loc[tr_p, common_g].values, 0.0))
    Xex = StandardScaler().fit_transform(np.nan_to_num(df_mb.loc[ex_p, common_g].values, 0.0))
    t_tr_b = clin_tb.loc[tr_p, "OS_MONTHS"].astype(float).values
    e_tr_b = clin_tb.loc[tr_p, "OS_STATUS"].apply(_parse_event).astype(int).values
    t_ex_b = clin_mb.loc[ex_p, "OS_MONTHS_x"].astype(float).values
    e_ex_b = clin_mb.loc[ex_p, "event"].astype(int).values
    w_b = fit_cox_standard(Xtr, t_tr_b, e_tr_b, l2=50.0)
    r_tr_b, r_ex_b = Xtr @ w_b, Xex @ w_b
    cph_mb = CoxPHFitter(penalizer=1e-4).fit(pd.DataFrame({"t": t_ex_b, "e": e_ex_b, "risk": r_ex_b}), duration_col="t", event_col="e")
    ph_res = proportional_hazard_test(cph_mb, pd.DataFrame({"t": t_ex_b, "e": e_ex_b, "risk": r_ex_b}), time_transform="rank")
    ph_p = float(ph_res.p_value[0])
    auc5_mb = ipcw_auc_at_horizon(t_tr_b, e_tr_b, t_ex_b, e_ex_b, r_ex_b, 60.0)
    ibs_mb = ipcw_ibs(t_tr_b, e_tr_b, r_tr_b, t_ex_b, e_ex_b, r_ex_b)
    diag_rows.append({"cohort": "METABRIC_BRCA", "test": "Schoenfeld_PH_and_5yAUC", "n": len(ex_p), "deaths": int(e_ex_b.sum()), "c_index": harrell_cindex(t_ex_b, r_ex_b, e_ex_b), "auc5y": auc5_mb, "ibs": ibs_mb, "ph_p": ph_p})
    print(f"  METABRIC BRCA (n={len(ex_p)}): C={harrell_cindex(t_ex_b, r_ex_b, e_ex_b):.3f}, AUC5y={auc5_mb:.3f}, IBS={ibs_mb:.3f}, Schoenfeld PH P={ph_p:.4g}")

    # METABRIC Age subgroups
    age_mb = pd.to_numeric(clin_mb.loc[ex_p, "AGE_AT_DIAGNOSIS"], errors="coerce").values
    for gname, gm in [("Age: <65", age_mb < 65), ("Age: >=65", age_mb >= 65)]:
        fairness_rows.append({"cohort": "METABRIC BRCA (281-gene RNA)", "subgroup": gname, "n": int(gm.sum()), "deaths": int(e_ex_b[gm].sum()), "c_std": harrell_cindex(t_ex_b[gm], r_ex_b[gm], e_ex_b[gm]), "c_mitigated": np.nan})

    # OncoSG East Asian LUAD stratified by EGFR mutation
    df_tl = pd.read_parquet(os.path.join(RNA_DIR, "tcga_luad.parquet")).set_index("patient_id")
    df_osg = pd.read_parquet(os.path.join(RNA_DIR, "ext_oncosg_luad.parquet")).set_index("patient_id")
    clin_tl = tcga_clin[tcga_clin["cancer"] == "LUAD"].drop_duplicates("patient_id").set_index("patient_id")
    clin_osg = pd.read_csv(os.path.join(RNA_DIR, "oncosg_clin_full.csv")).drop_duplicates("patient_id").set_index("patient_id")
    common_gl = sorted(set(df_tl.columns) & set(df_osg.columns))
    tr_pl = [p for p in df_tl.index if p in clin_tl.index and pd.notna(pd.to_numeric(clin_tl.loc[p, "OS_MONTHS"], errors="coerce")) and float(clin_tl.loc[p, "OS_MONTHS"]) > 0 and pd.notna(_parse_event(clin_tl.loc[p, "OS_STATUS"]))]
    ex_pl = [p for p in df_osg.index if p in clin_osg.index and pd.notna(clin_osg.loc[p, "OS_MONTHS_x"]) and float(clin_osg.loc[p, "OS_MONTHS_x"]) > 0]
    Xtr_l = StandardScaler().fit_transform(np.nan_to_num(df_tl.loc[tr_pl, common_gl].values, 0.0))
    Xex_l = StandardScaler().fit_transform(np.nan_to_num(df_osg.loc[ex_pl, common_gl].values, 0.0))
    t_tr_l = clin_tl.loc[tr_pl, "OS_MONTHS"].astype(float).values
    e_tr_l = clin_tl.loc[tr_pl, "OS_STATUS"].apply(_parse_event).astype(int).values
    t_ex_l = clin_osg.loc[ex_pl, "OS_MONTHS_x"].astype(float).values
    e_ex_l = clin_osg.loc[ex_pl, "event"].astype(int).values
    w_l = fit_cox_standard(Xtr_l, t_tr_l, e_tr_l, l2=50.0)
    r_tr_l, r_ex_l = Xtr_l @ w_l, Xex_l @ w_l
    egfr_arr = clin_osg.loc[ex_pl, "EGFR_MUT"].fillna(0).astype(int).values
    for tag, m in [("All_EastAsian", np.ones(len(ex_pl), dtype=bool)), ("EGFR_Mutant", egfr_arr == 1), ("EGFR_Wildtype", egfr_arr == 0)]:
        c_v = harrell_cindex(t_ex_l[m], r_ex_l[m], e_ex_l[m])
        diag_rows.append({"cohort": f"OncoSG_LUAD_{tag}", "test": "EGFR_Stratified", "n": int(m.sum()), "deaths": int(e_ex_l[m].sum()), "c_index": c_v, "auc5y": ipcw_auc_at_horizon(t_tr_l, e_tr_l, t_ex_l[m], e_ex_l[m], r_ex_l[m], 60.0), "ibs": np.nan, "ph_p": np.nan})
        fairness_rows.append({"cohort": "OncoSG East Asian LUAD (281-gene RNA)", "subgroup": tag, "n": int(m.sum()), "deaths": int(e_ex_l[m].sum()), "c_std": c_v, "c_mitigated": np.nan})
        print(f"  OncoSG LUAD [{tag:14s}]: n={m.sum():3d}, deaths={e_ex_l[m].sum():2d}, C={c_v:.3f}")

    pd.DataFrame(diag_rows).to_csv(os.path.join(RES_DIR, "v2_metabric_ph_and_oncosg_egfr.csv"), index=False)
    pd.DataFrame(fairness_rows).to_csv(os.path.join(RES_DIR, "v2_subgroup_fairness.csv"), index=False)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", nargs="+", default=["1", "2", "3", "456"])
    args = ap.parse_args()

    meta = pd.read_csv(os.path.join(DATA_DIR, "aligned_10cancer_meta.csv"))
    tcga_clin = pd.read_csv(os.path.join(DATA_DIR, "tcga_10cancer_clinical.csv"))
    cptac_full = pd.read_csv(os.path.join(RNA_DIR, "gdc_cptac3_clinical_full.csv"))
    npz = np.load(os.path.join(DATA_DIR, "aligned_10cancer_honeybee.npz"), allow_pickle=True)

    if "1" in args.modules:
        run_module1_clean_rna_probe(meta)
    if "2" in args.modules:
        run_module2_nlp_and_discrete_cbm(meta, npz)
    if "3" in args.modules:
        run_module3_censoring_and_strata(meta, npz)
    if "456" in args.modules:
        run_modules4_5_6(meta, npz, tcga_clin, cptac_full)
    print(f"\nCOMPLETED MODULES {args.modules}.")

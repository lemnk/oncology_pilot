"""
Gate-3 Pilot Verification for Blueprint 1:
Censoring Shortcuts & Chronological Leakage in Multimodal Oncology Benchmarks
+ Site-Stratified Cox Partial Likelihood Fix.

100% real public data:
  - TCGA PanCancer Atlas 10-cancer clinical/survival data (cBioPortal)
  - TCGA-Reports machine-readable pathology report corpus (Kefeli & Tatonetti, Patterns 2024)
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import re
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(RES_DIR, exist_ok=True)


def safe_cindex(times, scores, events):
    if events.sum() < 2 or len(times) < 5:
        return np.nan
    try:
        # lifelines: higher predicted_scores = longer survival; we pass -risk_score
        return float(concordance_index(times, -scores, events))
    except Exception:
        return np.nan


def within_site_cindex(times, scores, events, sites, min_events=3):
    """Compute sample-weighted average C-index strictly within each hospital (TSS)."""
    vals, weights = [], []
    for s in np.unique(sites):
        m = (sites == s)
        if events[m].sum() >= min_events and m.sum() >= 6:
            c = safe_cindex(times[m], scores[m], events[m])
            if not np.isnan(c):
                vals.append(c)
                weights.append(int(events[m].sum()))
    if not vals:
        return np.nan
    return float(np.average(vals, weights=weights))


def fit_l2_cox(X, times, events, l2=10.0, strata=None):
    """
    Fast, exact Breslow L2-regularized Cox PH solver via L-BFGS-B.
    If `strata` is provided, computes the exact Site-Stratified Cox partial log-likelihood
    (each risk set is restricted strictly to patients from the same hospital).
    """
    n, p = X.shape
    if strata is None:
        groups = [np.arange(n)]
    else:
        groups = []
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            if events[idx].sum() >= 1 and len(idx) >= 2:
                groups.append(idx)

    # Pre-sort each stratum by descending time for O(n) cumulative risk-set computation
    sorted_groups = []
    for idx in groups:
        order = idx[np.argsort(-times[idx], kind="mergesort")]
        sorted_groups.append((X[order], events[order]))

    n_events = max(1.0, float(events.sum()))

    def loss_and_grad(w):
        loss = 0.5 * l2 * np.dot(w, w)
        grad = l2 * w
        for Xg, eg in sorted_groups:
            eta = np.clip(Xg @ w, -30.0, 30.0)
            exp_eta = np.exp(eta)
            # cumsum along descending time = sum_{j: t_j >= t_i} exp(eta_j)
            cum_exp = np.cumsum(exp_eta)
            ev_mask = (eg == 1)
            if not np.any(ev_mask):
                continue
            loss += -np.sum(eta[ev_mask] - np.log(cum_exp[ev_mask] + 1e-12)) / n_events

            # Gradient wrt eta: -e_i + exp(eta_i) * sum_{k: t_k <= t_i, e_k=1} 1 / cum_exp[k]
            inv_cum = np.where(ev_mask, 1.0 / (cum_exp + 1e-12), 0.0)
            # suffix sum since times are descending: for index i, need sum over k >= i
            rev_cumsum = np.cumsum(inv_cum[::-1])[::-1]
            d_eta = (-eg + exp_eta * rev_cumsum) / n_events
            grad += Xg.T @ d_eta
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    return res.x


# Regex for post-surgical chronological leakage tokens in surgical pathology reports
POST_SURGICAL_PATTERNS = {
    "pTNM_stage": re.compile(r"\b(p[tnm][0-4x][a-c]?|yp[tnm][0-4x]|ajcc|stage\s+[ivx1-4][a-c]?)\b", re.I),
    "lymph_nodes": re.compile(r"\b(lymph\s+nodes?|nodal\s+metastas|sentinel\s+node|\d+\s*/\s*\d+\s*nodes?)\b", re.I),
    "margins": re.compile(r"\b(surgical\s+margin|resection\s+margin|margins?\s+(are|is)?\s*(free|negative|positive|involved|uninvolved))\b", re.I),
    "ihc_molecular": re.compile(r"\b(immunohistochem|ihc|her2|er\s*positive|pr\s*positive|ki-?67|p53|egfr|kras|braf|msi|mlh1|msh2)\b", re.I),
}

REDACT_REGEX = re.compile(
    r"\b(p[tnm][0-4x][a-c]?|yp[tnm][0-4x]|ajcc|stage\s+[ivx1-4][a-c]?|"
    r"lymph\s+nodes?|nodal\s+metastas\w*|sentinel\s+node\w*|metastat\w*|metastas\w*|"
    r"surgical\s+margin\w*|resection\s+margin\w*|margin\w*|"
    r"immunohistochem\w*|ihc|her2|ki-?67|mlh1|msh2|msh6|pms2|"
    r"cm|mm|grams?|weight|resection|lobectomy|mastectomy|colectomy|nephrectomy|hysterectomy)\b",
    re.I,
)


def load_data():
    clin = pd.read_csv(f"{DATA_DIR}/tcga_10cancer_clinical.csv")
    clin["OS_MONTHS"] = pd.to_numeric(clin["OS_MONTHS"], errors="coerce")
    clin["event"] = clin["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    clin = clin.dropna(subset=["OS_MONTHS", "tss"]).copy()
    clin = clin[clin["OS_MONTHS"] > 0].copy()

    # Locate unzipped TCGA_Reports.csv
    rep_path = None
    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            if fn.lower() == "tcga_reports.csv":
                rep_path = os.path.join(root, fn)
                break
    reports = None
    if rep_path and os.path.exists(rep_path):
        reports = pd.read_csv(rep_path)
        # Normalize patient_id column (first 12 chars: TCGA-XX-YYYY)
        id_col = [c for c in reports.columns if "patient" in c.lower() or "id" in c.lower() or "filename" in c.lower()][0]
        text_col = [c for c in reports.columns if "text" in c.lower() or "report" in c.lower()][0]
        reports["patient_id"] = reports[id_col].astype(str).str.slice(0, 12)
        reports["report_text"] = reports[text_col].fillna("").astype(str)
        reports = reports.drop_duplicates(subset=["patient_id"])[["patient_id", "report_text"]]
        print(f"Loaded TCGA-Reports: {len(reports)} unique patients from {rep_path}")
    else:
        print("WARNING: TCGA_Reports.csv not found!")
    return clin, reports


def run_experiment_a(clin):
    print("\n" + "=" * 95)
    print("EXPERIMENT A: PURE HOSPITAL-ID (TSS) SHORTCUT & ADMINISTRATIVE CENSORING AUDIT (10 CANCERS)")
    print("=" * 95)
    rows = []
    for cancer, df in clin.groupby("cancer"):
        df = df.reset_index(drop=True)
        times = df["OS_MONTHS"].values
        events = df["event"].values
        sites = df["tss"].values

        # Test whether censoring follow-up time differs significantly across hospitals (sites with >=10 censored)
        cens_groups = [g["OS_MONTHS"].values for _, g in df[df["event"] == 0].groupby("tss") if len(g) >= 10]
        kw_p = stats.kruskal(*cens_groups).pvalue if len(cens_groups) >= 2 else np.nan

        # Event rate spread across hospitals with >=15 patients
        site_stats = df.groupby("tss").agg(n=("event", "count"), ev=("event", "mean"), med_t=("OS_MONTHS", "median"))
        big = site_stats[site_stats["n"] >= 15]
        ev_spread = (big["ev"].max() - big["ev"].min()) if len(big) >= 2 else np.nan
        med_t_ratio = (big["med_t"].max() / max(0.5, big["med_t"].min())) if len(big) >= 2 else np.nan

        # Pure Hospital-ID (TSS) one-hot Cox model under 5-fold Random Stratified CV
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_rand = np.zeros(len(df))
        for tr, va in skf.split(df, events):
            X_tr = ohe.fit_transform(sites[tr].reshape(-1, 1))
            X_va = ohe.transform(sites[va].reshape(-1, 1))
            w = fit_l2_cox(X_tr, times[tr], events[tr], l2=1.0)
            oof_rand[va] = X_va @ w

        c_tss_rand = safe_cindex(times, oof_rand, events)
        c_tss_within = within_site_cindex(times, oof_rand, events, sites)

        # Compare to Stage + Age (post-surgical clinical baseline) under Site-Disjoint CV
        rows.append({
            "cancer": cancer,
            "N": len(df),
            "events": int(events.sum()),
            "n_sites": int(df["tss"].nunique()),
            "ev_rate_spread": round(float(ev_spread), 3) if not np.isnan(ev_spread) else np.nan,
            "med_followup_ratio": round(float(med_t_ratio), 1) if not np.isnan(med_t_ratio) else np.nan,
            "cens_kw_p": float(kw_p) if not np.isnan(kw_p) else np.nan,
            "TSS_only_RandomCV_Cidx": round(c_tss_rand, 4),
            "TSS_only_WithinSite_Cidx": round(c_tss_within, 4),
        })
    res_a = pd.DataFrame(rows).sort_values("TSS_only_RandomCV_Cidx", ascending=False)
    print(res_a.to_string(index=False))
    print(f"\n>>> Mean Pure-Hospital-ID C-index (Random 5-fold CV, ZERO biology): {res_a['TSS_only_RandomCV_Cidx'].mean():.4f}")
    print(f">>> Max  Pure-Hospital-ID C-index (Random 5-fold CV, ZERO biology): {res_a['TSS_only_RandomCV_Cidx'].max():.4f} ({res_a.iloc[0]['cancer']})")
    print(f">>> Mean Within-Hospital C-index of same model (true ranking):      {res_a['TSS_only_WithinSite_Cidx'].mean():.4f}")
    res_a.to_csv(f"{RES_DIR}/exp_a_tss_censoring_audit.csv", index=False)
    return res_a


def run_experiment_b_and_c(clin, reports):
    if reports is None:
        return None
    df_all = clin.merge(reports, on="patient_id", how="inner")
    print("\n" + "=" * 95)
    print(f"EXPERIMENTS B & C: TCGA-REPORTS HOSPITAL FINGERPRINT, CHRONOLOGICAL LEAKAGE & SITE-STRATIFIED COX FIX (N={len(df_all)})")
    print("=" * 95)

    rows = []
    for cancer, df in df_all.groupby("cancer"):
        df = df.reset_index(drop=True)
        if len(df) < 120 or df["event"].sum() < 25:
            continue
        texts = df["report_text"].values
        times = df["OS_MONTHS"].values
        events = df["event"].values
        sites = df["tss"].values

        # B1: Post-surgical leakage prevalence
        ptnm_pct = np.mean([bool(POST_SURGICAL_PATTERNS["pTNM_stage"].search(t)) for t in texts]) * 100
        node_pct = np.mean([bool(POST_SURGICAL_PATTERNS["lymph_nodes"].search(t)) for t in texts]) * 100
        marg_pct = np.mean([bool(POST_SURGICAL_PATTERNS["margins"].search(t)) for t in texts]) * 100

        # B2: Can a trivial TF-IDF classifier predict the Hospital (TSS) directly from "cleaned" TCGA-Reports?
        site_counts = df["tss"].value_counts()
        keep_sites = site_counts[site_counts >= 15].index
        sub = df[df["tss"].isin(keep_sites)].reset_index(drop=True)
        tss_acc, tss_f1 = np.nan, np.nan
        if len(keep_sites) >= 3:
            vec_s = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            Xs = vec_s.fit_transform(sub["report_text"].values)
            ys = sub["tss"].values
            skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            preds = np.empty_like(ys)
            for tr, va in skf_s.split(Xs, ys):
                clf = LogisticRegression(C=5.0, max_iter=500)
                clf.fit(Xs[tr], ys[tr])
                preds[va] = clf.predict(Xs[va])
            tss_acc = accuracy_score(ys, preds)
            tss_f1 = f1_score(ys, preds, average="macro")

        # B3 & C: Text-based Cox survival under Random CV vs. Site-Disjoint CV vs. Redacted Text vs. Site-Stratified Cox Fix
        # Precompute 64-dim SVD embeddings inside each fold (zero leakage!)
        def eval_text_cox(text_arr, split_mode="random", stratified_loss=False, l2=15.0):
            if split_mode == "random":
                splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(text_arr, events)
            else:
                splitter = GroupKFold(n_splits=5).split(text_arr, events, groups=sites)
            oof = np.zeros(len(text_arr))
            for tr, va in splitter:
                vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                X_tr_sp = vec.fit_transform(text_arr[tr])
                X_va_sp = vec.transform(text_arr[va])
                n_comp = min(48, X_tr_sp.shape[1] - 1, X_tr_sp.shape[0] - 2)
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                X_tr = svd.fit_transform(X_tr_sp)
                X_va = svd.transform(X_va_sp)
                scaler = StandardScaler()
                X_tr = scaler.fit_transform(X_tr)
                X_va = scaler.transform(X_va)
                w = fit_l2_cox(X_tr, times[tr], events[tr], l2=l2, strata=(sites[tr] if stratified_loss else None))
                oof[va] = X_va @ w
            return safe_cindex(times, oof, events), within_site_cindex(times, oof, events, sites), oof

        c_rand_pool, c_rand_within, oof_rand = eval_text_cox(texts, "random", stratified_loss=False)
        c_grp_pool, c_grp_within, oof_grp = eval_text_cox(texts, "group", stratified_loss=False)
        c_fix_pool, c_fix_within, oof_fix = eval_text_cox(texts, "group", stratified_loss=True)

        # Redacted text (removing post-surgical pTNM/nodes/margins/IHC) under Site-Disjoint CV
        redacted = np.array([REDACT_REGEX.sub(" ", t) for t in texts])
        c_red_pool, c_red_within, _ = eval_text_cox(redacted, "group", stratified_loss=False)

        rows.append({
            "cancer": cancer,
            "N_rep": len(df),
            "pTNM%": round(ptnm_pct, 1),
            "Nodes%": round(node_pct, 1),
            "Marg%": round(marg_pct, 1),
            "Site_Pred_Acc": round(tss_acc, 3) if not np.isnan(tss_acc) else np.nan,
            "Site_Pred_F1": round(tss_f1, 3) if not np.isnan(tss_f1) else np.nan,
            "RandCV_Pooled": round(c_rand_pool, 4),
            "SiteDisjoint_Pooled": round(c_grp_pool, 4),
            "Drop_Rand_to_Disj": round(c_rand_pool - c_grp_pool, 4),
            "Disj_Redacted": round(c_red_pool, 4),
            "PooledCox_WithinSite": round(c_grp_within, 4),
            "StratCox_WithinSite": round(c_fix_within, 4),
            "StratCox_Pooled": round(c_fix_pool, 4),
            "Fix_Gain_Pooled": round(c_fix_pool - c_grp_pool, 4),
            "Fix_Gain_Within": round(c_fix_within - c_grp_within, 4),
        })

    res_bc = pd.DataFrame(rows)
    print(res_bc.to_string(index=False))
    print("\n--- SUMMARY AVERAGES ACROSS CANCERS ---")
    print(f"Mean Hospital-ID Prediction Accuracy from 'Cleaned' TCGA-Reports: {res_bc['Site_Pred_Acc'].mean()*100:.1f}% (Macro-F1: {res_bc['Site_Pred_F1'].mean()*100:.1f}%)")
    print(f"Mean Post-Surgical Token Presence: pTNM/Stage={res_bc['pTNM%'].mean():.1f}%, LymphNodes={res_bc['Nodes%'].mean():.1f}%, Margins={res_bc['Marg%'].mean():.1f}%")
    print(f"Mean Text Survival C-index (Random 5-fold CV):                    {res_bc['RandCV_Pooled'].mean():.4f}")
    print(f"Mean Text Survival C-index (Site-Disjoint GroupKFold):            {res_bc['SiteDisjoint_Pooled'].mean():.4f} (Mean Drop: {res_bc['Drop_Rand_to_Disj'].mean():+.4f})")
    print(f"Mean Text Survival C-index (Site-Disjoint + Post-Op Redacted):    {res_bc['Disj_Redacted'].mean():.4f}")
    print(f"Mean Held-Out-Hospital Pooled C-index  | Pooled Cox vs Strat Cox: {res_bc['SiteDisjoint_Pooled'].mean():.4f} -> {res_bc['StratCox_Pooled'].mean():.4f} (Delta: {res_bc['Fix_Gain_Pooled'].mean():+.4f})")
    print(f"Mean Held-Out-Hospital Within-Site C   | Pooled Cox vs Strat Cox: {res_bc['PooledCox_WithinSite'].mean():.4f} -> {res_bc['StratCox_WithinSite'].mean():.4f} (Delta: {res_bc['Fix_Gain_Within'].mean():+.4f})")
    res_bc.to_csv(f"{RES_DIR}/exp_bc_reports_and_fix.csv", index=False)
    return res_bc


if __name__ == "__main__":
    clin, reports = load_data()
    run_experiment_a(clin)
    run_experiment_b_and_c(clin, reports)

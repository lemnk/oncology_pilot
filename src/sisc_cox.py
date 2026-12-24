"""
Site-Invariant, Censoring-Orthogonal Stratified Cox (SISC-Cox) & ChronoDistill.

Publication-grade convex survival learning and auditing primitives:
  - Per-fold Harrell's C-index, Within-Hospital C-index, Uno's IPCW C-index,
    and Censoring-Leakage C-index (|C_cens - 0.5|).
  - Standard Pooled Cox, IPCW-Weighted Cox, Site-Stratified Cox,
    SISC-Cox (Site-Stratified + Between-Site Risk Variance Penalty +
    Reverse-Cox Censoring-Orthogonal Penalty), and ChronoDistill
    (Privileged Cross-Modal Distillation into H&E-only inference).
  - Nested Site-Disjoint Inner CV for zero-leakage hyperparameter selection.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, StratifiedKFold
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index


# ---------------------------------------------------------------------------
# 1. Evaluation Metrics (Always Per-Fold — Zero OOF-Pooling Bias)
# ---------------------------------------------------------------------------

def harrell_cindex(times, risk_scores, events):
    """Standard Harrell's C-index. Higher risk_scores = shorter survival."""
    times = np.asarray(times, dtype=float)
    risk_scores = np.asarray(risk_scores, dtype=float)
    events = np.asarray(events, dtype=int)
    if events.sum() < 2 or len(times) < 5:
        return np.nan
    if np.allclose(risk_scores, risk_scores[0]):
        return 0.5
    try:
        return float(concordance_index(times, -risk_scores, events))
    except Exception:
        return np.nan


def censoring_leakage_cindex(times, risk_scores, events):
    """
    Reverse-event C-index: measures how well the model's risk score concordantly
    predicts administrative censoring time C (reverse indicator 1 - delta).
    Returns (raw_c_cens, abs_deviation_from_0.5).
    A biologically pure model should have abs_deviation near 0.0.
    """
    cens_ind = 1 - np.asarray(events, dtype=int)
    if cens_ind.sum() < 2 or len(times) < 5:
        return np.nan, np.nan
    c_raw = harrell_cindex(times, risk_scores, cens_ind)
    if np.isnan(c_raw):
        return np.nan, np.nan
    return c_raw, abs(c_raw - 0.5)


def within_site_cindex(times, risk_scores, events, sites, min_events=2, min_n=5):
    """
    Event-weighted average Harrell's C-index computed strictly within each hospital.
    A pure Hospital-ID shortcut receives EXACTLY 0.5000 (constant risk within site).
    """
    times = np.asarray(times, dtype=float)
    risk_scores = np.asarray(risk_scores, dtype=float)
    events = np.asarray(events, dtype=int)
    sites = np.asarray(sites)
    vals, weights = [], []
    for s in np.unique(sites):
        m = (sites == s)
        n_ev = int(events[m].sum())
        if n_ev >= min_events and m.sum() >= min_n:
            c = harrell_cindex(times[m], risk_scores[m], events[m])
            if not np.isnan(c):
                vals.append(c)
                weights.append(n_ev)
    if not vals:
        return np.nan
    return float(np.average(vals, weights=weights))


def fit_censoring_km(times, events):
    """Fit Kaplan-Meier estimate of censoring survival G(t) = P(C > t)."""
    kmf = KaplanMeierFitter()
    kmf.fit(np.asarray(times, dtype=float), event_observed=(1 - np.asarray(events, dtype=int)))
    return kmf


def eval_km_survival(kmf, t_query, floor=0.05):
    """Evaluate left-continuous G(t-) with lower floor to stabilize IPCW weights."""
    t_query = np.asarray(t_query, dtype=float)
    # Use small epsilon left shift to approximate G(t_i-)
    t_left = np.maximum(0.0, t_query - 1e-6)
    vals = kmf.predict(t_left).values
    return np.clip(vals, floor, 1.0)


def uno_ipcw_cindex(times_tr, events_tr, times_te, risk_te, events_te, tau_quantile=0.90):
    """
    Uno's Inverse Probability of Censoring Weighted (IPCW) C-index (Uno et al., 2011).
    Censoring-unbiased concordance estimator truncated at tau.
    """
    times_tr = np.asarray(times_tr, dtype=float)
    events_tr = np.asarray(events_tr, dtype=int)
    times_te = np.asarray(times_te, dtype=float)
    risk_te = np.asarray(risk_te, dtype=float)
    events_te = np.asarray(events_te, dtype=int)

    if events_te.sum() < 2 or len(times_te) < 5:
        return np.nan
    tau = float(np.quantile(times_tr, tau_quantile))
    kmf = fit_censoring_km(times_tr, events_tr)
    G_te = eval_km_survival(kmf, times_te, floor=0.05)

    ev_idx = np.where((events_te == 1) & (times_te < tau))[0]
    if len(ev_idx) < 2:
        return np.nan

    num = 0.0
    den = 0.0
    for i in ev_idx:
        t_i = times_te[i]
        r_i = risk_te[i]
        w_i = 1.0 / (G_te[i] ** 2)
        comp = times_te > t_i
        if not np.any(comp):
            continue
        r_j = risk_te[comp]
        conc = (r_i > r_j).astype(float) + 0.5 * (r_i == r_j).astype(float)
        num += w_i * float(np.sum(conc))
        den += w_i * float(len(r_j))
    if den <= 0.0:
        return np.nan
    return float(num / den)


# ---------------------------------------------------------------------------
# 2. Convex Survival Solvers (Exact Analytic Gradients via L-BFGS-B)
# ---------------------------------------------------------------------------

def _prepare_strata_groups(X, times, events, strata=None, sample_weights=None):
    n = X.shape[0]
    sw = np.ones(n, dtype=float) if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if strata is None:
        raw_groups = [np.arange(n)]
    else:
        strata = np.asarray(strata)
        raw_groups = []
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            if events[idx].sum() >= 1 and len(idx) >= 2:
                raw_groups.append(idx)
    sorted_groups = []
    total_w_events = 0.0
    for idx in raw_groups:
        order = idx[np.argsort(-times[idx], kind="mergesort")]
        ev_g = events[order].astype(float)
        sw_g = sw[order]
        total_w_events += float(np.sum(ev_g * sw_g))
        sorted_groups.append((X[order], ev_g, sw_g))
    return sorted_groups, max(1.0, total_w_events)


def _cox_loss_and_grad(w, sorted_groups, denom):
    loss = 0.0
    grad = np.zeros_like(w)
    for Xg, eg, swg in sorted_groups:
        eta = np.clip(Xg @ w, -25.0, 25.0)
        exp_eta = np.exp(eta)
        cum_exp = np.cumsum(exp_eta)
        ev_mask = (eg > 0.5)
        if not np.any(ev_mask):
            continue
        ew = eg * swg
        loss += -float(np.sum(ew[ev_mask] * (eta[ev_mask] - np.log(cum_exp[ev_mask] + 1e-12)))) / denom
        inv_cum = np.where(ev_mask, ew / (cum_exp + 1e-12), 0.0)
        rev_cumsum = np.cumsum(inv_cum[::-1])[::-1]
        d_eta = (-ew + exp_eta * rev_cumsum) / denom
        grad += Xg.T @ d_eta
    return loss, grad


def fit_cox_standard(X, times, events, l2=10.0):
    """Standard pooled L2-regularized Breslow Cox PH."""
    sorted_groups, denom = _prepare_strata_groups(X, times, events, strata=None)
    p = X.shape[1]

    def obj(w):
        loss, grad = _cox_loss_and_grad(w, sorted_groups, denom)
        return loss + 0.5 * l2 * float(np.dot(w, w)), grad + l2 * w

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


def fit_cox_ipcw(X, times, events, l2=10.0):
    """IPCW-weighted pooled Cox PH (weights events by 1 / G(t_i-))."""
    kmf = fit_censoring_km(times, events)
    G_vals = eval_km_survival(kmf, times, floor=0.10)
    sw = np.where(events == 1, 1.0 / G_vals, 1.0)
    # Normalize event weights to mean 1 so l2 scale stays comparable
    if events.sum() > 0:
        sw[events == 1] /= np.mean(sw[events == 1])
    sorted_groups, denom = _prepare_strata_groups(X, times, events, strata=None, sample_weights=sw)
    p = X.shape[1]

    def obj(w):
        loss, grad = _cox_loss_and_grad(w, sorted_groups, denom)
        return loss + 0.5 * l2 * float(np.dot(w, w)), grad + l2 * w

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


def fit_cox_stratified(X, times, events, sites, l2=10.0):
    """Exact Site-Stratified Breslow L2-regularized Cox PH."""
    sorted_groups, denom = _prepare_strata_groups(X, times, events, strata=sites)
    p = X.shape[1]

    def obj(w):
        loss, grad = _cox_loss_and_grad(w, sorted_groups, denom)
        return loss + 0.5 * l2 * float(np.dot(w, w)), grad + l2 * w

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


def compute_between_site_matrix(X, sites):
    """
    Compute weighted site-centroid matrix B (S_valid x p) such that
    B^T B = Sigma_between = (1/N) sum_s n_s (mu_s - mu)(mu_s - mu)^T.
    Using B directly keeps matrix-vector products O(S * p) instead of O(p^2)!
    """
    sites = np.asarray(sites)
    n = float(X.shape[0])
    mu = X.mean(axis=0, keepdims=True)
    rows = []
    for s in np.unique(sites):
        m = (sites == s)
        if m.sum() >= 2:
            rows.append(np.sqrt(m.sum() / n) * (X[m].mean(axis=0) - mu[0]))
    if not rows:
        return np.zeros((1, X.shape[1]), dtype=float)
    return np.vstack(rows)


def compute_censoring_direction(X, times, events, l2_cens=10.0):
    """
    Estimate the unit-norm covariance vector g_C = Sigma_X w_C / ||Sigma_X w_C||
    where w_C is the Reverse-Cox censoring hazard model fit on (t, 1 - delta).
    Penalizing (g_C^T w)^2 forces Cov(X w, X w_C) -> 0 without knowing test hospital IDs.
    """
    cens_ind = 1 - np.asarray(events, dtype=int)
    if cens_ind.sum() < 5:
        return np.zeros(X.shape[1], dtype=float)
    w_c = fit_cox_standard(X, times, cens_ind, l2=l2_cens)
    eta_c = X @ w_c
    eta_c = eta_c - np.mean(eta_c)
    if np.std(eta_c) < 1e-8:
        return np.zeros(X.shape[1], dtype=float)
    eta_c = eta_c / np.std(eta_c)
    Xc = X - X.mean(axis=0, keepdims=True)
    g_c = (Xc.T @ eta_c) / float(X.shape[0])
    norm = float(np.linalg.norm(g_c))
    return g_c / norm if norm > 1e-10 else np.zeros(X.shape[1], dtype=float)


def fit_sisc_cox(
    X,
    times,
    events,
    sites,
    l2=10.0,
    lam_site=10.0,
    lam_cens=5.0,
    use_stratified_loss=True,
    B_site=None,
    g_cens=None,
):
    """
    Site-Invariant, Censoring-Orthogonal Stratified Cox (SISC-Cox):
      min_w  L_strat_Cox(w)
           + (l2 / 2)       * ||w||_2^2
           + (lam_site / 2) * ||B_site w||_2^2       [between-site risk variance]
           + (lam_cens / 2) * (g_cens^T w)^2         [censoring-hazard covariance]

    Strictly convex, deterministic, O(S*p) penalty gradient, zero test-time site labels.
    """
    sorted_groups, denom = _prepare_strata_groups(
        X, times, events, strata=(sites if use_stratified_loss else None)
    )
    if B_site is None and lam_site > 0:
        B_site = compute_between_site_matrix(X, sites)
    if g_cens is None and lam_cens > 0:
        g_cens = compute_censoring_direction(X, times, events, l2_cens=max(5.0, l2))

    p = X.shape[1]

    def obj(w):
        loss, grad = _cox_loss_and_grad(w, sorted_groups, denom)
        loss += 0.5 * l2 * float(np.dot(w, w))
        grad += l2 * w
        if lam_site > 0 and B_site is not None:
            Bw = B_site @ w
            loss += 0.5 * lam_site * float(np.dot(Bw, Bw))
            grad += lam_site * (B_site.T @ Bw)
        if lam_cens > 0 and g_cens is not None:
            gw = float(np.dot(g_cens, w))
            loss += 0.5 * lam_cens * (gw * gw)
            grad += lam_cens * gw * g_cens
        return loss, grad

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


def fit_chronodistill_student(
    X_dep,
    teacher_risk,
    times,
    events,
    sites,
    alpha=0.5,
    l2=10.0,
    lam_site=10.0,
    lam_cens=5.0,
):
    """
    ChronoDistill (Site-Stratified Privileged Cross-Modal Distillation):
    Distills a debiased multimodal teacher's biological risk scores (standardized
    STRICTLY within each training hospital so zero hospital shift leaks to student)
    into a deployment-only modality X_dep (e.g., H&E UNI WSI only).

    Strictly convex joint objective:
      (1 - alpha) * L_strat_Cox(X_dep w)
      + (alpha / 2N) * ||X_dep w - teacher_within_site_z||_2^2
      + (l2 / 2) * ||w||_2^2 + (lam_site / 2) * ||B_site w||_2^2 + (lam_cens / 2) * (g_C^T w)^2
    """
    sites = np.asarray(sites)
    # Within-site standardize teacher risk so student learns ONLY intra-hospital biological ranking!
    t_z = np.zeros_like(teacher_risk, dtype=float)
    global_std = max(1e-6, float(np.std(teacher_risk)))
    global_mu = float(np.mean(teacher_risk))
    for s in np.unique(sites):
        m = (sites == s)
        if m.sum() >= 3 and np.std(teacher_risk[m]) > 1e-6:
            t_z[m] = (teacher_risk[m] - np.mean(teacher_risk[m])) / np.std(teacher_risk[m])
        else:
            t_z[m] = (teacher_risk[m] - global_mu) / global_std

    sorted_groups, denom = _prepare_strata_groups(X_dep, times, events, strata=sites)
    B_site = compute_between_site_matrix(X_dep, sites) if lam_site > 0 else None
    g_cens = compute_censoring_direction(X_dep, times, events, l2_cens=max(5.0, l2)) if lam_cens > 0 else None
    n = float(X_dep.shape[0])
    p = X_dep.shape[1]

    def obj(w):
        cox_l, cox_g = _cox_loss_and_grad(w, sorted_groups, denom)
        pred = X_dep @ w
        diff = pred - t_z
        mse_l = 0.5 * float(np.dot(diff, diff)) / n
        mse_g = (X_dep.T @ diff) / n

        loss = (1.0 - alpha) * cox_l + alpha * mse_l + 0.5 * l2 * float(np.dot(w, w))
        grad = (1.0 - alpha) * cox_g + alpha * mse_g + l2 * w

        if lam_site > 0 and B_site is not None:
            Bw = B_site @ w
            loss += 0.5 * lam_site * float(np.dot(Bw, Bw))
            grad += lam_site * (B_site.T @ Bw)
        if lam_cens > 0 and g_cens is not None:
            gw = float(np.dot(g_cens, w))
            loss += 0.5 * lam_cens * (gw * gw)
            grad += lam_cens * gw * g_cens
        return loss, grad

    res = minimize(obj, np.zeros(p), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


# ---------------------------------------------------------------------------
# 3. Nested Site-Disjoint Inner CV Hyperparameter Selection
# ---------------------------------------------------------------------------

def nested_select_l2(X_tr, t_tr, e_tr, s_tr, mode="standard", l2_grid=(1.0, 5.0, 20.0, 80.0)):
    """Select l2 strictly on inner hospital-disjoint folds."""
    n_sites = len(np.unique(s_tr))
    n_splits = min(3, n_sites)
    if n_splits < 2:
        return l2_grid[1]
    gkf = GroupKFold(n_splits=n_splits)
    best_l2, best_score = l2_grid[1], -1.0
    for l2 in l2_grid:
        fold_scores = []
        for itr, iva in gkf.split(X_tr, e_tr, groups=s_tr):
            if mode == "standard":
                w = fit_cox_standard(X_tr[itr], t_tr[itr], e_tr[itr], l2=l2)
            elif mode == "ipcw":
                w = fit_cox_ipcw(X_tr[itr], t_tr[itr], e_tr[itr], l2=l2)
            elif mode == "stratified":
                w = fit_cox_stratified(X_tr[itr], t_tr[itr], e_tr[itr], s_tr[itr], l2=l2)
            else:
                raise ValueError(mode)
            r = X_tr[iva] @ w
            c = harrell_cindex(t_tr[iva], r, e_tr[iva])
            if not np.isnan(c):
                fold_scores.append(c)
        if fold_scores and np.mean(fold_scores) > best_score:
            best_score = float(np.mean(fold_scores))
            best_l2 = l2
    return best_l2


def nested_select_sisc(
    X_tr,
    t_tr,
    e_tr,
    s_tr,
    l2_grid=(5.0, 20.0, 80.0),
    site_grid=(0.0, 5.0, 25.0, 100.0),
    cens_grid=(0.0, 5.0, 25.0),
):
    """
    Select (l2, lam_site, lam_cens) strictly on inner hospital-disjoint folds
    optimizing a combined unseen-hospital biological objective:
      score = mean(C_within_site) + 0.5 * mean(C_pooled) - 0.5 * mean(|C_cens - 0.5|)
    """
    n_sites = len(np.unique(s_tr))
    n_splits = min(3, n_sites)
    if n_splits < 2:
        return (20.0, 25.0, 5.0)
    gkf = GroupKFold(n_splits=n_splits)
    # Precompute inner folds' B_site and g_cens once for speed
    inner_cache = []
    for itr, iva in gkf.split(X_tr, e_tr, groups=s_tr):
        B_in = compute_between_site_matrix(X_tr[itr], s_tr[itr])
        g_in = compute_censoring_direction(X_tr[itr], t_tr[itr], e_tr[itr], l2_cens=20.0)
        inner_cache.append((itr, iva, B_in, g_in))

    best_cfg = (20.0, 25.0, 5.0)
    best_score = -1e9
    for l2 in l2_grid:
        for lam_site in site_grid:
            for lam_cens in cens_grid:
                scores = []
                for itr, iva, B_in, g_in in inner_cache:
                    w = fit_sisc_cox(
                        X_tr[itr], t_tr[itr], e_tr[itr], s_tr[itr],
                        l2=l2, lam_site=lam_site, lam_cens=lam_cens,
                        use_stratified_loss=True, B_site=B_in, g_cens=g_in
                    )
                    r = X_tr[iva] @ w
                    c_pool = harrell_cindex(t_tr[iva], r, e_tr[iva])
                    c_w = within_site_cindex(t_tr[iva], r, e_tr[iva], s_tr[iva])
                    _, c_leak = censoring_leakage_cindex(t_tr[iva], r, e_tr[iva])
                    if np.isnan(c_pool):
                        continue
                    c_bio = c_w if not np.isnan(c_w) else c_pool
                    leak = c_leak if not np.isnan(c_leak) else 0.0
                    scores.append(0.6 * c_bio + 0.4 * c_pool - 0.3 * leak)
                if scores and float(np.mean(scores)) > best_score:
                    best_score = float(np.mean(scores))
                    best_cfg = (l2, lam_site, lam_cens)
    return best_cfg

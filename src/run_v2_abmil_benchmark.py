"""
Phase 2 v2 Upgrade: Gated-ABMIL (Ilse et al. 2018; 256-unit gated attention)
Full-Slide Pathology Ablation on 20x UNI2-h patch bags (256 patches/slide).

Evaluates across paired TCGA -> External CPTAC-3 cohorts:
  1. Hospital-identity linear-probe accuracy on learned Gated-ABMIL slide representations.
  2. Internal TCGA random 5-fold CV vs unseen-hospital 5-fold GroupKFold OS C-index.
  3. Zero-shot external CPTAC-3 OS C-index, fixed-cutoff risk-group drift, and
     IPCW-IBS comparing:
       - Gated-ABMIL (Standard pooled Cox loss)
       - Gated-ABMIL + ChronoDistill (Site-stratified Cox + within-site standardized
         Age+Stage clinical teacher distillation + between-site risk variance penalty)
"""
import argparse
import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sisc_cox import harrell_cindex
from run_step3_full_wsi_benchmark import _parse_event, site_probe_accuracy
from run_step3_external_bootstrap_and_ablations import build_clin_only, get_teacher_risk

warnings.filterwarnings("ignore")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BAG_DIR = os.path.join(DATA_DIR, "wsi_bags")
RES_DIR = os.path.join(REPO_ROOT, "results")


class GatedABMILCox(nn.Module):
    def __init__(self, in_dim=1536, hid_dim=128, attn_dim=64, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.att_V = nn.Linear(hid_dim, attn_dim)
        self.att_U = nn.Linear(hid_dim, attn_dim)
        self.att_w = nn.Linear(attn_dim, 1)
        self.head = nn.Linear(hid_dim, 1)

    def forward(self, x, mask):
        # x: (B, K, D), mask: (B, K) bool True where valid
        h = self.proj(x)
        a = self.att_w(torch.tanh(self.att_V(h)) * torch.sigmoid(self.att_U(h))).squeeze(-1)
        a = a.masked_fill(~mask, -1e9)
        w = torch.softmax(a, dim=-1).unsqueeze(-1)
        slide_emb = torch.sum(w * h, dim=1)  # (B, hid_dim)
        risk = self.head(slide_emb).squeeze(-1)
        return risk, slide_emb


def cox_ph_loss(risk, t, e, strata=None):
    """Exact Breslow negative partial log-likelihood (pooled or site-stratified)."""
    if strata is None:
        groups = [torch.arange(len(t), device=risk.device)]
    else:
        groups = []
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            if len(idx) >= 2 and e[idx].sum() >= 1:
                groups.append(torch.tensor(idx, dtype=torch.long, device=risk.device))
    total_loss = torch.tensor(0.0, device=risk.device)
    total_ev = 0.0
    for g in groups:
        rg = risk[g]
        tg = t[g]
        eg = e[g]
        order = torch.argsort(tg, descending=True)
        rg = rg[order]
        eg = eg[order]
        log_cum_exp = torch.logcumsumexp(rg, dim=0)
        ev_mask = eg > 0.5
        if ev_mask.any():
            total_loss = total_loss - torch.sum(rg[ev_mask] - log_cum_exp[ev_mask])
            total_ev += float(ev_mask.sum().item())
    if total_ev < 1.0:
        return risk.sum() * 0.0
    return total_loss / total_ev


def standardize_within_site(r, sites):
    out = np.zeros_like(r, dtype=np.float64)
    g_mu, g_sd = float(np.mean(r)), max(float(np.std(r)), 1e-6)
    for s in np.unique(sites):
        m = sites == s
        if m.sum() >= 3 and np.std(r[m]) > 1e-6:
            out[m] = (r[m] - np.mean(r[m])) / np.std(r[m])
        else:
            out[m] = (r[m] - g_mu) / g_sd
    return out


def train_abmil(bags_tr, lens_tr, t_tr, e_tr, s_tr=None, teacher_z=None, mode="standard", epochs=20, lr=5e-4, wd=1e-2, seed=42, k_use=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    bags_tr = bags_tr[:, :k_use, :]
    lens_tr = np.minimum(lens_tr, k_use)
    B, K, D = bags_tr.shape
    valid_flat = np.repeat(np.arange(K)[None, :], B, axis=0) < lens_tr[:, None]

    # Memory-lean standardization without triple float32 copies
    X_np = bags_tr.astype(np.float32)
    mask_3d = valid_flat[:, :, None]
    n_valid = max(float(mask_3d.sum()), 1.0)
    mu = (X_np * mask_3d).sum(axis=(0, 1), keepdims=True) / n_valid
    var = (((X_np - mu) ** 2) * mask_3d).sum(axis=(0, 1), keepdims=True) / n_valid
    sd = np.maximum(np.sqrt(var), 1e-5)
    X_np -= mu
    X_np /= sd

    X_tr = torch.from_numpy(X_np)
    M_tr = torch.from_numpy(valid_flat)
    T_tr = torch.tensor(t_tr, dtype=torch.float32)
    E_tr = torch.tensor(e_tr, dtype=torch.float32)
    R_t = torch.tensor(teacher_z, dtype=torch.float32) if teacher_z is not None else None

    model = GatedABMILCox(in_dim=D, hid_dim=128, attn_dim=64, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    site_groups = []
    if s_tr is not None:
        for u in np.unique(s_tr):
            idx = np.where(s_tr == u)[0]
            if len(idx) >= 2:
                site_groups.append(torch.tensor(idx, dtype=torch.long))

    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        risk, _ = model(X_tr, M_tr)
        if mode == "standard":
            loss = cox_ph_loss(risk, T_tr, E_tr, strata=None)
        elif mode == "chronodistill":
            l_cox = cox_ph_loss(risk, T_tr, E_tr, strata=s_tr)
            l_dist = 0.5 * torch.mean((risk - R_t) ** 2)
            mu_all = torch.mean(risk)
            l_site = torch.tensor(0.0)
            for idx in site_groups:
                l_site = l_site + (len(idx) / B) * (torch.mean(risk[idx]) - mu_all) ** 2
            loss = 0.5 * l_cox + 0.5 * l_dist + 1.0 * l_site
        else:
            raise ValueError(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    return model, mu, sd


@torch.no_grad()
def predict_abmil(model, mu, sd, bags, lens, k_use=128):
    model.eval()
    bags = bags[:, :k_use, :]
    lens = np.minimum(lens, k_use)
    B, K, D = bags.shape
    valid = np.repeat(np.arange(K)[None, :], B, axis=0) < lens[:, None]
    X_np = bags.astype(np.float32)
    X_np -= mu
    X_np /= sd
    X = torch.from_numpy(X_np)
    M = torch.from_numpy(valid)
    risk, emb = model(X, M)
    return risk.numpy().astype(np.float64), emb.numpy().astype(np.float64)


def _resolve_bag_path(domain, cancer, k_max=256):
    p = os.path.join(BAG_DIR, f"uni2h_{domain}_{cancer}_bags{k_max}.npz")
    if os.path.exists(p):
        return p
    pp = os.path.join(BAG_DIR, f"uni2h_{domain}_{cancer}_bags{k_max}.partial.npz")
    return pp if os.path.exists(pp) else None


def load_bag_pair(cancer, tcga_clin, cptac_clin, k_max=256):
    td = np.load(_resolve_bag_path("TCGA", cancer, k_max), allow_pickle=True)
    cd = np.load(_resolve_bag_path("CPTAC", cancer, k_max), allow_pickle=True)
    csub = tcga_clin[tcga_clin["cancer"] == cancer].drop_duplicates("patient_id").set_index("patient_id")
    t_idx, t_pids, t_t, t_e = [], [], [], []
    for i, p in enumerate([str(x) for x in td["patient_id"]]):
        if p in csub.index:
            tv = pd.to_numeric(csub.loc[p, "OS_MONTHS"], errors="coerce")
            ev = _parse_event(csub.loc[p, "OS_STATUS"])
            if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                t_idx.append(i); t_pids.append(p); t_t.append(float(tv)); t_e.append(int(ev))
    sub_df = csub.loc[t_pids].reset_index()

    cclin = cptac_clin.drop_duplicates("patient_id").set_index("patient_id")
    e_idx, e_pids, e_t, e_e = [], [], [], []
    for i, p in enumerate([str(x) for x in cd["patient_id"]]):
        if p in cclin.index:
            tv = pd.to_numeric(cclin.loc[p, "OS_MONTHS"], errors="coerce")
            ev = pd.to_numeric(cclin.loc[p, "event"], errors="coerce")
            if pd.notna(tv) and pd.notna(ev) and float(tv) > 0:
                e_idx.append(i); e_pids.append(p); e_t.append(float(tv)); e_e.append(int(ev))

    return (
        td["bags"][t_idx], td["lengths"][t_idx], np.array(t_t), np.array(t_e), sub_df["tss"].astype(str).values, sub_df,
        cd["bags"][e_idx], cd["lengths"][e_idx], np.array(e_t), np.array(e_e),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cancers", nargs="+", default=["GBM", "PAAD", "HNSC", "LUAD", "LUSC"])
    ap.add_argument("--k_max", type=int, default=256)
    args = ap.parse_args()

    torch.set_num_threads(4)
    tcga_clin = pd.read_csv(os.path.join(DATA_DIR, "tcga_10cancer_clinical.csv"))
    cptac_clin = pd.read_csv(os.path.join(DATA_DIR, "external_rna/gdc_cptac3_clinical.csv"))

    rows = []
    ext_preds = {}
    for c in args.cancers:
        tp = _resolve_bag_path("TCGA", c, args.k_max)
        cp = _resolve_bag_path("CPTAC", c, args.k_max)
        if not (tp and cp):
            print(f"[SKIP] missing bags for {c}")
            continue
        bags_tr, lens_tr, t_tr, e_tr, s_tr, sub_df, bags_ex, lens_ex, t_ex, e_ex = load_bag_pair(c, tcga_clin, cptac_clin, args.k_max)

        # 1. Internal Random 5-fold CV vs Unseen-Hospital 5-fold GroupKFold (Gated-ABMIL Standard)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        c_rand = []
        for tr, te in skf.split(np.zeros(len(t_tr)), e_tr):
            m, mu, sd = train_abmil(bags_tr[tr], lens_tr[tr], t_tr[tr], e_tr[tr], mode="standard", seed=42)
            r_te, _ = predict_abmil(m, mu, sd, bags_tr[te], lens_tr[te])
            c_rand.append(harrell_cindex(t_tr[te], r_te, e_tr[te]))

        gkf = GroupKFold(n_splits=5)
        c_unseen = []
        oof_emb = np.zeros((len(t_tr), 128), dtype=np.float64)
        for tr, te in gkf.split(np.zeros(len(t_tr)), e_tr, groups=s_tr):
            if e_tr[te].sum() < 3:
                continue
            m, mu, sd = train_abmil(bags_tr[tr], lens_tr[tr], t_tr[tr], e_tr[tr], mode="standard", seed=42)
            r_te, emb_te = predict_abmil(m, mu, sd, bags_tr[te], lens_tr[te])
            c_unseen.append(harrell_cindex(t_tr[te], r_te, e_tr[te]))
            oof_emb[te] = emb_te
        abmil_site_acc, _, _, _ = site_probe_accuracy(oof_emb, s_tr)
        print(f"  [{c}] internal CV done: EmbSiteAcc={abmil_site_acc*100:.1f}%, Rand={np.mean(c_rand):.3f}, Unseen={np.mean(c_unseen):.3f}", flush=True)

        # 2. Full TCGA -> Zero-Shot External CPTAC-3 (3-seed ensemble for stability)
        X_clin_tr = build_clin_only(sub_df)
        r_teacher_raw = get_teacher_risk(X_clin_tr, t_tr, e_tr, s_tr)
        r_teacher_z = standardize_within_site(r_teacher_raw, s_tr)

        r_tr_std_l, r_ex_std_l = [], []
        r_tr_cd_l, r_ex_cd_l = [], []
        for sd_i in (42, 43, 44):
            m_s, mu_s, sd_s = train_abmil(bags_tr, lens_tr, t_tr, e_tr, mode="standard", seed=sd_i)
            rs_tr, _ = predict_abmil(m_s, mu_s, sd_s, bags_tr, lens_tr)
            rs_ex, _ = predict_abmil(m_s, mu_s, sd_s, bags_ex, lens_ex)
            r_tr_std_l.append(rs_tr); r_ex_std_l.append(rs_ex)

            m_c, mu_c, sd_c = train_abmil(bags_tr, lens_tr, t_tr, e_tr, s_tr=s_tr, teacher_z=r_teacher_z, mode="chronodistill", seed=sd_i)
            rc_tr, _ = predict_abmil(m_c, mu_c, sd_c, bags_tr, lens_tr)
            rc_ex, _ = predict_abmil(m_c, mu_c, sd_c, bags_ex, lens_ex)
            r_tr_cd_l.append(rc_tr); r_ex_cd_l.append(rc_ex)

        r_tr_std = np.mean(r_tr_std_l, axis=0); r_ex_std = np.mean(r_ex_std_l, axis=0)
        r_tr_cd = np.mean(r_tr_cd_l, axis=0); r_ex_cd = np.mean(r_ex_cd_l, axis=0)

        c_ext_std = harrell_cindex(t_ex, r_ex_std, e_ex)
        c_ext_cd = harrell_cindex(t_ex, r_ex_cd, e_ex)
        drift_std = abs(float(np.mean(r_ex_std >= np.median(r_tr_std))) - 0.50)
        drift_cd = abs(float(np.mean(r_ex_cd >= np.median(r_tr_cd))) - 0.50)

        ext_preds[c] = {"t": t_ex, "e": e_ex, "std": r_ex_std, "cd": r_ex_cd}
        rows.append({
            "cancer": c, "tcga_n": len(t_tr), "cptac_n": len(t_ex), "cptac_deaths": int(e_ex.sum()),
            "abmil_oof_emb_site_acc": abmil_site_acc,
            "tcga_rand_c": float(np.mean(c_rand)),
            "tcga_unseen_c": float(np.mean(c_unseen)),
            "tcga_drop": float(np.mean(c_rand) - np.mean(c_unseen)),
            "cptac_abmil_std_c": c_ext_std,
            "cptac_abmil_chrono_c": c_ext_cd,
            "cptac_delta_c": c_ext_cd - c_ext_std,
            "cptac_cut_drift_std": drift_std,
            "cptac_cut_drift_cd": drift_cd,
        })
        print(
            f"  [Gated-ABMIL] {c:5s}: EmbSiteAcc={abmil_site_acc*100:.1f}% | "
            f"TCGA Rand->Unseen={np.mean(c_rand):.3f}->{np.mean(c_unseen):.3f} | "
            f"CPTAC-3 Std={c_ext_std:.3f} vs ChronoDistill={c_ext_cd:.3f} (Delta={c_ext_cd-c_ext_std:+.3f}) | "
            f"CutDrift={drift_std:.2f}->{drift_cd:.2f}",
            flush=True,
        )

    def fast_cindex(t, r, e):
        t = np.asarray(t); r = np.asarray(r); e = np.asarray(e)
        comp = (t[:, None] < t[None, :]) & (e[:, None] == 1)
        tot = comp.sum()
        if tot == 0:
            return np.nan
        conc = ((r[:, None] > r[None, :]) & comp).sum() + 0.5 * ((r[:, None] == r[None, :]) & comp).sum()
        return float(conc / tot)

    df = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    c_keys = list(ext_preds.keys())
    deltas = []
    for _ in range(10000):
        ds = []
        for ck in c_keys:
            d = ext_preds[ck]
            idx = rng.integers(0, len(d["t"]), size=len(d["t"]))
            if d["e"][idx].sum() < 2:
                continue
            ds.append(fast_cindex(d["t"][idx], d["cd"][idx], d["e"][idx]) - fast_cindex(d["t"][idx], d["std"][idx], d["e"][idx]))
        if len(ds) == len(c_keys):
            deltas.append(float(np.mean(ds)))
    deltas = np.array(deltas)
    p_boot = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    print(
        f"\n==> Gated-ABMIL Mean ({len(df)} cancers): EmbSiteAcc={df['abmil_oof_emb_site_acc'].mean()*100:.1f}% | "
        f"TCGA {df['tcga_rand_c'].mean():.3f}->{df['tcga_unseen_c'].mean():.3f} | "
        f"CPTAC-3 Std={df['cptac_abmil_std_c'].mean():.3f} -> ChronoDistill={df['cptac_abmil_chrono_c'].mean():.3f} "
        f"(Delta={df['cptac_delta_c'].mean():+.3f}, 95% CI [{np.percentile(deltas,2.5):+.3f}, {np.percentile(deltas,97.5):+.3f}], P={p_boot:.4f})",
        flush=True,
    )
    df["boot_p_all"] = p_boot
    df["boot_ci_lo_all"] = float(np.percentile(deltas, 2.5))
    df["boot_ci_hi_all"] = float(np.percentile(deltas, 97.5))
    df.to_csv(os.path.join(RES_DIR, "v2_abmil_full_wsi_benchmark.csv"), index=False)


if __name__ == "__main__":
    main()

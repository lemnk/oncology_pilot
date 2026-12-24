"""
Part 1B: True Cross-Consortium External Validation (TCGA -> Zero-Shot External CPTAC-3, METABRIC, OncoSG).

Uses a pre-specified, literature-grounded 240-gene Pan-Cancer Hallmarks & Clinical Panel
(zero data-driven gene selection, zero leakage) fetched live via cBioPortal + NCI GDC APIs.
Evaluates 8 cross-consortium transfer pairs:
  1. TCGA-BRCA -> METABRIC (N ~ 1,900, 1,100+ deaths)
  2. TCGA-LUAD -> CPTAC-3 LUAD (GDC complete follow-up)
  3. TCGA-LUAD -> OncoSG LUAD (East Asian external cohort, N ~ 300)
  4. TCGA-LUSC -> CPTAC-3 LUSC
  5. TCGA-KIRC -> CPTAC-3 RCC
  6. TCGA-UCEC -> CPTAC-3 UCEC
  7. TCGA-PAAD -> CPTAC-3 PAAD
  8. TCGA-GBM  -> CPTAC-3 GBM

Compares Standard Pooled Cox, IPCW Cox, Site-Stratified Cox, and SISC-Cox
trained strictly on TCGA and evaluated ZERO-SHOT on external consortia,
plus quantifies clean transcriptomic C-index vs. leaked HONeYBEE SeNMo embeddings.
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import time
import warnings
import urllib.request
import urllib.parse
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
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
    nested_select_l2,
    nested_select_sisc,
)

warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(REPO_ROOT, "data")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(f"{DATA_DIR}/external_rna", exist_ok=True)

# Pre-specified Pan-Cancer Biology Panel (~215 canonical hallmark/clinical genes — zero dataset peeking)
HALLMARK_GENES = sorted(list(set([
    # Proliferation / Cell Cycle / G2M / E2F / PAM50
    "MKI67", "TOP2A", "CDK1", "CCNB1", "CCNB2", "CCNA2", "CCNE1", "CCND1", "BIRC5", "AURKA", "AURKB",
    "BUB1", "BUB1B", "CDC20", "CDC6", "CDCA8", "CENPA", "CENPF", "CHEK1", "CHEK2", "E2F1", "E2F2",
    "FOXM1", "KIF2C", "KIF11", "KIF20A", "MAD2L1", "MCM2", "MCM4", "MCM6", "MELK", "MYBL2", "NDC80",
    "NUSAP1", "PCNA", "PLK1", "PRC1", "PTTG1", "RRM2", "TPX2", "TTK", "TYMS", "UBE2C", "ZWINT",
    "CDKN2A", "CDKN1A", "CDKN1B", "RB1", "CDK4", "CDK6", "CDK2", "MYC", "MYCN",
    # PAM50 / Hormone / Lineage / Differentiation
    "ESR1", "PGR", "ERBB2", "FOXA1", "GATA3", "BCL2", "NAT1", "MLPH", "MAPT", "SCUBE2", "BAG1",
    "KRT5", "KRT14", "KRT17", "KRT7", "KRT19", "KRT20", "EGFR", "FOXC1", "MIA", "SFRP1", "PGR",
    "NKX2-1", "NAPSA", "TP63", "SOX2", "PAX8", "WT1", "CA9", "VHL", "PBRM1", "BAP1", "SETD2",
    "OLIG2", "GFAP", "IDH1", "ATRX", "MGMT", "TERT", "MUC1", "MUC5AC", "CEACAM5", "CDX2",
    # Immune / T-cell / Cytotoxic / Checkpoint / Macrophage / Interferon
    "CD3D", "CD3E", "CD4", "CD8A", "CD8B", "GZMA", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "CXCL11",
    "CXCL13", "CCL5", "STAT1", "IRF1", "IDO1", "CD274", "PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT",
    "FOXP3", "IL2RA", "CD19", "MS4A1", "CD79A", "CD68", "CD163", "CSF1R", "MRC1", "MARCO", "SPP1",
    "HLA-A", "HLA-B", "HLA-C", "HLA-DRA", "HLA-DRB1", "B2M", "TAP1", "TAP2", "LCP2", "PTPRC", "LCK",
    "NKG7", "GNLY", "KLRD1", "NCAM1", "IL6", "IL1B", "TNF", "IL10", "TGFB1", "CXCR4", "CCR7",
    # EMT / Stroma / CAF / ECM / Invasion / Angiogenesis
    "VIM", "CDH1", "CDH2", "FN1", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "MMP2", "MMP9", "MMP14",
    "FAP", "ACTA2", "COL1A1", "COL1A2", "COL3A1", "COL5A1", "POSTN", "SPARC", "LOX", "LOXL2", "THBS1",
    "THBS2", "TIMP1", "SERPINE1", "PLAU", "PLAUR", "ITGB1", "ITGA5", "TAGLN", "PDGFRB", "PDGFRA",
    "VEGFA", "VEGFB", "VEGFC", "KDR", "FLT1", "ANGPT2", "PECAM1", "ENG", "ESM1",
    # Hypoxia / Metabolism / Glycolysis
    "HIF1A", "EPAS1", "LDHA", "SLC2A1", "PGK1", "PKM", "ENO1", "ALDOA", "PFKP", "HK2", "PDK1",
    "BNIP3", "ADM", "NDRG1", "P4HA1", "EGLN1", "EGLN3", "FASN", "ACLY", "GLS", "G6PD", "SLC7A11",
    # DNA Damage / Repair / p53 / Apoptosis / Oncogenic Signaling
    "TP53", "MDM2", "ATM", "ATR", "BRCA1", "BRCA2", "RAD51", "PARP1", "MLH1", "MSH2", "MSH6", "PMS2",
    "BAX", "BAK1", "BCL2L1", "MCL1", "CASP3", "CASP8", "FAS", "BBC3", "PMAIP1", "GADD45A",
    "PIK3CA", "PTEN", "AKT1", "AKT2", "MTOR", "TSC1", "TSC2", "KRAS", "NRAS", "BRAF", "MAP2K1",
    "MAPK1", "MAPK3", "MET", "FGFR1", "FGFR2", "FGFR3", "ERBB3", "IGF1R", "ALK", "RET", "NTRK1",
    "CTNNB1", "APC", "AXIN2", "NOTCH1", "JAG1", "YAP1", "WWTR1", "NFKB1", "RELA", "STAT3", "JAK2",
    "SRC", "PTK2", "RHOA", "RAC1", "EZH2", "DNMT1", "DNMT3A", "HDAC1", "ARID1A", "SMAD4", "KEAP1", "NFE2L2",
])))


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ExternalVal/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"User-Agent": "ExternalVal/1.0", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def resolve_entrez_map():
    ginfo = post_json("https://www.cbioportal.org/api/genes/fetch?geneIdType=HUGO_GENE_SYMBOL", HALLMARK_GENES)
    return {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in ginfo if "entrezGeneId" in g}


def fetch_cbioportal_rna(study_id, profile_id, entrez_map, cache_name):
    cache_path = f"{DATA_DIR}/external_rna/{cache_name}.parquet"
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    samps = get_json(f"https://www.cbioportal.org/api/studies/{study_id}/samples?projection=ID")
    sids = [s["sampleId"] for s in samps]
    entrez_ids = list(entrez_map.keys())

    # Batch sampleIds in chunks of 300 to avoid API timeouts
    records = defaultdict(dict)
    for i in range(0, len(sids), 300):
        chunk = sids[i:i+300]
        vals = post_json(
            f"https://www.cbioportal.org/api/molecular-profiles/{profile_id}/molecular-data/fetch",
            {"entrezGeneIds": entrez_ids, "sampleIds": chunk},
        )
        for v in vals:
            pid = v["patientId"]
            g = entrez_map.get(v["entrezGeneId"])
            val = v.get("value")
            if g is not None and val is not None:
                records[pid][g] = float(val)

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "patient_id"
    df = df.reset_index()
    df.to_parquet(cache_path, index=False)
    print(f"  Cached {cache_name:24s}: {df.shape[0]:4d} patients x {df.shape[1]-1:3d} genes")
    return df


def fetch_gdc_cptac3_clinical():
    cache_path = f"{DATA_DIR}/external_rna/gdc_cptac3_clinical.csv"
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    flt = json.dumps({"op": "=", "content": {"field": "project.project_id", "value": "CPTAC-3"}})
    url = f"https://api.gdc.cancer.gov/cases?filters={urllib.parse.quote(flt)}&fields=submitter_id,primary_site,demographic.vital_status,demographic.days_to_death,follow_ups.days_to_follow_up,diagnoses.days_to_last_follow_up&size=2000"
    d = get_json(url)
    rows = []
    for h in d["data"]["hits"]:
        pid = h.get("submitter_id")
        dem = h.get("demographic") or {}
        vs = str(dem.get("vital_status", "")).lower()
        dtd = dem.get("days_to_death")
        fups = [f.get("days_to_follow_up") for f in (h.get("follow_ups") or []) if isinstance(f.get("days_to_follow_up"), (int, float)) and f.get("days_to_follow_up") > 0]
        diags = [dg.get("days_to_last_follow_up") for dg in (h.get("diagnoses") or []) if isinstance(dg.get("days_to_last_follow_up"), (int, float)) and dg.get("days_to_last_follow_up") > 0]
        all_fu = fups + diags
        if vs == "dead" and isinstance(dtd, (int, float)) and dtd > 0:
            rows.append({"patient_id": pid, "primary_site": h.get("primary_site"), "OS_MONTHS": dtd / 30.4375, "event": 1})
        elif all_fu:
            rows.append({"patient_id": pid, "primary_site": h.get("primary_site"), "OS_MONTHS": max(all_fu) / 30.4375, "event": 0})
    df = pd.DataFrame(rows).drop_duplicates(subset=["patient_id"])
    df.to_csv(cache_path, index=False)
    print(f"  Cached GDC CPTAC-3 clinical: {len(df)} patients with valid OS")
    return df


def fetch_cbioportal_os(study_id, cache_name):
    cache_path = f"{DATA_DIR}/external_rna/{cache_name}_clin.csv"
    if os.path.exists(cache_path):
        return pd.read_csv(cache_path)
    clin = get_json(f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY")
    pats = defaultdict(dict)
    for r in clin:
        pats[r["patientId"]][r["clinicalAttributeId"]] = r["value"]
    rows = []
    for pid, d in pats.items():
        try:
            m = float(d.get("OS_MONTHS", ""))
            st = str(d.get("OS_STATUS", ""))
            if m > 0 and st:
                ev = 1 if (st.startswith("1") or "DECEASED" in st.upper() or "DEAD" in st.upper()) else 0
                rows.append({"patient_id": pid, "OS_MONTHS": m, "event": ev})
        except Exception:
            pass
    df = pd.DataFrame(rows)
    df.to_csv(cache_path, index=False)
    print(f"  Cached {cache_name:24s} clinical: {len(df)} valid OS ({df['event'].sum()} deaths)")
    return df


def normalize_expression(df_mat, is_zscore=False):
    """Log2(x+1) for raw counts/FPKM, impute gene medians, then per-gene z-score within cohort (unlabeled)."""
    X = df_mat.values.astype(float)
    if not is_zscore:
        # Check if already log-scaled or raw counts/FPKM (max > 50 -> log2(x+1))
        if np.nanmax(X) > 50.0:
            X = np.log2(np.maximum(0.0, X) + 1.0)
    # Impute missing with column median
    for j in range(X.shape[1]):
        col = X[:, j]
        med = np.nanmedian(col) if np.any(np.isfinite(col)) else 0.0
        X[:, j] = np.where(np.isfinite(col), col, med)
    # Per-cohort unlabeled z-scoring aligns platform scales (RNA-seq vs FPKM vs microarray) with zero label leakage
    sc = StandardScaler()
    return sc.fit_transform(X)


def main():
    t0 = time.time()
    print("=== STEP 2 (PART 1B): CROSS-CONSORTIUM EXTERNAL VALIDATION (TCGA -> CPTAC-3 / METABRIC / OncoSG) ===")
    entrez_map = resolve_entrez_map()
    print(f"Resolved {len(entrez_map)}/{len(HALLMARK_GENES)} pre-specified Hallmark cancer genes.")

    tcga_clin = pd.read_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv")
    tcga_clin["OS_MONTHS"] = pd.to_numeric(tcga_clin["OS_MONTHS"], errors="coerce")
    tcga_clin["event"] = tcga_clin["OS_STATUS"].astype(str).str.startswith("1").astype(int)
    tcga_clin = tcga_clin[tcga_clin["OS_MONTHS"].gt(0) & tcga_clin["OS_STATUS"].notna() & tcga_clin["tss"].notna()].copy()

    cptac_clin = fetch_gdc_cptac3_clinical()
    metabric_clin = fetch_cbioportal_os("brca_metabric", "metabric")
    oncosg_clin = fetch_cbioportal_os("luad_oncosg_2020", "oncosg")

    # Define 8 cross-consortium transfer pairs: (cancer, tcga_study, tcga_prof, ext_name, ext_study, ext_prof, ext_clin_df, ext_is_zscore)
    PAIRS = [
        ("BRCA", "brca_tcga_pan_can_atlas_2018", "brca_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "METABRIC", "brca_metabric", "brca_metabric_mrna", metabric_clin, False),
        ("LUAD", "luad_tcga_pan_can_atlas_2018", "luad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "CPTAC3-LUAD", "luad_cptac_gdc", "luad_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
        ("LUAD", "luad_tcga_pan_can_atlas_2018", "luad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "OncoSG-LUAD", "luad_oncosg_2020", "luad_oncosg_2020_rna_seq_v2_mrna_median_Zscores", oncosg_clin, True),
        ("LUSC", "lusc_tcga_pan_can_atlas_2018", "lusc_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "CPTAC3-LUSC", "lusc_cptac_gdc", "lusc_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
        ("KIRC", "kirc_tcga_pan_can_atlas_2018", "kirc_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "CPTAC3-RCC", "rcc_cptac_gdc", "rcc_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
        ("UCEC", "ucec_tcga_pan_can_atlas_2018", "ucec_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "CPTAC3-UCEC", "uec_cptac_gdc", "uec_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
        ("PAAD", "paad_tcga_pan_can_atlas_2018", "paad_tcga_pan_can_atlas_2018_rna_seq_v2_mrna", "CPTAC3-PAAD", "pancreas_cptac_gdc", "pancreas_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
        ("GBM",  "gbm_tcga_pan_can_atlas_2018",  "gbm_tcga_pan_can_atlas_2018_rna_seq_v2_mrna",  "CPTAC3-GBM",  "brain_cptac_gdc", "brain_cptac_gdc_mrna_seq_fpkm", cptac_clin, False),
    ]

    # Load leaked SeNMo OS audit for direct comparison
    df_senmo = pd.read_csv(f"{RES_DIR}/step1_senmo_leakage_audit.csv").set_index("cancer")

    tcga_rna_cache = {}
    rows = []
    for cancer, t_study, t_prof, ext_name, e_study, e_prof, e_clin, e_is_z in PAIRS:
        if cancer not in tcga_rna_cache:
            tcga_rna_cache[cancer] = fetch_cbioportal_rna(t_study, t_prof, entrez_map, f"tcga_{cancer.lower()}")
        df_tr_rna = tcga_rna_cache[cancer]
        df_ex_rna = fetch_cbioportal_rna(e_study, e_prof, entrez_map, f"ext_{ext_name.lower().replace('-','_')}")

        # Align patients with survival
        tr_df = tcga_clin[tcga_clin["cancer"] == cancer][["patient_id", "tss", "OS_MONTHS", "event"]].merge(df_tr_rna, on="patient_id", how="inner")
        ex_df = e_clin[["patient_id", "OS_MONTHS", "event"]].merge(df_ex_rna, on="patient_id", how="inner")

        # Shared genes with non-zero variance in both cohorts
        tr_genes = set(df_tr_rna.columns) - {"patient_id"}
        ex_genes = set(df_ex_rna.columns) - {"patient_id"}
        shared = sorted([g for g in (tr_genes & ex_genes) if tr_df[g].notna().mean() > 0.8 and ex_df[g].notna().mean() > 0.8])

        X_tr = normalize_expression(tr_df[shared], is_zscore=False)
        X_ex = normalize_expression(ex_df[shared], is_zscore=e_is_z)
        t_tr, e_tr, s_tr = tr_df["OS_MONTHS"].values.astype(float), tr_df["event"].values.astype(int), tr_df["tss"].values
        t_ex, e_ex = ex_df["OS_MONTHS"].values.astype(float), ex_df["event"].values.astype(int)

        # 1. Internal TCGA Random CV vs Unseen-Hospital CV (clean RNA-seq!)
        c_rand = []
        for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=42).split(X_tr, e_tr):
            if e_tr[va_i].sum() < 2: continue
            w = fit_cox_standard(X_tr[tr_i], t_tr[tr_i], e_tr[tr_i], l2=40.0)
            c_rand.append(harrell_cindex(t_tr[va_i], X_tr[va_i] @ w, e_tr[va_i]))

        c_unseen_std, c_unseen_sisc = [], []
        for tr_i, va_i in GroupKFold(min(5, len(np.unique(s_tr)))).split(X_tr, e_tr, groups=s_tr):
            if e_tr[va_i].sum() < 2: continue
            w0 = fit_cox_standard(X_tr[tr_i], t_tr[tr_i], e_tr[tr_i], l2=40.0)
            w1 = fit_sisc_cox(X_tr[tr_i], t_tr[tr_i], e_tr[tr_i], s_tr[tr_i], l2=40.0, lam_site=20.0, lam_cens=15.0)
            c_unseen_std.append(harrell_cindex(t_tr[va_i], X_tr[va_i] @ w0, e_tr[va_i]))
            c_unseen_sisc.append(harrell_cindex(t_tr[va_i], X_tr[va_i] @ w1, e_tr[va_i]))

        # 2. ZERO-SHOT CROSS-CONSORTIUM TRANSFER (Train strictly on ALL TCGA -> Test ZERO-SHOT on External Cohort!)
        # Select hyperparameters strictly via nested hospital-disjoint CV inside TCGA (ZERO external peeking!)
        l2_std = nested_select_l2(X_tr, t_tr, e_tr, s_tr, mode="standard", l2_grid=(10.0, 40.0, 150.0))
        l2_ipcw = nested_select_l2(X_tr, t_tr, e_tr, s_tr, mode="ipcw", l2_grid=(10.0, 40.0, 150.0))
        l2_str = nested_select_l2(X_tr, t_tr, e_tr, s_tr, mode="stratified", l2_grid=(10.0, 40.0, 150.0))
        l2_s, ls_s, lc_s = nested_select_sisc(X_tr, t_tr, e_tr, s_tr, l2_grid=(15.0, 60.0), site_grid=(0.0, 20.0, 80.0), cens_grid=(0.0, 15.0))

        w_std = fit_cox_standard(X_tr, t_tr, e_tr, l2=l2_std)
        w_ipcw = fit_cox_ipcw(X_tr, t_tr, e_tr, l2=l2_ipcw)
        w_str = fit_cox_stratified(X_tr, t_tr, e_tr, s_tr, l2=l2_str)
        w_sisc = fit_sisc_cox(X_tr, t_tr, e_tr, s_tr, l2=l2_s, lam_site=ls_s, lam_cens=lc_s)

        r_std, r_ipcw, r_str, r_sisc = X_ex @ w_std, X_ex @ w_ipcw, X_ex @ w_str, X_ex @ w_sisc

        c_ex_std = harrell_cindex(t_ex, r_std, e_ex)
        c_ex_ipcw = harrell_cindex(t_ex, r_ipcw, e_ex)
        c_ex_str = harrell_cindex(t_ex, r_str, e_ex)
        c_ex_sisc = harrell_cindex(t_ex, r_sisc, e_ex)
        u_ex_std = uno_ipcw_cindex(t_tr, e_tr, t_ex, r_std, e_ex)
        u_ex_sisc = uno_ipcw_cindex(t_tr, e_tr, t_ex, r_sisc, e_ex)

        senmo_os = float(df_senmo.loc[cancer, "OS"]) if cancer in df_senmo.index else np.nan

        rows.append({
            "pair": f"{cancer}->{ext_name}",
            "N_tr": len(tr_df), "N_ex": len(ex_df), "ev_ex": int(e_ex.sum()), "n_genes": len(shared),
            "SeNMo_Leaked_TCGA": round(senmo_os, 4),
            "RNA_TCGA_Rand": round(float(np.nanmean(c_rand)), 4),
            "RNA_TCGA_Unseen": round(float(np.nanmean(c_unseen_std)), 4),
            "Ext_Std": round(c_ex_std, 4),
            "Ext_IPCW": round(c_ex_ipcw, 4),
            "Ext_Strat": round(c_ex_str, 4),
            "Ext_SISC": round(c_ex_sisc, 4),
            "Ext_Gain_SISC": round(c_ex_sisc - c_ex_std, 4),
            "Ext_Uno_Std": round(u_ex_std, 4) if not np.isnan(u_ex_std) else np.nan,
            "Ext_Uno_SISC": round(u_ex_sisc, 4) if not np.isnan(u_ex_sisc) else np.nan,
        })
        print(f"  {cancer:4s} -> {ext_name:12s} (N_ex={len(ex_df):4d}, ev={e_ex.sum():4d}) | SeNMo_Leaked={senmo_os:.3f} vs CleanRNA_TCGA={np.nanmean(c_unseen_std):.3f} | ZeroShot Ext: Std={c_ex_std:.4f} -> SISC={c_ex_sisc:.4f} ({c_ex_sisc-c_ex_std:+.4f})")

    res = pd.DataFrame(rows)
    res.to_csv(f"{RES_DIR}/step2_part1b_external_validation.csv", index=False)
    print("\n" + "=" * 125)
    print("PART 1B SUMMARY: ZERO-SHOT CROSS-CONSORTIUM VALIDATION (TCGA -> CPTAC-3 / METABRIC / OncoSG)")
    print("=" * 125)
    print(res.to_string(index=False))

    d_ext = res["Ext_SISC"] - res["Ext_Std"]
    p_ext = stats.wilcoxon(d_ext).pvalue if len(d_ext) >= 5 else np.nan
    d_senmo_vs_clean = res["SeNMo_Leaked_TCGA"] - res["RNA_TCGA_Unseen"]
    print(f"\n>>> Total External Validation Patients: N = {res['N_ex'].sum()} ({res['ev_ex'].sum()} deaths) across 8 cross-consortium cohorts")
    print(f">>> SeNMo Leaked Inflation vs Clean Pan-Cancer RNA-seq on TCGA: {res['SeNMo_Leaked_TCGA'].mean():.4f} vs {res['RNA_TCGA_Unseen'].mean():.4f} (Inflation = {d_senmo_vs_clean.mean():+.4f})")
    print(f">>> Zero-Shot External C-index: Std={res['Ext_Std'].mean():.4f} | IPCW={res['Ext_IPCW'].mean():.4f} | Strat={res['Ext_Strat'].mean():.4f} | SISC-Cox={res['Ext_SISC'].mean():.4f}")
    print(f">>> SISC-Cox vs Std External Gain: Delta={d_ext.mean():+.4f} | Wins={(d_ext>0).sum()}/{len(d_ext)} | Wilcoxon p={p_ext:.4f}")
    print(f"Runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

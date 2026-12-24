"""Fetch 10-cancer TCGA PanCancer Atlas clinical & survival data from cBioPortal API."""
import csv
import json
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import urllib.request
from collections import defaultdict

STUDIES = {
    "BRCA": "brca_tcga_pan_can_atlas_2018",
    "LUAD": "luad_tcga_pan_can_atlas_2018",
    "LUSC": "lusc_tcga_pan_can_atlas_2018",
    "COADREAD": "coadread_tcga_pan_can_atlas_2018",
    "KIRC": "kirc_tcga_pan_can_atlas_2018",
    "HNSC": "hnsc_tcga_pan_can_atlas_2018",
    "UCEC": "ucec_tcga_pan_can_atlas_2018",
    "GBM": "gbm_tcga_pan_can_atlas_2018",
    "OV": "ov_tcga_pan_can_atlas_2018",
    "PAAD": "paad_tcga_pan_can_atlas_2018",
}

KEEP_ATTRS = [
    "OS_MONTHS", "OS_STATUS",
    "DSS_MONTHS", "DSS_STATUS",
    "PFS_MONTHS", "PFS_STATUS",
    "AGE", "SEX", "RACE",
    "AJCC_PATHOLOGIC_TUMOR_STAGE",
    "PATH_T_STAGE", "PATH_N_STAGE", "PATH_M_STAGE",
    "SUBTYPE", "GRADE",
]

def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "OncologyPilot/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def main():
    os.makedirs(os.path.join(REPO_ROOT, "data"), exist_ok=True)
    out_path = os.path.join(REPO_ROOT, "data/tcga_10cancer_clinical.csv")
    rows = []
    for cancer, study_id in STUDIES.items():
        url = f"https://www.cbioportal.org/api/studies/{study_id}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY"
        data = fetch_json(url)
        patients = defaultdict(dict)
        for item in data:
            attr = item.get("clinicalAttributeId")
            if attr in KEEP_ATTRS:
                patients[item["patientId"]][attr] = item.get("value", "")
        n_valid = 0
        for pid, attrs in patients.items():
            if not pid.startswith("TCGA-"):
                continue
            parts = pid.split("-")
            tss = parts[1] if len(parts) >= 2 else ""
            row = {"cancer": cancer, "patient_id": pid, "tss": tss}
            for k in KEEP_ATTRS:
                row[k] = attrs.get(k, "")
            rows.append(row)
            if row["OS_MONTHS"] and row["OS_STATUS"]:
                n_valid += 1
        print(f"Fetched {cancer:8s} ({study_id}): {len(patients):4d} patients ({n_valid:4d} with OS)")

    fieldnames = ["cancer", "patient_id", "tss"] + KEEP_ATTRS
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} total rows -> {out_path}")

if __name__ == "__main__":
    main()

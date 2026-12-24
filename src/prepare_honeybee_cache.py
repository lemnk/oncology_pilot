"""
Stream-extract and align all 4 HONeYBEE (npj Digital Medicine, 2025) foundation-model
modalities for our 10-cancer TCGA PanCancer Atlas cohort into a fast, zero-leakage cache:
  1. UNI (1024-d, Diagnostic FFPE Whole-Slide Images, patient-level mean pooling)
  2. GatorTron-Base (1024-d, Pathology Reports)
  3. MedGemma (2560-d, Pathology Reports)
  4. SeNMo (48-d, Multi-Omics primary tumor embeddings)
"""
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from collections import defaultdict

DATA_DIR = os.path.join(REPO_ROOT, "data")
HB_DIR = f"{DATA_DIR}/honeybee"


def decode_embedding(raw_bytes, shape_arr):
    shp = tuple(int(x) for x in shape_arr)
    n_elem = int(np.prod(shp))
    n_bytes = len(raw_bytes)
    if n_bytes == n_elem * 4:
        arr = np.frombuffer(raw_bytes, dtype=np.float32).reshape(shp)
    elif n_bytes == n_elem * 2:
        arr = np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shp)
    elif n_bytes == n_elem * 8:
        arr = np.frombuffer(raw_bytes, dtype=np.float64).astype(np.float32).reshape(shp)
    else:
        raise ValueError(f"Unexpected bytes={n_bytes} for shape={shp}")
    return arr


def load_uni_for_patients(target_pids):
    p = f"{HB_DIR}/wsi_uni.parquet"
    pf = pq.ParquetFile(p)
    diag_vecs = defaultdict(list)
    all_vecs = defaultdict(list)
    printed_sample = False

    for batch in pf.iter_batches(
        batch_size=512,
        columns=["PatientID", "experimental_strategy", "file_name", "embedding", "embedding_shape"],
    ):
        pids = batch.column("PatientID").to_pylist()
        strats = batch.column("experimental_strategy").to_pylist()
        fnames = batch.column("file_name").to_pylist()
        embs = batch.column("embedding").to_pylist()
        shapes = batch.column("embedding_shape").to_pylist()

        for pid, strat, fn, b, shp in zip(pids, strats, fnames, embs, shapes):
            if pid is None or b is None or shp is None:
                continue
            pid12 = str(pid)[:12]
            if pid12 not in target_pids:
                continue
            arr = decode_embedding(b, shp)
            if not printed_sample:
                print(f"  [UNI sample] pid={pid12}, strat={strat}, fn={fn[:30]}, shape={arr.shape}, bytes={len(b)}")
                printed_sample = True
            # Pool across patches/regions inside slide -> 1024-d slide vector
            slide_vec = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
            if not np.all(np.isfinite(slide_vec)):
                continue
            all_vecs[pid12].append(slide_vec)
            is_diag = (str(strat) == "Diagnostic Slide") or ("-DX" in str(fn))
            if is_diag:
                diag_vecs[pid12].append(slide_vec)

    # Prefer Diagnostic Slides (FFPE DX) strictly; record slide count
    out = {}
    for pid in target_pids:
        if pid in diag_vecs:
            out[pid] = np.mean(diag_vecs[pid], axis=0).astype(np.float32)
    print(f"Extracted UNI Diagnostic FFPE embeddings for {len(out)}/{len(target_pids)} target patients (any-slide={len(all_vecs)})")
    return out


def load_report_model(parquet_path, target_pids, name):
    df = pd.read_parquet(parquet_path, columns=["PatientID", "embedding", "embedding_shape"])
    vecs = defaultdict(list)
    for pid, b, shp in zip(df["PatientID"], df["embedding"], df["embedding_shape"]):
        if pid is None or b is None or shp is None:
            continue
        pid12 = str(pid)[:12]
        if pid12 not in target_pids:
            continue
        arr = decode_embedding(b, shp)
        v = arr.mean(axis=0) if arr.ndim == 2 else arr.reshape(-1)
        if np.all(np.isfinite(v)):
            vecs[pid12].append(v)
    out = {pid: np.mean(vs, axis=0).astype(np.float32) for pid, vs in vecs.items()}
    dim = next(iter(out.values())).shape[0] if out else 0
    print(f"Extracted {name} ({dim}-d) embeddings for {len(out)}/{len(target_pids)} target patients")
    return out


def load_senmo(target_pids):
    df = pd.read_parquet(f"{HB_DIR}/senmo.parquet")
    vecs = defaultdict(list)
    for pid, sid, emb in zip(df["PatientID"], df["SampleID"], df["Embeddings"]):
        pid12 = str(pid)[:12]
        if pid12 not in target_pids:
            continue
        # Primary tumor samples have sample type 01-09 (exclude normal 11)
        sid_s = str(sid)
        if len(sid_s) >= 15 and sid_s[13:15] in ("10", "11", "12"):
            continue
        v = np.asarray(emb, dtype=np.float32)
        if np.all(np.isfinite(v)):
            vecs[pid12].append(v)
    out = {pid: np.mean(vs, axis=0).astype(np.float32) for pid, vs in vecs.items()}
    dim = next(iter(out.values())).shape[0] if out else 0
    print(f"Extracted SeNMo ({dim}-d) embeddings for {len(out)}/{len(target_pids)} target patients")
    return out


def main():
    clin = pd.read_csv(f"{DATA_DIR}/tcga_10cancer_clinical.csv")
    clin = clin.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    target_pids = set(clin["patient_id"].values)
    print(f"Target 10-cancer cohort: {len(target_pids)} unique patients")

    uni_map = load_uni_for_patients(target_pids)
    gator_map = load_report_model(f"{HB_DIR}/report_gatortron.parquet", target_pids, "GatorTron-Base")
    medg_map = load_report_model(f"{HB_DIR}/report_medgemma.parquet", target_pids, "MedGemma")
    senmo_map = load_senmo(target_pids)

    # Mark availability per patient
    clin["has_uni"] = clin["patient_id"].isin(uni_map)
    clin["has_gatortron"] = clin["patient_id"].isin(gator_map)
    clin["has_medgemma"] = clin["patient_id"].isin(medg_map)
    clin["has_senmo"] = clin["patient_id"].isin(senmo_map)
    clin["has_all4"] = clin["has_uni"] & clin["has_gatortron"] & clin["has_medgemma"] & clin["has_senmo"]

    print("\n=== PER-CANCER MULTIMODAL ALIGNMENT SUMMARY ===")
    summary = clin.groupby("cancer")[["has_uni", "has_gatortron", "has_medgemma", "has_senmo", "has_all4"]].sum()
    summary["total"] = clin.groupby("cancer").size()
    print(summary[["total", "has_uni", "has_gatortron", "has_medgemma", "has_senmo", "has_all4"]])

    # Save dense aligned arrays indexed by clin row order (zeros where missing, masked by boolean flags)
    n = len(clin)
    X_uni = np.zeros((n, 1024), dtype=np.float32)
    X_gator = np.zeros((n, 1024), dtype=np.float32)
    X_medg = np.zeros((n, 2560), dtype=np.float32)
    X_senmo = np.zeros((n, 48), dtype=np.float32)

    for i, pid in enumerate(clin["patient_id"].values):
        if pid in uni_map:
            X_uni[i] = uni_map[pid]
        if pid in gator_map:
            X_gator[i] = gator_map[pid]
        if pid in medg_map:
            X_medg[i] = medg_map[pid]
        if pid in senmo_map:
            X_senmo[i] = senmo_map[pid]

    clin.to_csv(f"{DATA_DIR}/aligned_10cancer_meta.csv", index=False)
    np.savez_compressed(
        f"{DATA_DIR}/aligned_10cancer_honeybee.npz",
        X_uni=X_uni,
        X_gator=X_gator,
        X_medg=X_medg,
        X_senmo=X_senmo,
    )
    print(f"\nSaved aligned cache -> {DATA_DIR}/aligned_10cancer_honeybee.npz")


if __name__ == "__main__":
    main()

"""
Stream-download full-WSI patch features (.h5) from HuggingFace (UNI2-h / Virchow2),
compute slide-level pooled representations (mean, l2_mean, std, n_patches) in memory,
and immediately delete each raw .h5 file to keep disk usage near zero.

Resumable per cohort: saves one .npz per (model, domain, cancer).
"""
import argparse
import os
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import h5py
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

PAIRS = [
    ("KIRC", "TCGA-KIRC", "CPTAC_CCRCC"),
    ("LUAD", "TCGA-LUAD", "CPTAC_LUAD"),
    ("LUSC", "TCGA-LUSC", "CPTAC_LSCC"),
    ("HNSC", "TCGA-HNSC", "CPTAC_HNSCC"),
    ("UCEC", "TCGA-UCEC", "CPTAC_UCEC"),
    ("GBM",  "TCGA-GBM",  "CPTAC_GBM"),
    ("PAAD", "TCGA-PAAD", "CPTAC_PDA"),
]

REPOS = {
    "uni2h": "sofieneb/uni2h_features",
    "virchow2": "sofieneb/virchow2_features",
}


def select_slides(api, repo, domain, subdir, valid_pts):
    """Select 1 slide per matched patient (preferring DX1 for TCGA)."""
    items = list(api.list_repo_tree(repo, path_in_repo=f"{domain}/{subdir}", repo_type="dataset", recursive=False))
    by_pt = {}
    for it in items:
        bn = os.path.basename(it.path)
        if not bn.endswith(".h5"):
            continue
        if domain == "TCGA":
            pid = bn[:12]
            if pid not in valid_pts:
                continue
            is_dx1 = "-DX1." in bn
            if pid not in by_pt or (is_dx1 and "-DX1." not in os.path.basename(by_pt[pid].path)):
                by_pt[pid] = it
        else:
            m = re.match(r"^(C3[LN]-\d+)", bn)
            if not m:
                continue
            pid = m.group(1)
            if pid not in valid_pts:
                continue
            if pid not in by_pt:
                by_pt[pid] = it
    return sorted(by_pt.items(), key=lambda kv: kv[0])


def process_one(repo, token, pid, repo_path, tmp_root):
    """Download single .h5, pool features, delete immediately."""
    for attempt in range(3):
        local_dir = tempfile.mkdtemp(dir=tmp_root)
        try:
            fp = hf_hub_download(
                repo_id=repo,
                filename=repo_path,
                repo_type="dataset",
                token=token,
                local_dir=local_dir,
            )
            fsize = os.path.getsize(fp)
            with h5py.File(fp, "r") as f:
                feats = f["features"][:]  # (N, D) float32
            n_patches = int(feats.shape[0])
            if n_patches == 0:
                return pid, repo_path, None, None, None, 0, fsize
            feats64 = feats.astype(np.float64, copy=False)
            mean_v = feats64.mean(axis=0).astype(np.float32)
            std_v = feats64.std(axis=0).astype(np.float32)
            norms = np.linalg.norm(feats64, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-8)
            l2_mean_v = (feats64 / norms).mean(axis=0).astype(np.float32)
            return pid, repo_path, mean_v, l2_mean_v, std_v, n_patches, fsize
        except Exception as e:
            if attempt == 2:
                return pid, repo_path, f"ERR:{e}", None, None, 0, 0
            time.sleep(2 * (attempt + 1))
        finally:
            # Clean up temporary directory completely
            for root, dirs, files in os.walk(local_dir, topdown=False):
                for fn in files:
                    try:
                        os.remove(os.path.join(root, fn))
                    except OSError:
                        pass
                for dn in dirs:
                    try:
                        os.rmdir(os.path.join(root, dn))
                    except OSError:
                        pass
            try:
                os.rmdir(local_dir)
            except OSError:
                pass


def run_cohort(api, repo, token, model_name, domain, cancer, subdir, valid_pts, out_dir, workers, max_seconds=500, global_t0=None):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{model_name}_{domain}_{cancer}.npz")
    part_path = os.path.join(out_dir, f"{model_name}_{domain}_{cancer}.partial.npz")
    if os.path.exists(out_path):
        d = np.load(out_path, allow_pickle=True)
        print(f"[SKIP] {out_path} already exists (N={len(d['patient_id'])})", flush=True)
        return True

    results = []
    done_pids = set()
    if os.path.exists(part_path):
        d = np.load(part_path, allow_pickle=True)
        for i in range(len(d["patient_id"])):
            pid = str(d["patient_id"][i])
            done_pids.add(pid)
            results.append((
                pid,
                str(d["slide_name"][i]),
                d["X_mean"][i].astype(np.float32),
                d["X_l2"][i].astype(np.float32),
                d["X_std"][i].astype(np.float32),
                int(d["n_patches"][i]),
            ))
        print(f"[RESUME] Loaded {len(done_pids)} slides from {part_path}", flush=True)

    all_slides = select_slides(api, repo, domain, subdir, valid_pts)
    slides = [(pid, it) for pid, it in all_slides if pid not in done_pids]
    tot_gb = sum(getattr(it, "size", 0) or 0 for _, it in slides) / 1e9
    print(f"[START] {model_name} {domain}/{cancer} ({subdir}): {len(slides)} remaining/{len(all_slides)} slides, {tot_gb:.2f} GB, workers={workers}", flush=True)

    def save_npz(path, res_list):
        res_sorted = sorted(res_list, key=lambda x: x[0])
        np.savez_compressed(
            path,
            patient_id=np.array([r[0] for r in res_sorted], dtype=object),
            slide_name=np.array([r[1] for r in res_sorted], dtype=object),
            X_mean=np.stack([r[2] for r in res_sorted], axis=0).astype(np.float32),
            X_l2=np.stack([r[3] for r in res_sorted], axis=0).astype(np.float32),
            X_std=np.stack([r[4] for r in res_sorted], axis=0).astype(np.float32),
            n_patches=np.array([r[5] for r in res_sorted], dtype=np.int32),
        )

    t0 = time.time()
    gt0 = global_t0 if global_t0 is not None else t0
    tot_bytes = 0
    errors = 0
    timed_out = False
    if slides:
        with tempfile.TemporaryDirectory(prefix="wsi_stream_") as tmp_root:
            # Process in batches of 25 so we can stop cleanly at max_seconds
            for b_start in range(0, len(slides), 25):
                if max_seconds > 0 and (time.time() - gt0) >= max_seconds:
                    timed_out = True
                    break
                batch = slides[b_start:b_start + 25]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futs = {
                        ex.submit(process_one, repo, token, pid, it.path, tmp_root): pid
                        for pid, it in batch
                    }
                    for fut in as_completed(futs):
                        pid, rpath, mean_v, l2_v, std_v, n_p, fsz = fut.result()
                        tot_bytes += fsz
                        if isinstance(mean_v, str) or mean_v is None:
                            errors += 1
                            print(f"  [WARN] {pid} failed: {mean_v}", flush=True)
                        else:
                            results.append((pid, os.path.basename(rpath), mean_v, l2_v, std_v, n_p))
                if results:
                    save_npz(part_path, results)
                dt = max(time.time() - t0, 1e-3)
                mbps = (tot_bytes / 1e6) / dt
                print(
                    f"  [{model_name} {domain}/{cancer}] {len(results)}/{len(all_slides)} "
                    f"({tot_bytes/1e9:.2f} GB in {dt:.1f}s, {mbps:.1f} MB/s, errs={errors})",
                    flush=True,
                )

    if timed_out:
        print(f"[CHECKPOINT] Reached max_seconds={max_seconds}s; saved {len(results)}/{len(all_slides)} to {part_path}", flush=True)
        return False

    if not results:
        print(f"[ERROR] No slides succeeded for {model_name} {domain}/{cancer}", flush=True)
        return True

    save_npz(out_path, results)
    if os.path.exists(part_path):
        try:
            os.remove(part_path)
        except OSError:
            pass
    dt = time.time() - t0
    n_patches = np.array([r[5] for r in results], dtype=np.int32)
    print(
        f"[DONE] Saved {out_path}: N={len(results)}, dim={results[0][2].shape[0]}, "
        f"median_patches={int(np.median(n_patches))}, elapsed={dt:.1f}s",
        flush=True,
    )
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["uni2h", "virchow2"], required=True)
    ap.add_argument("--domains", nargs="+", default=["CPTAC", "TCGA"])
    ap.add_argument("--cancers", nargs="+", default=[p[0] for p in PAIRS])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max_seconds", type=int, default=480)
    ap.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "data/wsi_full"))
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN env var is required", file=sys.stderr)
        sys.exit(1)

    tcga_clin = pd.read_csv(os.path.join(REPO_ROOT, "data/tcga_10cancer_clinical.csv"))
    tcga_pts = set(tcga_clin["patient_id"].astype(str))
    cptac_clin = pd.read_csv(os.path.join(REPO_ROOT, "data/external_rna/gdc_cptac3_clinical.csv"))
    cptac_clin = cptac_clin.dropna(subset=["OS_MONTHS", "event"])
    cptac_clin = cptac_clin[cptac_clin["OS_MONTHS"] > 0]
    cptac_pts = set(cptac_clin["patient_id"].astype(str))

    api = HfApi(token=token)
    repo = REPOS[args.model]
    pair_map = {p[0]: (p[1], p[2]) for p in PAIRS}
    gt0 = time.time()

    for domain in args.domains:
        for cancer in args.cancers:
            tcga_sub, cptac_sub = pair_map[cancer]
            if domain == "CPTAC":
                ok = run_cohort(api, repo, token, args.model, "CPTAC", cancer, cptac_sub, cptac_pts, args.out_dir, args.workers, args.max_seconds, gt0)
            else:
                ok = run_cohort(api, repo, token, args.model, "TCGA", cancer, tcga_sub, tcga_pts, args.out_dir, args.workers, args.max_seconds, gt0)
            if not ok:
                return


if __name__ == "__main__":
    main()

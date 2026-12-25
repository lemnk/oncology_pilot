"""
Stream-download 20x UNI2-h patch features (.h5) from sofieneb/uni2h_features,
sample up to K=256 spatially/index-uniform patches per slide in float16 for
Gated-ABMIL survival benchmarking, and immediately delete raw .h5 files.
Resumable with incremental checkpointing.
"""
import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import h5py
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

from stream_wsi_features import PAIRS, REPOS, select_slides

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sample_one(repo, token, pid, repo_path, tmp_root, k_max=256):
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
            with h5py.File(fp, "r") as f:
                ds = f["features"]
                m = int(ds.shape[0])
                if m == 0:
                    return pid, None, 0
                if m <= k_max:
                    arr = ds[:].astype(np.float16)
                    # Pad up to k_max with zeros and track real length
                    pad = np.zeros((k_max, arr.shape[1]), dtype=np.float16)
                    pad[:m] = arr
                    return pid, pad, m
                else:
                    idx = np.linspace(0, m - 1, k_max, dtype=int)
                    # h5py fancy indexing requires strictly increasing unique indices
                    idx = np.unique(idx)
                    arr = ds[idx].astype(np.float16)
                    if arr.shape[0] < k_max:
                        pad = np.zeros((k_max, arr.shape[1]), dtype=np.float16)
                        pad[:arr.shape[0]] = arr
                        return pid, pad, int(arr.shape[0])
                    return pid, arr, k_max
        except Exception as e:
            if attempt == 2:
                return pid, f"ERR:{e}", 0
            time.sleep(2 * (attempt + 1))
        finally:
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


def stream_cohort_bags(api, repo, token, domain, cancer, subdir, valid_pts, out_dir, workers=6, k_max=256, max_seconds=450, t0=None):
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"uni2h_{domain}_{cancer}_bags{k_max}.npz")
    part_path = os.path.join(out_dir, f"uni2h_{domain}_{cancer}_bags{k_max}.partial.npz")
    if os.path.exists(out_path):
        d = np.load(out_path, allow_pickle=True)
        print(f"[SKIP] {out_path} exists (N={len(d['patient_id'])})", flush=True)
        return True

    selected = select_slides(api, repo, domain, subdir, valid_pts)
    done = {}
    if os.path.exists(part_path):
        d = np.load(part_path, allow_pickle=True)
        for i, p in enumerate(d["patient_id"]):
            done[str(p)] = (d["bags"][i], int(d["lengths"][i]))
        print(f"[RESUME] {domain}/{cancer}: loaded {len(done)}/{len(selected)}", flush=True)

    todo = [(p, it.path) for p, it in selected if p not in done]
    print(f"[START] {domain}/{cancer}: {len(todo)} remaining of {len(selected)}", flush=True)

    def save_ckpt(path):
        pids = sorted(done.keys())
        if not pids:
            return
        bags = np.stack([done[p][0] for p in pids], axis=0)
        lens = np.array([done[p][1] for p in pids], dtype=np.int32)
        np.savez(path, patient_id=np.array(pids), bags=bags, lengths=lens)

    tmp_root = tempfile.mkdtemp(prefix="abmil_stream_")
    try:
        completed = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(sample_one, repo, token, p, rp, tmp_root, k_max) for p, rp in todo]
            for fut in as_completed(futs):
                pid, arr, ln = fut.result()
                completed += 1
                if isinstance(arr, np.ndarray) and ln > 0:
                    done[pid] = (arr, ln)
                if completed % 40 == 0 or completed == len(todo):
                    save_ckpt(part_path)
                    elapsed = time.time() - (t0 or time.time())
                    print(f"  {domain}/{cancer}: {len(done)}/{len(selected)} done ({elapsed:.0f}s)", flush=True)
                if t0 and (time.time() - t0) > max_seconds:
                    save_ckpt(part_path)
                    print(f"[TIME LIMIT] saved {len(done)}/{len(selected)} for {domain}/{cancer}", flush=True)
                    return False
        save_ckpt(out_path)
        if os.path.exists(part_path):
            os.remove(part_path)
        print(f"[DONE] {out_path} (N={len(done)})", flush=True)
        return True
    finally:
        try:
            os.rmdir(tmp_root)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cancers", nargs="+", default=["GBM", "PAAD", "HNSC", "LUAD", "LUSC"])
    ap.add_argument("--domains", nargs="+", default=["CPTAC", "TCGA"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--k_max", type=int, default=256)
    ap.add_argument("--max_seconds", type=int, default=450)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN env var is required", file=sys.stderr)
        sys.exit(1)

    tcga_clin = pd.read_csv(os.path.join(REPO_ROOT, "data/tcga_10cancer_clinical.csv"))
    cptac_clin = pd.read_csv(os.path.join(REPO_ROOT, "data/external_rna/gdc_cptac3_clinical.csv"))
    api = HfApi(token=token)
    repo = REPOS["uni2h"]
    out_dir = os.path.join(REPO_ROOT, "data/wsi_bags")
    pair_map = {c: (ts, cs) for c, ts, cs in PAIRS}
    t0 = time.time()

    for dom in args.domains:
        for c in args.cancers:
            ts, cs = pair_map[c]
            if dom == "TCGA":
                valid = set(tcga_clin[tcga_clin["cancer"] == c]["patient_id"].astype(str))
                subdir = ts
            else:
                valid = set(cptac_clin["patient_id"].astype(str))
                subdir = cs
            ok = stream_cohort_bags(api, repo, token, dom, c, subdir, valid, out_dir, args.workers, args.k_max, args.max_seconds, t0)
            if not ok:
                return


if __name__ == "__main__":
    main()

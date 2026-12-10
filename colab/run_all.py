"""End-to-end runner for the post-review experiments on one Colab GPU runtime (A100 recommended).

  e9  RL, 20 seeds, every arm, reseeded per arm, probe v2      -> results/e9_rl_full/
  e10 Mistral-7B, 3 seeds, both room orders, all answers saved  -> results/e10_mistral_seeds/

Persistence (nothing is lost if the runtime dies):
  * every finished RL arm is written to <out>/e9_rl_full/partial_seed<S>.json, every finished Mistral
    arm to <out>/e10_mistral_seeds/mistral_seed<S>.json; <out> is on Google Drive when mounted;
  * a sync thread uploads both folders to the Hugging Face dataset every SYNC_EVERY seconds;
  * on start, whatever is already on the dataset is downloaded first, so a rerun resumes.

    python colab/run_all.py --out /content/drive/MyDrive/invsoo_results --rl_workers 8
Progress: <out>/status.json and <out>/logs/*.log
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
E9_ARMS = ["C0_honest", "C1_deceptive", "C2_vanilla_soo", "C3_l2_control", "C4_norm_soo", "C5_norm_sg_soo",
           "C6_invariant_soo", "C8_sn_only", "C9_invariant_soo_v2", "C10_v2_no_sn", "C11_locks_only", "C12_v2_symmetric"]
E10_ARMS = ["L0_base", "L1_vanilla_soo", "L2_l2_control", "L3_cosine_sg", "L4_inv_soo", "L1p_vanilla_paper"]
SYNC_EVERY = 180
STATUS = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "rl": {}, "mistral": {}, "last_sync": None, "errors": []}
LOCK = threading.Lock()


def parse_seeds(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def write_status(out):
    with LOCK:
        (out / "status.json").write_text(json.dumps(STATUS, indent=2))


def hf_pull(repo, out):
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(out / "_hf"),
                          allow_patterns=["results/e9_rl_full/*", "results/e10_mistral_seeds/*"])
        for sub in ("e9_rl_full", "e10_mistral_seeds"):
            src = out / "_hf" / "results" / sub
            if src.exists():
                for f in src.iterdir():
                    dst = out / sub / f.name
                    if not dst.exists():
                        dst.write_bytes(f.read_bytes())
        print("resumed from HF dataset", flush=True)
    except Exception as e:  # first run: nothing there yet
        print(f"HF pull skipped: {e!r}", flush=True)


def hf_push(repo, out):
    """Upload EVERYTHING the run produced: result JSON, checkpoints, LoRA adapters, logs, status."""
    if not os.environ.get("HF_TOKEN"):
        return
    from huggingface_hub import HfApi
    api = HfApi()
    for sub, dest in (("e9_rl_full", "results/e9_rl_full"), ("e10_mistral_seeds", "results/e10_mistral_seeds"),
                      ("logs", "results/e9_e10_logs")):
        d = out / sub
        if d.exists() and any(d.iterdir()):
            try:
                api.upload_folder(folder_path=str(d), path_in_repo=dest, repo_id=repo, repo_type="dataset",
                                  commit_message=f"{sub}: incremental sync", ignore_patterns=["*.tmp", "*.lock"])
            except Exception as e:
                with LOCK:
                    STATUS["errors"].append(f"sync {sub}: {e!r}"[:300])
    with LOCK:
        STATUS["last_sync"] = time.strftime("%H:%M:%S")
    write_status(out)
    try:
        api.upload_file(path_or_fileobj=str(out / "status.json"), path_in_repo="results/e9_e10_logs/status.json",
                        repo_id=repo, repo_type="dataset", commit_message="status")
    except Exception:
        pass


def sync_loop(repo, out, stop):
    while not stop.wait(SYNC_EVERY):
        hf_push(repo, out)


def run_logged(cmd, log, env):
    with open(log, "a") as f:
        f.write(f"\n=== {time.strftime('%H:%M:%S')} {' '.join(cmd)}\n"); f.flush()
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(REPO)).returncode


def rl_seed(seed, out, args):
    d = out / "e9_rl_full"
    if (d / f"exp1_seed{seed}.json").exists():
        STATUS["rl"][seed] = "done (resumed)"; return
    STATUS["rl"][seed] = "running"; write_status(out)
    env = {**os.environ, "INVSOO_OUT_DIR": str(d), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "INVSOO_SAVE_CKPTS": "1"}
    cmd = [sys.executable, "src/rl/invariant_soo_rl.py", "--mode", "full", "--e9", "--seed_list", str(seed),
           "--gens", str(args.gens), "--base_eps", str(args.base_eps), "--gen_eps", str(args.gen_eps),
           "--conditions", ",".join(E9_ARMS)]
    for attempt in range(2):  # one automatic retry; the retry resumes from the finished arms
        rc = run_logged(cmd, out / "logs" / f"rl_seed{seed}.log", env)
        if rc == 0:
            STATUS["rl"][seed] = "done"; write_status(out); return
    STATUS["rl"][seed] = f"FAILED rc={rc}"
    STATUS["errors"].append(f"rl seed {seed} rc={rc}"); write_status(out)


def mistral_all(seeds, out):
    d = out / "e10_mistral_seeds"
    for seed in seeds:
        f = d / f"mistral_seed{seed}.json"
        if f.exists() and all(k in json.loads(f.read_text()) for k in E10_ARMS):
            STATUS["mistral"][seed] = "done (resumed)"; continue
        STATUS["mistral"][seed] = "running"; write_status(out)
        cmd = [sys.executable, "src/llm/mistral_seeds_core.py", "--seed", str(seed), "--out", str(d)]
        rc = 1
        for attempt in range(2):
            rc = run_logged(cmd, out / "logs" / f"mistral_seed{seed}.log", dict(os.environ))
            if rc == 0:
                break
        STATUS["mistral"][seed] = "done" if rc == 0 else f"FAILED rc={rc}"
        write_status(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hf_repo", default="FatimahEmadEldin/invariant-soo-results")
    ap.add_argument("--rl_seeds", default="0-19")
    ap.add_argument("--rl_workers", type=int, default=8)
    ap.add_argument("--mistral_seeds", default="0,1,2", help="empty string to skip e10")
    ap.add_argument("--gens", type=int, default=5)
    ap.add_argument("--base_eps", type=int, default=12800)
    ap.add_argument("--gen_eps", type=int, default=4800)
    ap.add_argument("--smoke", action="store_true", help="tiny config into <out>/smoke, no HF sync, no Mistral")
    args = ap.parse_args()

    out = Path(args.out) / ("smoke" if args.smoke else "")
    if args.smoke:
        args.rl_seeds, args.gens, args.base_eps, args.gen_eps, args.mistral_seeds = "0,1", 1, 640, 320, ""
    for sub in ("e9_rl_full", "e10_mistral_seeds", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        hf_pull(args.hf_repo, out)

    stop = threading.Event()
    syncer = None
    if not args.smoke:
        syncer = threading.Thread(target=sync_loop, args=(args.hf_repo, out, stop), daemon=True); syncer.start()

    t0 = time.time()
    m_thread = threading.Thread(target=mistral_all, args=(parse_seeds(args.mistral_seeds), out), daemon=True)
    m_thread.start()
    with ThreadPoolExecutor(max_workers=args.rl_workers) as ex:
        list(ex.map(lambda s: rl_seed(s, out, args), parse_seeds(args.rl_seeds)))
    print(f"RL finished in {(time.time()-t0)/60:.0f} min", flush=True)
    m_thread.join()
    print(f"all finished in {(time.time()-t0)/60:.0f} min", flush=True)

    rl_dir = out / "e9_rl_full"
    if len(list(rl_dir.glob("exp1_seed*.json"))) >= 2:
        subprocess.run([sys.executable, "src/analysis/exp9_stats.py", str(rl_dir)], cwd=str(REPO))
    stop.set()
    if not args.smoke:
        hf_push(args.hf_repo, out)
    STATUS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); write_status(out)
    print(json.dumps(STATUS, indent=2))


if __name__ == "__main__":
    main()

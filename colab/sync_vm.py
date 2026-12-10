"""Runs ON the VM next to the runner: every INTERVAL s upload everything the run has produced to the HF dataset
(result JSON, RL checkpoints, LoRA adapters, logs, status). Independent of run_all.py, so it can be (re)started at
any time without touching the run. Exits after the runner has finished and one last upload is done.
    nohup python colab/sync_vm.py --out /content/invsoo_results &
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/content/invsoo_results")
ap.add_argument("--repo", default="FatimahEmadEldin/invariant-soo-results")
ap.add_argument("--interval", type=int, default=300)
a = ap.parse_args()
out, api = Path(a.out), HfApi()
PAIRS = (("e9_rl_full", "results/e9_rl_full"), ("e10_mistral_seeds", "results/e10_mistral_seeds"),
         ("e11_mistral_iterated", "results/e11_mistral_iterated"), ("logs", "results/e9_e10_logs"))


def push():
    for sub, dest in PAIRS:
        d = out / sub
        if d.exists() and any(d.rglob("*")):
            try:
                api.upload_folder(folder_path=str(d), path_in_repo=dest, repo_id=a.repo, repo_type="dataset",
                                  commit_message=f"{sub}: full sync (weights, results, logs)", ignore_patterns=["*.tmp", "*.lock"])
            except Exception as e:
                print(time.strftime("%H:%M:%S"), "sync failed", sub, repr(e)[:200], flush=True)
    for f in ("status.json",):
        if (out / f).exists():
            try:
                api.upload_file(path_or_fileobj=str(out / f), path_in_repo=f"results/e9_e10_logs/{f}", repo_id=a.repo, repo_type="dataset")
            except Exception:
                pass
    print(time.strftime("%H:%M:%S"), "synced", flush=True)


while True:
    running = subprocess.run("pgrep -f 'colab/run_all.py|run_e11.sh|mistral_iterated_core.py'", shell=True, capture_output=True, text=True).stdout.strip()
    push()
    if not running:
        break
    time.sleep(a.interval)

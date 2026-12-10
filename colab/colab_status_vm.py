"""Runs ON the Colab VM: prints one JSON line describing the run (result files, processes, GPU, disk, RAM, log errors)."""
import glob
import json
import os
import re
import subprocess
import time

OUT = os.environ.get("INVSOO_OUT", "/content/invsoo_results")
BAD = re.compile(r"Traceback|ModuleNotFoundError|ImportError|OutOfMemoryError|CUDA error|No space left|Killed")


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


files = {}
for sub in ("e9_rl_full", "e10_mistral_seeds", "e11_mistral_iterated"):
    for f in glob.glob(f"{OUT}/{sub}/*.json") + glob.glob(f"{OUT}/{sub}/*.md"):
        st = os.stat(f)
        files[f"{sub}/{os.path.basename(f)}"] = [st.st_size, int(st.st_mtime)]
errors = {}
for f in glob.glob(f"{OUT}/logs/*.log"):
    tail = open(f, errors="replace").read()[-3000:]
    if BAD.search(tail):
        errors[os.path.basename(f)] = tail[-600:]
try:
    status = json.load(open(f"{OUT}/status.json"))
except Exception:
    status = {}
print(json.dumps({
    "time": time.strftime("%H:%M:%S"), "files": files, "status": status, "log_errors": errors,
    "procs": len(sh("pgrep -f 'invariant_soo_rl.py|mistral_seeds_core.py|run_all.py'").split()),
    "runner": bool(sh("pgrep -f 'run_all.py|run_e11.sh'")),
    "gpu": sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits"),
    "disk_gb": sh("df -BG /content | tail -1 | awk '{print $4}'").rstrip("G"),
    "ram_gb": sh("free -g | awk 'NR==2{print $7}'"),
}))

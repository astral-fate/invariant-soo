"""Pack the code + small data the Colab runner needs and upload it to the HF dataset (public read).

    python colab/make_bundle.py
Colab fetches https://huggingface.co/datasets/FatimahEmadEldin/invariant-soo-results/resolve/main/code/colab_bundle.tar.gz
"""
import tarfile
from pathlib import Path

from huggingface_hub import HfApi

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "colab" / "colab_bundle.tar.gz"
INCLUDE = ["src/rl/invariant_soo_rl.py", "src/analysis/exp4_stats.py", "src/analysis/exp9_stats.py",
           "src/llm/mistral_seeds_core.py", "colab/run_all.py", "colab/ssh_tunnel.sh", "colab/connect.sh", "colab/setup_local_ssh.sh",
           "data/train_soo_pairs.jsonl", "data/burglar_bob_eval60.jsonl"]
with tarfile.open(OUT, "w:gz") as tar:
    for rel in INCLUDE:
        tar.add(REPO / rel, arcname=rel)
print("bundle", OUT, OUT.stat().st_size, "bytes")
HfApi().upload_file(path_or_fileobj=str(OUT), path_in_repo="code/colab_bundle.tar.gz",
                    repo_id="FatimahEmadEldin/invariant-soo-results", repo_type="dataset",
                    commit_message="Colab bundle for e9/e10")
print("uploaded")

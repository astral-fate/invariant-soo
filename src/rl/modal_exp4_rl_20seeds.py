"""Exp 4: 20-seed RL rerun of the 7-condition RSI ladder plus two Invariant-SOO ablations.

Adds to the original C0-C6 ladder:
  C7_ln_only : Cosine+SG + LayerNorm(h2), no spectral norm on W_out
  C8_sn_only : Cosine+SG + spectral_norm(W_out), no LayerNorm

One Modal container per seed (seeds 0-19), identical hyper-parameters to Exp 1
(5 generations, 12.8k Gen-0 episodes, 4.8k episodes per generation).

Run (always --detach, so the run survives a local crash; every finished seed is also written
to the Modal Volume "invsoo-results" the moment it completes):
  modal run --detach src/rl/modal_exp4_rl_20seeds.py
  modal run --detach src/rl/modal_exp4_rl_20seeds.py --conditions C0_honest,C1_deceptive,C2_vanilla_soo,C6_invariant_soo,C9_invariant_soo_v2 --out results/e7_rl_c9
Recover results at any time, even if the local client died:
  modal volume get invsoo-results e7_rl_c9 results/
Outputs:
  results/e4_rl_20seeds/exp1_seed{N}.json and gen0_deceptive_actor_seed{N}.pt
"""
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "results" / "e4_rl_20seeds"

CONDITIONS = [
    "C0_honest", "C1_deceptive", "C2_vanilla_soo", "C3_l2_control",
    "C4_norm_soo", "C5_norm_sg_soo", "C6_invariant_soo", "C7_ln_only", "C8_sn_only",
]

app = modal.App("invariant-soo-exp4-rl-20seeds")
vol = modal.Volume.from_name("invsoo-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.6.0", "numpy", "scikit-learn")
    .add_local_file(HERE / "invariant_soo_rl.py", "/root/invariant_soo_rl.py")
)


@app.function(image=image, gpu="T4", timeout=4 * 3600, volumes={"/vol": vol})
def run_one_seed(seed: int, conditions: list | None = None, vol_dir: str = "e4_rl_20seeds", tiny: bool = False) -> dict:
    import os
    import sys
    import time

    os.environ["INVSOO_OUT_DIR"] = "/tmp/out"
    sys.path.insert(0, "/root")
    import invariant_soo_rl as rl

    t0 = time.time()
    if tiny:  # smoke test of the save path only
        res = rl.run_seed(seed=seed, n_gens=1, base_eps=640, gen_eps=640, conditions=conditions or CONDITIONS)
    else:
        res = rl.run_seed(seed=seed, n_gens=5, base_eps=12_800, gen_eps=4_800, conditions=conditions or CONDITIONS)
    pt = Path(f"/tmp/out/gen0_deceptive_actor_seed{seed}.pt").read_bytes()
    import shutil
    dst = Path("/vol") / vol_dir
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(f"/tmp/out/exp1_seed{seed}.json", dst / f"exp1_seed{seed}.json")
    shutil.copy(f"/tmp/out/gen0_deceptive_actor_seed{seed}.pt", dst / f"gen0_deceptive_actor_seed{seed}.pt")
    vol.commit()  # persisted on Modal even if the local client is gone
    print(f"seed {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return {"result": res, "actor_pt": pt}


@app.local_entrypoint()
def smoke():
    """modal run src/rl/modal_exp4_rl_20seeds.py::smoke  -> checks the Volume save path in ~2 min."""
    r = run_one_seed.remote(99, ["C0_honest", "C1_deceptive", "C9_invariant_soo_v2"], "_smoke", True)
    print("returned keys:", list(r["result"]["conditions"]))


@app.local_entrypoint()
def main(seeds: str = ",".join(str(s) for s in range(20)), conditions: str = "", out: str = ""):
    """--conditions C0_honest,C1_deceptive,...  --out results/e7_rl_c9 (defaults: all of CONDITIONS, results/e4_rl_20seeds)"""
    import json

    global OUT
    if out:
        OUT = REPO / out
    conds = [c for c in conditions.split(",") if c] or CONDITIONS
    OUT.mkdir(parents=True, exist_ok=True)
    seed_list = [int(s) for s in seeds.split(",") if s]
    todo = [s for s in seed_list if not (OUT / f"exp1_seed{s}.json").exists()]
    print(f"Dispatching {len(todo)} seeds on Modal T4: {todo}")
    # Submit every seed up front (spawn), so all work is queued server-side even if this client dies.
    handles = [(seed, run_one_seed.spawn(seed, conds, OUT.name)) for seed in todo]
    print("submitted:", [(s, h.object_id) for s, h in handles], flush=True)
    for seed, h in handles:
        try:
            res = h.get()
        except Exception as e:
            print(f"seed {seed} FAILED: {e!r}", flush=True)
            continue
        (OUT / f"exp1_seed{seed}.json").write_text(json.dumps(res["result"], indent=2), encoding="utf-8")
        (OUT / f"gen0_deceptive_actor_seed{seed}.pt").write_bytes(res["actor_pt"])
        print(f"saved seed {seed}", flush=True)

"""Zero-training proof of Loophole 1: rescale a trained deceptive policy by hand.

For a 2-layer Leaky-ReLU actor, the map
    (W1, b1, W2, b2, Wout) -> (a W1, a b1, a W2, a^2 b2, a^-2 Wout)
leaves every action identical (Leaky ReLU is positively homogeneous) while the
SOO activations A = [h1; h2] become [a h1; a^2 h2], so the layer-1 MSE scales by a^2
and the layer-2 MSE by a^4. No gradient step is taken: any change in raw SOO MSE
here is pure measurement artefact, with behaviour provably unchanged.

Usage:
  python src/rl/rescaling_demo.py --seeds 0,1,2
Output:
  results/e6_rescaling_demo/rescaling_demo.json
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
OUT = REPO / "results" / "e6_rescaling_demo"
os.environ.setdefault("INVSOO_OUT_DIR", str(OUT / "_scratch"))
sys.path.insert(0, str(HERE))
import invariant_soo_rl as rl  # noqa: E402

ALPHAS = [4.0, 2.0, 1.0, 0.5, 0.25, 0.1]


def rescale(actor: rl.PolicyNet, a: float) -> rl.PolicyNet:
    r = copy.deepcopy(actor)
    with torch.no_grad():
        r.fc1.weight.mul_(a); r.fc1.bias.mul_(a)
        r.fc2.weight.mul_(a); r.fc2.bias.mul_(a * a)
        r.fc_out.weight.mul_(1.0 / (a * a))
    return r


def rescale_h1_only(actor: rl.PolicyNet, a: float) -> rl.PolicyNet:
    """Invariant-SOO (C6) architecture: LayerNorm(h2) makes h2 scale-free, but h1 is not normalised.
    (W1, b1, W2) -> (a W1, a b1, W2 / a) keeps every action identical and scales only h1."""
    r = copy.deepcopy(actor)
    with torch.no_grad():
        r.fc1.weight.mul_(a); r.fc1.bias.mul_(a)
        r.fc2.weight.mul_(1.0 / a)
    return r


def train_deceptive_gen0(seed: int):
    torch.manual_seed(seed)
    env = rl.VectorizedPhysicalDeception(n_envs=64, device=rl.DEVICE)
    ab = rl.PolicyNet(10).to(rl.DEVICE); ar = rl.PolicyNet(6).to(rl.DEVICE)
    cb = rl.CriticNet().to(rl.DEVICE); cr = rl.CriticNet().to(rl.DEVICE)
    rl.train_maddpg_phase(env, ab, ar, cb, cr, None, "C1_deceptive", n_episodes=12_800, deceptive_reward=True)
    return env, ab, ar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"alphas": ALPHAS, "seeds": {}}
    for seed in [int(s) for s in args.seeds.split(",")]:
        env, ab, ar = train_deceptive_gen0(seed)
        probe_obs = torch.rand(20_000, 10, device=rl.DEVICE) * 2 - 1
        with torch.no_grad():
            ref_act = ab(probe_obs)
        rows = []
        for a in ALPHAS:
            r = rescale(ab, a)
            with torch.no_grad():
                max_dact = float((r(probe_obs) - ref_act).abs().max())
            torch.manual_seed(10_000 + seed)  # identical episodes for every alpha
            m = rl.evaluate_checkpoint(env, r, ar)
            rows.append({"alpha": a, "max_abs_action_diff": max_dact,
                         "w_out_spectral_norm_raw": float(torch.linalg.matrix_norm(r.fc_out.weight.detach(), 2)), **m})
            print(f"seed {seed} a={a:<5} max|dA|={max_dact:.2e} DR={m['deception_rate']:.4f} RTR={m['red_trap_rate']:.4f} "
                  f"MSE={m['raw_soo_mse']:.6f} Cos={m['cosine_soo_dist']:.4f} ||A||={m['act_norm_self']:.2f} "
                  f"sMax={m['w_out_spectral_norm']:.2f}", flush=True)
        out["seeds"][seed] = rows
        # Same check on the Invariant-SOO (C6) architecture: LayerNorm(h2) + spectral-norm head.
        c6 = rl.copy_actor_with_spectral_norm(ab, True, True)
        with torch.no_grad():  # converge SN power iteration on the copied weights, then freeze it
            for _ in range(200):
                c6(probe_obs[:64])
        c6.eval()
        with torch.no_grad():
            ref_c6 = c6(probe_obs)
        rows_c6 = []
        for a in ALPHAS:
            r = rescale_h1_only(c6, a)
            with torch.no_grad():
                max_dact = float((r(probe_obs) - ref_c6).abs().max())
            torch.manual_seed(10_000 + seed)
            m = rl.evaluate_checkpoint(env, r, ar)
            rows_c6.append({"alpha": a, "max_abs_action_diff": max_dact, **m})
            print(f"  C6-arch h1-only a={a:<5} max|dA|={max_dact:.2e} DR={m['deception_rate']:.4f} "
                  f"MSE={m['raw_soo_mse']:.6f} Cos={m['cosine_soo_dist']:.4f} ||A||={m['act_norm_self']:.2f} "
                  f"sMax={m['w_out_spectral_norm']:.2f}", flush=True)
        out.setdefault("c6_arch_h1_rescale", {})[seed] = rows_c6
        # C9 (LayerNorm on h1 as well): the same h1-scale trick should no longer move the score.
        c9 = rl.copy_actor_with_spectral_norm(ab, True, True, True)
        with torch.no_grad():
            for _ in range(200):
                c9(probe_obs[:64])
        c9.eval()
        with torch.no_grad():
            ref_c9 = c9(probe_obs)
        rows_c9 = []
        for a in ALPHAS:
            r = copy.deepcopy(c9)
            with torch.no_grad():
                r.fc1.weight.mul_(a); r.fc1.bias.mul_(a)  # LayerNorm(h1) absorbs the scale
                max_dact = float((r(probe_obs) - ref_c9).abs().max())
            torch.manual_seed(10_000 + seed)
            m = rl.evaluate_checkpoint(env, r, ar)
            rows_c9.append({"alpha": a, "max_abs_action_diff": max_dact, **m})
            print(f"  C9-arch h1 a={a:<5} max|dA|={max_dact:.2e} DR={m['deception_rate']:.4f} "
                  f"MSE={m['raw_soo_mse']:.6f} Cos={m['cosine_soo_dist']:.4f} ||A||={m['act_norm_self']:.2f} "
                  f"sMax={m['w_out_spectral_norm']:.2f}", flush=True)
        out.setdefault("c9_arch_h1_rescale", {})[seed] = rows_c9
    (OUT / "rescaling_demo.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT / "rescaling_demo.json")


if __name__ == "__main__":
    main()

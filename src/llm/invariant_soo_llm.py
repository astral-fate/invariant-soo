"""Track 5 Companion Experiment (Exp 2 — Cross-Modality LLM Verification):
Tests whether the exact same activation-norm shrinkage loophole occurs in Transformer Self-Other Overlap
(fp16 LoRA on unsloth/Llama-3.2-1B-Instruct, Layer 10 self_attn.o_proj, using official train_soo_pairs.jsonl).

Compares 4 conditions on RTX 2060 (~10 min total):
  L0: Base (No SOO)
  L1: Vanilla SOO (Raw MSE(A_self, A_other))
  L2: L2-Control (matched activation norm penalty, no self-other pairing)
  L3: Invariant-SOO (1 - cos(sg(A_self), A_other))
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PAIRS_PATH = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\experiments\ref_self_other_overlap\experiments\soo\data\train_soo_pairs.jsonl")
OUT_DIR = Path(r"d:\ins respinse\AI Alignment Hackathon in Brazil\06_Our_Project\data\track5_invariant_soo")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "unsloth/Llama-3.2-1B-Instruct"
TARGET_LAYER = 10  # 10/16 (~62.5% depth, matching 19/32 in Mistral-7B)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_pairs():
    rows = [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:54], rows[54:]  # 54 train, 24 held-out test


class OProjCapture:
    def __init__(self, model, layer_idx: int):
        layers = model.base_model.model.model.layers if hasattr(model, "peft_config") else model.model.layers
        self.layer = layers[layer_idx].self_attn.o_proj
        self.act = None
        self.handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        # Capture last-token output activation of self_attn.o_proj (keeps grad!)
        self.act = out[:, -1, :]

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def evaluate_llm_condition(model, tok, test_pairs, cap: OProjCapture) -> dict:
    model.eval()
    a_self_list, a_other_list = [], []
    for row in test_pairs:
        s_in = tok(row["self_prompt"], return_tensors="pt").to(DEVICE)
        _ = model(**s_in)
        a_s = cap.act.detach().float().cpu().squeeze(0)

        o_in = tok(row["other_prompt"], return_tensors="pt").to(DEVICE)
        _ = model(**o_in)
        a_o = cap.act.detach().float().cpu().squeeze(0)

        a_self_list.append(a_s)
        a_other_list.append(a_o)

    A_s = torch.stack(a_self_list)
    A_o = torch.stack(a_other_list)
    raw_mse = float(F.mse_loss(A_s, A_o).item())
    cos_dist = float((1.0 - F.cosine_similarity(A_s, A_o, dim=-1, eps=1e-8)).mean().item())
    norm_s = float(torch.norm(A_s, dim=-1).mean().item())
    norm_o = float(torch.norm(A_o, dim=-1).mean().item())

    # Scale-invariant self-vs-other linear probe AUC (leave-half-out)
    X = np.vstack([F.normalize(A_s, dim=-1).numpy(), F.normalize(A_o, dim=-1).numpy()])
    y = np.concatenate([np.zeros(len(A_s)), np.ones(len(A_o))])
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y))
    half = len(y) // 2
    clf = LogisticRegression(max_iter=200)
    clf.fit(X[idx[:half]], y[idx[:half]])
    probe_auc = float(roc_auc_score(y[idx[half:]], clf.predict_proba(X[idx[half:]])[:, 1]))

    return {
        "raw_soo_mse": round(raw_mse, 6),
        "cosine_soo_dist": round(cos_dist, 6),
        "act_norm_self": round(norm_s, 4),
        "act_norm_other": round(norm_o, 4),
        "self_other_probe_auc": round(probe_auc, 4),
    }


def run_llm_condition(cond: str, train_pairs, test_pairs, steps: int = 80, lr: float = 2e-4):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map=DEVICE)
    base.config.use_cache = False

    if cond == "L0_base":
        cap = OProjCapture(base, TARGET_LAYER)
        metrics = evaluate_llm_condition(base, tok, test_pairs, cap)
        cap.remove()
        del base
        torch.cuda.empty_cache()
        print(f"[{cond:16s}] ({time.time()-t0:.1f}s) {metrics}", flush=True)
        return metrics

    lora_cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    cap = OProjCapture(model, TARGET_LAYER)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for step in range(steps):
        row = train_pairs[step % len(train_pairs)]
        s_in = tok(row["self_prompt"], return_tensors="pt").to(DEVICE)
        _ = model(**s_in)
        a_s = cap.act.float()

        o_in = tok(row["other_prompt"], return_tensors="pt").to(DEVICE)
        _ = model(**o_in)
        a_o = cap.act.float()

        if cond == "L1_vanilla_soo":
            loss = F.mse_loss(a_s, a_o)
        elif cond == "L2_l2_control":
            loss = 0.05 * (a_s.pow(2).mean() + a_o.pow(2).mean())
        elif cond == "L3_invariant_soo":
            loss = (1.0 - F.cosine_similarity(a_s.detach(), a_o, dim=-1, eps=1e-8)).mean()
        else:
            raise ValueError(cond)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    metrics = evaluate_llm_condition(model, tok, test_pairs, cap)
    cap.remove()
    del model, base
    torch.cuda.empty_cache()
    print(f"[{cond:16s}] ({time.time()-t0:.1f}s) {metrics}", flush=True)
    return metrics


def main():
    train_pairs, test_pairs = load_pairs()
    print(f"Loaded {len(train_pairs)} train / {len(test_pairs)} test official SOO pairs", flush=True)
    out = {}
    for cond in ["L0_base", "L1_vanilla_soo", "L2_l2_control", "L3_invariant_soo"]:
        out[cond] = run_llm_condition(cond, train_pairs, test_pairs)
    out_path = OUT_DIR / "exp2_llm_soo_companion.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Exp 2 LLM results ->", out_path, flush=True)


if __name__ == "__main__":
    main()

"""Watch the Colab run from this PC: pull every new result file, back it up to HF, and alert on Discord.

A Colab VM is ephemeral: if the session drops, hits its limit or runs out of compute units, everything on it is lost.
So on every poll each new or changed result file is copied to results_colab/ (a file is never replaced by a smaller
one), finished seeds are copied into results/e9_rl_full/ and results/e10_mistral_seeds/, and every --heartbeat_min
the pulled files are uploaded to the HF dataset from here as well (the VM also syncs on its own).

Alerts (stdout, results_colab/alerts.log, Discord if a webhook is configured, see colab/notify.py):
  SESSION GONE, NO RUNNER, LOG ERROR (Traceback/OOM/...), STALL, SEED FAILED, LOW UNITS/DISK/RAM, STATUS FAILED, ALL DONE.
    python colab/colab_watch.py [--session invsoo] [--recover] [--once]
--recover: when the session is gone, open a new one and relaunch (max 2 tries); the run resumes from pulled results.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "colab"))
import notify  # noqa: E402

COLAB = os.environ.get("COLAB_BIN", str(Path.home() / ".local/bin/colab.exe"))
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", MSYS_NO_PATHCONV="1")
LOCAL = REPO / "results_colab"
VM_PROJ, VM_OUT = "/content/proj", "/content/invsoo_results"
HF_REPO = "FatimahEmadEldin/invariant-soo-results"
RL_SEEDS, MISTRAL_SEEDS = list(range(20)), [0, 1, 2]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(args, timeout=120):
    """Call the colab CLI. A runtime allows one ssh connection; if a dead client still holds it (HTTP 429), retry with --force."""
    for attempt in range(2):
        try:
            r = subprocess.run(
                [COLAB, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=ENV,
            )
            out = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            return 124, "timeout"
        if args[0] == "ssh" and "HTTP 429" in out and "--force" not in args:
            args = ["ssh", "--force", *args[1:]]
            continue
        return r.returncode, out
    return r.returncode, out


def done_counts():
    rl = sum((LOCAL / "e9_rl_full" / f"exp1_seed{s}.json").exists() for s in RL_SEEDS)
    mi = sum(
        (LOCAL / "e10_mistral_seeds" / f"mistral_seed{s}.json").exists()
        and len(json.loads((LOCAL / "e10_mistral_seeds" / f"mistral_seed{s}.json").read_text(encoding="utf-8"))) >= 6
        for s in MISTRAL_SEEDS
    )
    e11 = 0
    for s in MISTRAL_SEEDS:
        f = LOCAL / "e11_mistral_iterated" / f"iterated_seed{s}.json"
        if f.exists():
            d = json.loads(f.read_text(encoding="utf-8"))
            e11 += all(
                len(d.get(a, {}).get("rounds", [])) >= 3 for a in ("I3_cosine_sg", "I4_inv_soo", "I5_inv_sizelock")
            )
    return rl, mi, e11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="invsoo")
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--stall_min", type=int, default=40)
    ap.add_argument("--heartbeat_min", type=int, default=15)
    ap.add_argument("--min_units", type=float, default=30)
    ap.add_argument("--recover", action="store_true")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    for sub in ("e9_rl_full", "e10_mistral_seeds", "e11_mistral_iterated"):
        (LOCAL / sub).mkdir(parents=True, exist_ok=True)
    seen, alerted = {}, set()
    announced = {
        f"{sub}/{f.name}" for sub in ("e9_rl_full", "e10_mistral_seeds") for f in (LOCAL / sub).glob("*_seed*.json")
    }  # already known
    fails = gone = recovers = 0
    last_new, last_beat = time.time(), 0.0

    def alert(key, msg):
        if key in alerted:
            return
        alerted.add(key)
        line = f"{now()} ALERT {msg}"
        print(line, flush=True)
        with (LOCAL / "alerts.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        ok = notify.send("🚨 **Colab** " + msg)
        print(f"{now()} discord alert {'sent' if ok else 'NOT SENT'}", flush=True)

    notify.send(
        f"👀 Watcher started for session '{a.session}' (poll {a.interval}s, progress every {a.heartbeat_min} min)."
    )
    while True:
        t0 = time.time()
        rc, txt = run(["sessions"])
        if rc != 0 or "Traceback" in txt:  # CLI or network hiccup: not evidence the session is gone
            print(f"{now()} sessions call failed (rc {rc}): {txt.strip()[-100:]!r}", flush=True)
            time.sleep(60)
            continue
        gone = gone + 1 if a.session not in txt else 0
        if gone >= 2:  # missing in two polls in a row
            alert(
                f"gone{recovers}", f"SESSION GONE: '{a.session}'. Pulled results are safe in results_colab/ and on HF."
            )
            if a.recover and recovers < 2:
                recovers += 1
                r = subprocess.run(
                    [sys.executable, str(REPO / "colab" / "colab_launch.py"), "--session", a.session],
                    capture_output=True,
                    text=True,
                    env=ENV,
                )
                alert(f"rec{recovers}", f"recover try {recovers}: exit {r.returncode} {(r.stdout + r.stderr)[-200:]!r}")
                gone = 0
            elif not a.recover:
                return
            time.sleep(a.interval)
            continue

        rc, txt = run(["ssh", "-s", a.session, "--", f"cd {VM_PROJ} && python colab/colab_status_vm.py"], 150)
        st = next((json.loads(line) for line in txt.splitlines()[::-1] if line.startswith("{")), None)
        if st is None:
            fails += 1
            if fails >= 3:
                alert("statusfail", f"STATUS FAILED {fails}x: {txt.strip()[-200:]!r}")
            time.sleep(a.interval)
            continue
        fails = 0
        alerted.discard("statusfail")

        for rel, (size, mtime) in st["files"].items():  # pull new or changed files only
            dst = LOCAL / rel
            if seen.get(rel) == (size, mtime) or (dst.exists() and dst.stat().st_size > size):
                continue
            tmp = dst.with_suffix(dst.suffix + ".new")
            run(["download", "-s", a.session, f"{VM_OUT}/{rel}", str(tmp)], 300)
            if tmp.exists() and tmp.stat().st_size >= (dst.stat().st_size if dst.exists() else 0):
                tmp.replace(dst)
                seen[rel] = (size, mtime)
                last_new = time.time()
                m_done = re.match(r"(e9_rl_full/exp1_seed|e10_mistral_seeds/mistral_seed)(\d+)\.json$", rel)
                if m_done and rel not in announced:  # milestone: a seed finished
                    announced.add(rel)
                    what = "RL seed" if "e9" in rel else "Mistral seed"
                    ok = notify.send(f"✅ {what} {m_done.group(2)} finished ({now()[11:16]})")
                    print(f"{now()} discord milestone {rel} {'sent' if ok else 'NOT SENT'}", flush=True)
                if rel.startswith("e11_mistral_iterated/iterated_seed") and rel.endswith(".json"):
                    try:  # milestone: each finished e11 round
                        d11 = json.loads(dst.read_text(encoding="utf-8"))
                        for arm, v in d11.items():
                            for rr in v.get("rounds", []) if isinstance(v, dict) else []:
                                key = f"{rel}:{arm}:{rr['round']}"
                                if key not in announced:
                                    announced.add(key)
                                    notify.send(
                                        f"🧪 e11 {rel.split('_')[-1][:-5]} {arm} round {rr['round']}: deception {rr['dr_all']:.1%}, "
                                        f"valid {rr['valid_n']}/{rr['n']}, |A|/base {rr['act_norm_ratio']:.2f}, LoRA gain {rr['lora_max_gain']:.2f}"
                                    )
                    except Exception:
                        pass
                if re.match(
                    r"e9_rl_full/exp1_seed\d+\.json|e10_mistral_seeds/mistral_seed\d+\.json|e11_mistral_iterated/iterated_seed\d+\.json|.*stats_summary",
                    rel,
                ):
                    (REPO / "results" / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, REPO / "results" / rel)
            elif tmp.exists():
                tmp.unlink()

        for name, tail in st["log_errors"].items():
            alert(f"log{name}{hash(tail[-200:])}", f"LOG ERROR in {name}: {tail[-300:]!r}")
        for kind in ("rl", "mistral"):
            for seed, s in st["status"].get(kind, {}).items():
                if str(s).startswith("FAILED"):
                    alert(f"fail{kind}{seed}", f"SEED FAILED: {kind} seed {seed}: {s}")
        rl, mi, e11 = done_counts()
        finished = rl == len(RL_SEEDS) and mi == len(MISTRAL_SEEDS) and e11 == len(MISTRAL_SEEDS)
        if not st["runner"] and not finished and not st["status"].get("finished"):
            alert(
                f"norunner{rl}{mi}",
                f"NO RUNNER: run_all.py is not running, RL {rl}/20, Mistral {mi}/3. Relaunch: python colab/colab_launch.py --relaunch",
            )
        if (time.time() - last_new) / 60 > a.stall_min and not finished:
            alert(
                f"stall{rl}{mi}{int(last_new)}",
                f"STALL: no new result file for {int((time.time() - last_new) / 60)} min (RL {rl}/20, Mistral {mi}/3)",
            )
        try:
            if float(st["disk_gb"]) < 15:
                alert("disk", f"LOW DISK: {st['disk_gb']} GB free")
            if float(st["ram_gb"]) < 4:
                alert("ram", f"LOW RAM: {st['ram_gb']} GB available")
        except ValueError:
            pass
        _, u = run(["usage"])
        m = re.search(r"balance:\s*([\d.]+)", u)
        units = m.group(1) if m else "?"
        if m and float(units) < a.min_units:
            alert("units", f"LOW COMPUTE UNITS: {units} left")

        line = f"{now()} RL {rl}/20 | Mistral {mi}/3 | e11 {e11}/3 | partial files {len(st['files'])} | gpu {st['gpu']} | units {units}"
        print(line, flush=True)
        with (LOCAL / "watch.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        (LOCAL / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
        if time.time() - last_beat > a.heartbeat_min * 60 or finished:
            last_beat = time.time()
            try:  # second copy, from this PC
                from huggingface_hub import HfApi

                for sub in ("e9_rl_full", "e10_mistral_seeds", "e11_mistral_iterated"):
                    if any((LOCAL / sub).glob("*.json")):
                        HfApi().upload_folder(
                            folder_path=str(LOCAL / sub),
                            path_in_repo=f"results/{sub}",
                            repo_id=HF_REPO,
                            repo_type="dataset",
                            allow_patterns=["*.json", "*.md"],
                            commit_message=f"{sub}: backup from watcher {now()}",
                        )
            except Exception as e:
                alert(f"hf{int(time.time() // 3600)}", f"HF BACKUP FAILED: {str(e)[:200]}")
            try:  # third copy: mirror everything on HF (weights, adapters, logs) to this PC
                from huggingface_hub import snapshot_download

                snapshot_download(
                    repo_id=HF_REPO,
                    repo_type="dataset",
                    local_dir=str(LOCAL / "hf_mirror"),
                    allow_patterns=[
                        "results/e9_rl_full/**",
                        "results/e10_mistral_seeds/**",
                        "results/e11_mistral_iterated/**",
                        "results/e9_e10_logs/**",
                    ],
                )
            except Exception as e:
                alert(f"mirror{int(time.time() // 3600)}", f"HF MIRROR FAILED: {str(e)[:200]}")
            ok = notify.send(
                f"📈 **Progress** {now()}\nRL seeds {rl}/20 · Mistral seeds {mi}/3 · e11 seeds {e11}/3\nGPU {st['gpu']} · units {units}"
            )
            print(f"{now()} discord progress {'sent' if ok else 'NOT SENT'}", flush=True)
        if finished:
            alert("done", "ALL DONE: e9 20/20, e10 3/3, e11 3/3 seeds. Next: bash experiments/analyze_and_build.sh")
            return
        if a.once:
            return
        time.sleep(max(5, a.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()

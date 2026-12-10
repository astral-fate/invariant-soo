"""Start (or restart) the e9 + e10 run on a Colab GPU from this PC, with the Colab CLI. No notebook tab needed.

    python colab/colab_launch.py --smoke            # new session, tiny run in the foreground, prints the result
    python colab/colab_launch.py                    # new A100 session, full run in the background
    python colab/colab_launch.py --relaunch         # reuse the session: re-upload code, restart the runner
Then watch it:  python colab/colab_watch.py --recover

The bundle carries the code plus every result already pulled to results_colab/, and run_all.py also pulls from the
HF dataset, so a relaunch only reruns unfinished arms. The local HF login is uploaded as a file (gated Mistral
weights, HF sync from the VM); it never appears on a command line.
"""
import argparse
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "colab"))
from colab_watch import COLAB, ENV, LOCAL, VM_OUT, VM_PROJ, run  # noqa: E402
import notify  # noqa: E402

PIP = "pip install -q peft bitsandbytes"  # no -U: keep Colab's preinstalled torch/transformers/hub/sklearn


def bundle():
    stage = LOCAL / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    tgz = stage / "bundle.tgz"
    skip = lambda i: None if ("__pycache__" in i.name or i.name.endswith(".pyc")) else i  # noqa: E731
    with tarfile.open(tgz, "w:gz") as t:
        for p in ("src", "data", "colab/run_all.py", "colab/colab_status_vm.py", "colab/sync_vm.py"):
            t.add(REPO / p, arcname=f"proj/{p}", filter=skip)
        for sub in ("e9_rl_full", "e10_mistral_seeds"):  # resume from rows already pulled
            for f in sorted((LOCAL / sub).glob("*.json")) if (LOCAL / sub).exists() else []:
                t.add(f, arcname=f"invsoo_results/{sub}/{f.name}")
    return tgz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="invsoo")
    ap.add_argument("--gpu", default="A100")
    ap.add_argument("--relaunch", action="store_true", help="reuse the existing session")
    ap.add_argument("--smoke", action="store_true", help="2 seeds x 1 round, no Mistral, foreground")
    ap.add_argument("--rl_workers", type=int, default=8)
    a = ap.parse_args()

    if not a.relaunch:
        for attempt in range(6):  # A100s are often briefly out of capacity: retry for ~10 min
            rc, o = run(["new", "-s", a.session, "--gpu", a.gpu], 900)
            print(o[-300:])
            if rc == 0 or "capacity" not in o:
                break
            time.sleep(100)
        if rc != 0:
            sys.exit("session creation failed (capacity, quota or terms): " + o[-200:])
    tgz = bundle()
    print(run(["upload", "-s", a.session, str(tgz), "/content/bundle.tgz"], 600)[1][-150:])
    from huggingface_hub import get_token  # env HF_TOKEN or the stored login, whichever exists
    token = get_token()
    if token:
        tok = LOCAL / "stage" / "hf_token"
        tok.write_text(token, encoding="utf-8")
        try:
            run(["ssh", "-s", a.session, "--", "mkdir -p /root/.cache/huggingface"])
            print(run(["upload", "-s", a.session, str(tok), "/root/.cache/huggingface/token"])[1][-100:])
        finally:
            tok.unlink()  # never leave the token on disk in the repo tree
    else:
        print("WARNING: no local HF login; Mistral (gated) will fail and the VM will not sync to HF")
    setup = f"cd /content && tar xzf bundle.tgz && {PIP} && python -c 'import torch;print(torch.cuda.get_device_name(0))'"
    print(run(["ssh", "-s", a.session, "--", setup], 900)[1][-300:])

    env = f"cd {VM_PROJ} && export HF_TOKEN=$(cat /root/.cache/huggingface/token 2>/dev/null) PYTHONIOENCODING=utf-8 HF_HOME=/content/hf"
    if a.smoke:
        rc, o = run(["ssh", "-s", a.session, "--", f"{env} && python colab/run_all.py --out {VM_OUT} --smoke && "
                     f"INVSOO_OUT={VM_OUT}/smoke python colab/colab_status_vm.py"], 1800)
        print(o[-2500:])
        sys.exit(rc)
    run(["ssh", "-s", a.session, "--", "pkill -f run_all.py; pkill -f invariant_soo_rl.py; pkill -f mistral_seeds_core.py; true"])
    cmd = (f"{env} && nohup python colab/run_all.py --out {VM_OUT} --rl_workers {a.rl_workers} "
           f"> /content/run_all.log 2>&1 < /dev/null & sleep 20; "
           f"pkill -f colab/sync_vm.py; nohup python colab/sync_vm.py --out {VM_OUT} > /content/sync_vm.log 2>&1 < /dev/null &")
    subprocess.Popen([COLAB, "ssh", "-s", a.session, "--", cmd], env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(30)
    print(run(["ssh", "-s", a.session, "--", "pgrep -af run_all.py | head -3; tail -5 /content/run_all.log"])[1][-600:])
    notify.send(f"▶️ e9/e10 launched on Colab ({a.gpu}, session '{a.session}'{', relaunch' if a.relaunch else ''}).")
    print("launched. Watch with: python colab/colab_watch.py --recover")


if __name__ == "__main__":
    main()

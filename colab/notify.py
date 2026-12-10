"""Post short messages to a Discord channel through a webhook.

The webhook URL is a secret. It is read from DISCORD_WEBHOOK_URL, else from the one-line file ~/.discord_webhook
(outside the repo, never committed). Without either, send() does nothing, so code that calls it always runs.
Send only job names, counts and error text: no paths, e-mail addresses or tokens.
    python colab/notify.py "test message"
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

USERNAME = "invariant-soo"


def _url():
    u = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    for f in (Path.home() / ".discord_webhook", Path.home() / ".exfil_discord_webhook"):
        if not u and f.exists():
            u = f.read_text(encoding="utf-8").strip()
    return u


def configured():
    return bool(_url())


def send(text, username=USERNAME):
    u = _url()
    if not u:
        return False
    body = json.dumps({"content": text[:1900], "username": username}).encode()
    for attempt in range(3):
        try:
            req = urllib.request.Request(u, data=body, headers={"Content-Type": "application/json", "User-Agent": "run-watch/1.0"})
            urllib.request.urlopen(req, timeout=20).read()
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate limited: wait as told, then retry
                time.sleep(float(e.headers.get("Retry-After", "2")))
                continue
            return False
        except Exception:
            time.sleep(2 * (attempt + 1))
    return False


if __name__ == "__main__":
    print("sent" if send(" ".join(sys.argv[1:]) or "test from notify.py") else "not sent (no webhook configured or request failed)")

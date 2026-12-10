#!/bin/bash
# Run ONCE on your own machine (Git Bash):  bash colab/setup_local_ssh.sh
# Creates a dedicated key, fetches cloudflared, adds a "Host invsoo-colab" entry, prints the public key to paste into Colab.
set -e
[ -f ~/.ssh/invsoo_colab ] || ssh-keygen -t ed25519 -f ~/.ssh/invsoo_colab -N "" -C "invsoo-colab" -q
mkdir -p /d/tools
[ -f /d/tools/cloudflared.exe ] || curl -sL -o /d/tools/cloudflared.exe https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe
grep -q "Host invsoo-colab" ~/.ssh/config 2>/dev/null || cat >> ~/.ssh/config <<'CFG'

Host invsoo-colab
    HostName CHANGE_ME.trycloudflare.com
    User root
    IdentityFile ~/.ssh/invsoo_colab
    IdentitiesOnly yes
    ProxyCommand D:/tools/cloudflared.exe access ssh --hostname %h
    StrictHostKeyChecking accept-new
    UserKnownHostsFile ~/.ssh/known_hosts_invsoo
    ServerAliveInterval 30
CFG
echo "Public key to paste into the Colab notebook (cell 3):"
cat ~/.ssh/invsoo_colab.pub

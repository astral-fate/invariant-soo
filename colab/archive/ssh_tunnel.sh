#!/bin/bash
# Key-only SSH into this Colab runtime through a Cloudflare quick tunnel (no account, no open port).
#   bash colab/ssh_tunnel.sh "<ssh public key>"
# Prints SSH_HOST=<name>.trycloudflare.com ; connect from your machine with
#   ssh -o ProxyCommand="cloudflared access ssh --hostname %h" root@<SSH_HOST>
set -e
PUBKEY="$1"
[ -z "$PUBKEY" ] && { echo "usage: ssh_tunnel.sh '<public key>'"; exit 1; }
apt-get -qq update >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y openssh-server >/dev/null
mkdir -p /root/.ssh /run/sshd
grep -qF "$PUBKEY" /root/.ssh/authorized_keys 2>/dev/null || echo "$PUBKEY" >> /root/.ssh/authorized_keys
chmod 700 /root/.ssh && chmod 600 /root/.ssh/authorized_keys
grep -q "^PasswordAuthentication no" /etc/ssh/sshd_config || cat >> /etc/ssh/sshd_config <<CFG
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin prohibit-password
PubkeyAuthentication yes
CFG
pgrep -x sshd >/dev/null || /usr/sbin/sshd
[ -x /usr/local/bin/cloudflared ] || { wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared; }
pkill -f "cloudflared tunnel" || true
nohup cloudflared tunnel --no-autoupdate --url ssh://localhost:22 > /content/cloudflared.log 2>&1 &
H=""
for i in $(seq 1 45); do H=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' /content/cloudflared.log | head -1); [ -n "$H" ] && break; sleep 2; done
[ -z "$H" ] && { echo "tunnel did not come up:"; tail -20 /content/cloudflared.log; exit 1; }
echo "SSH_HOST=${H#https://}"

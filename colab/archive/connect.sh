#!/bin/bash
# bash colab/connect.sh <name>.trycloudflare.com   -> points Host invsoo-colab at this session's tunnel and tests it
set -e
H="${1#https://}"
sed -i "/^Host invsoo-colab$/,/^Host /{s/^    HostName .*/    HostName $H/}" ~/.ssh/config
ssh invsoo-colab 'nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv; cat /content/drive/MyDrive/invsoo_results/status.json 2>/dev/null | head -40'

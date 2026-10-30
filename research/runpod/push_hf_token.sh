#!/usr/bin/env bash
# Run on the Mac. Asks for the Hugging Face write token once (not echoed, not
# saved on the Mac) and writes it to /root/.cache/huggingface/token on each pod,
# the container disk, which is deleted when the pod is terminated. The token is
# sent over ssh stdin, so it never appears in a command line or a log.
#
# usage: bash research/runpod/push_hf_token.sh <ip>:<port> [<ip>:<port> ...]
set -euo pipefail
read -rsp "HF write token: " T; echo
for hp in "$@"; do
  printf '%s' "$T" | ssh -o BatchMode=yes -i ~/.ssh/id_ed25519 -p "${hp##*:}" "root@${hp%%:*}" \
    'mkdir -p /root/.cache/huggingface && umask 077 && cat > /root/.cache/huggingface/token &&
     echo "$(hostname): token written ($(wc -c < /root/.cache/huggingface/token) bytes)"'
done
unset T

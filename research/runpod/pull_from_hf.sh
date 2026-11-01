#!/usr/bin/env bash
# Run on the Mac. Downloads the run archives that the pods uploaded to the
# Hugging Face dataset repo, checks each against its .sha256, and unpacks it
# into experiments/. A private repo needs a token with read access: HF_TOKEN,
# a token saved by `hf auth login`, or the prompt below (not echoed or saved).
#
# usage: bash research/runpod/pull_from_hf.sh [name ...]   default: b3_p1 ... b3_p12
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || set -- b3_p1 b3_p2 b3_p3 b3_p4 b3_p5 b3_p6 b3_p7 b3_p8 b3_p9 b3_p10 b3_p11 b3_p12
if [ -z "${HF_TOKEN:-}" ] && [ ! -f ~/.cache/huggingface/token ]; then
  read -rsp "HF read token: " HF_TOKEN; echo
  export HF_TOKEN
fi
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --with huggingface_hub python - "$@" <<'PY'
import hashlib, os, sys, tarfile
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

REPO = "whyhugo/VeriPromiseESG-ntcir19"
for name in sys.argv[1:]:
    try:
        tar = hf_hub_download(REPO, "runs/%s.tar.gz" % name, repo_type="dataset")
        want = open(hf_hub_download(REPO, "runs/%s.tar.gz.sha256" % name,
                                    repo_type="dataset")).read().split()[0]
    except EntryNotFoundError:
        print("%s: not on the Hub yet" % name)
        continue
    h = hashlib.sha256()
    with open(tar, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != want:
        print("%s: CHECKSUM MISMATCH, not unpacked" % name)
        continue
    with tarfile.open(tar) as t:
        t.extractall("experiments", filter="data")
    print("%s: verified, unpacked into experiments/%s" % (name, name))
PY

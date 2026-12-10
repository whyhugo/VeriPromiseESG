"""Pack one run directory, upload it to the Hugging Face dataset repo, download
it back and check the SHA-256. Exit 0 only when the copy on the Hub matches,
so the caller can terminate the pod knowing the results are safe.

The token comes from huggingface_hub's usual places (HF_TOKEN, or
~/.cache/huggingface/token on the container disk, which goes away with the
pod). It needs write access to the repo.

usage: python research/runpod/hf_upload.py <name> [--repo whyhugo/VeriPromiseESG-ntcir19]
       packs experiments/<name>/ and experiments/run_<name>.log into
       runs/<name>.tar.gz in the repo
"""
import argparse
import hashlib
import os
import sys
import tarfile
import tempfile

from huggingface_hub import HfApi, hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXP = os.path.join(ROOT, "experiments")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--repo", default="whyhugo/VeriPromiseESG-ntcir19")
    args = ap.parse_args()

    src = os.path.join(EXP, args.name)
    log = os.path.join(EXP, "run_%s.log" % args.name)
    if not os.path.isdir(src):
        sys.exit("no %s" % src)
    tmp = tempfile.mkdtemp()
    tar = os.path.join(tmp, "%s.tar.gz" % args.name)
    with tarfile.open(tar, "w:gz") as t:
        t.add(src, arcname=args.name)
        if os.path.exists(log):
            t.add(log, arcname="run_%s.log" % args.name)
    digest = sha256(tar)
    with open(tar + ".sha256", "w") as f:
        f.write("%s  %s.tar.gz\n" % (digest, args.name))

    api = HfApi()
    dest = "runs/%s.tar.gz" % args.name
    info = api.upload_file(path_or_fileobj=tar, path_in_repo=dest, repo_id=args.repo,
                           repo_type="dataset",
                           commit_message="%s results" % args.name)
    api.upload_file(path_or_fileobj=tar + ".sha256", path_in_repo=dest + ".sha256",
                    repo_id=args.repo, repo_type="dataset",
                    commit_message="%s checksum" % args.name)

    back = hf_hub_download(args.repo, dest, repo_type="dataset",
                           revision=info.oid, local_dir=os.path.join(tmp, "back"),
                           force_download=True)
    got = sha256(back)
    if got != digest:
        sys.exit("checksum mismatch: local %s, hub %s" % (digest, got))
    print("uploaded %s (%d bytes, sha256 %s), verified" % (dest, os.path.getsize(tar), digest))


if __name__ == "__main__":
    main()

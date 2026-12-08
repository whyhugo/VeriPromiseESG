#!/usr/bin/env bash
# Second batch of revision runs, one pod per call (research/paper/EXPERIMENT_LOG.md, batch 2):
#
#   F3     one model per subtask on all rows, N/A as a class, projected  (script 13 --formulation full)
#   J, D   two more initialisation seeds of the formulation comparison (scripts 14, 13)
#   Dsub   the factorized cascade under the submitted training recipe  (script 13 --recipe submitted)
#
# Every run uses split seed 42, so folds match the first batch (run_seed.sh).
# Results go to experiments/b2_p<pod>/, one subdirectory per run, with each
# run's markdown report copied into experiments/b2_p<pod>/reports/. The log is
# experiments/run_b2_p<pod>.log, the layout watch_pull.sh expects.
#
#   pod 1  Dsub DeBERTa s42
#   pod 2  J, D, F3 s101; Dsub MacBERT s42
#   pod 3  J, D, F3 s202; Dsub RoBERTa s42
#   pod 4  F3 s42, F3 s13; Dsub RoBERTa s13
#   pod 5  F3 s77; Dsub RoBERTa s77
#
# Steps write .done markers and scripts 13 and 14 resume from the last
# finished fold, so rerunning the same command after a crash continues.
#
# When the script ends, nobody needs to be watching:
#   success  hf_upload.py packs experiments/<name>/ and the log, uploads them
#            to the Hugging Face dataset repo, downloads them back and checks
#            the SHA-256; only then does the pod terminate itself.
#   failure  (of the runs or of the upload) the pod stops itself after
#            --stop-after hours (default 0.25). Stopped, /workspace is kept and
#            only disk is billed. experiments/KEEP_ALIVE cancels the stop.
# With --smoke the upload is tested too, but the pod is neither stopped nor
# terminated.
#
# usage: bash research/runpod/run_batch2.sh <pod 1-5> [--smoke] [--stop-after <hours>]
set -euo pipefail
POD=$1; shift
SMOKE=0; STOP_AFTER=0.25
while [ $# -gt 0 ]; do
  case $1 in
    --smoke) SMOKE=1 ;;
    --stop-after) STOP_AFTER=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done

pod_env() {
  export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
}

finish() {
  local rc=$?
  set +e
  echo "== script exit code $rc $(date '+%F %T')"
  if [ "$rc" = 0 ] && $PY research/runpod/hf_upload.py "$NAME"; then
    if [ "$SMOKE" = 1 ]; then echo "== smoke: upload verified; pod left running"; return; fi
    echo "== results on the Hub; terminating pod"
    pod_env; runpodctl remove pod "$RUNPOD_POD_ID"
    return
  fi
  [ "$SMOKE" = 1 ] && { echo "== smoke FAILED; pod left running"; return; }
  local secs; secs=$(awk "BEGIN{print int($STOP_AFTER * 3600)}")
  echo "== FAILED (exit $rc or upload); pod stops in ${STOP_AFTER}h unless experiments/KEEP_ALIVE exists"
  nohup bash -c "sleep $secs
    [ -f '$PWD/experiments/KEEP_ALIVE' ] && exit 0
    export \$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
    runpodctl stop pod \$RUNPOD_POD_ID" > /dev/null 2>&1 &
}

cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
# The write token lives on the container disk, which is deleted with the pod,
# not under HF_HOME on /workspace, which may be a network volume that outlives it.
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/root/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}
ROB=hfl/chinese-roberta-wwm-ext-large
MAC=hfl/chinese-macbert-large
DEB=IDEA-CCNL/Erlangshen-DeBERTa-v2-320M-Chinese

if [ "$SMOKE" = 1 ]; then
  NAME=smoke_b2_p$POD; EP=1; LIM=(--limit 300)
else
  NAME=b2_p$POD; EP=15; LIM=()
fi
OUT=experiments/$NAME
mkdir -p "$OUT/reports"
trap finish EXIT

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$OUT/$name.done" ]; then echo "== $name already done"; return; fi
  echo "== $name start $(date '+%F %T')"
  "$@"
  cp research/output/*_"$name".md "$OUT/reports/"
  touch "$OUT/$name.done"
  echo "== $name done $(date '+%F %T')"
}

J() {
  step "J_s$1" $PY research/scripts/14_joint_multitask_control.py --epochs $EP --seed "$1" \
      --split-seed 42 --loss-weights none --tag "J_s$1" --out-dir "$OUT/J_s$1" "${LIM[@]}"
}
D() {
  step "D_s$1" $PY research/scripts/13_dedicated_heads_full.py --epochs $EP --seed "$1" \
      --split-seed 42 --tag "D_s$1" --out-dir "$OUT/D_s$1" "${LIM[@]}"
}
F3() {
  step "F3_s$1" $PY research/scripts/13_dedicated_heads_full.py --formulation full \
      --epochs $EP --seed "$1" --split-seed 42 --tag "F3_s$1" --out-dir "$OUT/F3_s$1" "${LIM[@]}"
}
Dsub() {  # Dsub <short name> <model> <lr> <batch size> <amp> <seed>
  step "Dsub_$1_s$6" $PY research/scripts/13_dedicated_heads_full.py --recipe submitted \
      --model "$2" --lr "$3" --bs "$4" --amp "$5" --epochs $EP --seed "$6" --split-seed 42 \
      --tag "Dsub_$1_s$6" --out-dir "$OUT/Dsub_$1_s$6" "${LIM[@]}"
}

case $POD in
  1) Dsub deberta $DEB 2e-5 8 none 42 ;;
  2) J 101; D 101; F3 101; Dsub macbert $MAC 4e-5 16 fp16 42 ;;
  3) J 202; D 202; F3 202; Dsub roberta $ROB 4e-5 16 fp16 42 ;;
  4) F3 42; F3 13; Dsub roberta $ROB 4e-5 16 fp16 13 ;;
  5) F3 77; Dsub roberta $ROB 4e-5 16 fp16 77 ;;
  *) echo "pod must be 1-5"; exit 1 ;;
esac

echo "== all done $(date '+%F %T')"

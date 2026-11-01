#!/usr/bin/env bash
# Batch 3 on one pod with six GPUs: part <i> of run_batch3.sh runs on GPU i-1,
# all six side by side, each with its own log experiments/run_b3_p<i>.log.
#
# When the last part ends, nobody needs to be watching:
#   every part is uploaded with hf_upload.py, finished or not, so nothing that
#   was computed is lost;
#   all six finished and uploaded  ->  the pod terminates itself;
#   otherwise                      ->  the pod stops itself after --stop-after
#                                      hours (default 0.25); experiments/KEEP_ALIVE
#                                      cancels the stop. Rerunning this script
#                                      skips finished steps.
#
# usage: bash research/runpod/run_batch3_all.sh [--smoke] [--stop-after <hours>]
#   --smoke  runs the six parts on 300 rows and one epoch, uploads only
#            smoke_b3_p1 (to test the token and the upload), and leaves the pod
#            running.
set -uo pipefail
SMOKE=0; STOP_AFTER=0.25
while [ $# -gt 0 ]; do
  case $1 in
    --smoke) SMOKE=1 ;;
    --stop-after) STOP_AFTER=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done

cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/root/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}
PRE=b3_p; FLAGS=(--no-finish)
[ "$SMOKE" = 1 ] && { PRE=smoke_b3_p; FLAGS+=(--smoke); }
mkdir -p experiments

$PY - <<'PY' || exit 1
from huggingface_hub import snapshot_download
for m in ["hfl/chinese-roberta-wwm-ext-large", "hfl/chinese-macbert-large",
          "IDEA-CCNL/Erlangshen-DeBERTa-v2-320M-Chinese"]:
    snapshot_download(m)
PY

echo "== batch 3 start $(date '+%F %T')"
pids=()
for i in 1 2 3 4 5 6; do
  log=experiments/run_$PRE$i.log
  # Offline: six parts asking the Hub at once got HTTP 429 in the smoke test,
  # so the three models are downloaded beforehand and training never calls out.
  ( CUDA_VISIBLE_DEVICES=$((i - 1)) HF_HUB_OFFLINE=1 \
      bash research/runpod/run_batch3.sh $i "${FLAGS[@]}"
    rc=$?; echo "EXIT $rc" ) >> "$log" 2>&1 &
  pids+=($!)
  sleep 20  # stagger model loading and tokenisation
done

fail=0
for i in 1 2 3 4 5 6; do
  wait "${pids[$((i - 1))]}"
  rc=$(tail -1 experiments/run_$PRE$i.log | awk '/^EXIT/{print $2}')
  echo "== part $i exit ${rc:-?} $(date '+%F %T')"
  [ "$rc" = 0 ] || fail=1
done

if [ "$SMOKE" = 1 ]; then
  $PY research/runpod/hf_upload.py smoke_b3_p1 || fail=1
  echo "== smoke done, failures: $fail; pod left running"
  exit $fail
fi

for i in 1 2 3 4 5 6; do
  $PY research/runpod/hf_upload.py b3_p$i || fail=1
done

if [ "$fail" = 0 ]; then
  echo "== all six on the Hub; terminating pod $(date '+%F %T')"
  export $(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
  runpodctl remove pod "$RUNPOD_POD_ID"
else
  secs=$(awk "BEGIN{print int($STOP_AFTER * 3600)}")
  echo "== FAILED; pod stops in ${STOP_AFTER}h unless experiments/KEEP_ALIVE exists"
  nohup bash -c "sleep $secs
    [ -f '$PWD/experiments/KEEP_ALIVE' ] && exit 0
    export \$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
    runpodctl stop pod \$RUNPOD_POD_ID" > /dev/null 2>&1 &
fi

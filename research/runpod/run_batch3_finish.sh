#!/usr/bin/env bash
# Takes over the end of run_batch3_all.sh while its six parts are running, to
# add part 7 (run_batch3_rerun.sh, RoBERTa C seeds 42, 13 and 77):
#
#   1. pauses run_batch3_all.sh (SIGSTOP on that one process; the six parts,
#      its children, keep running and still write "EXIT <rc>" to their logs),
#      so it can no longer upload or terminate the pod early;
#   2. starts each part-7 seed on the first GPU whose part has ended
#      (part i runs on GPU i-1);
#   3. when all six parts and three seeds have ended, uploads b3_p1 ... b3_p7
#      with hf_upload.py and terminates the pod if everything succeeded;
#      otherwise stops it after --stop-after hours (default 0.25) unless
#      experiments/KEEP_ALIVE exists.
#
# Its own log is experiments/run_b3_p7.log, uploaded with b3_p7.
#
# usage: bash research/runpod/run_batch3_finish.sh <pid of run_batch3_all.sh> [--stop-after <hours>]
set -uo pipefail
WRAPPER=$1; shift
STOP_AFTER=0.25
[ "${1:-}" = --stop-after ] && STOP_AFTER=$2

cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/root/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}
OUT=experiments/b3_p7
mkdir -p "$OUT"

kill -STOP "$WRAPPER" || exit 1
echo "== paused run_batch3_all.sh (pid $WRAPPER) $(date '+%F %T')"
# If this script dies before the upload, the paused wrapper resumes and still
# uploads parts 1-6 and ends the pod, so the pod is never left running.
trap 'kill -CONT "$WRAPPER"' EXIT
trap 'exit 1' TERM INT HUP

part_rc() {  # exit code of part $1, empty while it runs
  tail -1 "experiments/run_b3_p$1.log" 2>/dev/null | awk '/^EXIT/{print $2}'
}

SEEDS=(42 13 77)
declare -A gpu_used     # part number -> 1 once a seed has been given its GPU
pids=(); next=0
while :; do
  done_parts=0
  for i in 1 2 3 4 5 6; do
    [ -n "$(part_rc $i)" ] || continue
    done_parts=$((done_parts + 1))
    if [ "$next" -lt 3 ] && [ -z "${gpu_used[$i]:-}" ]; then
      gpu_used[$i]=1
      s=${SEEDS[$next]}; next=$((next + 1))
      echo "== seed $s on GPU $((i - 1)) $(date '+%F %T')"
      ( CUDA_VISIBLE_DEVICES=$((i - 1)) HF_HUB_OFFLINE=1 \
          bash research/runpod/run_batch3_rerun.sh "$s"
        echo "EXIT $?" ) >> "$OUT/run_s$s.log" 2>&1 &
      pids+=($!)
    fi
  done
  [ "$done_parts" = 6 ] && [ "$next" = 3 ] && break
  sleep "${POLL:-60}"
done
for p in "${pids[@]}"; do wait "$p"; done
trap - EXIT TERM INT HUP

fail=0
for i in 1 2 3 4 5 6; do
  rc=$(part_rc $i); echo "== part $i exit $rc"; [ "$rc" = 0 ] || fail=1
done
for s in "${SEEDS[@]}"; do
  rc=$(tail -1 "$OUT/run_s$s.log" | awk '/^EXIT/{print $2}')
  echo "== part 7 seed $s exit $rc"; [ "$rc" = 0 ] || fail=1
done

for i in 1 2 3 4 5 6 7; do
  $PY research/runpod/hf_upload.py b3_p$i || fail=1
done

if [ "$fail" = 0 ]; then
  echo "== all seven on the Hub; terminating pod $(date '+%F %T')"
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

#!/usr/bin/env bash
# Takes over the end of run_batch3_finish.sh to add parts 8 and 9 of
# run_batch3.sh (factorized cascade MacBERT, seeds 13 and 77) on two GPUs that
# the first six parts left idle:
#
#   1. pauses run_batch3_finish.sh (SIGSTOP; part 7's seed 77, its child, keeps
#      running), so it can no longer upload or terminate the pod early;
#   2. runs parts 8 and 9 side by side on GPUs 0 and 1;
#   3. when they and part 7 have ended, uploads b3_p1 ... b3_p9 and terminates
#      the pod if everything succeeded; otherwise stops it after --stop-after
#      hours (default 0.25) unless experiments/KEEP_ALIVE exists.
#
# If this script dies before the upload, the paused run_batch3_finish.sh
# resumes and still uploads parts 1-7 and ends the pod.
# Its own log is experiments/run_b3_extra.log, uploaded with b3_p9.
#
# usage: bash research/runpod/run_batch3_extra.sh <pid of run_batch3_finish.sh> <pid of run_batch3_all.sh> [--stop-after <hours>]
set -uo pipefail
SUPER=$1 WRAPPER=$2; shift 2
STOP_AFTER=0.25
[ "${1:-}" = --stop-after ] && STOP_AFTER=$2

cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/root/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}

kill -STOP "$SUPER" || exit 1
echo "== paused run_batch3_finish.sh (pid $SUPER) $(date '+%F %T')"
trap 'kill -CONT "$SUPER"' EXIT
trap 'exit 1' TERM INT HUP

pids=()
for i in 8 9; do
  ( CUDA_VISIBLE_DEVICES=$((i - 8)) HF_HUB_OFFLINE=1 \
      bash research/runpod/run_batch3.sh $i --no-finish
    echo "EXIT $?" ) >> "experiments/run_b3_p$i.log" 2>&1 &
  pids+=($!)
  sleep 20
done
for p in "${pids[@]}"; do wait "$p"; done

rc_of() { tail -1 "$1" 2>/dev/null | awk '/^EXIT/{print $2}'; }
# Part 7's seed 77 runs under the paused supervisor; wait for its EXIT line.
until [ -n "$(rc_of experiments/b3_p7/run_s77.log)" ]; do sleep "${POLL:-60}"; done
trap - EXIT TERM INT HUP
# The work of both earlier finishers is done here; drop them so neither acts.
kill -9 "$SUPER" "$WRAPPER" 2>/dev/null

fail=0
for i in 1 2 3 4 5 6 8 9; do
  rc=$(rc_of experiments/run_b3_p$i.log); echo "== part $i exit $rc"; [ "$rc" = 0 ] || fail=1
done
for s in 42 13 77; do
  rc=$(rc_of experiments/b3_p7/run_s$s.log); echo "== part 7 seed $s exit $rc"; [ "$rc" = 0 ] || fail=1
done

cp experiments/run_b3_extra.log experiments/b3_p9/ 2>/dev/null
for i in 1 2 3 4 5 6 7 8 9; do
  $PY research/runpod/hf_upload.py b3_p$i || fail=1
done

if [ "$fail" = 0 ]; then
  echo "== all nine on the Hub; terminating pod $(date '+%F %T')"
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

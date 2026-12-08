#!/usr/bin/env bash
# Third batch of revision runs: the formulation comparison under the main
# recipe with five seeds, and the shared-encoder MacBERT and DeBERTa runs
# repeated on the RTX 4090 (research/paper/EXPERIMENT_LOG.md, batch 3). One pod per call:
#
#   C      shared encoder, main recipe              (train_baseline.py)
#   Fm     one encoder per subtask, all rows, N/A as a class, projected
#          (script 13 --formulation full --recipe submitted)
#   Dm     factorized cascade, main recipe           (script 13 --recipe submitted)
#
# Every run holds out the same rows: train_baseline.py's folds (stratified by
# evidence_status, split seed 42), which script 13 uses with
# --fold-stratify evidence_status. C RoBERTa seeds 42, 13 and 77 are the
# reruns of run_seed.sh and are not repeated here.
#
#   pod 1  Dm DeBERTa s42
#   pod 2  C DeBERTa s42, s13
#   pod 3  Fm s42, s13, s77; C RoBERTa s101
#   pod 4  Fm s101, s202; C RoBERTa s202; C MacBERT s42, s13, s77
#   pod 5  Dm RoBERTa s42, s13, s77; Dm MacBERT s42
#   pod 6  Dm RoBERTa s101, s202; C DeBERTa s77
#
# Results go to experiments/b3_p<pod>/, one subdirectory per run; the log is
# experiments/run_b3_p<pod>.log. Steps write .done markers and script 13
# resumes from its last finished fold, so rerunning after a crash continues.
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
# On one pod with six GPUs, run_batch3_all.sh runs the six parts side by side
# with --no-finish, then uploads and terminates once for all of them.
#
# usage: bash research/runpod/run_batch3.sh <part 1-9> [--smoke] [--no-finish] [--stop-after <hours>]
set -euo pipefail
POD=$1; shift
SMOKE=0; STOP_AFTER=0.25; FINISH=1
while [ $# -gt 0 ]; do
  case $1 in
    --smoke) SMOKE=1 ;;
    --no-finish) FINISH=0 ;;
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
  NAME=smoke_b3_p$POD; EP=1; LIM=(--limit 300)
  TB_LIM=(--limit-data 120 --max-train-batches 3)
else
  NAME=b3_p$POD; EP=15; LIM=(); TB_LIM=()
fi
OUT=experiments/$NAME
mkdir -p "$OUT/reports"
[ "$FINISH" = 1 ] && trap finish EXIT

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$OUT/$name.done" ]; then echo "== $name already done"; return; fi
  echo "== $name start $(date '+%F %T')"
  "$@"
  touch "$OUT/$name.done"
  echo "== $name done $(date '+%F %T')"
}

s13() {  # s13 <name> <script 13 options...>: one script 13 run and its report
  local name=$1; shift
  $PY research/scripts/13_dedicated_heads_full.py --recipe submitted \
      --fold-stratify evidence_status --epochs $EP --split-seed 42 \
      --tag "$name" --out-dir "$OUT/$name" "${LIM[@]}" "$@"
  cp research/output/*_"$name".md "$OUT/reports/"
}

Fm() {  # Fm <seed>
  step "Fm_s$1" s13 "Fm_s$1" --formulation full --model $ROB --lr 4e-5 --bs 16 \
      --amp fp16 --seed "$1"
}
Dm() {  # Dm <short name> <model> <lr> <batch size> <amp> <seed>
  step "Dm_$1_s$6" s13 "Dm_$1_s$6" --model "$2" --lr "$3" --bs "$4" --amp "$5" --seed "$6"
}

c_run() {  # c_run <name> <model> <lr> <batch size> <fp16 flag or ""> <seed>
  local name=$1 dir
  $PY scripts/train_baseline.py --model-name "$2" --max-len 384 --batch-size "$4" \
      --lr "$3" --class-weight balanced $5 --cv-stratify-field evidence_status \
      --seed "$6" --split-seed 42 --output-dir "$OUT" --skip-plots "${TB_LIM[@]}" \
      --merge-val --cv-folds 5 --epochs $EP --experiment-name "$name"
  # Test probabilities per checkpoint, then drop the weights.
  dir=$(ls -dt "$OUT"/*_"$name" | head -1)
  $PY scripts/predict_test.py --checkpoint $(find "$dir" -name best_model.pt | sort) \
      --output "$OUT/${name}_test.csv" --save-probs "$OUT/${name}_test_probs.pt"
  find "$dir" -name best_model.pt -delete
}
C() {  # C <short name> <model> <lr> <batch size> <fp16 flag or ""> <seed>
  step "C_$1_s$6" c_run "C_$1_s$6" "$2" "$3" "$4" "$5" "$6"
}

case $POD in
  1) Dm deberta $DEB 2e-5 8 none 42 ;;
  2) C deberta $DEB 2e-5 8 "" 42; C deberta $DEB 2e-5 8 "" 13 ;;
  3) Fm 42; Fm 13; Fm 77; C roberta $ROB 4e-5 16 --fp16 101 ;;
  4) Fm 101; Fm 202; C roberta $ROB 4e-5 16 --fp16 202
     for s in 42 13 77; do C macbert $MAC 4e-5 16 --fp16 $s; done ;;
  5) for s in 42 13 77; do Dm roberta $ROB 4e-5 16 fp16 $s; done
     Dm macbert $MAC 4e-5 16 fp16 42 ;;
  6) Dm roberta $ROB 4e-5 16 fp16 101; Dm roberta $ROB 4e-5 16 fp16 202
     C deberta $DEB 2e-5 8 "" 77 ;;
  # Added on the same pod after the first six ended (run_batch3_extra.sh).
  8) Dm macbert $MAC 4e-5 16 fp16 13 ;;
  9) Dm macbert $MAC 4e-5 16 fp16 77 ;;
  *) echo "pod must be 1-9"; exit 1 ;;
esac

echo "== all done $(date '+%F %T')"

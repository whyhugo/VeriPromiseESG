#!/usr/bin/env bash
# One pod, one initialisation seed: the runs of research/paper/REVISION_PLAN.md
# section 8.2. Folds are fixed with split seed 42 on every pod; only the
# initialisation seed differs between pods.
#
# Order puts the runs that decide the paper's story first:
#   J   shared encoder, unweighted task losses     (script 14)
#   D   factorized cascade                         (script 13)
#   C   submitted recipe, 5-fold CV on train+val   (train_baseline.py)
#   A1  official train only, epoch picked on official val
#   A3  all 2,000 rows, fixed epoch count = median best epoch of C
#   Jw  J with competition-weighted task losses    (only with --with-jw)
#
# Each step writes a .done marker, so rerunning the script after a crash skips
# finished steps; scripts 13 and 14 also resume from their last finished fold.
#
# With --stop-after <hours>, the pod stops itself that many hours after the
# script ends (finished or failed), unless experiments/KEEP_ALIVE exists. A
# stopped pod keeps /workspace and bills only for disk, so results that nobody
# pulled are not lost and the GPU is not billed while idle.
#
# usage: bash research/runpod/run_seed.sh <seed> [--with-jw] [--smoke] [--stop-after <hours>]
set -euo pipefail
SEED=$1; shift
JW=0; SMOKE=0; STOP_AFTER=""
while [ $# -gt 0 ]; do
  case $1 in
    --with-jw) JW=1 ;;
    --smoke) SMOKE=1 ;;
    --stop-after) STOP_AFTER=$2; shift ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
  shift
done

schedule_stop() {
  [ -n "$STOP_AFTER" ] || return 0
  echo "== pod stops in ${STOP_AFTER}h unless experiments/KEEP_ALIVE exists"
  nohup bash -c "sleep \$(( $STOP_AFTER * 3600 ))
    [ -f '$PWD/experiments/KEEP_ALIVE' ] && exit 0
    export \$(tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_(POD_ID|API_KEY)=' | xargs)
    runpodctl stop pod \$RUNPOD_POD_ID" > /dev/null 2>&1 &
}

cd "$(dirname "$0")/../.."
trap schedule_stop EXIT
export HF_HOME=${HF_HOME:-/workspace/hf}
PY=${PY:-python3}
MODEL=hfl/chinese-roberta-wwm-ext-large

if [ "$SMOKE" = 1 ]; then
  OUT=experiments/smoke_s${SEED}; EP=1
  TB_LIM=(--limit-data 120 --max-train-batches 3); R_LIM=(--limit 300)
else
  OUT=experiments/rev_s${SEED}; EP=15
  TB_LIM=(); R_LIM=()
fi
mkdir -p "$OUT"
TB=(--model-name $MODEL --max-len 384 --batch-size 16 --lr 4e-5 --class-weight balanced
    --fp16 --cv-stratify-field evidence_status --seed "$SEED" --split-seed 42
    --output-dir "$OUT" --skip-plots "${TB_LIM[@]}")

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$OUT/$name.done" ]; then echo "== $name already done"; return; fi
  echo "== $name start $(date '+%F %T')"
  "$@"
  touch "$OUT/$name.done"
  echo "== $name done $(date '+%F %T')"
}

latest() { ls -dt "$OUT"/*_"$1" | head -1; }

predict() {  # predict <name>: test probabilities per checkpoint, then drop the weights
  local dir; dir=$(latest "$1")
  $PY scripts/predict_test.py --checkpoint $(find "$dir" -name best_model.pt | sort) \
      --output "$OUT/$1_test.csv" --save-probs "$OUT/$1_test_probs.pt"
  find "$dir" -name best_model.pt -delete
}

step J $PY research/scripts/14_joint_multitask_control.py --epochs $EP --seed "$SEED" \
    --split-seed 42 --loss-weights none --tag "J_s$SEED" --out-dir "$OUT/J" "${R_LIM[@]}"

step D $PY research/scripts/13_dedicated_heads_full.py --epochs $EP --seed "$SEED" \
    --split-seed 42 --tag "D_s$SEED" --out-dir "$OUT/D" "${R_LIM[@]}"

step C_train $PY scripts/train_baseline.py "${TB[@]}" --merge-val --cv-folds 5 \
    --epochs $EP --experiment-name C
step C_predict predict C

step A1_train $PY scripts/train_baseline.py "${TB[@]}" --holdout-val --epochs $EP \
    --experiment-name A1
step A1_predict predict A1

A3_EP=$($PY - "$(latest C)" <<'PY'
import json, statistics, sys
from pathlib import Path
best = [max(json.loads(p.read_text()), key=lambda h: h["weighted_score"])["epoch"]
        for p in sorted(Path(sys.argv[1]).glob("fold*/history.json"))]
print(int(statistics.median(best)))
PY
)
echo "A3 epochs = median best epoch of C = $A3_EP"
echo "$A3_EP" > "$OUT/A3_epochs.txt"
step A3_train $PY scripts/train_baseline.py "${TB[@]}" --merge-val --full-train \
    --epochs "$A3_EP" --experiment-name A3
step A3_predict predict A3

if [ "$JW" = 1 ]; then
  step Jw $PY research/scripts/14_joint_multitask_control.py --epochs $EP --seed "$SEED" \
      --split-seed 42 --loss-weights competition --tag "Jw_s$SEED" --out-dir "$OUT/Jw" "${R_LIM[@]}"
fi

echo "== all done $(date '+%F %T')"

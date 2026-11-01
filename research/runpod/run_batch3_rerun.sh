#!/usr/bin/env bash
# Batch 3, part 7: the shared-encoder RoBERTa runs of seeds 42, 13 and 77
# (first trained by run_seed.sh) repeated with the same command as the other C
# runs of run_batch3.sh, so that out-of-fold probabilities are saved and they
# run on the same machine. One seed per call, on whichever GPU
# run_batch3_finish.sh gives it. Results go to experiments/b3_p7/, the log of
# each seed to experiments/b3_p7/run_s<seed>.log.
#
# usage: bash research/runpod/run_batch3_rerun.sh <seed>
set -euo pipefail
SEED=$1
cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
PY=${PY:-/workspace/venv/bin/python}
OUT=experiments/b3_p7
NAME=C_roberta_s$SEED
mkdir -p "$OUT"
if [ -f "$OUT/$NAME.done" ]; then echo "== $NAME already done"; exit 0; fi

echo "== $NAME start $(date '+%F %T')"
$PY scripts/train_baseline.py --model-name hfl/chinese-roberta-wwm-ext-large --max-len 384 \
    --batch-size 16 --lr 4e-5 --class-weight balanced --fp16 \
    --cv-stratify-field evidence_status --seed "$SEED" --split-seed 42 \
    --output-dir "$OUT" --skip-plots --merge-val --cv-folds 5 --epochs 15 \
    --experiment-name "$NAME"
# Test and out-of-fold probabilities per checkpoint, then drop the weights.
dir=$(ls -dt "$OUT"/*_"$NAME" | head -1)
$PY scripts/predict_test.py --checkpoint $(find "$dir" -name best_model.pt | sort) \
    --output "$OUT/${NAME}_test.csv" --save-probs "$OUT/${NAME}_test_probs.pt"
find "$dir" -name best_model.pt -delete
touch "$OUT/$NAME.done"
echo "== $NAME done $(date '+%F %T')"

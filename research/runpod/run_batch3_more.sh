#!/usr/bin/env bash
# Batch 3, parts 10-12: short shared-encoder runs (about 30 minutes each) on GPUs
# that sit idle while parts 8 and 9 finish (about 75 minutes), so they cost
# nothing extra and do not delay run_batch3_extra.sh:
#
#   part 10  C MacBERT s101   (with s202, MacBERT reaches five seeds like RoBERTa)
#   part 11  C MacBERT s202
#   part 12  C RoBERTa s42 again, the same command as part 7's s42: two runs of
#            one seed on one machine show how much of a seed-to-seed gap is
#            GPU nondeterminism alone
#
# Same command as the C runs of run_batch3.sh. Each part uploads itself with
# hf_upload.py as soon as it ends; run_batch3_extra.sh terminates the pod later
# and does not wait for these (if one runs late, only that part is lost).
# Log of part i: experiments/run_b3_p<i>.log; uploads: experiments/run_b3_more.log.
#
# usage: bash research/runpod/run_batch3_more.sh   (parts 10, 11, 12 on GPUs 2, 4, 5)
set -uo pipefail
cd "$(dirname "$0")/../.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-/root/.cache/huggingface/token}
PY=${PY:-/workspace/venv/bin/python}
ROB=hfl/chinese-roberta-wwm-ext-large
MAC=hfl/chinese-macbert-large

c_run() {  # c_run <part> <short name> <model> <seed>
  local out=experiments/b3_p$1 name=C_$2_s$4 dir
  mkdir -p "$out"
  echo "== $name start $(date '+%F %T')"
  $PY scripts/train_baseline.py --model-name "$3" --max-len 384 --batch-size 16 \
      --lr 4e-5 --class-weight balanced --fp16 --cv-stratify-field evidence_status \
      --seed "$4" --split-seed 42 --output-dir "$out" --skip-plots \
      --merge-val --cv-folds 5 --epochs 15 --experiment-name "$name" || return 1
  dir=$(ls -dt "$out"/*_"$name" | head -1)
  $PY scripts/predict_test.py --checkpoint $(find "$dir" -name best_model.pt | sort) \
      --output "$out/${name}_test.csv" --save-probs "$out/${name}_test_probs.pt" || return 1
  find "$dir" -name best_model.pt -delete
  echo "== $name done $(date '+%F %T')"
}

part() {  # part <part> <gpu> <short name> <model> <seed>
  ( export CUDA_VISIBLE_DEVICES=$2 HF_HUB_OFFLINE=1
    c_run "$1" "$3" "$4" "$5"; echo "EXIT $?" ) >> "experiments/run_b3_p$1.log" 2>&1
  $PY research/runpod/hf_upload.py "b3_p$1" >> experiments/run_b3_more.log 2>&1
  echo "== part $1 upload exit $? $(date '+%F %T')" >> experiments/run_b3_more.log
}

part 10 4 macbert $MAC 101 &
sleep 20
part 11 5 macbert $MAC 202 &
sleep 20
part 12 2 roberta $ROB 42 &
wait

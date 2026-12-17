#!/usr/bin/env bash
# Round 10: more diverse per-review cross-encoders for the ensemble (v30 = review3 + review2 + bi).
#   1. review5: as review3 but 512-token pairs (batch 1 x 4 accumulation to stay under the VRAM cap)
#   2. review6: L6 base model, 384-token pairs, 7 negatives from the top-100
#   3. ensembles of review5 / review6 with review3, review2, review1
# GPU capped at 70% of the 12 GB card. Run from the repo root: bash scripts/auto_round10.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"
L6=cross-encoder/ms-marco-MiniLM-L-6-v2

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|test)" | tail -n 12 >> "$LOG/summary.txt"
}

COMMON="--cand outputs/cand_long --agg mean --n-neg 7 --neg-depth 100 --epochs 2 --rerank-k 100
        --eval-k 50 --score-bs 128 --vram-frac 0.7"
R3=outputs/ce_review3_k100
R2=outputs/ce_review2_long_k100
R1=outputs/ce_review_long_k100

# 1. 512-token pairs
step review5 src/review_ce.py $COMMON --max-len 512 --batch-size 1 --accum 4 \
     --ckpt outputs/cross_review5.pt --save-scores outputs/ce_review5_k100 \
     --submit submissions/v37_review5_k100.csv
step ens_r5_r3_r2 src/ensemble_ce.py --k 100 --scores outputs/ce_review5_k100 $R3 $R2 \
     --submit submissions/v38_review5_3_2.csv
step ens_r3_r5_r2 src/ensemble_ce.py --k 100 --scores $R3 outputs/ce_review5_k100 $R2 \
     --submit submissions/v39_review3_5_2.csv

# 2. smaller base model (different architecture depth -> more diverse errors)
step review6 src/review_ce.py $COMMON --base-model $L6 --max-len 384 --batch-size 2 --accum 2 \
     --ckpt outputs/cross_review6.pt --save-scores outputs/ce_review6_k100 \
     --submit submissions/v40_review6_k100.csv
step ens_r3_all src/ensemble_ce.py --k 100 \
     --scores $R3 outputs/ce_review5_k100 outputs/ce_review6_k100 $R2 $R1 \
     --submit submissions/v41_review3_all.csv

echo "=== round 10 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

#!/usr/bin/env bash
# Round 9: per-review cross-encoder v3 (longer pairs, deeper and more negatives).
#   0. train-item prior on top of v25 (cheap, Kaggle-only check: val has no seen targets)
#   1. review3: max-len 384, 7 negatives from the top-100 (was 256 / 5 from the top-50)
#   2. review3 + review2 + review1 ensemble, and other pooling of the per-review logits
#   3. review4: same as review3 but negatives skip the first 3 ranks (near-duplicates)
# GPU capped at 70% of the 12 GB card. Run from the repo root: bash scripts/auto_round9.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|test)" | tail -n 12 >> "$LOG/summary.txt"
}

V3="--cand outputs/cand_long --agg mean --max-len 384 --n-neg 7 --neg-depth 100 --batch-size 2 --accum 2
    --epochs 2 --rerank-k 100 --eval-k 50 --score-bs 128 --vram-frac 0.7"

# 0. train-item prior (beta in units of 1/61)
step prior_b002 src/prior.py --beta 0.02 --submit submissions/v28_prior_b002.csv
step prior_b005 src/prior.py --beta 0.05 --submit submissions/v28_prior_b005.csv

# 1. review CE v3
step review3 src/review_ce.py $V3 --ckpt outputs/cross_review3.pt \
     --save-scores outputs/ce_review3_k100 --submit submissions/v29_review3_k100.csv

# 2. ensembles and pooling
step ens_r3_r2 src/ensemble_ce.py --k 100 --scores outputs/ce_review3_k100 outputs/ce_review2_long_k100 \
     --submit submissions/v30_review3_review2.csv
step ens_r3_r2_r1 src/ensemble_ce.py --k 100 \
     --scores outputs/ce_review3_k100 outputs/ce_review2_long_k100 outputs/ce_review_long_k100 \
     --submit submissions/v31_review3_review21.csv
step agg_r3 src/agg_sweep.py --raw outputs/ce_review3_k100 --submit submissions/v32_review3_pool.csv

# 3. review CE v4: skip the top-3 ranks when drawing negatives
step review4 src/review_ce.py $V3 --neg-skip 3 --ckpt outputs/cross_review4.pt \
     --save-scores outputs/ce_review4_k100 --submit submissions/v33_review4_k100.csv
step ens_r4_r3_r2 src/ensemble_ce.py --k 100 \
     --scores outputs/ce_review4_k100 outputs/ce_review3_k100 outputs/ce_review2_long_k100 \
     --submit submissions/v34_review43_2.csv
step agg_r4 src/agg_sweep.py --raw outputs/ce_review4_k100 --submit submissions/v35_review4_pool.csv

echo "=== round 9 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

#!/usr/bin/env bash
# Round 6: more diverse cross-encoders on the 512-token candidates (cand_long, = v13).
#   1. existing L6 cross-encoders (v5, v9) added to the v13 ensemble
#   2. per-review cross-encoder (src/review_ce.py) added to the ensemble
#   3. rerank depth 50 -> 100 for the two v13 cross-encoders
# Memory: scoring is chunked (RAM); review-CE training peaks at ~4-7 GB VRAM.
# Run from the repo root: bash scripts/auto_round6.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"
L12=cross-encoder/ms-marco-MiniLM-L-12-v2
L6=cross-encoder/ms-marco-MiniLM-L-6-v2

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save)" | tail -n 12 >> "$LOG/summary.txt"
}

# 1. L6 cross-encoders on cand_long, then the 4-CE ensemble
for v in v5 v9; do
  step "score_${v}_long" src/cross_rerank.py --skip-train --ckpt "outputs/cross_${v}.pt" --base-model $L6 \
       --cand outputs/cand_long --rerank-k 50 --submit "$LOG/${v}_long.csv" --save-scores "outputs/ce_${v}_long"
done
step ens_long4 src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_512_long outputs/ce_v10_long outputs/ce_v5_long outputs/ce_v9_long \
     --submit submissions/v18_long_ce_ens4.csv

# 2. per-review cross-encoder, then the 5-CE ensemble
step review_ce src/review_ce.py --cand outputs/cand_long --agg mean --n-neg 5 --batch-size 4 \
     --max-len 256 --epochs 2 --rerank-k 50 --ckpt outputs/cross_review.pt \
     --save-scores outputs/ce_review_long --submit "$LOG/review_long.csv"
step ens_long_rev src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_512_long outputs/ce_v10_long outputs/ce_review_long \
     --submit submissions/v19_long_ce_ens_rev.csv
step ens_long5 src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_512_long outputs/ce_v10_long outputs/ce_review_long outputs/ce_v5_long outputs/ce_v9_long \
     --submit submissions/v20_long_ce_ens5.csv

# 3. rerank the top-100 instead of the top-50 (v13 cross-encoders)
step score_512_k100 src/cross_rerank.py --skip-train --ckpt outputs/cross_512.pt --base-model $L12 \
     --cand outputs/cand_long --rerank-k 100 --max-len 512 --submit "$LOG/512_k100.csv" \
     --save-scores outputs/ce_512_long_k100
step score_v10_k100 src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $L12 \
     --cand outputs/cand_long --rerank-k 100 --submit "$LOG/v10_k100.csv" \
     --save-scores outputs/ce_v10_long_k100
step ens_k100 src/ensemble_ce.py --cand outputs/cand_long --k 100 \
     --scores outputs/ce_512_long_k100 outputs/ce_v10_long_k100 \
     --submit submissions/v21_long_ce_ens_k100.csv

echo "=== round 6 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

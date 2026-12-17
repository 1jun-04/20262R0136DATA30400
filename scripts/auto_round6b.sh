#!/usr/bin/env bash
# Round 6b: continue round 6 from the trained per-review cross-encoder (outputs/cross_review.pt).
# Every GPU process is capped at 60% of the 12 GB card (--vram-frac, default 0.6).
# Run from the repo root: bash scripts/auto_round6b.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"
L12=cross-encoder/ms-marco-MiniLM-L-12-v2

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save)" | tail -n 12 >> "$LOG/summary.txt"
}

# 1. per-review cross-encoder scores (val + test), top-50
step review_score src/review_ce.py --skip-train --ckpt outputs/cross_review.pt --cand outputs/cand_long \
     --agg mean --max-len 256 --rerank-k 50 --save-scores outputs/ce_review_long \
     --submit submissions/v19_long_review_ce.csv

# 2. ensembles with the per-review cross-encoder
step ens_long_rev src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_review_long outputs/ce_512_long outputs/ce_v10_long \
     --submit submissions/v20_long_ens_rev.csv
step ens_long5 src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_review_long outputs/ce_512_long outputs/ce_v10_long outputs/ce_v5_long outputs/ce_v9_long \
     --submit submissions/v21_long_ens5.csv

# 3. rerank the top-100 (R@100 0.912 vs R@50 0.844)
step review_k100 src/review_ce.py --skip-train --ckpt outputs/cross_review.pt --cand outputs/cand_long \
     --agg mean --max-len 256 --rerank-k 100 --save-scores outputs/ce_review_long_k100 \
     --submit "$LOG/review_k100.csv"
step score_512_k100 src/cross_rerank.py --skip-train --ckpt outputs/cross_512.pt --base-model $L12 \
     --cand outputs/cand_long --rerank-k 100 --max-len 512 --submit "$LOG/512_k100.csv" \
     --save-scores outputs/ce_512_long_k100
step score_v10_k100 src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $L12 \
     --cand outputs/cand_long --rerank-k 100 --submit "$LOG/v10_k100.csv" \
     --save-scores outputs/ce_v10_long_k100
step ens_k100 src/ensemble_ce.py --cand outputs/cand_long --k 100 \
     --scores outputs/ce_review_long_k100 outputs/ce_512_long_k100 outputs/ce_v10_long_k100 \
     --submit submissions/v22_long_ens_rev_k100.csv

echo "=== round 6b done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

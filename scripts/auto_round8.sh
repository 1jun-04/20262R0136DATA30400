#!/usr/bin/env bash
# Round 8: top-100 reranking with the first per-review CE, then both per-review CEs together.
# Run from the repo root: bash scripts/auto_round8.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save)" | tail -n 12 >> "$LOG/summary.txt"
}

# 1. first per-review CE (2 epochs) on the top-100
step review_k100b src/review_ce.py --skip-train --ckpt outputs/cross_review.pt --cand outputs/cand_long \
     --agg mean --max-len 256 --rerank-k 100 --vram-frac 0.7 --save-scores outputs/ce_review_long_k100 \
     --submit submissions/v26_long_review_k100.csv

# 2. both per-review CEs on the top-100
step ens_rev12_k100 src/ensemble_ce.py --cand outputs/cand_long --k 100 \
     --scores outputs/ce_review2_long_k100 outputs/ce_review_long_k100 \
     --submit submissions/v27_long_review12_k100.csv

echo "=== round 8 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

#!/usr/bin/env bash
# Round 7: stronger per-review cross-encoder (3 epochs), then rerank depth 100.
# GPU cap 70% (~8.5 GB; other apps hold ~3 GB of the 12 GB card).
# Run from the repo root: bash scripts/auto_round7.sh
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

# 1. per-review CE, 3 epochs (2 epochs was still improving: 0.6745 -> 0.6870)
step review2 src/review_ce.py --cand outputs/cand_long --agg mean --n-neg 5 --batch-size 4 \
     --max-len 256 --epochs 3 --rerank-k 50 --vram-frac 0.7 --ckpt outputs/cross_review2.pt \
     --save-scores outputs/ce_review2_long --submit submissions/v23_long_review2.csv

# 2. the two per-review CEs together
step ens_rev12 src/ensemble_ce.py --cand outputs/cand_long \
     --scores outputs/ce_review2_long outputs/ce_review_long \
     --submit submissions/v24_long_review12.csv

# 3. rerank the top-100 with the new per-review CE (R@100 0.912 vs R@50 0.844)
step review2_k100 src/review_ce.py --skip-train --ckpt outputs/cross_review2.pt --cand outputs/cand_long \
     --agg mean --max-len 256 --rerank-k 100 --vram-frac 0.7 --save-scores outputs/ce_review2_long_k100 \
     --submit submissions/v25_long_review2_k100.csv

echo "=== round 7 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

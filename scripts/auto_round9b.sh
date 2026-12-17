#!/usr/bin/env bash
# Round 9b: resume round 9 after an interrupt - score test with the trained review4 checkpoint.
# Run from the repo root: bash scripts/auto_round9b.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|test)" | tail -n 12 >> "$LOG/summary.txt"
}

step review4_score src/review_ce.py --skip-train --ckpt outputs/cross_review4.pt --cand outputs/cand_long \
     --agg mean --max-len 384 --rerank-k 100 --score-bs 128 --vram-frac 0.7 \
     --save-scores outputs/ce_review4_k100 --submit submissions/v33_review4_k100.csv
step ens_r4_r3_r2 src/ensemble_ce.py --k 100 \
     --scores outputs/ce_review3_k100 outputs/ce_review4_k100 outputs/ce_review2_long_k100 \
     --submit submissions/v34_review34_2.csv
step agg_r4 src/agg_sweep.py --raw outputs/ce_review4_k100 --submit submissions/v35_review4_pool.csv
echo "=== round 9b done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

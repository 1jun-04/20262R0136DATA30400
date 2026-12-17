#!/usr/bin/env bash
# Round 2: build on the 512-token bi-encoder (round 1 best).
# Run from the repo root: bash scripts/auto_round2.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"
CE=cross-encoder/ms-marco-MiniLM-L-12-v2

step() {  # step <name> <args...>
  local name=$1; shift
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  echo "    exit=$?  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|val|epoch|stage-2|fold|save)|^  \[" | tail -n 20 >> "$LOG/summary.txt"
}

# 1. test submission: 512-token bi-encoder candidates + v10 cross-encoder
step sub_long_v10 src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $CE \
     --cand outputs/cand_long --rerank-k 50 --submit submissions/v11_long_ce.csv \
     --save-scores outputs/ce_v10_long

# 2. cross-encoder retrained on the new candidates with 512-token inputs
step ce512 src/cross_rerank.py --base-model $CE --cand outputs/cand_long --max-len 512 \
     --epochs 2 --n-neg 7 --neg-depth 50 --rerank-k 50 \
     --ckpt outputs/cross_512.pt --submit submissions/v12_long_ce512.csv \
     --save-scores outputs/ce_512_long

echo "=== round 2 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

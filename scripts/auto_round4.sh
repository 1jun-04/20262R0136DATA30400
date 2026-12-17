#!/usr/bin/env bash
# Round 4: test submissions on the self-trained bi-encoder's candidates (cand_st),
# a self-trained cross-encoder, and a cross-encoder ensemble.
# Run from the repo root: bash scripts/auto_round4.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|val|epoch|stage-2|pseudo|save)|^  \[" | tail -n 20 >> "$LOG/summary.txt"
}

# 1. self-trained bi-encoder + 512-token cross-encoder (test submission)
step sub_st_512 src/cross_rerank.py --skip-train --ckpt outputs/cross_512.pt --base-model $CE \
     --cand outputs/cand_st --rerank-k 50 --max-len 512 \
     --submit submissions/v14_st_ce512.csv --save-scores outputs/ce_512_st

# 2. cross-encoder trained on train + pseudo-labelled queries
step ce512_st src/cross_rerank.py --base-model $CE --cand outputs/cand_st --max-len 512 \
     --pseudo outputs/pseudo_r1.json --epochs 2 --n-neg 7 --neg-depth 50 --rerank-k 50 \
     --ckpt outputs/cross_512_st.pt --submit submissions/v15_st_ce512st.csv --save-scores outputs/ce_512st_st

# 3. v10 cross-encoder on the same candidates, then the ensemble
step sub_st_v10 src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $CE \
     --cand outputs/cand_st --rerank-k 50 \
     --submit "$LOG/st_v10.csv" --save-scores outputs/ce_v10_st
step ens_st src/ensemble_ce.py --cand outputs/cand_st \
     --scores outputs/ce_512st_st outputs/ce_512_st outputs/ce_v10_st \
     --submit submissions/v16_st_ce_ens.csv

echo "=== round 4 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

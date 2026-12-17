#!/usr/bin/env bash
# Round 3: self-training with confident pseudo-labels on the unlabeled (val + test) queries.
# Run from the repo root: bash scripts/auto_round3.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|val|epoch|stage-2|pseudo|choose|save)|^  \[" | tail -n 20 >> "$LOG/summary.txt"
}

# 1. pseudo-labels from the round-2 pipeline (512-token bi-encoder + 512-token cross-encoder)
step pseudo src/pseudo.py --cand outputs/cand_long --scores outputs/ce_512_long --w 0.5 --target 0.85 \
     --out outputs/pseudo_r1.json

# 2. 512-token bi-encoder trained on train + pseudo-labelled queries
step train_st src/rerank.py --pseudo outputs/pseudo_r1.json --max-len 512 --grad-ckpt --epochs 3 \
     --ckpt outputs/ft_st.pt --submit "$LOG/st.csv"
step fuse_st src/fuse.py --ckpt outputs/ft_st.pt --max-len 512 --cand-out outputs/cand_st \
     --submit "$LOG/st_fused.csv"

# 3. both cross-encoders on the new candidates (val only)
step ce_st_v10 src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $CE \
     --cand outputs/cand_st --rerank-k 50 --val-only
step ce_st_512 src/cross_rerank.py --skip-train --ckpt outputs/cross_512.pt --base-model $CE \
     --cand outputs/cand_st --rerank-k 50 --max-len 512 --val-only

echo "=== round 3 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

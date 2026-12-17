#!/usr/bin/env bash
# Round 5: retrain the self-trained 512-token bi-encoder on all 20k labelled queries
# (validation included) + test pseudo-labels. No validation is possible, so the
# epoch count (2) and the RRF weight (0.5) come from the earlier runs.
# Run from the repo root: bash scripts/auto_round5.sh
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
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|pseudo|save)|^  \[" | tail -n 20 >> "$LOG/summary.txt"
}

# test pseudo-labels only (validation queries now have their real labels)
step pseudo_test -c "import json; r=json.load(open('outputs/pseudo_r1.json')); \
json.dump([x for x in r if x['split']=='test'], open('outputs/pseudo_test.json','w')); \
print('[save] outputs/pseudo_test.json', sum(x['split']=='test' for x in r))"

[ "${SKIP_TRAIN:-0}" = 1 ] || step train_full src/rerank.py --full-train --pseudo outputs/pseudo_test.json --max-len 512 --grad-ckpt \
     --epochs 2 --ckpt outputs/ft_full.pt --submit "$LOG/full.csv"
step fuse_full src/fuse.py --ckpt outputs/ft_full.pt --max-len 512 --cand-out outputs/cand_full \
     --variant concat+0.5max \
     --submit "$LOG/full_fused.csv"
step sub_full src/cross_rerank.py --skip-train --ckpt outputs/cross_512.pt --base-model $CE \
     --cand outputs/cand_full --rerank-k 50 --max-len 512 --w 0.5 \
     --submit submissions/v17_full_ce512.csv --save-scores outputs/ce_512_full

echo "=== round 5 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

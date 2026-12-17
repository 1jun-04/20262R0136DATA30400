#!/usr/bin/env bash
# Round 1: improve the first-stage bi-encoder.
#   each run: train bi-encoder -> fuse (val report + candidates) -> v10 cross-encoder on val
# Run from the repo root: bash scripts/auto_round1.sh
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
  grep -E "^\[(best|val|epoch|stage-2|fold|save)|^  \[" "$LOG/$name.log" | tail -n 20 >> "$LOG/summary.txt"
}

evaluate() {  # evaluate <tag> <max_len> <ckpt...>
  local tag=$1 len=$2; shift 2
  step "fuse_$tag" src/fuse.py --ckpt "$@" --max-len "$len" --cand-out "outputs/cand_$tag" \
       --submit "$LOG/${tag}_fused.csv"
  step "ce_$tag" src/cross_rerank.py --skip-train --ckpt outputs/cross_v10.pt --base-model $CE \
       --cand "outputs/cand_$tag" --rerank-k 50 --val-only
}

# 0. single-model baseline (v2 bi-encoder) end to end
evaluate v2 256 outputs/ft_v2.pt

# 1. re-mined hard negatives (ANCE-style): negatives from the fine-tuned models' lists
step train_ance src/rerank.py --cand-train outputs/cand_ft_train.csv --epochs 3 \
     --ckpt outputs/ft_ance.pt --submit "$LOG/ance.csv"
evaluate ance 256 outputs/ft_ance.pt

# 2. same, but skip the top-3 (likely false negatives: variants of the gold product)
step train_ance_s3 src/rerank.py --cand-train outputs/cand_ft_train.csv --neg-start 3 --epochs 3 \
     --ckpt outputs/ft_ance_s3.pt --submit "$LOG/ance_s3.csv"
evaluate ance_s3 256 outputs/ft_ance_s3.pt

# 3. longer inputs: 54% of products and 71% of queries exceed 256 tokens
step train_long src/rerank.py --max-len 512 --grad-ckpt --epochs 3 \
     --ckpt outputs/ft_long.pt --submit "$LOG/long.csv"
evaluate long 512 outputs/ft_long.pt

# 4. cross-fitted cross-encoder teacher, then distillation into the bi-encoder
step teacher src/teacher.py
step train_kd src/rerank.py --teacher outputs/teacher_train.npz --epochs 3 \
     --ckpt outputs/ft_kd.pt --submit "$LOG/kd.csv"
evaluate kd 256 outputs/ft_kd.pt

echo "=== round 1 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"

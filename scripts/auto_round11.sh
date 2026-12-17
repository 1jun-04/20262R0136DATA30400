#!/usr/bin/env bash
# Round 11: rerank the top-200 instead of the top-100.
# The first 100 candidates stay identical, so only ranks 101-200 are scored and the
# scores are appended to the saved k=100 scores (half the cost of a full k=200 run).
# GPU capped at 70% of the 12 GB card. Run from the repo root: bash scripts/auto_round11.sh
set -u
PY=${PY:-python}
export PYTHONPATH=src PYTHONIOENCODING=utf-8
LOG=outputs/auto
mkdir -p "$LOG"

# Resumable: a finished step leaves outputs/auto/done/<name> and is skipped when the
# script is run again; long scoring steps also keep finished chunks (*_parts folders).
DONE=$LOG/done
mkdir -p "$DONE"
step() {  # step <name> <args...>
  local name=$1; shift
  if [ -f "$DONE/$name" ]; then echo "=== $name  already done, skipped" | tee -a "$LOG/summary.txt"; return; fi
  echo "=== $name  start $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  "$PY" "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "    exit=$rc  end $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
  tr '\r' '\n' < "$LOG/$name.log" | grep -E "^\[(best|epoch|stage-2|save|test|split|concat|cv|rrf)" | tail -n 12 >> "$LOG/summary.txt"
  if [ $rc -eq 0 ]; then touch "$DONE/$name"; else echo "    step failed, stopping" | tee -a "$LOG/summary.txt"; exit $rc; fi
}

# 1. depth-200 candidates from the same bi-encoder as cand_long, then tail / extended lists
step fuse_d200 src/fuse.py --ckpt outputs/ft_long.pt --max-len 512 --depth 200 \
     --cand-out outputs/cand_d200 --submit "$LOG/d200_fused.csv"
step split_d200 src/extend_cand.py split

# 2. score ranks 101-200 with the cross-encoders of v30 (review3, review2) and review5
score_tail() {  # score_tail <name> <ckpt> <max_len>
  step "tail_$1" src/review_ce.py --skip-train --ckpt "$2" --cand outputs/cand_tail --agg mean \
       --max-len "$3" --rerank-k 100 --score-bs 128 --vram-frac 0.7 \
       --save-scores "outputs/ce_$1_tail" --submit "$LOG/tail_$1.csv"
}
score_tail review3 outputs/cross_review3.pt 384
step cat_review3 src/extend_cand.py concat --scores outputs/ce_review3_k100 outputs/ce_review3_tail outputs/ce_review3_k200
score_tail review2 outputs/cross_review2.pt 256
step cat_review2 src/extend_cand.py concat --scores outputs/ce_review2_long_k100 outputs/ce_review2_tail outputs/ce_review2_k200

# 3. v30 recipe on the top-200
step ens_k200 src/ensemble_ce.py --cand outputs/cand_ext --k 200 \
     --scores outputs/ce_review3_k200 outputs/ce_review2_k200 --submit submissions/v42_review3_2_k200.csv
step ltr_k200 src/ltr_fuse.py --cand outputs/cand_ext --k 200 --model lr \
     --scores outputs/ce_review3_k200 outputs/ce_review2_k200 --rrf-weights 1 0.5 0.5 \
     --submit submissions/v43_ltr_review3_2_k200.csv

score_tail review5 outputs/cross_review5.pt 512
step cat_review5 src/extend_cand.py concat --scores outputs/ce_review5_k100 outputs/ce_review5_tail outputs/ce_review5_k200
step ens_k200_r5 src/ensemble_ce.py --cand outputs/cand_ext --k 200 \
     --scores outputs/ce_review3_k200 outputs/ce_review5_k200 outputs/ce_review2_k200 \
     --submit submissions/v44_review3_5_2_k200.csv

echo "=== round 11 done $(date '+%m-%d %H:%M')" | tee -a "$LOG/summary.txt"
